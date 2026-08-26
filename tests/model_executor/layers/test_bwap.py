# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for BWAP (Batch-wise Adaptive FFN Pruning), eager path.

Covers Phase 1 vs Phase 2a numerical equivalence, eligibility guards, and the
**per-request** warmup -> explore -> prune schedule from arXiv:2608.14003 —
including the continuous-batching case where a late-joining request must run its
own warmup instead of being pruned with other requests' mask.

Run `pytest tests/model_executor/layers/test_bwap.py`.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import vllm.model_executor.layers.bwap as bwap
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.bwap import (
    BWAPLayerState,
    BWAPManager,
    check_bwap_eligibility,
    compute_row_modes,
    dense_masked_mlp,
    fused_pruned_mlp,
    gather_ffn_weights,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.llama import LlamaMLP


class _NativeSiluAndMul(SiluAndMul):
    """SiluAndMul forced onto the reference implementation so the tests do
    not depend on the compiled vllm._C silu_and_mul kernel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return SiluAndMul.forward_native(x)


class _TinyLinear(nn.Module):
    """Stand-in for a vLLM parallel linear: returns (output, bias)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features)) if bias else None
        self.quant_method = object() if quantized else UnquantizedLinearMethod()
        self.num_calls = 0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.num_calls += 1
        return F.linear(x, self.weight, self.bias), self.bias


class TinyGatedMLP(nn.Module):
    """Mimics the Llama gate_up_proj / SiluAndMul / down_proj FFN layout."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.gate_up_proj = _TinyLinear(
            hidden_size, 2 * intermediate_size, bias=bias, quantized=quantized
        )
        self.down_proj = _TinyLinear(
            intermediate_size, hidden_size, bias=bias, quantized=quantized
        )
        self.act_fn = _NativeSiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        z = self.act_fn(gate_up)
        out, _ = self.down_proj(z)
        return out


@pytest.fixture(autouse=True)
def _single_tp(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bwap, "get_tensor_model_parallel_world_size", lambda: 1)


def _dense(x, w_gu, w_down):
    ones = torch.ones(w_down.shape[1], dtype=x.dtype)
    return dense_masked_mlp(x, w_gu, w_down, ones)


# --- Phase 1 vs 2a equivalence + gather correctness ------------------------


def test_fused_pruned_mlp_matches_dense_masked_mlp() -> None:
    torch.manual_seed(0)
    hidden, d_ff, k, tokens = 32, 64, 30, 8
    x = torch.randn(tokens, hidden, dtype=torch.float64)
    gate_up_w = torch.randn(2 * d_ff, hidden, dtype=torch.float64)
    down_w = torch.randn(hidden, d_ff, dtype=torch.float64)
    keep_idx = torch.randperm(d_ff)[:k].sort().values
    mask = torch.zeros(d_ff, dtype=torch.float64)
    mask[keep_idx] = 1.0
    gate_up_k, down_k = gather_ffn_weights(gate_up_w, down_w, keep_idx, d_ff)
    expected = dense_masked_mlp(x, gate_up_w, down_w, mask)
    actual = fused_pruned_mlp(x, gate_up_k, down_k)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_gather_ffn_weights_pairs_gate_and_up_rows() -> None:
    hidden, d_ff = 4, 8
    gate_up_w = torch.arange(2 * d_ff * hidden, dtype=torch.float32).reshape(
        2 * d_ff, hidden
    )
    down_w = torch.arange(hidden * d_ff, dtype=torch.float32).reshape(hidden, d_ff)
    keep_idx = torch.tensor([1, 5])
    gate_up_k, down_k = gather_ffn_weights(gate_up_w, down_w, keep_idx, d_ff)
    expected_rows = torch.cat([gate_up_w[keep_idx], gate_up_w[keep_idx + d_ff]])
    torch.testing.assert_close(gate_up_k, expected_rows)
    torch.testing.assert_close(down_k, down_w[:, keep_idx])


# --- Eligibility -----------------------------------------------------------


def test_eligibility_guards() -> None:
    eligible = TinyGatedMLP(hidden_size=16, intermediate_size=32)
    assert check_bwap_eligibility(eligible) is None

    # TP > 1 stays eligible for the Phase-1 masked path (per-shard pruning); the
    # fused gather-GEMM is what needs TP == 1, and the manager disables it there.
    assert BWAPManager(sparsity=0.5, fused=True, tp_size=2).fused is False
    assert BWAPManager(sparsity=0.5, fused=True, tp_size=1).fused is True

    reason = check_bwap_eligibility(TinyGatedMLP(16, 32, quantized=True))
    assert reason is not None and "quantized" in reason
    reason = check_bwap_eligibility(TinyGatedMLP(16, 32, bias=True))
    assert reason is not None and "biased" in reason
    gelu = TinyGatedMLP(16, 32)
    gelu.act_fn = nn.GELU()  # type: ignore[assignment]
    reason = check_bwap_eligibility(gelu)
    assert reason is not None and "SiluAndMul" in reason


# --- Per-request scheduling (the fix) --------------------------------------


def test_compute_row_modes_per_request() -> None:
    """Warmup rows collect; post-warmup rows prune during the sparse window and
    collect during exploration — evaluated independently per request."""
    t_init, t_prune, t_trans = 4, 3, 5  # explore = 2
    # steps: 0 (warmup), 3 (warmup), 4 (cycle_pos 0 -> prune), 6 (pos 2 -> prune),
    # 7 (pos 3 -> explore/collect), 9 (pos 0 -> prune)
    steps = torch.tensor([0, 3, 4, 6, 7, 9])
    prune, collect = compute_row_modes(
        steps, t_init=t_init, t_prune=t_prune, t_trans=t_trans
    )
    assert prune.tolist() == [False, False, True, True, False, True]
    assert collect.tolist() == [True, True, False, False, True, False]


def test_late_joiner_not_pruned_under_continuous_batching() -> None:
    """The bug this fixes: a request at decode step 0 batched with a long-running
    request must run its OWN warmup (collect), not be pruned with the shared
    mask. A global counter would prune both."""
    mgr = BWAPManager(sparsity=0.5, fused=False, warmup_steps=64)
    seq = torch.tensor([1064, 1])  # old req (step 1000), new joiner (step 0)
    pl = torch.tensor([64, 1])  # prompt lens
    mgr.prepare(["old", "new"], seq, pl, is_decode=True)
    assert mgr.prune_rows.tolist() == [True, False]  # new joiner collects
    assert mgr.has_prune and mgr.has_collect and not mgr.all_prune


def test_layer_forward_per_row_gating() -> None:
    """A mixed decode batch: the pruning row gets the shared mask; the exploring
    row stays dense and contributes to the score."""
    torch.manual_seed(0)
    hidden, d_ff = 16, 32
    mlp = TinyGatedMLP(hidden, d_ff)
    mgr = BWAPManager(sparsity=0.5, fused=False, warmup_steps=2, prune_steps=3, explore_steps=2)
    state = BWAPLayerState(mlp, mgr)
    x = torch.randn(2, hidden)

    # Step 1: both rows in warmup (steps 0,0) -> collect, seeds the mask memory.
    mgr.prepare(["a", "b"], torch.tensor([2, 2]), torch.tensor([2, 2]), is_decode=True)
    state.forward(x)  # steps = 0 -> both collect

    # Step 2: req a past warmup & pruning (step 5), req b still exploring (step 1).
    mgr.prepare(["a", "b"], torch.tensor([7, 3]), torch.tensor([2, 2]), is_decode=True)
    assert mgr.prune_rows.tolist() == [True, False]
    out = state.forward(x)

    mask = state.mask  # materialized during the forward
    w_gu, w_down = mlp.gate_up_proj.weight, mlp.down_proj.weight
    exp_prune = dense_masked_mlp(x[:1], w_gu, w_down, mask)
    exp_collect = _dense(x[1:], w_gu, w_down)
    torch.testing.assert_close(out[:1], exp_prune, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out[1:], exp_collect, rtol=1e-4, atol=1e-4)


def test_all_prune_uses_fused_gather_path() -> None:
    """When every row prunes and fused=True, the k-wide gather-GEMM runs and the
    full-width projections are not called."""
    torch.manual_seed(0)
    hidden, d_ff = 16, 32
    mlp = TinyGatedMLP(hidden, d_ff)
    mgr = BWAPManager(sparsity=0.5, fused=True, warmup_steps=2, prune_steps=3, explore_steps=2)
    state = BWAPLayerState(mlp, mgr)
    x = torch.randn(2, hidden)

    mgr.prepare(["a", "b"], torch.tensor([2, 2]), torch.tensor([2, 2]), is_decode=True)
    state.forward(x)  # warmup collect -> seeds memory + (on next prune) gather
    calls_before = mlp.gate_up_proj.num_calls

    # Both rows pruning (steps 5) -> all_prune -> fused path.
    mgr.prepare(["a", "b"], torch.tensor([7, 7]), torch.tensor([2, 2]), is_decode=True)
    assert mgr.all_prune
    out = state.forward(x)
    assert mlp.gate_up_proj.num_calls == calls_before  # full GEMM skipped
    expected = fused_pruned_mlp(x, state.gate_up_k, state.down_k)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_prompt_forward_stays_dense_and_collects() -> None:
    """A non-decode (prompt/extend) forward collects from all rows and never
    prunes (row-count may exceed num_reqs)."""
    torch.manual_seed(0)
    mlp = TinyGatedMLP(16, 32)
    mgr = BWAPManager(sparsity=0.5, fused=False)
    state = BWAPLayerState(mlp, mgr)
    mgr.prepare(["a"], torch.tensor([8]), torch.tensor([8]), is_decode=False)
    assert mgr.prune_rows is None
    x = torch.randn(8, 16)  # 8 prompt tokens, 1 request
    out = state.forward(x)
    torch.testing.assert_close(
        out, _dense(x, mlp.gate_up_proj.weight, mlp.down_proj.weight), rtol=1e-4, atol=1e-4
    )
    assert state.memory is not None  # scores collected


# --- Wiring ----------------------------------------------------------------


def test_llama_mlp_forward_dispatches_to_bwap_state() -> None:
    torch.manual_seed(0)
    mlp = cast(Any, LlamaMLP.__new__(LlamaMLP))
    nn.Module.__init__(mlp)
    mlp.gate_up_proj = _TinyLinear(16, 64)
    mlp.down_proj = _TinyLinear(32, 16)
    mlp.act_fn = _NativeSiluAndMul()

    x = torch.randn(4, 16)
    expected = TinyGatedMLP.forward(mlp, x)
    out = mlp.forward(x)
    assert mlp.gate_up_proj.num_calls == 2
    torch.testing.assert_close(out, expected)

    sentinel = torch.full((4, 16), 7.0)
    mlp.bwap_state = SimpleNamespace(forward=lambda _: sentinel)
    assert mlp.forward(x) is sentinel
    assert mlp.gate_up_proj.num_calls == 2  # dense path not re-entered


def test_maybe_attach_only_eligible_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    class _TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_ok = TinyGatedMLP(16, 32)
            self.mlp_quant = TinyGatedMLP(16, 32, quantized=True)
            self.other = nn.Linear(16, 16)

    torch.manual_seed(0)
    monkeypatch.setattr(bwap, "get_tensor_model_parallel_world_size", lambda: 1)
    model = _TinyModel()
    model_config = SimpleNamespace(
        bwap_sparsity=0.5,
        bwap_fused=False,
        bwap_t_init=8,
        bwap_t_explore=4,
        bwap_t_prune=16,
        enforce_eager=True,
    )
    manager = BWAPManager.maybe_attach(model, model_config)  # type: ignore[arg-type]
    assert isinstance(getattr(model.mlp_ok, "bwap_state", None), BWAPLayerState)
    assert not hasattr(model.mlp_quant, "bwap_state")
    assert not hasattr(model.other, "bwap_state")
    assert len(manager.layer_states) == 1


def test_manager_rejects_invalid_sparsity() -> None:
    with pytest.raises(ValueError, match="bwap_sparsity"):
        BWAPManager(sparsity=1.0, fused=False)
