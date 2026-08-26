# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for BWAP (Batch-wise Adaptive FFN Pruning), eager path.

Covers the Phase 1 vs Phase 2a numerical equivalence, the eligibility
guards, and the warmup -> explore -> prune schedule from arXiv:2608.14003.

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


def test_fused_pruned_mlp_matches_dense_masked_mlp() -> None:
    """Phase 2a gather-GEMM must equal Phase 1 masking up to fp tolerance."""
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
    """Gathered gate_up rows must pair gate row i with up row i + D_ff."""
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


def test_eligibility_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """TP > 1, quantized, biased, or non-SiluAndMul MLPs must be ineligible."""
    eligible = TinyGatedMLP(hidden_size=16, intermediate_size=32)
    assert check_bwap_eligibility(eligible) is None

    monkeypatch.setattr(bwap, "get_tensor_model_parallel_world_size", lambda: 2)
    reason = check_bwap_eligibility(eligible)
    assert reason is not None and "tp_size" in reason
    monkeypatch.setattr(bwap, "get_tensor_model_parallel_world_size", lambda: 1)

    quantized = TinyGatedMLP(16, 32, quantized=True)
    reason = check_bwap_eligibility(quantized)
    assert reason is not None and "quantized" in reason

    biased = TinyGatedMLP(16, 32, bias=True)
    reason = check_bwap_eligibility(biased)
    assert reason is not None and "biased" in reason

    gelu_mlp = TinyGatedMLP(16, 32)
    gelu_mlp.act_fn = nn.GELU()  # type: ignore[assignment]
    reason = check_bwap_eligibility(gelu_mlp)
    assert reason is not None and "SiluAndMul" in reason


def test_schedule_warmup_explore_prune() -> None:
    """Warmup seeds the mask; explore refreshes it; sparse steps skip the
    full-width GEMMs and run on the gathered weights."""
    torch.manual_seed(0)
    warmup, interval, explore = 4, 5, 2
    mlp = TinyGatedMLP(hidden_size=16, intermediate_size=32)
    state = BWAPLayerState(
        mlp,
        sparsity=0.5,
        fused=True,
        warmup_steps=warmup,
        prune_interval=interval,
        explore_steps=explore,
    )
    x = torch.randn(3, 16)

    dense_calls = 0
    for _ in range(warmup):
        out = state.forward(x)
        assert out.shape == (3, 16)
        dense_calls += 1
        assert mlp.gate_up_proj.num_calls == dense_calls
    assert state.mask is not None and state.mask_version == 1
    assert int(state.mask.sum().item()) == state.k

    # Exploration block: dense steps, with a refresh on the last one.
    for _ in range(explore):
        state.forward(x)
        dense_calls += 1
        assert mlp.gate_up_proj.num_calls == dense_calls
    assert state.mask_version == 2
    mask = state.mask
    assert mask is not None

    # Sparse steps: full-width projections are not called; outputs match the
    # dense-masked reference for the current mask.
    gate_up_w, down_w = mlp.gate_up_proj.weight, mlp.down_proj.weight
    for _ in range(interval - explore):
        out = state.forward(x)
        expected = dense_masked_mlp(x, gate_up_w, down_w, mask)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
    assert mlp.gate_up_proj.num_calls == dense_calls


def test_llama_mlp_forward_dispatches_to_bwap_state() -> None:
    """Without bwap_state the forward is the original dense path; with it,
    the state owns the forward (mutually exclusive, no double-processing)."""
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


def test_maybe_attach_only_eligible_layers() -> None:
    """maybe_attach wires eligible MLPs and skips ineligible ones."""

    class _TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_ok = TinyGatedMLP(16, 32)
            self.mlp_quant = TinyGatedMLP(16, 32, quantized=True)
            self.other = nn.Linear(16, 16)

    torch.manual_seed(0)
    model = _TinyModel()
    model_config = SimpleNamespace(
        bwap_sparsity=0.5, bwap_fused=False, enforce_eager=True
    )

    manager = BWAPManager.maybe_attach(model, model_config)  # type: ignore[arg-type]

    assert isinstance(getattr(model.mlp_ok, "bwap_state", None), BWAPLayerState)
    assert not hasattr(model.mlp_quant, "bwap_state")
    assert not hasattr(model.other, "bwap_state")
    assert len(manager.layer_states) == 1


def test_manager_rejects_invalid_sparsity() -> None:
    with pytest.raises(ValueError, match="bwap_sparsity"):
        BWAPManager(sparsity=1.0, fused=False)
