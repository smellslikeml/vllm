# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BWAP: Batch-wise Adaptive FFN Pruning (eager functional path).

Training-free, activation-aware FFN neuron pruning for gated-MLP LLMs from
"Batch-wise Adaptive Pruning: Periodic Neuron Activation-Aware Weight
Pruning for Language Reasoning Models" (arXiv:2608.14003, COLM 2026).

This module implements Phase 1 (activation masking, the correctness
reference) and Phase 2a (gather-GEMM, the throughput path). CUDA-graph
capture (Phase 2b) is intentionally deferred: under vLLM's compiled +
piecewise-cudagraph path, between-replay buffer updates are only visible
when threaded as dynamic graph inputs or via a custom op reading
persistent buffers. The gathered weights live as plain tensors on
:class:`BWAPLayerState` to leave that extension seam open.
"""

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# Schedule constants from arXiv:2608.14003 (§3.3, App. L/N): T_init dense
# warmup steps seed the mask; the mask is refreshed every T_trans steps
# after T_E dense exploration steps (T_trans = T_E + T_p).
BWAP_WARMUP_STEPS = 64  # T_init
BWAP_PRUNE_INTERVAL = 20  # T_trans
BWAP_EXPLORE_STEPS = 2  # T_E


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """Reference SiluAndMul on a fused gate_up activation of shape [T, 2d]."""
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]


def dense_masked_mlp(
    x: torch.Tensor,
    gate_up_w: torch.Tensor,
    down_w: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Phase 1 correctness reference: full GEMMs, mask the activation.

    Args:
        x: Hidden states of shape [T, hidden].
        gate_up_w: Fused gate_up weight of shape [2 * D_ff, hidden].
        down_w: Down weight of shape [hidden, D_ff].
        mask: 0/1 neuron mask of shape [D_ff].

    Returns:
        Output hidden states of shape [T, hidden].
    """
    z = silu_and_mul(F.linear(x, gate_up_w)) * mask
    return F.linear(z, down_w)


def gather_ffn_weights(
    gate_up_w: torch.Tensor,
    down_w: torch.Tensor,
    keep_idx: torch.Tensor,
    d_ff: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather retained weight slices once per mask refresh (Phase 2a).

    Args:
        gate_up_w: Fused gate_up weight of shape [2 * D_ff, hidden].
        down_w: Down weight of shape [hidden, D_ff].
        keep_idx: Retained neuron indices of shape [k].
        d_ff: Full FFN intermediate size.

    Returns:
        Gathered (gate_up_k, down_k) of shapes [2k, hidden] and [hidden, k].
    """
    merged = torch.cat([keep_idx, keep_idx + d_ff])
    return (
        gate_up_w.index_select(0, merged).contiguous(),
        down_w.index_select(1, keep_idx).contiguous(),
    )


def fused_pruned_mlp(
    x: torch.Tensor,
    gate_up_k: torch.Tensor,
    down_k: torch.Tensor,
) -> torch.Tensor:
    """Phase 2a throughput path: plain k-wide GEMMs on gathered weights."""
    return F.linear(silu_and_mul(F.linear(x, gate_up_k)), down_k)


def is_gated_mlp(module: nn.Module) -> bool:
    """Whether the module has the gated-MLP shape BWAP hooks into."""
    return all(
        hasattr(module, attr) for attr in ("gate_up_proj", "down_proj", "act_fn")
    )


def check_bwap_eligibility(mlp: Any) -> str | None:
    """Check whether a gated MLP can run BWAP.

    Args:
        mlp: A module satisfying :func:`is_gated_mlp`.

    Returns:
        None if eligible, otherwise a human-readable reason for falling
        back to the dense forward.
    """
    if not isinstance(mlp.act_fn, SiluAndMul):
        return "activation is not SiluAndMul"
    for proj in (mlp.gate_up_proj, mlp.down_proj):
        if not isinstance(proj.quant_method, UnquantizedLinearMethod):
            return "quantized FFN weights are not supported"
        if proj.bias is not None:
            return "biased FFN is not supported"
    if get_tensor_model_parallel_world_size() != 1:
        return "BWAP requires tp_size == 1"
    return None


class BWAPLayerState:
    """Per-layer BWAP state: importance memory, mask, and gathered weights.

    Attached to an eligible MLP module as ``mlp.bwap_state``; the module's
    forward delegates here when present. The mask is shared across the
    batch and rebuilt from a max-aggregated importance memory, so the
    gather cost of Phase 2a is amortized over the prune interval.
    """

    def __init__(
        self,
        mlp: Any,
        sparsity: float,
        fused: bool,
        warmup_steps: int = BWAP_WARMUP_STEPS,
        prune_interval: int = BWAP_PRUNE_INTERVAL,
        explore_steps: int = BWAP_EXPLORE_STEPS,
    ) -> None:
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.act_fn = mlp.act_fn
        self.d_ff = mlp.down_proj.weight.shape[1]
        # k = round((1 - rho) * D_ff) retained neurons (arXiv:2608.14003).
        self.k = min(max(int(round((1.0 - sparsity) * self.d_ff)), 1), self.d_ff)
        self.fused = fused
        self.warmup_steps = warmup_steps
        self.prune_interval = prune_interval
        self.explore_steps = explore_steps
        self.step = 0
        self.mask_version = 0
        self.memory: torch.Tensor | None = None
        self.mask: torch.Tensor | None = None
        self.keep_idx: torch.Tensor | None = None
        self.gate_up_k: torch.Tensor | None = None
        self.down_k: torch.Tensor | None = None

    def _cycle_pos(self) -> int:
        return (self.step - self.warmup_steps) % self.prune_interval

    def _is_dense_step(self) -> bool:
        return self.step < self.warmup_steps or self._cycle_pos() < self.explore_steps

    def _is_refresh_step(self) -> bool:
        if self.step < self.warmup_steps:
            return self.step == self.warmup_steps - 1
        return self._cycle_pos() == self.explore_steps - 1

    def _update_memory(self, z: torch.Tensor) -> None:
        # Row-wise l2-normalize per token, then take the elementwise max
        # across the active rows of the batch (Eq. 2 + batch aggregation,
        # arXiv:2608.14003). In the eager path the forward batch contains
        # only active (un-finished) rows, so no padding/EOS filtering is
        # needed. The 1/sqrt(T) length debias is monotonic and does not
        # change the top-k ranking, so it is omitted.
        z_bar = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
        s = z_bar.abs().amax(dim=0)
        # Activation memory: elementwise max across update phases.
        self.memory = s if self.memory is None else torch.maximum(self.memory, s)

    def _refresh_mask(self) -> None:
        assert self.memory is not None
        self.keep_idx = torch.topk(self.memory, self.k).indices.sort().values
        self.mask = torch.zeros_like(self.memory)
        self.mask[self.keep_idx] = 1.0
        self.mask_version += 1
        if self.fused:
            self.gate_up_k, self.down_k = gather_ffn_weights(
                self.gate_up_proj.weight,
                self.down_proj.weight,
                self.keep_idx,
                self.d_ff,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the BWAP forward for this layer and advance the schedule."""
        dense = self._is_dense_step()
        refresh = dense and self._is_refresh_step()
        self.step += 1
        if not dense and self.mask is not None:
            if self.fused:
                assert self.gate_up_k is not None and self.down_k is not None
                return fused_pruned_mlp(x, self.gate_up_k, self.down_k)
            gate_up, _ = self.gate_up_proj(x)
            z = self.act_fn(gate_up) * self.mask
            out, _ = self.down_proj(z)
            return out
        gate_up, _ = self.gate_up_proj(x)
        z = self.act_fn(gate_up)
        self._update_memory(z)
        if refresh:
            self._refresh_mask()
        out, _ = self.down_proj(z)
        return out


class BWAPManager:
    """Constructs and attaches per-layer BWAP state to eligible MLPs."""

    def __init__(self, sparsity: float, fused: bool) -> None:
        if not 0.0 <= sparsity < 1.0:
            raise ValueError(f"bwap_sparsity must be in [0, 1), got {sparsity}.")
        self.sparsity = sparsity
        self.fused = fused
        self.layer_states: list[BWAPLayerState] = []

    @classmethod
    def maybe_attach(
        cls, model: nn.Module, model_config: "ModelConfig"
    ) -> "BWAPManager":
        """Attach a :class:`BWAPLayerState` to every eligible gated MLP.

        Ineligible layers (quantized, biased, TP > 1, non-SiluAndMul) are
        skipped with a warning and keep the original dense forward.

        Args:
            model: The loaded model (top-level module).
            model_config: The vLLM ModelConfig carrying the BWAP knobs.

        Returns:
            The manager holding all attached per-layer states.
        """
        manager = cls(
            sparsity=model_config.bwap_sparsity,
            fused=model_config.bwap_fused,
        )
        if not model_config.enforce_eager:
            logger.warning(
                "BWAP is implemented for the eager path only; mask refreshes "
                "are not visible under CUDA graph capture (Phase 2b is "
                "deferred). Run with enforce_eager=True for correct results."
            )
        for name, module in model.named_modules():
            if not is_gated_mlp(module):
                continue
            reason = check_bwap_eligibility(module)
            if reason is not None:
                logger.warning(
                    "BWAP: skipping %s (%s); falling back to dense forward.",
                    name,
                    reason,
                )
                continue
            state = BWAPLayerState(module, manager.sparsity, manager.fused)
            setattr(module, "bwap_state", state)
            manager.layer_states.append(state)
        logger.info(
            "BWAP enabled: attached to %d FFN layers (sparsity=%.2f, fused=%s).",
            len(manager.layer_states),
            manager.sparsity,
            manager.fused,
        )
        return manager
