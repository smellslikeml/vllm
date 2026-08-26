# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BWAP: Batch-wise Adaptive FFN Pruning (eager functional path).

Training-free, activation-aware FFN neuron pruning for gated-MLP LLMs from
"Batch-wise Adaptive Pruning: Periodic Neuron Activation-Aware Weight
Pruning for Language Reasoning Models" (arXiv:2608.14003, COLM 2026).

Implements Phase 1 (activation masking, the correctness reference) and Phase 2a
(gather-GEMM, the throughput path). CUDA-graph capture (Phase 2b) is
intentionally deferred: under vLLM's compiled + piecewise-cudagraph path,
between-replay buffer updates are only visible when threaded as dynamic graph
inputs or via a custom op reading persistent buffers. The gathered weights live
as plain tensors on :class:`BWAPLayerState` to leave that extension seam open.

**Scheduling is per request, not global.** The step count for each request is
``seq_len - prompt_len`` (its own decode position), so under continuous batching
a late-joining request runs its own ``T_init`` warmup rather than being pruned
immediately with a mask built from other requests' activations. Each decode
forward gates its batch rows by phase: rows still exploring contribute to the
shared importance score; rows past warmup have the shared mask applied. This
mirrors the SGLang reference (per-request ``compute_row_modes`` gating that,
under a synchronized decode batch, reduces exactly to the paper's global
schedule).
"""

import math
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

# Schedule defaults mirror the SGLang reference's validated run (arXiv:2608.14003):
# T_init dense warmup steps seed the mask; thereafter each request alternates
# T_prune sparse steps and T_explore dense steps. The transition period
# T_trans = T_prune + T_explore = 20 tracks the paper's ~22-token median neuron
# re-firing period. Tunable per run via --bwap-t-{init,explore,prune}.
BWAP_WARMUP_STEPS = 8  # T_init
BWAP_PRUNE_STEPS = 16  # T_prune
BWAP_EXPLORE_STEPS = 4  # T_explore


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


_EPS = 1e-8


def _row_l2_normalize(z: torch.Tensor) -> torch.Tensor:
    """L2-normalize each token's activation vector (row-wise)."""
    return z / z.norm(dim=-1, keepdim=True).clamp_min(_EPS)


def compute_prompt_scores(z: torch.Tensor) -> torch.Tensor:
    """Importance over a prompt/extend forward (Eq. 2 pooled, arXiv:2608.14003).

    Row-L2-normalize each token, then take the column-L2 over tokens divided by
    ``sqrt(T)`` -- the pooled per-neuron score the SGLang reference seeds ``s0``
    with. Distinct from decode scoring, which is a per-row max (Eq. 3).
    """
    z_norm = _row_l2_normalize(z.float())
    return z_norm.norm(dim=0) / math.sqrt(max(z.shape[0], 1))


def compute_decode_scores(z: torch.Tensor) -> torch.Tensor:
    """Importance over decode rows: Eq. 2 per row (T=1), Eq. 3 batch max.

    Each row is one token of one exploring request, so the per-sequence score is
    the magnitude of its row-normalized activation and the batch aggregation is
    the element-wise max across rows.
    """
    return _row_l2_normalize(z.float()).abs().amax(dim=0)


def compute_row_modes(
    steps: torch.Tensor, *, t_init: int, t_prune: int, t_trans: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-request (prune_rows, collect_rows) boolean masks from decode steps.

    A request explores (collects, no prune) for its first ``t_init`` steps, then
    alternates ``t_prune`` sparse steps and ``t_trans - t_prune`` explore steps.
    ``collect_rows`` is the exact complement of ``prune_rows``: a row either
    contributes to the shared score this step or has the mask applied to it.
    ``torch`` int ``%`` is non-negative; ``in_init`` rows are excluded anyway.
    """
    in_init = steps < t_init
    cycle_pos = (steps - t_init) % t_trans
    prune_rows = (~in_init) & (cycle_pos < t_prune)
    return prune_rows, ~prune_rows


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
        None if eligible, otherwise a human-readable reason for falling back to
        the dense forward.
    """
    if not isinstance(mlp.act_fn, SiluAndMul):
        return "activation is not SiluAndMul"
    for proj in (mlp.gate_up_proj, mlp.down_proj):
        if not isinstance(proj.quant_method, UnquantizedLinearMethod):
            return "quantized FFN weights are not supported"
        if proj.bias is not None:
            return "biased FFN is not supported"
    # TP > 1 is eligible for the Phase-1 masked path: gate_up_proj shards the
    # intermediate dim, so each rank scores and prunes its own shard's neurons
    # with no cross-rank communication (per-shard top-k, as in the SGLang
    # reference). Only the fused gather-GEMM needs tp_size == 1 (the manager
    # disables it under TP).
    return None


class BWAPLayerState:
    """Per-layer BWAP state: importance memory, shared mask, gathered weights.

    Attached to an eligible MLP as ``mlp.bwap_state``; the MLP forward delegates
    here. The per-row phase for the current step is read from the shared
    :class:`BWAPManager` (set once per forward), so a single manager drives every
    layer. The mask is rebuilt lazily and version-gated: exploration updates the
    importance memory (bumping ``mem_version``), and the next step that needs the
    mask rematerializes it (and, if fused, re-gathers the retained weights).
    """

    def __init__(self, mlp: Any, manager: "BWAPManager") -> None:
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.act_fn = mlp.act_fn
        self.d_ff = mlp.down_proj.weight.shape[1]
        self.manager = manager
        # k = round((1 - rho) * D_ff) retained neurons (arXiv:2608.14003).
        self.k = manager.k_for(self.d_ff)
        self.memory: torch.Tensor | None = None
        self.mask: torch.Tensor | None = None
        self.keep_idx: torch.Tensor | None = None
        self.mem_version = 0
        self.mask_version = -1
        self.gate_up_k: torch.Tensor | None = None
        self.down_k: torch.Tensor | None = None

    def _update_memory(self, scores: torch.Tensor) -> None:
        # Max-aggregate a per-neuron importance score into the running memory
        # (arXiv:2608.14003, Eq. 3). ``scores`` comes from ``compute_prompt_scores``
        # (Eq. 2 pooled, on a prompt/extend forward) or ``compute_decode_scores``
        # (per-row max, on decode) -- the prompt/decode split mirrors the SGLang
        # reference. The memory is a per-layer running max SHARED across requests
        # and never reset: finished requests are retired by the scheduler (so they
        # stop contributing) and the keep-mask is a shared batch mask by design.
        self.memory = (
            scores.detach()
            if self.memory is None
            else torch.maximum(self.memory, scores)
        )
        self.mem_version += 1

    def _mask_for(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Rematerialize the shared keep-mask (and gathered weights) if stale."""
        if self.mask is None or self.mask_version != self.mem_version:
            if self.memory is None:
                # No scores yet: an all-ones mask reproduces the dense output.
                self.mask = torch.ones(self.d_ff, dtype=torch.float32, device=device)
                self.keep_idx = None
                self.gate_up_k = self.down_k = None
            else:
                self.keep_idx = torch.topk(self.memory, self.k).indices.sort().values
                self.mask = torch.zeros(self.d_ff, dtype=torch.float32, device=device)
                self.mask[self.keep_idx] = 1.0
                if self.manager.fused:
                    self.gate_up_k, self.down_k = gather_ffn_weights(
                        self.gate_up_proj.weight,
                        self.down_proj.weight,
                        self.keep_idx,
                        self.d_ff,
                    )
            self.mask_version = self.mem_version
        return self.mask.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the BWAP forward for this layer using the manager's row phases."""
        m = self.manager
        prune_rows = m.prune_rows
        # Dense path when this is not a clean per-request decode step. Two cases:
        #  - prompt/extend (prune_rows is None): seed the mask from the pooled
        #    prompt score s0 (Eq. 2), like the SGLang reference's PROMPT phase.
        #  - a decode row-count mismatch (e.g. speculative decode packs multiple
        #    tokens per request): stay dense and do NOT collect, so mislabeled
        #    rows never enter the importance memory (matches the reference).
        if prune_rows is None or x.shape[0] != prune_rows.shape[0]:
            gate_up, _ = self.gate_up_proj(x)
            z = self.act_fn(gate_up)
            if prune_rows is None and z.shape[0] > 0:
                self._update_memory(compute_prompt_scores(z))
            out, _ = self.down_proj(z)
            return out

        # All-prune fast path: whole batch pruning with a shared mask -> k-wide
        # gather-GEMM (Phase 2a). Falls through if the mask has no scores yet.
        if m.all_prune and self.fused_ready:
            self._mask_for(x.device, x.dtype)
            if self.gate_up_k is not None:
                return fused_pruned_mlp(x, self.gate_up_k, self.down_k)

        # Mixed / masked path: full GEMMs, gate each row by its phase.
        gate_up, _ = self.gate_up_proj(x)
        z = self.act_fn(gate_up)
        if m.has_collect:
            self._update_memory(compute_decode_scores(z[m.collect_rows]))
        if m.has_prune:
            mask = self._mask_for(x.device, x.dtype)
            gate = prune_rows.view(-1, *([1] * (z.dim() - 1)))
            z = torch.where(gate, z * mask, z)
        out, _ = self.down_proj(z)
        return out

    @property
    def fused_ready(self) -> bool:
        return self.manager.fused


class BWAPManager:
    """Owns the per-request schedule and every layer's BWAP state.

    ``prepare_from_runner`` is called once per forward (before the model runs) to
    set the per-row phase for this step from the batch's per-request decode
    positions; every :class:`BWAPLayerState` then reads that shared phase.
    """

    def __init__(
        self,
        sparsity: float,
        fused: bool,
        warmup_steps: int = BWAP_WARMUP_STEPS,
        prune_steps: int = BWAP_PRUNE_STEPS,
        explore_steps: int = BWAP_EXPLORE_STEPS,
        tp_size: int = 1,
    ) -> None:
        if not 0.0 <= sparsity < 1.0:
            raise ValueError(f"bwap_sparsity must be in [0, 1), got {sparsity}.")
        self.sparsity = sparsity
        self.tp_size = tp_size
        if fused and tp_size != 1:
            logger.warning(
                "BWAP: fused gather-GEMM requires tp_size == 1; falling back to "
                "the Phase-1 masked path under tp_size=%d.",
                tp_size,
            )
            fused = False
        self.fused = fused
        self.t_init = warmup_steps
        self.t_prune = prune_steps
        self.t_trans = prune_steps + explore_steps
        self.layer_states: list[BWAPLayerState] = []
        # Per-request prompt length, recorded while the request is still
        # prefilling; decode step = seq_len - prompt_len thereafter.
        self.prompt_lens: dict[str, int] = {}
        self._seen: set[str] = set()
        # Current-step per-row phase (set by prepare_from_runner).
        self.prune_rows: torch.Tensor | None = None
        self.collect_rows: torch.Tensor | None = None
        self.has_prune = False
        self.has_collect = False
        self.all_prune = False

    def k_for(self, d_ff: int) -> int:
        return min(max(int(round((1.0 - self.sparsity) * d_ff)), 1), d_ff)

    def prepare(
        self,
        req_ids: list[str],
        seq_lens: torch.Tensor,
        prompt_lens: torch.Tensor,
        is_decode: bool,
    ) -> None:
        """Set the per-row phase from this forward's batch (pure, testable).

        Args:
            req_ids: Request ids for the ``num_reqs`` rows.
            seq_lens: Per-request sequence length, shape [num_reqs].
            prompt_lens: Per-request prompt length, shape [num_reqs].
            is_decode: Whether this is a one-token-per-request decode forward.
        """
        if not is_decode or seq_lens.numel() == 0:
            # Prompt/extend (or empty): stay dense; the layer collects from all
            # rows via its row-count-mismatch path.
            self.prune_rows = self.collect_rows = None
            self.has_prune = False
            self.has_collect = True
            self.all_prune = False
            return
        steps = (seq_lens - prompt_lens).clamp_min(0)
        self.prune_rows, self.collect_rows = compute_row_modes(
            steps, t_init=self.t_init, t_prune=self.t_prune, t_trans=self.t_trans
        )
        self.has_prune = bool(self.prune_rows.any())
        self.has_collect = bool(self.collect_rows.any())
        self.all_prune = self.has_prune and not self.has_collect

    def prepare_from_runner(self, runner: Any) -> None:
        """Wire :meth:`prepare` to the vLLM GPU model runner (eager path).

        NOTE: this is the vLLM-version-specific coupling — the exact fields for
        per-request seq/prompt lengths and the decode/extend split need
        validation against a live server (the CUDA-graph 2b path is separate).
        Kept in one place so the runner diff is a single guarded call.
        """
        ib = getattr(runner, "input_batch", None)
        num_reqs = getattr(ib, "num_reqs", 0) if ib is not None else 0
        if num_reqs == 0:
            self.prepare([], runner.seq_lens[:0], runner.seq_lens[:0], is_decode=False)
            return
        req_ids = list(ib.req_ids[:num_reqs])
        seq_lens = runner.seq_lens[:num_reqs]
        # Record/refresh prompt_len while a request is still prefilling; once it
        # is decoding, seq_len - prompt_len is its own decode step. num_prompt
        # tokens is the stable per-request prompt length in the persistent batch.
        num_prompt = getattr(ib, "num_prompt_tokens", None)
        prompt_list = []
        for i, rid in enumerate(req_ids):
            pl = int(num_prompt[i]) if num_prompt is not None else int(seq_lens[i])
            self.prompt_lens[rid] = pl
            prompt_list.append(pl)
        prompt_lens = torch.tensor(
            prompt_list, device=seq_lens.device, dtype=seq_lens.dtype
        )
        # One token per request => decode; otherwise treat as prompt/extend.
        num_tokens = int(getattr(runner, "_num_input_tokens", num_reqs) or num_reqs)
        is_decode = num_tokens == num_reqs
        # Drop finished requests from the prompt-len table to bound growth.
        live = set(req_ids)
        stale = self._seen - live
        for rid in stale:
            self.prompt_lens.pop(rid, None)
        self._seen = live
        self.prepare(req_ids, seq_lens, prompt_lens, is_decode=is_decode)

    @classmethod
    def maybe_attach(
        cls, model: nn.Module, model_config: "ModelConfig"
    ) -> "BWAPManager":
        """Attach a :class:`BWAPLayerState` to every eligible gated MLP.

        Ineligible layers (quantized, biased, non-SiluAndMul) are skipped with a
        warning and keep the original dense forward. TP > 1 stays eligible for the
        Phase-1 masked path (per-shard pruning); only the fused path needs TP == 1.
        """
        manager = cls(
            sparsity=model_config.bwap_sparsity,
            fused=model_config.bwap_fused,
            warmup_steps=model_config.bwap_t_init,
            prune_steps=model_config.bwap_t_prune,
            explore_steps=model_config.bwap_t_explore,
            tp_size=get_tensor_model_parallel_world_size(),
        )
        if not model_config.enforce_eager:
            logger.warning(
                "BWAP is implemented for the eager path only; mask refreshes are "
                "not visible under CUDA graph capture (Phase 2b is deferred). Run "
                "with enforce_eager=True for correct results."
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
            state = BWAPLayerState(module, manager)
            setattr(module, "bwap_state", state)
            manager.layer_states.append(state)
        logger.info(
            "BWAP enabled: attached to %d FFN layers (sparsity=%.2f, fused=%s).",
            len(manager.layer_states),
            manager.sparsity,
            manager.fused,
        )
        return manager
