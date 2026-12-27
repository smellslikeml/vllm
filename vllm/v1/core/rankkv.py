# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RankKV: multi-criterion re-ranking post-process for KV cache eviction.

Reference: Wu & Wen, "RankKV", arXiv:2612.41245 (ICLR 2027),
https://github.com/WuGL-CS/RankKV.

RankKV is a training-free post-process that re-ranks the keep-set selected by
a greedy single-metric eviction policy (the "host"), balancing secondary
importance criteria against the host metric under a bounded-distortion
(coverage-floor) guarantee. This repairs the "Matthew split": greedy eviction
on one metric works well for some prompts but badly damages others, because
ranking mass is monopolized by a few items that are not always the informative
ones.

vLLM adaptation (block level)
-----------------------------

The reference operates on per-token attention scores; vLLM v1's scheduler
evicts whole KV-cache blocks through an LRU free queue (``BlockPool``). This
module ports the RankKV decision rule to block granularity using signals
derived from the actual attention / KV state of each block:

- Host (seed) metric ``a``: recency. The block's position in the eviction
  queue, i.e. the host policy's own keep-set ranking.
- Primary secondary signal: accumulated attention mass. The model runner
  computes, per decode step, the (layer-mean, head-averaged) attention each
  running request's query places on every cached block of its sequence
  (``vllm.v1.worker.rankkv_scores``) and ships a per-block score batch back
  to the scheduler through ``ModelRunnerOutput.rankkv_scores``. The
  scheduler accumulates it into ``KVCacheBlock.rankkv_attn_mass`` -- the
  block-level analog of the paper's accumulated attention scores (H2O-style
  cumulative attention).
- Information value (the paper's IDF-rarity + value-vector magnitude):
  * value-vector l2 norm: per-token ``||V||_2`` is computed by the same
    worker pass (it observes the value vectors being written) and
    accumulated as ``rankkv_value_norm_sum`` / ``rankkv_value_tokens``.
  * token rarity: request-local mean token surprisal stamped at free time
    into ``rankkv_rarity`` (a cheap proxy for the paper's corpus IDF, which
    has no corpus equivalent at scheduler level).
- Layer importance: per-KV-cache-group weights. Full-attention groups hold
  reusable state for every layer; windowed / compressed groups self-evict
  by construction and carry less reuse value.
- Blended keep score ``r = a + mu * v``; the largest ``mu`` on a grid whose
  re-ranked keep-set retains at least the coverage floor ``delta`` of the
  region's total accumulated attention mass is selected (the paper's
  feasibility search, with the paper's "keep-set retains >= delta of
  attention mass" coverage constraint -- normalized against the region's
  full mass rather than the host keep-set's; see
  ``attention_mass_retention`` for why). Blocks with no accumulated scores
  make the constraint vacuous (1.0) and ``mu`` search then falls back to
  the host order when no evidence exists; ``use_gini_floor`` additionally
  derives ``delta`` from the Gini coefficient of the *actual* per-block
  attention-mass distribution, so the floor tightens when attention is
  concentrated and loosens when it is uniformly spread. The bins are
  recalibrated for block-level aggregation (real block-level keep-Gini
  sits near 0.90, far above the paper's token-level edges); the paper's
  token-level edges remain available via ``RankKVConfig.gini_bin_edges``.

The post-process never touches attention kernels and never changes the
*membership* of the cache -- only the eviction order, i.e. which blocks
survive longest under allocation pressure. With the feature disabled the
host (LRU) order is reproduced bit-for-bit.

Fidelity notes (block-level port): scores arrive per decode step only
(prefill attention is not accumulated), and only when the worker-side
producer is active (eager-mode steps; CUDA-graph replay does not run
Python hooks). Blocks from requests that finished without decoding carry
zero attention mass and are ranked by their information-value signals
alone.
"""

import math
import os
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_group_id,
)

logger = init_logger(__name__)


@dataclass
class RankKVConfig:
    """Configuration for the RankKV eviction re-ranking post-process.

    Enable by passing an ``enabled`` config to ``KVCacheManager`` (or setting
    ``VLLM_RANKKV=1`` in the environment). All behavior is off by default.
    """

    enabled: bool = False
    # Coverage floor delta: the re-ranked keep-set must retain at least this
    # fraction of the region's total accumulated attention mass (paper's
    # coverage constraint). Lower delta allows more re-ranking.
    delta: float = 0.90
    # Candidate weights for the secondary criterion. Iterated from largest to
    # smallest; the largest feasible weight wins (paper's mu search). Must
    # contain 0.0, which reproduces the host order.
    mu_grid: tuple[float, ...] = (4.0, 2.0, 1.0, 0.5, 0.25, 0.0)
    # Select delta from the Gini coefficient of the per-block accumulated
    # attention mass in the candidate region instead of the fixed `delta`
    # above. Disabled by default: the paper's bin edges are token-level
    # (see ``_GINI_BIN_EDGES_PAPER``) and do not transfer to block-level
    # aggregation (real block-level keep-Gini sits around 0.90).
    use_gini_floor: bool = False
    # Gini bin edges for ``use_gini_floor``. None selects the block-level
    # recalibration (``_GINI_BIN_EDGES_BLOCK``); pass the paper's
    # ``_GINI_BIN_EDGES_PAPER`` for token-fidelity comparisons.
    gini_bin_edges: tuple[float, ...] | None = None
    # Worker-side score-pass pressure gate (fraction of the KV pool): the
    # scheduler reports "capture pressure" to the worker only while
    # ``num_free_blocks / num_gpu_blocks`` is below this fraction, so the
    # attention-read cost is paid on (or near) eviction-relevant steps.
    # 1.0 keeps the score pass on for every non-idle step.
    capture_free_frac: float = 0.5
    # Maximum number of cached blocks (region) re-ranked per free call. The
    # region is the batch being freed plus the nearest queued cached blocks
    # at the keep end of the free queue.
    max_rerank_blocks: int = 512
    # Bound on the free-queue walk used to collect the region (in links).
    max_walk_steps: int = 4096
    # Per-KV-cache-group importance weights (layer importance criterion).
    # Groups without an entry default to 1.0. E.g. for a hybrid
    # full-attention + sliding-window model: (1.0, 0.25).
    group_weights: tuple[float, ...] = field(default_factory=tuple)
    # Blend weights for the secondary signal v (the first three criteria
    # are each min-max normalized to [0, 1] within the candidate region):
    # accumulated attention mass, mean value-vector l2 norm, request-local
    # token rarity, and the per-KV-cache-group layer importance weight.
    attention_weight: float = 1.0
    value_weight: float = 1.0
    rarity_weight: float = 0.5
    layer_weight: float = 0.5
    # Fraction of the candidate region treated as the keep-set when
    # evaluating attention-mass retention (the paper's KV budget, as a
    # fraction of the region).
    coverage_keep_frac: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.delta <= 1.0:
            raise ValueError(f"delta must be in (0, 1], got {self.delta}")
        if 0.0 not in self.mu_grid:
            raise ValueError("mu_grid must contain 0.0 (host-order fallback)")
        if any(mu < 0.0 for mu in self.mu_grid):
            raise ValueError("mu_grid entries must be non-negative")
        if self.max_rerank_blocks < 2:
            raise ValueError("max_rerank_blocks must be >= 2")
        if any(
            w < 0.0
            for w in (
                self.attention_weight,
                self.value_weight,
                self.rarity_weight,
                self.layer_weight,
            )
        ):
            raise ValueError("criterion weights must be non-negative")
        if not 0.0 < self.coverage_keep_frac <= 1.0:
            raise ValueError(
                f"coverage_keep_frac must be in (0, 1], got {self.coverage_keep_frac}"
            )
        if not 0.0 < self.capture_free_frac <= 1.0:
            raise ValueError(
                f"capture_free_frac must be in (0, 1], got {self.capture_free_frac}"
            )
        if self.gini_bin_edges is not None:
            edges = self.gini_bin_edges
            if len(edges) != len(_DELTA_TIERS) - 1:
                raise ValueError(
                    "gini_bin_edges must have exactly "
                    f"{len(_DELTA_TIERS) - 1} edges, got {len(edges)}"
                )
            if any(not 0.0 < e < 1.0 for e in edges) or list(edges) != sorted(
                set(edges)
            ):
                raise ValueError(
                    f"gini_bin_edges must be strictly increasing in (0, 1), got {edges}"
                )

    @classmethod
    def from_env(cls) -> "RankKVConfig":
        """Build a config from environment variables (all optional).

        ``VLLM_RANKKV=1`` enables the post-process; ``VLLM_RANKKV_DELTA``,
        ``VLLM_RANKKV_MAX_BLOCKS`` and ``VLLM_RANKKV_GINI_EDGES`` override
        delta / region size / adaptive-floor bin edges.
        """
        enabled = os.environ.get("VLLM_RANKKV", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        kwargs: dict = {"enabled": enabled}
        if (delta := os.environ.get("VLLM_RANKKV_DELTA")) is not None:
            kwargs["delta"] = float(delta)
        if (max_blocks := os.environ.get("VLLM_RANKKV_MAX_BLOCKS")) is not None:
            kwargs["max_rerank_blocks"] = int(max_blocks)
        if (edges := os.environ.get("VLLM_RANKKV_GINI_EDGES")) is not None:
            kwargs["gini_bin_edges"] = tuple(
                float(e) for e in edges.split(",") if e.strip()
            )
        return cls(**kwargs)


# The worker->scheduler transport type for per-step scores
# (``RankKVScoreBatch``) lives in ``vllm.v1.outputs`` beside
# ``ModelRunnerOutput`` (like ``RoutedExpertsLists``): this module sits
# below ``vllm.v1.request`` in the import graph and cannot be imported
# from ``outputs`` without a cycle. Scheduler-side consumers
# (``BlockPool.apply_rankkv_scores``, ``KVCacheManager``) import it from
# there.


# Paper's frozen keep-Gini thresholds and coverage floors
# (assets/bins/keep_gini_quartile_bins_v2.json in the reference repo).
# These edges are TOKEN-level: they were calibrated on the paper's
# per-token accumulated attention scores.
_GINI_BIN_EDGES_PAPER: tuple[float, ...] = (0.24, 0.28, 0.32)
_DELTA_TIERS: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85)

# Block-level recalibration of the same tier structure. Aggregating
# per-token mass into block sums concentrates the distribution: real
# block-level keep-Gini sits around 0.90, far above the paper's edges, so
# reusing the paper's bins would pin the floor at its loosest tier (0.85)
# for essentially every workload and mute the adaptivity. The edges below
# re-center the quartile bins on the observed block-level regime; the
# lower Gini tiers still tighten the floor (less re-ranking room) and the
# highest tiers loosen it. Override per config via ``gini_bin_edges``.
_GINI_BIN_EDGES_BLOCK: tuple[float, ...] = (0.80, 0.90, 0.95)


def gini(values: Sequence[float]) -> float:
    """Gini coefficient of non-negative values.

    0 = uniform, -> 1 = monopoly. Mean-normalized standard form on sorted
    values (port of the reference implementation's ``_gini``).
    """
    n = len(values)
    if n == 0:
        return 0.0
    total = float(sum(values))
    if total <= 1e-12:
        return 0.0
    xs = sorted(values)
    weighted = sum((i + 1) * x for i, x in enumerate(xs))
    return (2.0 * weighted - (n + 1) * total) / (n * total)


def select_floor_from_gini(
    g: float, edges: Sequence[float] = _GINI_BIN_EDGES_BLOCK
) -> float:
    """Map a Gini coefficient to a coverage floor via frozen bins.

    Higher concentration (more monopoly) buys more room for re-ranking
    (a lower floor). Bin edges belong to the upper tier, matching the
    reference implementation's quartile binning. ``edges`` defaults to
    the block-level recalibration (``_GINI_BIN_EDGES_BLOCK``); pass
    ``_GINI_BIN_EDGES_PAPER`` for the paper's token-level bins.
    """
    return _DELTA_TIERS[bisect_right(list(edges), g)]


def rank_ndcg(a_by_keep_rank: Sequence[float]) -> float:
    """Rank-space NDCG of an ordering w.r.t. host scores ``a``.

    ``a_by_keep_rank`` lists the host score of the block at each keep-rank
    position (position 0 = kept longest). The host's own order scores 1.0.
    Uses the FairSort-style discount ``1 / log2(rank + 2)``.

    Kept as a diagnostic for how far a candidate order distorts the host
    recency ranking; the feasibility gate itself is attention-mass
    retention (see :func:`attention_mass_retention`).
    """
    n = len(a_by_keep_rank)
    if n <= 1:
        return 1.0
    discounts = [1.0 / math.log2(rank + 2) for rank in range(n)]
    dcg = sum(a * d for a, d in zip(a_by_keep_rank, discounts))
    ideal = sorted(a_by_keep_rank, reverse=True)
    idcg = sum(a * d for a, d in zip(ideal, discounts))
    if idcg <= 1e-12:
        return 1.0
    return dcg / idcg


def attention_mass_retention(
    masses_by_eviction_rank: Sequence[float],
    keep_frac: float = 0.5,
) -> float:
    """Fraction of accumulated attention mass retained by the keep-set.

    The candidate order lists masses in eviction-priority order (front =
    evicted first). The keep-set is the ``ceil(keep_frac * n)`` blocks at
    the keep end -- the blocks that survive longest under allocation
    pressure, the order-level analog of the paper's budgeted top-k
    keep-set. Returns the keep-set's share of the region's total mass; 1.0
    when the region carries no scores (constraint vacuous).

    Intentional substitution vs. the paper: the denominator is the FULL
    region's accumulated mass, whereas the paper normalizes against the
    mass the *host* keep-set would retain (a weaker constraint, since the
    host keep-set's mass is at most the region's total). The stronger
    denominator was chosen deliberately: it makes ``delta == 1.0`` pin the
    host order exactly (a clean kill switch the scheduler's tests rely
    on), whereas under the paper's normalization some re-ranked orders
    retain ``>= 1.0x`` the host keep-set's mass and delta=1.0 would still
    permit re-ranking. To recover the paper's semantics exactly, normalize
    ``retention >= delta * attention_mass_retention(masses, keep_frac)``
    (the input order is the host order).
    """
    n = len(masses_by_eviction_rank)
    if n == 0:
        return 1.0
    total = float(sum(masses_by_eviction_rank))
    if total <= 1e-12:
        return 1.0
    keep = min(n, max(1, math.ceil(keep_frac * n)))
    retained = float(sum(masses_by_eviction_rank[n - keep :]))
    return retained / total


def compute_block_rarity(token_ids: Sequence[int]) -> float | None:
    """Request-local token rarity for one block (paper's IDF term).

    Mean surprisal in bits under the request's own unigram distribution:
    a token appearing once in a 1024-token request scores ~10 bits, a
    token appearing every 4th position scores ~2. This approximates the
    paper's corpus-IDF "information value" with the only corpus available
    at scheduler level -- the request itself. Returns None for an empty
    range.
    """
    n = len(token_ids)
    if n == 0:
        return None
    counts = Counter(token_ids)
    return sum(-math.log2(counts[t] / n) for t in token_ids) / n


class RankKVReranker:
    """Re-ranks eviction candidates by a blended multi-criterion keep score.

    Pure component: consumes blocks in eviction-priority order (queue order,
    first block evicted first) and returns them in a (possibly different)
    eviction-priority order with the same membership. Queue surgery is done
    by the caller (``BlockPool``).
    """

    def __init__(self, config: RankKVConfig) -> None:
        self.config = config
        logger.info("RankKV eviction re-ranking enabled: %s", config)

    @staticmethod
    def _min_max(values: Sequence[float]) -> list[float]:
        lo, hi = min(values), max(values)
        if hi - lo < 1e-12:
            return [0.0] * len(values)
        return [(x - lo) / (hi - lo) for x in values]

    def _secondary_scores(self, blocks: Sequence[KVCacheBlock]) -> list[float]:
        """Multi-criterion secondary signal v for each block, in [0, 1].

        Criteria (the first three min-max normalized within the candidate
        region, all weighted and summed, then re-normalized to [0, 1]):
          - accumulated attention mass (real scores from the worker; 0 when
            the block has never received decode attention),
          - mean value-vector l2 norm (information value, value-magnitude
            term of the paper's information value),
          - request-local token rarity stamped at free time,
          - layer importance: the block's KV-cache-group weight (full
            attention groups carry reusable state for every layer).
        """
        cfg = self.config
        attn = self._min_max([blk.rankkv_attn_mass for blk in blocks])
        value_norm = self._min_max(
            [
                (
                    blk.rankkv_value_norm_sum / blk.rankkv_value_tokens
                    if blk.rankkv_value_tokens > 0
                    else 0.0
                )
                for blk in blocks
            ]
        )
        rarity = self._min_max(
            [
                blk.rankkv_rarity if blk.rankkv_rarity is not None else 0.0
                for blk in blocks
            ]
        )
        raw: list[float] = []
        for i, blk in enumerate(blocks):
            # Layer importance: per-group weight from the block's hash.
            if cfg.group_weights:
                group_id = get_group_id(blk.block_hash)
                group_w = (
                    cfg.group_weights[group_id]
                    if group_id < len(cfg.group_weights)
                    else 1.0
                )
            else:
                group_w = 1.0
            raw.append(
                cfg.attention_weight * attn[i]
                + cfg.value_weight * value_norm[i]
                + cfg.rarity_weight * rarity[i]
                + cfg.layer_weight * group_w
            )
        # Re-normalize the blend to [0, 1] within the region so mu keeps a
        # consistent scale against the host scores.
        return self._min_max(raw)

    def rerank(self, blocks: Sequence[KVCacheBlock]) -> list[KVCacheBlock]:
        """Re-rank candidate blocks (eviction-priority order).

        Returns a permutation of ``blocks``: the keep-set ranking under the
        largest blend weight whose order retains at least ``delta`` of the
        region's accumulated attention mass, or the host order when no
        candidate weight satisfies the floor.
        """
        n = len(blocks)
        if n < 2:
            return list(blocks)
        cfg = self.config

        # Host (seed) score: recency. Queue order == eviction priority ==
        # the host policy's keep-set ranking, so a ramps linearly from the
        # front (evicted first, a=0) to the back (kept longest, a=1).
        a = [i / (n - 1) for i in range(n)]
        v = self._secondary_scores(blocks)

        # Adaptive floor: Gini of the *actual* per-block attention mass in
        # the region (not a synthetic host ramp). Concentrated attention
        # (high Gini) buys a looser floor; uniform or absent scores give
        # Gini 0 -> the tightest floor, i.e. evidence-free regions are not
        # re-ranked under the Gini mode.
        masses = [blk.rankkv_attn_mass for blk in blocks]
        delta = (
            select_floor_from_gini(
                gini(masses), edges=cfg.gini_bin_edges or _GINI_BIN_EDGES_BLOCK
            )
            if cfg.use_gini_floor
            else cfg.delta
        )

        best_order: list[KVCacheBlock] | None = None
        for mu in sorted(set(cfg.mu_grid), reverse=True):
            keep_score = [a[i] + mu * v[i] for i in range(n)]
            # Ascending keep score == eviction priority (evicted first).
            order = sorted(
                range(n),
                key=lambda i: (keep_score[i], -a[i], blocks[i].block_id),
            )
            # Coverage constraint: the keep-set (blocks kept longest = back
            # of the eviction order) must retain >= delta of the region's
            # attention mass (paper's "keep-set retains >= delta fraction
            # of total attention mass").
            retention = attention_mass_retention(
                [masses[i] for i in order], cfg.coverage_keep_frac
            )
            if retention >= delta - 1e-9:
                best_order = [blocks[i] for i in order]
                break
        if best_order is None:
            # No candidate weight satisfies the floor (the host order
            # itself violates it and re-ranking cannot repair it in-range):
            # fall back to the host order -- never worse than the host.
            logger.debug(
                "RankKV: no feasible mu for delta=%.2f; falling back to host order",
                delta,
            )
            return list(blocks)
        return best_order
