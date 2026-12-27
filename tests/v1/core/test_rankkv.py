# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the RankKV KV-cache eviction re-ranking post-process.

Covers the attention-derived signal path: per-block accumulators
(attention mass, value-vector norms, token rarity), the adaptive Gini
floor computed on real score distributions, the attention-mass retention
coverage constraint, the transactional queue surgery in ``BlockPool``, and
the worker-side score producer (Path B query-key scoring).
"""

import math

import pytest
import torch
from torch.nn import Module

from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.rankkv import (
    _GINI_BIN_EDGES_PAPER,
    RankKVConfig,
    RankKVReranker,
    attention_mass_retention,
    compute_block_rarity,
    gini,
    rank_ndcg,
    select_floor_from_gini,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import RankKVScoreBatch
from vllm.v1.worker.rankkv_scores import RankKVScoreProducer

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def make_cached_block(
    pool: BlockPool,
    content: bytes,
    group_id: int = 0,
    num_tokens: int | None = None,
):
    """Take a fresh block from the pool and mark it as cached in-place."""
    (block,) = pool.get_new_blocks(1)
    block.set_block_hash(make_block_hash_with_group_id(content, group_id), num_tokens)
    block.ref_cnt = 0
    return block


# ---------------------------------------------------------------------------
# Algorithm helpers
# ---------------------------------------------------------------------------


def test_gini_uniform_is_zero_and_monopoly_is_high():
    n = 64
    assert gini([1.0] * n) == pytest.approx(0.0, abs=1e-9)
    # All mass on one item.
    vals = [0.0] * n
    vals[0] = 1.0
    assert gini(vals) == pytest.approx((n - 1) / n, rel=1e-6)
    # An arbitrary attention-mass distribution lands strictly between.
    assert 0.0 < gini([1.0, 2.0, 5.0, 40.0]) < (3 / 4)


def test_gini_is_non_degenerate_on_real_score_shapes():
    """The Gini input is the actual per-block attention mass, so distinct
    score distributions must produce distinct coefficients and floors
    (regression guard against the old synthetic-ramp behavior, which
    returned the same value for every region)."""
    uniform = [1.0] * 4  # gini 0.0
    mild = [0.0, 1.0, 1.0, 1.0]  # gini 0.25
    split = [0.0, 0.0, 1.0, 1.0]  # gini 0.50
    spiky = [0.0] * 15 + [100.0]  # gini ~0.94
    monopoly = [0.0] * 19 + [100.0]  # gini 0.95 (max for n=20)
    assert gini(uniform) == pytest.approx(0.0, abs=1e-9)
    assert gini(uniform) < gini(mild) < gini(split) < gini(spiky) < gini(monopoly)
    # Block-level floor tiers: modest concentrations stay in the tightest
    # tier (host order), a spiky block distribution loosens to 0.90, and a
    # single-block monopoly reaches the loosest 0.85.
    assert select_floor_from_gini(gini(uniform)) == 1.0
    assert select_floor_from_gini(gini(split)) == 1.0
    assert select_floor_from_gini(gini(spiky)) == 0.90
    assert select_floor_from_gini(gini(monopoly)) == 0.85


def test_floor_selection_gini_tiers_block_level_and_paper():
    # Block-level recalibration (the default): aggregating per-token mass
    # into block sums concentrates the distribution (real block-level
    # keep-Gini sits near 0.90), so the paper's quartile bins re-center
    # there -- otherwise every real workload pins the loosest floor.
    assert select_floor_from_gini(0.10) == 1.0
    assert select_floor_from_gini(0.80) == 0.95
    assert select_floor_from_gini(0.85) == 0.95
    assert select_floor_from_gini(0.92) == 0.90
    assert select_floor_from_gini(0.95) == 0.85
    assert select_floor_from_gini(0.99) == 0.85
    # The paper's token-level bins remain available for fidelity
    # comparisons (frozen edges [0.24, 0.28, 0.32] from
    # keep_gini_quartile_bins_v2.json in the reference repo).
    paper = _GINI_BIN_EDGES_PAPER
    assert select_floor_from_gini(0.10, edges=paper) == 1.0
    assert select_floor_from_gini(0.24, edges=paper) == 0.95
    assert select_floor_from_gini(0.27, edges=paper) == 0.95
    assert select_floor_from_gini(0.30, edges=paper) == 0.90
    assert select_floor_from_gini(0.32, edges=paper) == 0.85
    assert select_floor_from_gini(0.50, edges=paper) == 0.85


def test_rank_ndcg_host_order_is_one_and_swaps_lower_it():
    a = [0.9, 0.7, 0.4, 0.1]  # keep-rank order == host order -> NDCG 1.0
    assert rank_ndcg(a) == pytest.approx(1.0)
    # Fully reversed (worst blocks kept longest) degrades below any floor.
    assert rank_ndcg(list(reversed(a))) < 0.9


def test_attention_mass_retention_bounds_keep_set():
    masses = [1.0, 1.0, 1.0, 1.0]  # eviction-priority order
    # Host order: keep-set is the back half -> 50% of the mass.
    assert attention_mass_retention(masses, 0.5) == pytest.approx(0.5)
    # A re-rank that hoards mass at the keep end retains everything.
    assert attention_mass_retention([0.0, 0.0, 4.0, 3.0], 0.5) == pytest.approx(1.0)
    # A re-rank that buries the heavy block up front loses its mass.
    assert attention_mass_retention([7.0, 0.0, 0.0, 0.0], 0.5) == pytest.approx(0.0)
    # No scores at all -> the constraint is vacuous.
    assert attention_mass_retention([0.0, 0.0, 0.0, 0.0], 0.5) == 1.0


def test_compute_block_rarity_ranks_token_rarity():
    # A block of all-distinct tokens has maximum surprisal.
    unique = compute_block_rarity(list(range(16)))
    # A block of one repeated token has the minimum nonzero surprisal.
    repeated = compute_block_rarity([7] * 16)
    assert unique is not None and repeated is not None
    assert unique > repeated
    assert repeated == pytest.approx(0.0)
    # Mixed content lands in between; empty range gives None.
    mixed = compute_block_rarity([1, 1, 1, 1, 2, 3, 4, 5])
    assert repeated < mixed < unique
    assert compute_block_rarity([]) is None


def test_config_validation():
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, delta=0.0)
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, mu_grid=(1.0, 2.0))  # no 0.0 fallback
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, max_rerank_blocks=1)
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, attention_weight=-1.0)
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, coverage_keep_frac=0.0)
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, capture_free_frac=0.0)
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, capture_free_frac=1.5)
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, gini_bin_edges=(0.9, 0.8))  # not increasing
    with pytest.raises(ValueError):
        RankKVConfig(enabled=True, gini_bin_edges=(0.0, 0.5))  # out of range


def test_config_from_env(monkeypatch):
    monkeypatch.delenv("VLLM_RANKKV", raising=False)
    assert RankKVConfig.from_env().enabled is False
    monkeypatch.setenv("VLLM_RANKKV", "1")
    assert RankKVConfig.from_env().enabled is True
    monkeypatch.setenv("VLLM_RANKKV_DELTA", "0.95")
    cfg = RankKVConfig.from_env()
    assert cfg.enabled is True and cfg.delta == 0.95
    # Block-level Gini bin edges default; env override parses a CSV list.
    assert cfg.gini_bin_edges is None
    monkeypatch.setenv("VLLM_RANKKV_GINI_EDGES", "0.24,0.28,0.32")
    cfg = RankKVConfig.from_env()
    assert cfg.gini_bin_edges == (0.24, 0.28, 0.32)


# ---------------------------------------------------------------------------
# RankKVReranker (pure component)
# ---------------------------------------------------------------------------


def _region_from_stats(
    masses: list[float],
    value_norms: list[float] | None = None,
    rarities: list[float | None] | None = None,
    group_ids: list[int] | None = None,
) -> list:
    """Build a candidate region in queue order with given signal stamps."""
    # +1 for the null block every pool holds back.
    pool = BlockPool(
        num_gpu_blocks=len(masses) + 1, enable_caching=True, hash_block_size=1
    )
    blocks = []
    for i, mass in enumerate(masses):
        gid = group_ids[i] if group_ids else 0
        blk = make_cached_block(pool, content=f"blk{i}".encode(), group_id=gid)
        blk.rankkv_attn_mass = mass
        if value_norms is not None:
            blk.rankkv_value_norm_sum = value_norms[i]
            blk.rankkv_value_tokens = 1
        if rarities is not None:
            blk.rankkv_rarity = rarities[i]
        blocks.append(blk)
    return blocks


def test_reranker_is_a_permutation():
    region = _region_from_stats([1.0, 0.2, 0.5, 0.1, 3.0])
    reranker = RankKVReranker(RankKVConfig(enabled=True, delta=0.85))
    out = reranker.rerank(region)
    assert sorted(b.block_id for b in out) == sorted(b.block_id for b in region)


def test_reranker_attention_heavy_blocks_survive_longer():
    # LRU (host) order evicts the front first; put the attention-heavy
    # block at the front so the host order would sacrifice ~94% of the
    # region's accumulated attention mass. RankKV must hoard it at the
    # keep end instead.
    masses = [8.0, 0.1, 0.1, 0.1, 0.1, 0.1]
    region = _region_from_stats(masses)
    reranker = RankKVReranker(RankKVConfig(enabled=True, delta=0.60, rarity_weight=0.0))
    out = reranker.rerank(region)
    assert out != list(region)
    # Eviction position: 0 = evicted first, len-1 = kept longest.
    evict_pos = {b.block_id: i for i, b in enumerate(out)}
    heavy = region[0].block_id
    # The heavy block is in the keep half and outlives every light block.
    assert evict_pos[heavy] >= len(out) // 2
    assert all(evict_pos[heavy] > evict_pos[b.block_id] for b in region[1:])


def test_reranker_mu_zero_grid_reproduces_host_order():
    region = _region_from_stats([1.0, 0.5, 0.0])
    reranker = RankKVReranker(RankKVConfig(enabled=True, mu_grid=(0.0,)))
    assert reranker.rerank(region) == region


def test_reranker_delta_one_reproduces_host_order():
    region = _region_from_stats([1.0, 0.75, 0.5, 0.25, 0.0])
    reranker = RankKVReranker(RankKVConfig(enabled=True, delta=1.0))
    assert reranker.rerank(region) == region


def test_reranker_coverage_floor_gates_re_ranking():
    """The coverage constraint (attention-mass retention) gates the mu
    search: a secondary criterion that sacrifices mass is rejected at
    high delta and accepted at low delta."""
    # Attention mass sits at the keep end; rarity sits at the front.
    # Re-ranking by rarity alone would destroy the retention.
    masses = [0.0, 0.0, 1.0, 1.0]
    rarities = [10.0, 9.0, 0.0, 0.0]
    region = _region_from_stats(masses, rarities=rarities)
    reranker = RankKVReranker(
        RankKVConfig(
            enabled=True,
            delta=0.90,
            rarity_weight=1.0,
            attention_weight=0.0,
            mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0),
        )
    )
    # Every mu order that follows rarity retains 0% of the mass -> the
    # search falls all the way back to the host order.
    assert reranker.rerank(region) == list(region)

    # Loosen the floor: a partially blended order becomes feasible.
    reranker_loose = RankKVReranker(
        RankKVConfig(
            enabled=True,
            delta=0.30,
            rarity_weight=1.0,
            attention_weight=0.0,
            mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0),
        )
    )
    out = reranker_loose.rerank(region)
    assert out != list(region)
    mass_blocks = {region[2].block_id, region[3].block_id}
    kept = {b.block_id for b in out[-2:]}
    assert len(kept & mass_blocks) == 1  # retains 50% >= delta=0.30


def test_reranker_infeasible_floor_falls_back_to_host_order():
    # Best achievable retention (keep the heavier of two blocks) is 0.8;
    # a 0.9 floor is unsatisfiable for any order -> host order fallback.
    region = _region_from_stats([8.0, 2.0])
    reranker = RankKVReranker(
        RankKVConfig(enabled=True, delta=0.90, coverage_keep_frac=0.5)
    )
    assert reranker.rerank(region) == list(region)


def test_reranker_gini_floor_mode_uses_real_scores():
    """With the adaptive floor (block-level bins), a uniform score
    distribution (Gini 0) pins the floor at 1.0 -- unreachable by any
    keep-set under the region-total denominator, so the host order wins --
    while a maximally concentrated distribution (Gini (n-1)/n = 0.95 for
    n=20, in the loosest block-level tier) buys room to re-rank."""
    cfg = RankKVConfig(enabled=True, use_gini_floor=True, rarity_weight=0.0)

    n = 20  # max achievable Gini here is 19/20 = 0.95, above the top edge
    uniform = _region_from_stats([1.0] * n)
    assert RankKVReranker(cfg).rerank(uniform) == list(uniform)

    concentrated = _region_from_stats([100.0] + [0.0] * (n - 1))
    out = RankKVReranker(cfg).rerank(concentrated)
    assert out != list(concentrated)
    # The concentrated block is kept longest.
    assert out[-1].block_id == concentrated[0].block_id


def test_reranker_gini_floor_paper_edges_recalibrated_via_config():
    """``gini_bin_edges`` overrides the block-level defaults. The same
    moderately-concentrated region (Gini ~0.47) is 'spiky' by the paper's
    token-level calibration (floor 0.85 -> feasible re-rank) but
    'unremarkable' at block level (floor 1.0 -> unreachable when more
    blocks carry mass than the keep-set can hold -> host order)."""
    masses = [10.0] * 8 + [1.0] * 12
    region = _region_from_stats(masses)
    assert gini(masses) == pytest.approx(0.4696, abs=1e-3)
    # 20 massy blocks, keep-set of 10: best retention is 82/92 ~ 0.89 < 1.0,
    # so the tightest floor forces the host order.
    cfg_block = RankKVConfig(enabled=True, use_gini_floor=True, rarity_weight=0.0)
    assert RankKVReranker(cfg_block).rerank(region) == list(region)

    cfg_paper = RankKVConfig(
        enabled=True,
        use_gini_floor=True,
        rarity_weight=0.0,
        gini_bin_edges=_GINI_BIN_EDGES_PAPER,
    )
    out = RankKVReranker(cfg_paper).rerank(region)
    assert out != list(region)
    # The heaviest blocks drift to the keep end.
    heavy_ids = {region[i].block_id for i in range(8)}
    assert {b.block_id for b in out[-8:]} == heavy_ids


def test_reranker_value_norm_and_rarity_break_ties():
    # Equal attention mass everywhere: information-value signals decide.
    region = _region_from_stats(
        [1.0, 1.0, 1.0, 1.0],
        value_norms=[1.0, 5.0, 1.0, 5.0],
        rarities=[8.0, 1.0, 8.0, 1.0],
    )
    reranker = RankKVReranker(
        RankKVConfig(enabled=True, delta=0.30, value_weight=1.0, rarity_weight=1.0)
    )
    out = reranker.rerank(region)
    evict_pos = {b.block_id: i for i, b in enumerate(out)}
    # High-value blocks (higher value norm, rarer tokens) kept longest.
    assert evict_pos[region[1].block_id] > evict_pos[region[0].block_id]
    assert evict_pos[region[3].block_id] > evict_pos[region[2].block_id]


def test_reranker_no_signals_reproduces_host_order():
    # A region with no scores at all: secondary scores are all zero, so
    # every mu reproduces the host order.
    region = _region_from_stats([0.0, 0.0, 0.0, 0.0])
    reranker = RankKVReranker(RankKVConfig(enabled=True, delta=0.30))
    assert reranker.rerank(region) == list(region)


def test_reranker_group_weights_cross_group():
    # Blocks from two groups interleaved in queue order; give group 0 full
    # importance and group 1 none: group-0 blocks should drift to keep end.
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=1)
    blocks = [
        make_cached_block(pool, f"g{g}b{i}".encode(), group_id=g)
        for i in range(2)
        for g in (0, 1)
    ]
    for blk in blocks:
        blk.rankkv_attn_mass = 1.0  # neutral mass, isolate the layer criterion
    reranker = RankKVReranker(
        RankKVConfig(
            enabled=True,
            # Uniform mass caps retention at keep_frac; keep the floor
            # satisfiable so the layer criterion can act.
            delta=0.5,
            mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0),
            group_weights=(1.0, 0.0),
            layer_weight=1.0,
            attention_weight=0.0,
            value_weight=0.0,
            rarity_weight=0.0,
        )
    )
    out = reranker.rerank(blocks)
    evict_pos = {b.block_id: i for i, b in enumerate(out)}
    g0 = [b for b in blocks if b.block_hash.endswith((0).to_bytes(4, "big"))]
    g1 = [b for b in blocks if b.block_hash.endswith((1).to_bytes(4, "big"))]
    assert min(evict_pos[b.block_id] for b in g0) > min(
        evict_pos[b.block_id] for b in g1
    )


# ---------------------------------------------------------------------------
# Worker-side score producer (Path B)
# ---------------------------------------------------------------------------


class _FakeAttnImpl:
    """Stand-in for the attention backend: in the real ``Attention`` class
    the softmax ``scale`` lives on ``self.impl``, not on the module."""

    def __init__(self, scale: float):
        self.scale = scale


class _FakeAttn(Module):
    """Minimal Attention-layer stand-in exposing the attributes the
    producer's capture seam reads, laid out like the real ``Attention``
    (head geometry on the module, scale on ``impl`` and nowhere else --
    a producer regression to ``module.scale`` must fail these tests)."""

    def __init__(self, num_heads=2, num_kv_heads=2, head_size=8, scale=None):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.head_size_v = head_size
        self.impl = _FakeAttnImpl(scale if scale is not None else head_size**-0.5)


# Standard vLLM attention-layer naming; the producer derives the per-layer
# KV-cache index from it (``model.layers.<N>...`` -> depth N).
_LAYER0 = "model.layers.0.self_attn"
_LAYER1 = "model.layers.1.self_attn"
_LAYER2 = "model.layers.2.self_attn"
_LAYER3 = "model.layers.3.self_attn"


def _make_kv_config(
    block_size=4,
    num_kv_heads=2,
    head_size=8,
    layer_names=(_LAYER0,),
    num_groups=None,
) -> KVCacheConfig:
    if num_groups is None:
        groups = [
            KVCacheGroupSpec(
                list(layer_names),
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=num_kv_heads,
                    head_size=head_size,
                    dtype=torch.float32,
                ),
            )
        ]
    else:
        # One layer per group (e.g. a hypothetical hybrid layout); all
        # full-attention here.
        assert len(layer_names) == num_groups
        groups = [
            KVCacheGroupSpec(
                [name],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=num_kv_heads,
                    head_size=head_size,
                    dtype=torch.float32,
                ),
            )
            for name in layer_names
        ]
    return KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def _enable_producer(block_size=4, num_kv_heads=2, head_size=8, **kwargs):
    producer = RankKVScoreProducer(
        None, _make_kv_config(block_size, num_kv_heads, head_size, **kwargs)
    )
    assert producer.enabled, "VLLM_RANKKV must be set for producer tests"
    return producer


def _reference_mass(
    q, k_cache_blocks, seq_len, block_size, scale, num_heads, block_ids=None
):
    """Independent head-averaged attention computation for a single
    decode query over a flat sequence of cached keys.

    ``block_ids`` maps token-block index -> pool block id (defaults to the
    identity mapping, i.e. blocks laid out from pool block 0)."""
    k = []
    for t in range(seq_len):
        tbl = t // block_size
        blk_id = block_ids[tbl] if block_ids is not None else tbl
        blk = k_cache_blocks[blk_id]
        off = t % block_size
        k.append(blk[:, off, :])  # [H_kv, d]
    k = torch.stack(k)  # [seq, H_kv, d]
    num_kv_heads = k.shape[1]
    group = num_heads // num_kv_heads
    per_head = []
    for h in range(num_heads):
        kv_h = h // group
        logits = (k[:, kv_h, :] @ q[h]) * scale
        per_head.append(torch.softmax(logits, dim=-1))
    return torch.stack(per_head).mean(dim=0)  # [seq]


@pytest.fixture
def _rankkv_env(monkeypatch):
    monkeypatch.setenv("VLLM_RANKKV", "1")
    # Dense capture in tests; the subsampling test overrides the stride.
    monkeypatch.setenv("VLLM_RANKKV_CAPTURE_EVERY", "1")
    yield
    monkeypatch.delenv("VLLM_RANKKV", raising=False)
    monkeypatch.delenv("VLLM_RANKKV_CAPTURE_EVERY", raising=False)


def test_producer_attention_mass_matches_reference(_rankkv_env):
    producer = _enable_producer()
    module = _FakeAttn(num_heads=2, num_kv_heads=2, head_size=8)
    torch.manual_seed(0)

    block_size = producer.block_size  # 4
    kv_cache = torch.randn(8, 2, block_size, 8)  # [blocks, kvh, bs, d]
    seq_len = 2 * block_size
    q = torch.randn(1, 2, 8)  # one decode token
    v = torch.randn(1, 2, 8)

    producer._capture(_LAYER0, module, (q, q, v), {})
    # The written token lands in block 1 (slot 5).
    batch = producer.end_step(
        kv_caches=[kv_cache],
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([seq_len]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([5]),
        num_reqs=1,
        num_tokens=1,
    )
    assert batch is not None
    assert sorted(batch.block_ids) == [0, 1]

    expected = _reference_mass(
        q[0].float(), kv_cache, seq_len, block_size, module.impl.scale, 2
    )
    got = {b: m for b, m in zip(batch.block_ids, batch.attn_mass)}
    assert got[0] == pytest.approx(expected[:block_size].sum().item(), rel=1e-5)
    assert got[1] == pytest.approx(expected[block_size:].sum().item(), rel=1e-5)
    # Mass sums to one decode query's total attention.
    assert sum(got.values()) == pytest.approx(1.0, rel=1e-5)


def test_producer_scale_missing_drops_capture(_rankkv_env):
    """A module exposing no scale at all (neither ``module.scale`` nor
    ``module.impl.scale``) contributes nothing instead of crashing."""
    producer = _enable_producer()

    class _NoScale(Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 2
            self.num_kv_heads = 2
            self.head_size = 8
            self.head_size_v = 8

    q = torch.randn(1, 2, 8)
    v = torch.randn(1, 2, 8)
    producer._capture(_LAYER0, _NoScale(), (q, q, v), {})
    batch = producer.end_step(
        kv_caches=[torch.randn(8, 2, 4, 8)],
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    assert batch is None


def test_producer_value_norms(_rankkv_env):
    producer = _enable_producer()
    module = _FakeAttn()
    kv_cache = torch.zeros(8, 2, 4, 8)

    v = torch.full((1, 2, 8), 3.0)  # per-token ||V|| = sqrt(2*8*9) = 12
    q = torch.zeros(1, 2, 8)
    producer._capture(_LAYER0, module, (q, q, v), {})
    batch = producer.end_step(
        kv_caches=[kv_cache],
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([4]),  # block 1, offset 0
        num_reqs=1,
        num_tokens=1,
    )
    assert batch is not None
    got = {
        b: (s, c)
        for b, s, c in zip(
            batch.block_ids, batch.value_norm_sum, batch.value_token_counts
        )
    }
    # Only block 1 received a write; block 0 has attention (uniform
    # softmax from the zero query) but no value observations.
    assert 0 in got and got[0][1] == 0
    assert got[1][1] == 1
    assert got[1][0] == pytest.approx(math.sqrt(2 * 8 * 9), rel=1e-5)


def test_producer_prefill_excluded_from_mass_included_in_value(_rankkv_env):
    producer = _enable_producer()
    module = _FakeAttn()
    kv_cache = torch.randn(8, 2, 4, 8)
    # Request 0: 1 decode token; request 1: a 5-token prefill chunk.
    q = torch.randn(6, 2, 8)
    v = torch.randn(6, 2, 8)
    producer._capture(_LAYER0, module, (q, q, v), {})
    batch = producer.end_step(
        kv_caches=[kv_cache],
        query_start_loc=torch.tensor([0, 1, 6]),
        seq_lens=torch.tensor([8, 5]),
        block_table=torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]),
        slot_mapping=torch.arange(6),
        num_reqs=2,
        num_tokens=6,
    )
    assert batch is not None
    mass_blocks = {b for b, m in zip(batch.block_ids, batch.attn_mass) if m > 0.0}
    # Prefill request's blocks (4..7) get no attention mass.
    assert all(b < 4 for b in mass_blocks)
    # Value norms cover every written token: slots 0..5 map to blocks
    # 0,0,0,0,1,1 -> 4 observations on block 0, 2 on block 1.
    cnt = {b: c for b, c in zip(batch.block_ids, batch.value_token_counts)}
    assert cnt.get(0) == 4 and cnt.get(1) == 2


def test_producer_gqa_head_mapping(_rankkv_env):
    # 4 query heads over 2 kv heads: GQA groups of 2 must average.
    producer = _enable_producer(num_kv_heads=2, head_size=8)
    module = _FakeAttn(num_heads=4, num_kv_heads=2, head_size=8)
    kv_cache = torch.randn(8, 2, 4, 8)
    seq_len = 8
    q = torch.randn(1, 4, 8)
    v = torch.zeros(1, 2, 8)
    producer._capture(_LAYER0, module, (q, q, v), {})
    batch = producer.end_step(
        kv_caches=[kv_cache],
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([seq_len]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    expected = _reference_mass(q[0].float(), kv_cache, seq_len, 4, module.impl.scale, 4)
    got = {b: m for b, m in zip(batch.block_ids, batch.attn_mass)}
    assert got[0] == pytest.approx(expected[:4].sum().item(), rel=1e-5)
    assert got[1] == pytest.approx(expected[4:].sum().item(), rel=1e-5)


def test_producer_nhd_layout_equivalent(_rankkv_env):
    # [blocks, block_size, kvh, d] layout must give identical results to
    # the permuted FlashAttention-style layout.
    producer = _enable_producer()
    module = _FakeAttn()
    torch.manual_seed(1)
    kv_hnd = torch.randn(8, 2, 4, 8)  # [blocks, kvh, bs, d]
    kv_nhd = kv_hnd.permute(0, 2, 1, 3).contiguous()  # [blocks, bs, kvh, d]
    q = torch.randn(1, 2, 8)
    v = torch.zeros(1, 2, 8)
    args = dict(
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    producer._capture(_LAYER0, module, (q, q, v), {})
    batch_a = producer.end_step(kv_caches=[kv_hnd], **args)
    producer._capture(_LAYER0, module, (q, q, v), {})
    batch_b = producer.end_step(kv_caches=[kv_nhd], **args)
    assert batch_a is not None and batch_b is not None
    assert batch_a.attn_mass == pytest.approx(batch_b.attn_mass, rel=1e-6)


def test_producer_layout_resolved_disambiguation(_rankkv_env):
    """When num_kv_heads == block_size the two 4-D layouts are
    shape-identical; the resolved KV cache layout (stamped on the config
    by the engine core) must disambiguate them. Without it, attention
    scoring is disabled with a warning (cache-independent value norms
    still flow)."""
    torch.manual_seed(2)
    kv_hnd = torch.randn(8, 2, 2, 8)  # [blocks, kvh, bs, d], kvh == bs == 2
    kv_nhd = kv_hnd.permute(0, 2, 1, 3).contiguous()  # [blocks, bs, kvh, d]
    q = torch.randn(1, 2, 8)
    v = torch.zeros(1, 2, 8)
    args = dict(
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([4]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )

    def run(layout_name: str | None, cache) -> RankKVScoreBatch:
        kv_cfg = _make_kv_config(block_size=2, num_kv_heads=2, head_size=8)
        if layout_name is not None:
            kv_cfg.kv_cache_layout = layout_name
        producer = RankKVScoreProducer(None, kv_cfg)
        producer._capture(_LAYER0, _FakeAttn(), (q, q, v), {})
        batch = producer.end_step(kv_caches=[cache], **args)
        assert batch is not None
        return batch

    # Each layout flavor paired with its matching physical cache: both
    # must recover the same attention mass (sum = 1 decode query).
    batch_hnd = run("LBHNC", kv_hnd)
    batch_nhd = run("LBNHC", kv_nhd)
    assert batch_hnd.attn_mass == pytest.approx(batch_nhd.attn_mass, rel=1e-6)
    assert sum(batch_hnd.attn_mass) == pytest.approx(1.0, rel=1e-5)

    # The layout is actually honored: feeding a cache whose physical
    # arrangement contradicts the resolved layout reads the wrong keys
    # and yields a different result.
    batch_wrong = run("LBNHC", kv_hnd)
    assert batch_wrong.attn_mass != pytest.approx(batch_hnd.attn_mass, rel=1e-3)

    # No layout: the shapes are ambiguous -> attention mass silently zero,
    # value norms unaffected (zero value tensor here).
    batch_none = run(None, kv_hnd)
    assert sum(batch_none.attn_mass) == 0.0
    assert sum(batch_none.value_norm_sum) == 0.0


def test_producer_disabled_is_noop(monkeypatch):
    monkeypatch.delenv("VLLM_RANKKV", raising=False)
    producer = RankKVScoreProducer(None, _make_kv_config())
    assert producer.enabled is False
    module = _FakeAttn()
    producer.attach({_LAYER0: module})  # must not register hooks
    batch = producer.end_step(
        kv_caches=[torch.zeros(8, 2, 4, 8)],
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([4]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    assert batch is None


def test_producer_layer_mean_over_captures(_rankkv_env):
    # Two captures of the same layer: per-step mass is the layer mean.
    producer = _enable_producer()
    kv_cache = torch.randn(8, 2, 4, 8)
    q = torch.randn(1, 2, 8)
    v = torch.zeros(1, 2, 8)
    args = dict(
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    producer._capture(_LAYER0, _FakeAttn(), (q, q, v), {})
    one = producer.end_step(kv_caches=[kv_cache], **args)
    producer._capture(_LAYER0, _FakeAttn(), (q, q, v), {})
    producer._capture(_LAYER0, _FakeAttn(), (q, q, v), {})
    two = producer.end_step(kv_caches=[kv_cache], **args)
    assert one is not None and two is not None
    # Same layer captured twice -> same per-step mean.
    assert two.attn_mass == pytest.approx(one.attn_mass, rel=1e-6)


def test_producer_per_layer_kv_cache_indexing(_rankkv_env):
    """C2 regression: each captured layer's query must be dotted against
    ITS OWN layer's cached keys (kv_caches is indexed by layer position,
    not by KV-cache-group id). Two layers share group 0, so a producer
    that indexes ``kv_caches[group_id]`` scores both against layer 0's
    cache and fails the per-layer references below."""
    producer = _enable_producer(layer_names=(_LAYER0, _LAYER1))
    torch.manual_seed(7)
    cache0 = torch.randn(8, 2, 4, 8)
    cache1 = torch.randn(8, 2, 4, 8)
    assert producer._layer_cache_index[_LAYER0] == 0
    assert producer._layer_cache_index[_LAYER1] == 1

    q0 = torch.randn(1, 2, 8)
    q1 = torch.randn(1, 2, 8)
    v = torch.zeros(1, 2, 8)
    producer._capture(_LAYER0, _FakeAttn(), (q0, q0, v), {})
    producer._capture(_LAYER1, _FakeAttn(), (q1, q1, v), {})
    args = dict(
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    batch = producer.end_step(kv_caches=[cache0, cache1], **args)
    assert batch is not None

    scale = _FakeAttn().impl.scale
    expected0 = _reference_mass(q0[0].float(), cache0, 8, 4, scale, 2)
    expected1 = _reference_mass(q1[0].float(), cache1, 8, 4, scale, 2)
    # Layer mean over the two captured layers, each against its own cache.
    expected = {
        0: (expected0[:4].sum() + expected1[:4].sum()).item() / 2,
        1: (expected0[4:].sum() + expected1[4:].sum()).item() / 2,
    }
    got = {b: m for b, m in zip(batch.block_ids, batch.attn_mass)}
    assert got[0] == pytest.approx(expected[0], rel=1e-5)
    assert got[1] == pytest.approx(expected[1], rel=1e-5)

    # Decisiveness check: scoring both layers against layer 0's cache (the
    # old group-id bug) produces a materially different result.
    wrong1 = _reference_mass(q1[0].float(), cache0, 8, 4, scale, 2)
    wrong = {
        0: (expected0[:4].sum() + wrong1[:4].sum()).item() / 2,
        1: (expected0[4:].sum() + wrong1[4:].sum()).item() / 2,
    }
    assert got[0] != pytest.approx(wrong[0], rel=1e-3) or got[1] != pytest.approx(
        wrong[1], rel=1e-3
    )


def test_producer_multi_group_kv_cache_indexing(_rankkv_env):
    """Layers in different KV-cache groups still resolve their own caches
    by layer position (not group id)."""
    producer = _enable_producer(layer_names=(_LAYER0, _LAYER3), num_groups=2)
    torch.manual_seed(11)
    cache0 = torch.randn(8, 2, 4, 8)
    cache3 = torch.randn(8, 2, 4, 8)
    # Layer positions follow the sorted transformer depth, not group id.
    assert producer._layer_cache_index[_LAYER0] == 0
    assert producer._layer_cache_index[_LAYER3] == 1

    q0 = torch.randn(1, 2, 8)
    q3 = torch.randn(1, 2, 8)
    v = torch.zeros(1, 2, 8)
    producer._capture(_LAYER0, _FakeAttn(), (q0, q0, v), {})
    producer._capture(_LAYER3, _FakeAttn(), (q3, q3, v), {})
    args = dict(
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    batch = producer.end_step(kv_caches=[cache0, cache3], **args)
    assert batch is not None
    scale = _FakeAttn().impl.scale
    expected0 = _reference_mass(q0[0].float(), cache0, 8, 4, scale, 2)
    expected3 = _reference_mass(q3[0].float(), cache3, 8, 4, scale, 2)
    got = {b: m for b, m in zip(batch.block_ids, batch.attn_mass)}
    assert got[0] == pytest.approx(
        (expected0[:4].sum() + expected3[:4].sum()).item() / 2, rel=1e-5
    )
    assert got[1] == pytest.approx(
        (expected0[4:].sum() + expected3[4:].sum()).item() / 2, rel=1e-5
    )


def test_producer_stale_capture_cleared_on_aborted_step(_rankkv_env):
    """A step that aborts between capture and end_step must not leak its
    tensors into the next step's score batch (begin_step clears them)."""
    producer = _enable_producer()
    kv_cache = torch.randn(8, 2, 4, 8)
    q = torch.randn(1, 2, 8)
    v = torch.zeros(1, 2, 8)
    args = dict(
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )

    # Step A captures, then "aborts" (end_step never runs).
    producer._capture(_LAYER0, _FakeAttn(), (q, q, v), {})
    assert len(producer._captured) == 1
    producer.begin_step()
    assert producer._captured == []

    # Step B has no captures of its own -> no batch, and no stale scores.
    assert producer.end_step(kv_caches=[kv_cache], **args) is None

    # The stale counter was reset: the next healthy step scores normally.
    producer._capture(_LAYER0, _FakeAttn(), (q, q, v), {})
    batch = producer.end_step(kv_caches=[kv_cache], **args)
    assert batch is not None
    assert sorted(batch.block_ids) == [0, 1]
    assert sum(batch.attn_mass) == pytest.approx(1.0, rel=1e-5)


def test_producer_capture_every_subsampling(_rankkv_env, monkeypatch):
    """VLLM_RANKKV_CAPTURE_EVERY=k captures only every k-th layer (by
    transformer depth); the emitted mass is the mean over the captured
    subset."""
    monkeypatch.setenv("VLLM_RANKKV_CAPTURE_EVERY", "2")
    producer = _enable_producer(layer_names=(_LAYER0, _LAYER1, _LAYER2, _LAYER3))
    # One cache tensor per layer (the runner's kv_caches layout).
    kv_cache = torch.randn(8, 2, 4, 8)
    kv_caches = [kv_cache] * 4
    q = torch.zeros(1, 2, 8)  # zero query -> uniform softmax mass
    v = torch.zeros(1, 2, 8)
    for name in (_LAYER0, _LAYER1, _LAYER2, _LAYER3):
        producer._capture(name, _FakeAttn(), (q, q, v), {})
    # Depths 0, 2 captured; depths 1, 3 skipped by the stride.
    assert [c.layer_name for c in producer._captured] == [_LAYER0, _LAYER2]
    batch = producer.end_step(
        kv_caches=kv_caches,
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([8]),
        block_table=torch.tensor([[0, 1, 2, 3]]),
        slot_mapping=torch.tensor([0]),
        num_reqs=1,
        num_tokens=1,
    )
    assert batch is not None
    # Uniform softmax (zero query) over 2 blocks -> 0.5 each, mean over
    # the captured subset only.
    assert batch.attn_mass == pytest.approx([0.5, 0.5], rel=1e-5)


def test_producer_batched_multi_request_matches_reference(_rankkv_env):
    """The batched decode-attention pass must reproduce the per-request
    reference for several decode requests with different sequence lengths
    (plus an excluded prefill request)."""
    producer = _enable_producer(num_kv_heads=2, head_size=8)
    module = _FakeAttn(num_heads=4, num_kv_heads=2, head_size=8)
    torch.manual_seed(3)
    kv_cache = torch.randn(8, 2, 4, 8)

    # Rows: r0 decode (seq 6), r1 decode (seq 3), r2 decode (seq 8),
    # r3 prefill (5 tokens). Decode query rows are 0, 1, 2.
    q = torch.randn(8, 4, 8)
    v = torch.randn(8, 2, 8)
    producer._capture(_LAYER0, module, (q, q, v), {})
    # r0 -> blocks 0,1; r1 -> block 2; r2 -> blocks 4,5; r3 -> blocks 6,7.
    batch = producer.end_step(
        kv_caches=[kv_cache],
        query_start_loc=torch.tensor([0, 1, 2, 3, 8]),
        seq_lens=torch.tensor([6, 3, 8, 5]),
        block_table=torch.tensor(
            [[0, 1, 2, 3], [2, 4, 5, 6], [4, 5, 6, 7], [6, 7, 0, 0]]
        ),
        slot_mapping=torch.tensor([7, 10, 18, 24, 25, 26, 27, 28]),
        num_reqs=4,
        num_tokens=8,
    )
    assert batch is not None

    scale = module.impl.scale
    tables = {0: [0, 1, 2, 3], 1: [2, 4, 5, 6], 2: [4, 5, 6, 7]}
    lens = {0: 6, 1: 3, 2: 8}
    expected: dict[int, float] = {}
    for req, seq_len in lens.items():
        masses = _reference_mass(
            q[req].float(),
            kv_cache,
            seq_len,
            4,
            scale,
            4,
            block_ids=tables[req],
        )
        n_blocks = (seq_len + 3) // 4
        for j in range(n_blocks):
            blk = tables[req][j]
            expected[blk] = (
                expected.get(blk, 0.0) + masses[j * 4 : (j + 1) * 4].sum().item()
            )
    got = {b: m for b, m in zip(batch.block_ids, batch.attn_mass)}
    # Blocks 6, 7 carry only the prefill request's value norms (written
    # slots), no attention mass; blocks 0-5 carry the decode mass.
    assert set(got) == set(expected) | {6, 7}
    for blk, mass in expected.items():
        assert got[blk] == pytest.approx(mass, rel=1e-5)
    assert got[6] == pytest.approx(0.0, abs=1e-9)
    assert got[7] == pytest.approx(0.0, abs=1e-9)


def test_producer_chunked_batching_matches_unchunked(_rankkv_env, monkeypatch):
    """Forcing the memory-bounded request chunking (tiny float budget)
    must not change the emitted scores."""
    args = dict(
        query_start_loc=torch.tensor([0, 1, 2, 3, 8]),
        seq_lens=torch.tensor([6, 3, 8, 5]),
        block_table=torch.tensor(
            [[0, 1, 2, 3], [2, 4, 5, 6], [4, 5, 6, 7], [6, 7, 0, 0]]
        ),
        slot_mapping=torch.tensor([7, 10, 18, 24, 25, 26, 27, 28]),
        num_reqs=4,
        num_tokens=8,
    )

    def run() -> RankKVScoreBatch:
        producer = _enable_producer(num_kv_heads=2, head_size=8)
        torch.manual_seed(5)
        kv_cache = torch.randn(8, 2, 4, 8)
        q = torch.randn(8, 4, 8)
        v = torch.zeros(8, 2, 8)
        producer._capture(
            _LAYER0, _FakeAttn(num_heads=4, num_kv_heads=2), (q, q, v), {}
        )
        batch = producer.end_step(kv_caches=[kv_cache], **args)
        assert batch is not None
        return batch

    import vllm.v1.worker.rankkv_scores as rankkv_scores_mod

    whole = run()
    monkeypatch.setattr(rankkv_scores_mod, "_MAX_CHUNK_FLOATS", 64)
    forced = run()
    assert whole.block_ids == forced.block_ids
    assert whole.attn_mass == pytest.approx(forced.attn_mass, rel=1e-6)
    assert whole.value_norm_sum == pytest.approx(forced.value_norm_sum, rel=1e-6)


def test_scheduler_output_pressure_flag_defaults_off():
    """The pressure gate ships in SchedulerOutput; it defaults to False so
    workers connected to older schedulers skip the score pass safely."""
    from vllm.v1.core.sched.output import SchedulerOutput

    assert SchedulerOutput.make_empty().rankkv_capture_pressure is False


# ---------------------------------------------------------------------------
# BlockPool integration
# ---------------------------------------------------------------------------


def _free_request_blocks(pool: BlockPool, blocks: list) -> None:
    """Free a request's blocks the way the managers do (tail evicted first)."""
    pool.free_blocks(list(reversed(blocks)))


def test_block_pool_rankkv_disabled_matches_vanilla_allocation():
    def run(pool: BlockPool) -> list[int]:
        for req in range(2):
            blocks = pool.get_new_blocks(4)
            for i, blk in enumerate(blocks):
                blk.set_block_hash(
                    make_block_hash_with_group_id(f"r{req}b{i}".encode(), 0)
                )
            _free_request_blocks(pool, blocks)
        # Consume from the front (eviction order) to observe the order.
        order = [pool.free_block_queue.popleft().block_id for _ in range(8)]
        pool.free_block_queue.append_n([pool.blocks[i] for i in order])
        return order

    vanilla = run(BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=1))
    # delta=1.0 -> no feasible re-rank beyond mu=0 -> must equal vanilla.
    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=1)
    pool.enable_rankkv(RankKVConfig(enabled=True, delta=1.0))
    assert run(pool) == vanilla


def test_block_pool_rankkv_reorders_eviction_order():
    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=1)
    pool.enable_rankkv(
        RankKVConfig(enabled=True, delta=0.60, mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0))
    )
    for req in range(2):
        blocks = pool.get_new_blocks(4)
        for i, blk in enumerate(blocks):
            blk.set_block_hash(make_block_hash_with_group_id(f"r{req}b{i}".encode(), 0))
            # Request heads accumulate the most attention mass (every
            # decode query attends the sequence head).
            blk.rankkv_attn_mass = 3.0 if i == 0 else 0.1
        _free_request_blocks(pool, blocks)

    queue_order = pool.free_block_queue.get_all_free_blocks()
    # The two attention-heavy head blocks are nearest the keep end.
    heavy = {b.block_id for b in queue_order if b.rankkv_attn_mass == 3.0}
    assert len(heavy) == 2
    assert {b.block_id for b in queue_order[-2:]} == heavy
    # num_free_blocks stayed consistent through the surgery.
    assert pool.free_block_queue.num_free_blocks == len(queue_order)


def test_block_pool_rankkv_stats_reset_on_reallocation():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=1)
    pool.enable_rankkv(RankKVConfig(enabled=True))
    blocks = pool.get_new_blocks(4)
    for i, blk in enumerate(blocks):
        blk.set_block_hash(make_block_hash_with_group_id(f"b{i}".encode(), 0))
        blk.rankkv_attn_mass = 5.0
        blk.rankkv_value_norm_sum = 1.0
        blk.rankkv_value_tokens = 2
        blk.rankkv_rarity = 3.0
    _free_request_blocks(pool, blocks)
    assert all(b.rankkv_attn_mass == 5.0 for b in blocks)
    # Re-allocate the (now free) blocks: accumulators must be cleared.
    reallocated = pool.get_new_blocks(2)
    assert all(
        b.rankkv_attn_mass == 0.0
        and b.rankkv_value_norm_sum == 0.0
        and b.rankkv_value_tokens == 0
        and b.rankkv_rarity is None
        for b in reallocated
    )


def test_block_pool_apply_rankkv_scores_accumulates_and_guards():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=1)
    pool.enable_rankkv(RankKVConfig(enabled=True))
    blocks = pool.get_new_blocks(2)
    bid0, bid1 = blocks[0].block_id, blocks[1].block_id

    pool.apply_rankkv_scores(
        RankKVScoreBatch(
            block_ids=[bid0, bid1],
            attn_mass=[1.0, 2.0],
            value_norm_sum=[0.5, 1.0],
            value_token_counts=[1, 1],
        )
    )
    pool.apply_rankkv_scores(
        RankKVScoreBatch(
            block_ids=[bid0],
            attn_mass=[3.0],
            value_norm_sum=[0.5],
            value_token_counts=[1],
        )
    )
    assert blocks[0].rankkv_attn_mass == pytest.approx(4.0)
    assert blocks[0].rankkv_value_norm_sum == pytest.approx(1.0)
    assert blocks[0].rankkv_value_tokens == 2
    assert blocks[1].rankkv_attn_mass == pytest.approx(2.0)

    # Free block bid0 (ref_cnt -> 0): scores arriving for it are dropped.
    _free_request_blocks(pool, [blocks[0]])
    pool.apply_rankkv_scores(
        RankKVScoreBatch(
            block_ids=[bid0],
            attn_mass=[100.0],
            value_norm_sum=[100.0],
            value_token_counts=[10],
        )
    )
    assert blocks[0].rankkv_attn_mass == pytest.approx(4.0)


def test_block_pool_rankkv_preserves_prefix_cache_hits():
    """Eviction-order re-ranking must not break prefix-cache lookup."""
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=1)
    pool.enable_rankkv(
        RankKVConfig(enabled=True, delta=0.85, mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0))
    )
    blocks = pool.get_new_blocks(4)
    contents = [f"b{i}".encode() for i in range(4)]
    for i, blk in enumerate(blocks):
        h = make_block_hash_with_group_id(contents[i], 0)
        blk.set_block_hash(h)
        blk.rankkv_attn_mass = float(4 - i)  # distinct scores -> real re-rank
        # Register in the cache index the way cache_full_blocks does.
        pool.cached_block_hash_to_block.insert(h, blk)
    _free_request_blocks(pool, blocks)
    # Every cached block must still be findable by hash after re-ranking.
    for content in contents:
        found = pool.get_cached_block(content, [0])
        assert found is not None


def test_block_pool_rankkv_rerank_is_transactional(monkeypatch):
    """If a queue removal fails mid-surgery, the removed blocks are
    re-appended in their original order and the host order is used."""
    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=1)
    pool.enable_rankkv(
        RankKVConfig(enabled=True, delta=0.60, mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0))
    )

    def alloc_and_free(req: int) -> list:
        blocks = pool.get_new_blocks(4)
        for i, blk in enumerate(blocks):
            blk.set_block_hash(make_block_hash_with_group_id(f"r{req}b{i}".encode(), 0))
            blk.rankkv_attn_mass = 3.0 if i == 0 else 0.1
        _free_request_blocks(pool, blocks)
        return blocks

    # Request A frees normally; its blocks sit in the queue (region).
    blocks_a = alloc_and_free(0)
    before_order = pool.free_block_queue.get_all_free_blocks()
    before_ids = [b.block_id for b in before_order]
    before_count = pool.free_block_queue.num_free_blocks

    # Sabotage the second removal inside the re-rank.
    orig_remove = pool.free_block_queue.remove
    calls = {"n": 0}

    def flaky_remove(block):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated queue surgery failure")
        return orig_remove(block)

    monkeypatch.setattr(pool.free_block_queue, "remove", flaky_remove)
    alloc_and_free(1)  # must not corrupt the queue

    queue_order = pool.free_block_queue.get_all_free_blocks()
    ids = [b.block_id for b in queue_order]
    # The failed surgery must not lose or duplicate anything: allocation
    # and free cancel out, so membership and count match the state before
    # the failed re-rank.
    assert sorted(ids) == sorted(before_ids)
    assert pool.free_block_queue.num_free_blocks == before_count
    # A's region blocks survived the rollback intact.
    for blk in blocks_a:
        assert blk.block_id in ids

    # Restore remove; a subsequent free must produce a healthy re-rank.
    monkeypatch.setattr(pool.free_block_queue, "remove", orig_remove)
    alloc_and_free(2)
    final_order = pool.free_block_queue.get_all_free_blocks()
    heavy = [b for b in final_order if b.rankkv_attn_mass == 3.0]
    assert len(heavy) >= 1
    assert heavy[-1] == final_order[-1]


# ---------------------------------------------------------------------------
# KVCacheManager end-to-end (single full-attention group)
# ---------------------------------------------------------------------------


def _make_manager(
    num_blocks: int, rankkv_config: RankKVConfig | None
) -> KVCacheManager:
    block_size = 16
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    return KVCacheManager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        scheduler_block_size=block_size,
        rankkv_config=rankkv_config,
    )


def test_manager_rankkv_disabled_by_default():
    manager = _make_manager(num_blocks=16, rankkv_config=None)
    assert manager.block_pool._rankkv is None
    assert manager.rankkv_config.enabled is False


def test_manager_rankkv_enabled_via_config():
    cfg = RankKVConfig(enabled=True)
    manager = _make_manager(num_blocks=16, rankkv_config=cfg)
    assert manager.block_pool._rankkv is not None
    assert manager.rankkv_config is cfg


def test_manager_rankkv_env_fallback(monkeypatch):
    monkeypatch.setenv("VLLM_RANKKV", "1")
    manager = _make_manager(num_blocks=16, rankkv_config=None)
    assert manager.block_pool._rankkv is not None
    monkeypatch.delenv("VLLM_RANKKV")
    manager = _make_manager(num_blocks=16, rankkv_config=None)
    assert manager.block_pool._rankkv is None


def test_manager_rankkv_end_to_end_free_and_realloc():
    """Free two requests with RankKV on, then exhaust the pool.

    The engine must stay consistent: block counts match, freed blocks are
    reusable, cached hashes survive, and the eviction order is re-ranked
    so attention-heavy blocks outlive low-signal blocks across requests.
    """
    cfg = RankKVConfig(
        enabled=True, delta=0.60, mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0)
    )
    manager = _make_manager(num_blocks=16, rankkv_config=cfg)
    pool = manager.block_pool

    req_blocks = {}
    for req in ("A", "B"):
        blocks = pool.get_new_blocks(4)
        for i, blk in enumerate(blocks):
            h = make_block_hash_with_group_id(f"{req}{i}".encode(), 0)
            blk.set_block_hash(h)
            pool.cached_block_hash_to_block.insert(h, blk)
            # Attention mass: heads heavy, tails light (simulates what
            # apply_rankkv_scores accumulates during decode).
            blk.rankkv_attn_mass = 2.0 if i == 0 else 0.1
        req_blocks[req] = blocks
    for req in ("A", "B"):
        pool.free_blocks(list(reversed(req_blocks[req])))

    # Cached blocks survived as a group; hashes must resolve.
    for req in ("A", "B"):
        for i in range(4):
            assert pool.get_cached_block(f"{req}{i}".encode(), [0]) is not None

    # Queue order: the attention-heavy head blocks are at the keep end.
    order = pool.free_block_queue.get_all_free_blocks()
    heavy = {b.block_id for b in order if b.rankkv_attn_mass == 2.0}
    assert {b.block_id for b in order[-2:]} == heavy

    # Consistency: all 16 blocks accounted for (1 null + 8 cached-free + 7
    # never-allocated free).
    assert pool.free_block_queue.num_free_blocks == pool.num_gpu_blocks - 1

    # Allocation under pressure still works and clears signals.
    fresh = pool.get_new_blocks(4)
    assert all(b.rankkv_attn_mass == 0.0 and b.rankkv_rarity is None for b in fresh)


# ---------------------------------------------------------------------------
# Full KVCacheManager API path (allocate -> cache -> free, with rarity)
# ---------------------------------------------------------------------------


def _make_real_request(
    request_id: str, num_tokens: int, block_size: int, token_offset: int = 0
):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256 as _sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request as VllmRequest

    sampling_params = SamplingParams(max_tokens=4)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return VllmRequest(
        request_id=request_id,
        prompt_token_ids=[token_offset + i for i in range(num_tokens)],
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, _sha256),
    )


def test_manager_full_api_with_rankkv_enabled():
    """Drive the real allocate/cache/free path with RankKV enabled.

    Two distinct prompts are prefilled, cached, finished and freed; the run
    must stay consistent (block accounting, prefix-cache lookups), and the
    free-time rarity stamp must reflect each block's token content (no
    worker scores in this test, so rarity is the only live signal).
    """
    block_size = 16
    cfg = RankKVConfig(
        enabled=True, delta=0.60, mu_grid=(4.0, 2.0, 1.0, 0.5, 0.25, 0.0)
    )
    manager = _make_manager(num_blocks=24, rankkv_config=cfg)

    from vllm.v1.core.kv_cache_utils import get_block_hash

    for offset, req_id in enumerate(("A", "B")):
        req = _make_real_request(
            req_id,
            num_tokens=4 * block_size,
            block_size=block_size,
            token_offset=1000 * (offset + 1),
        )
        computed, num_computed, _ = manager.get_computed_blocks(req)
        assert num_computed == 0
        blocks = manager.allocate_slots(req, req.num_tokens, num_computed, computed)
        assert blocks is not None
        req.num_computed_tokens = req.num_tokens
        manager.cache_blocks(req, req.num_tokens)
        # Free through the real path (reverse order like the managers do).
        manager.free(req)

    pool = manager.block_pool
    assert pool.free_block_queue.num_free_blocks == pool.num_gpu_blocks - 1

    # Every cached block's hash still resolves through the cache index
    # (re-ranking must not disturb hash bookkeeping).
    cached_blocks = [
        b for b in pool.free_block_queue.get_all_free_blocks() if b.block_hash
    ]
    assert len(cached_blocks) == 8
    for blk in cached_blocks:
        assert pool.get_cached_block(get_block_hash(blk.block_hash), [0]) is not None

    # Free-time rarity stamps must reflect the tokens each block covers:
    # look up block 0 of request A by its content hash and compare with an
    # independent rarity computation.
    from vllm.v1.core.rankkv import compute_block_rarity

    req_a_tokens = [1000 + i for i in range(4 * block_size)]
    first_block_rarity = compute_block_rarity(req_a_tokens[:block_size])
    first_blk = None
    for blk in cached_blocks:
        if blk.rankkv_rarity == pytest.approx(first_block_rarity):
            first_blk = blk
            break
    assert first_blk is not None, (
        "the first block of request A must carry its exact rarity stamp"
    )
    # No worker scores in this test: attention mass stays zero.
    assert first_blk.rankkv_attn_mass == 0.0
