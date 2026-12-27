# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side RankKV score producer (Path B: separate score computation).

Per decode step, computes the attention-derived signals that the RankKV
eviction re-ranking post-process consumes at scheduler level
(``vllm.v1.core.rankkv``) and emits a per-block :class:`RankKVScoreBatch`
into ``ModelRunnerOutput.rankkv_scores``:

- Attention mass: for every decode request (query span of length 1), the
  current query attends over the request's cached blocks; we re-compute
  those scores from the captured query and the cached keys -- softmax over
  the full sequence, averaged over heads -- and sum the mass per block.
  This is the block-level analog of the paper's accumulated attention
  scores (H2O-style cumulative attention). Unlike the fused attention
  kernels, which never materialize the weight matrix, this is
  backend-independent (Path B in the paper-fidelity plan): the score pass
  reads the same query/KV state the kernels use, without modifying them.
- Value-vector magnitude: per-token ``||V||_2`` over the value vectors
  being written this step (prefill and decode), summed per block.

The per-block scores are accumulated across steps by the scheduler
(``BlockPool.apply_rankkv_scores``), reproducing the paper's accumulation
over the decode lifetime.

Capture seam: forward *pre*-hooks on the model's Attention layers record
each layer's query/value tensors during the step; the score pass runs at
the end of the step (``end_step``), after forward, while the KV cache and
scheduler metadata are still valid.

Cost control (the score pass is an extra attention read per captured
layer per decode token, so it is heavily bounded by default):
  - Layer subsampling: only every k-th layer is captured
    (``VLLM_RANKKV_CAPTURE_EVERY``, default 4).
  - Pressure gate: the scheduler reports whether the KV pool is under
    allocation pressure (``SchedulerOutput.rankkv_capture_pressure``);
    the runner skips the score pass entirely on pressure-free steps.
  - Batched transfers: request metadata is read with a single D2H
    transfer per step and all per-block reductions are synced back in
    batched ``cat().tolist()`` calls -- no per-request / per-layer
    ``.item()``/``.tolist()`` stalls inside the loops. The query-key
    einsum runs as one batched operation per chunk of decode requests,
    with the chunk size bounded so the gathered key tensor stays within
    a fixed memory budget.

Fidelity limitations (documented by design):
  - Hooks are Python: they fire on eager steps but not on CUDA-graph
    replay, so under piecewise/full CUDA graphs only non-replayed steps
    contribute scores. Run with graphs disabled for full-fidelity
    accumulation.
  - Layer subsampling means the attention-mass signal is the mean over
    the *captured* subset of layers (still rank-faithful; see above).
  - The query-key score pass is head-averaged re-computation: it costs
    roughly one extra attention read per captured layer per decode token
    (O(H * seq * d)). Layers of non-full-attention (windowed / compressed)
    KV-cache groups are skipped: those blocks self-evict by construction.
  - MLA-style layers that do not pass an explicit value tensor through
    ``Attention.forward`` contribute nothing (skipped with a one-time
    debug note).
"""

import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import Module

from vllm.config.cache import _layout_from_name
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.rankkv import RankKVConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, is_full_attention_spec
from vllm.v1.outputs import RankKVScoreBatch

logger = init_logger(__name__)

# Guard against unbounded capture growth if end_step is never called
# (e.g. an exception aborted the step).
_MAX_CAPTURED_STEPS = 4

# Default layer subsampling stride: capture 1 of every k layers.
_DEFAULT_CAPTURE_EVERY = 4

# Bound on the gathered key / logit tensors per request chunk of the
# batched decode-attention pass (in float32 elements), so long-context
# batches cannot blow up memory: the chunking splits the request loop
# into few large einsums instead of one tiny einsum per request.
_MAX_CHUNK_FLOATS = 64 * 1024 * 1024


@dataclass
class _CapturedLayer:
    """One Attention layer's tensors for the current step."""

    layer_name: str
    # Position of this layer's cache in the runner's per-layer ``kv_caches``
    # list (same order as ``bind_kv_cache``); None when the layer name does
    # not follow the standard ``model.layers.<N>...`` convention, in which
    # case only the cache-independent value-norm signal is computed.
    layer_index: int | None
    scale: float
    # [num_tokens, num_heads, head_dim]
    query: torch.Tensor
    # [num_tokens, num_kv_heads, head_dim_v]
    value: torch.Tensor


class RankKVScoreProducer:
    """Captures per-step attention signals and emits per-block score batches.

    One instance per worker. Attach after the model and KV caches are
    initialized; call :meth:`end_step` once per engine step before the
    runner output is assembled.
    """

    def __init__(
        self,
        vllm_config,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        self.enabled = RankKVConfig.from_env().enabled
        self.kv_cache_config = kv_cache_config
        # Group-0 block size: vLLM v1 shares one block id / slot space
        # across KV-cache groups, so slot // block_size maps every token
        # slot to its pool block regardless of group.
        self.block_size = (
            kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
            if kv_cache_config.kv_cache_groups
            else 16
        )
        # Attention layers eligible for scoring: layers of full-attention
        # KV-cache groups only (windowed/compressed groups self-evict).
        self._scoring_layers: dict[str, int] = {}
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            if not is_full_attention_spec(group.kv_cache_spec):
                continue
            for layer_name in group.layer_names:
                self._scoring_layers[layer_name] = gid
        # Map each scoring layer to its position in the runner's per-layer
        # ``kv_caches`` list. That list is ordered by sorted
        # ``extract_layer_index`` (see ``bind_kv_cache`` in
        # ``vllm.v1.worker.utils``) -- NOT by KV-cache-group id -- so the
        # score pass must look caches up by layer, never by group.
        self._layer_cache_index: dict[str, int | None] = {}
        extracted: dict[str, int] = {}
        for layer_name in self._scoring_layers:
            try:
                extracted[layer_name] = extract_layer_index(layer_name)
            except (AssertionError, ValueError):
                # Non-standard naming: cannot map the layer to its cache;
                # it still contributes value norms (cache-independent).
                self._layer_cache_index[layer_name] = None
        for pos, layer_name in enumerate(sorted(extracted, key=extracted.get)):
            self._layer_cache_index[layer_name] = pos
        # Layer subsampling stride: capture only every k-th layer
        # (VLLM_RANKKV_CAPTURE_EVERY, default 4). The stride index is the
        # transformer depth (extracted layer index) when available, so the
        # sampled set is spread over the whole model; unmappable names
        # fall back to their scoring-order position.
        self._capture_every = _DEFAULT_CAPTURE_EVERY
        if (raw := os.environ.get("VLLM_RANKKV_CAPTURE_EVERY")) is not None:
            try:
                self._capture_every = max(1, int(raw))
            except ValueError:
                logger.warning(
                    "RankKV: invalid VLLM_RANKKV_CAPTURE_EVERY=%r; using default %d",
                    raw,
                    _DEFAULT_CAPTURE_EVERY,
                )
        self._capture_stride_index: dict[str, int] = {}
        for pos, layer_name in enumerate(sorted(self._scoring_layers)):
            self._capture_stride_index[layer_name] = extracted.get(layer_name, pos)
        # Resolved KV cache layout: the physical axis order of the per-layer
        # 4-D cache view. When known (engine core resolves and stamps it on
        # the config), it disambiguates the cache layout exactly -- shape
        # sniffing alone cannot tell [blocks, kvh, bs, d] from
        # [blocks, bs, kvh, d] when num_kv_heads == block_size.
        self._layer_view_order: tuple[int, ...] | None = None
        layout_name = getattr(kv_cache_config, "kv_cache_layout", None)
        if layout_name is not None:
            try:
                self._layer_view_order = _layout_from_name(layout_name).layer_view_order
            except (KeyError, ValueError):
                logger.warning(
                    "RankKV: unknown KV cache layout %r; falling back to "
                    "shape-based cache disambiguation",
                    layout_name,
                )
        self._captured: list[_CapturedLayer] = []
        self._hook_handles: list[Callable[[], None]] = []
        self._warned: set[str] = set()
        self._steps_since_end_step = 0

    # ------------------------------------------------------------------
    # Capture (forward pre-hooks)
    # ------------------------------------------------------------------

    def attach(self, layers: dict[str, Module]) -> None:
        """Register forward pre-hooks on the given Attention layers.

        No-op when RankKV is disabled.
        """
        if not self.enabled:
            return
        for layer_name, layer in layers.items():
            if layer_name not in self._scoring_layers:
                continue
            handle = layer.register_forward_pre_hook(
                self._make_pre_hook(layer_name),
                with_kwargs=True,
            )
            self._hook_handles.append(handle.remove)

    def detach(self) -> None:
        for remove in self._hook_handles:
            remove()
        self._hook_handles.clear()
        self._captured.clear()

    def _make_pre_hook(self, layer_name: str) -> Callable:
        def pre_hook(module: Module, args: tuple, kwargs: dict) -> None:
            try:
                self._capture(layer_name, module, args, kwargs)
            except Exception:
                # The producer must never break the forward pass.
                if "hook" not in self._warned:
                    self._warned.add("hook")
                    logger.exception(
                        "RankKV score capture failed for %s; dropping this "
                        "layer from scoring",
                        layer_name,
                    )
                self._scoring_layers.pop(layer_name, None)

        return pre_hook

    def begin_step(self) -> None:
        """Drop captures left over from a previous step.

        Called by the runner at the start of every ``execute_model``: if the
        previous step aborted between capture and ``end_step`` (e.g. an
        exception in forward), its captured tensors must not leak into this
        step's score batch.
        """
        self.clear_step()

    def clear_step(self) -> None:
        """Discard the current step's captures without computing scores."""
        self._captured.clear()
        self._steps_since_end_step = 0

    def _capture(
        self, layer_name: str, module: Module, args: tuple, kwargs: dict
    ) -> None:
        if self._capture_stride_index.get(layer_name, 0) % self._capture_every:
            # Layer subsampling: this layer is not part of the captured set.
            return
        # Attention.forward(query, key, value, output_shape=None,
        #                   output_dtype=None)
        query = args[0] if args else kwargs.get("query")
        key = args[1] if len(args) > 1 else kwargs.get("key")
        value = args[2] if len(args) > 2 else kwargs.get("value")
        if query is None or key is None or value is None:
            # MLA / KV-sharing layers do not expose an explicit V here.
            logger.debug_once(
                "RankKV: %s does not expose k/v tensors; skipping its "
                "score contribution",
                layer_name,
            )
            return
        num_heads = getattr(module, "num_heads", None)
        num_kv_heads = getattr(module, "num_kv_heads", None)
        head_size = getattr(module, "head_size", None)
        head_size_v = getattr(module, "head_size_v", None) or head_size
        # The softmax scale lives on the attention backend (``module.impl``)
        # in the real Attention class, not on the module itself.
        scale = getattr(module, "scale", None)
        if scale is None:
            scale = getattr(getattr(module, "impl", None), "scale", None)
        if None in (num_heads, num_kv_heads, head_size, scale):
            if "scale" not in self._warned:
                self._warned.add("scale")
                logger.debug_once(
                    "RankKV: %s exposes no attention scale "
                    "(neither module.scale nor module.impl.scale); "
                    "skipping its score contribution",
                    layer_name,
                )
            return
        if self._steps_since_end_step >= _MAX_CAPTURED_STEPS:
            # A step's end_step never ran (aborted step); start fresh.
            # (Fallback guard: the runner also clears via begin_step.)
            self._captured.clear()
            self._steps_since_end_step = 0
        self._captured.append(
            _CapturedLayer(
                layer_name=layer_name,
                layer_index=self._layer_cache_index.get(layer_name),
                scale=float(scale),
                query=query.view(-1, num_heads, head_size).detach(),
                value=value.view(-1, num_kv_heads, head_size_v).detach(),
            )
        )

    # ------------------------------------------------------------------
    # Per-step score computation
    # ------------------------------------------------------------------

    def end_step(
        self,
        kv_caches: list[torch.Tensor | None],
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        num_reqs: int,
        num_tokens: int,
    ) -> RankKVScoreBatch | None:
        """Compute this step's per-block scores from the captured tensors.

        Args:
            kv_caches: per-layer cache tensors (the runner's
                ``self.kv_caches``), ordered by sorted layer index (the
                ``bind_kv_cache`` order) -- one entry per Attention layer,
                NOT one per KV-cache group.
            query_start_loc: [num_reqs + 1] cumulative query token spans.
            seq_lens: [num_reqs] per-request sequence lengths.
            block_table: [num_reqs, max_blocks] group-0 block table (pool
                block ids; shared across groups).
            slot_mapping: [num_tokens] physical slot per token (any group;
                the slot space is shared).
            num_reqs / num_tokens: unpadded request / token counts.

        Returns None when RankKV is disabled, nothing was captured (e.g.
        CUDA-graph replay), or the step produced no scores.
        """
        if not self.enabled or not self._captured:
            self._captured.clear()
            self._steps_since_end_step += 1
            return None
        try:
            return self._compute(
                kv_caches,
                query_start_loc,
                seq_lens,
                block_table,
                slot_mapping,
                num_reqs,
                num_tokens,
            )
        except Exception:
            if "compute" not in self._warned:
                self._warned.add("compute")
                logger.exception(
                    "RankKV score computation failed; scores are dropped for this step"
                )
            return None
        finally:
            self._captured.clear()
            self._steps_since_end_step = 0

    def _compute(
        self,
        kv_caches: list[torch.Tensor | None],
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        num_reqs: int,
        num_tokens: int,
    ) -> RankKVScoreBatch | None:
        device = query_start_loc.device
        attn_by_block: dict[int, float] = {}
        vnorm_by_block: dict[int, float] = {}
        vcnt_by_block: dict[int, int] = {}

        # One batched D2H transfer for all request metadata (span lengths +
        # seq lens): a single sync per step instead of two per request.
        meta = torch.cat(
            (
                query_start_loc[: num_reqs + 1].to(torch.int64),
                seq_lens[:num_reqs].to(torch.int64),
            )
        ).tolist()
        qsl_cpu = meta[: num_reqs + 1]
        seq_lens_cpu = meta[num_reqs + 1 :]
        # Decode requests are the rows with a query span of length 1.
        decode_reqs = [r for r in range(num_reqs) if qsl_cpu[r + 1] - qsl_cpu[r] == 1]

        # Per-block reductions are accumulated as GPU tensors and synced
        # back in batched cat().tolist() calls at the end of the step.
        vnorm_parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        attn_parts: list[tuple[torch.Tensor, torch.Tensor]] = []

        num_captured = len(self._captured)
        for captured in self._captured:
            # Value-vector magnitudes: per-token ||V||_2 (norm over kv
            # heads and head dims) for every token written this step,
            # attributed to blocks via the slot mapping (the slot space
            # is shared across groups). Cache-independent: computed even
            # when the layer's cache cannot be mapped.
            vnorms = captured.value.float().norm(dim=(-2, -1))
            n = min(num_tokens, vnorms.shape[0])
            blocks = torch.div(
                slot_mapping[:n].to(device=device, dtype=torch.long),
                self.block_size,
                rounding_mode="floor",
            )
            uniq, inv = torch.unique(blocks, return_inverse=True)
            sums = torch.zeros(
                uniq.shape[0], dtype=torch.float64, device=device
            ).index_add_(0, inv, vnorms[:n].to(torch.float64))
            counts = torch.bincount(inv, minlength=uniq.shape[0]).to(torch.int64)
            vnorm_parts.append((uniq, sums, counts))

            # Attention mass for decode requests (Path B): re-compute the
            # query-key scores against the *layer's own* cached keys. Skip
            # prefill rows: their one-shot attention is not part of the
            # paper's decode accumulation.
            if not decode_reqs:
                continue
            layer_index = captured.layer_index
            kv_cache = (
                kv_caches[layer_index]
                if layer_index is not None and layer_index < len(kv_caches)
                else None
            )
            if kv_cache is None:
                if "cache-map" not in self._warned:
                    self._warned.add("cache-map")
                    logger.debug_once(
                        "RankKV: no KV cache mapped for %s; only its "
                        "value-norm signal is computed",
                        captured.layer_name,
                    )
                continue
            k_flat = self._read_cached_keys(kv_cache)
            if k_flat is None:
                continue
            self._decode_attention_mass(
                k_flat,
                captured,
                decode_reqs,
                qsl_cpu,
                seq_lens_cpu,
                block_table,
                device,
                attn_parts,
            )

        if not attn_parts and not vnorm_parts:
            return None
        # Batched D2H: two / three syncs per step regardless of the number
        # of captured layers or decode requests.
        if vnorm_parts:
            for blk_id, s, c in zip(
                torch.cat([u for u, _, _ in vnorm_parts]).tolist(),
                torch.cat([s for _, s, _ in vnorm_parts]).tolist(),
                torch.cat([c for _, _, c in vnorm_parts]).tolist(),
                strict=True,
            ):
                vnorm_by_block[blk_id] = vnorm_by_block.get(blk_id, 0.0) + s
                vcnt_by_block[blk_id] = vcnt_by_block.get(blk_id, 0) + c
        if attn_parts:
            for blk_id, m in zip(
                torch.cat([u for u, _ in attn_parts]).tolist(),
                torch.cat([s for _, s in attn_parts]).tolist(),
                strict=True,
            ):
                attn_by_block[blk_id] = attn_by_block.get(blk_id, 0.0) + m

        if not attn_by_block and not vnorm_by_block:
            return None
        all_ids = sorted(set(attn_by_block) | set(vnorm_by_block))
        # Attention mass is the layer-mean over the captured layers (the
        # scheduler accumulates the per-step means across decode steps);
        # value norms ship as raw sums with their (token, layer) counts so
        # the scheduler's running mean is exact.
        return RankKVScoreBatch(
            block_ids=all_ids,
            attn_mass=[attn_by_block.get(b, 0.0) / num_captured for b in all_ids],
            value_norm_sum=[vnorm_by_block.get(b, 0.0) for b in all_ids],
            value_token_counts=[vcnt_by_block.get(b, 0) for b in all_ids],
        )

    def _decode_attention_mass(
        self,
        k_flat: torch.Tensor,
        captured: _CapturedLayer,
        decode_reqs: list[int],
        qsl_cpu: list[int],
        seq_lens_cpu: list[int],
        block_table: torch.Tensor,
        device,
        out: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Batched Path-B attention mass for one captured layer.

        Appends ``(unique_block_ids, per_block_mass)`` GPU tensors to
        ``out``; no D2H syncs. All decode requests of the step are processed
        in memory-bounded chunks with a single batched einsum per chunk:
        for each request (query span length 1) the query attends over the
        request's cached blocks, softmax over the full sequence, averaged
        over query heads (GQA: query head h reads kv head h // group_size).
        """
        num_q_heads = captured.query.shape[1]
        num_kv_heads = k_flat.shape[2]
        if num_q_heads % num_kv_heads:
            if "gqa" not in self._warned:
                self._warned.add("gqa")
                logger.warning(
                    "RankKV: %d query heads do not tile %d kv heads on "
                    "%s; skipping its attention-mass contribution",
                    num_q_heads,
                    num_kv_heads,
                    captured.layer_name,
                )
            return
        group_size = num_q_heads // num_kv_heads
        block_size = self.block_size

        rows = [r for r in decode_reqs if seq_lens_cpu[r] > 0]
        if not rows:
            return
        lens = torch.tensor([seq_lens_cpu[r] for r in rows])
        req_rows = torch.tensor(rows, device=device)
        q_rows = torch.tensor([qsl_cpu[r] for r in rows], device=device)
        max_len = int(lens.max())
        max_tbl = block_table.shape[1]

        # Chunk size bounded so the gathered keys ([rc, T, kvh, d]) and
        # logits ([rc, T, H_q]) stay within _MAX_CHUNK_FLOATS elements.
        per_req = max_len * max(num_kv_heads * k_flat.shape[3], num_q_heads)
        chunk = max(1, _MAX_CHUNK_FLOATS // max(per_req, 1))

        for start in range(0, len(rows), chunk):
            stop = min(start + chunk, len(rows))
            lens_c = lens[start:stop].to(device)
            rc = stop - start
            t_max = int(lens[start:stop].max())
            pos = torch.arange(t_max, device=device)
            valid = pos[None, :] < lens_c[:, None]  # [rc, T]
            # Padded token -> (block, offset) index. Out-of-range columns
            # of shorter requests gather garbage that the softmax mask
            # discards below.
            tok_blk = torch.div(pos, block_size, rounding_mode="floor").clamp_(
                max=max_tbl - 1
            )
            off_in_blk = pos % block_size
            req_c = req_rows[start:stop]
            blk_ids = block_table[req_c[:, None], tok_blk[None, :]]  # [rc, T]
            # [rc, T, H_kv, d] -- k_flat is [blocks, block_size, kv_heads,
            # head_dim] (see _read_cached_keys).
            keys = k_flat[blk_ids, off_in_blk].float()
            q = captured.query.index_select(0, q_rows[start:stop]).float()
            # GQA: view query heads as [kv_head, group]; each group shares
            # one cached key head.
            q_g = q.view(rc, num_kv_heads, group_size, q.shape[2])
            # logits[r, g, j, t] = q_{r,(g*G+j)} . k_{r,t,g} * scale
            # (the key head index g is aligned with the query group g, not
            # contracted -- GQA groups share one cached key head).
            logits = torch.einsum("rgjd,rtgd->rgjt", q_g, keys) * captured.scale
            neg_inf = torch.finfo(logits.dtype).min
            logits = torch.where(valid[:, None, None, :], logits, neg_inf)
            # Head-mean softmax mass: [rc, T].
            probs = torch.softmax(logits, dim=-1).mean(dim=(1, 2))
            flat_valid = valid.reshape(-1)
            blk_flat = blk_ids.reshape(-1)[flat_valid]
            uniq, inv = torch.unique(blk_flat, return_inverse=True)
            sums = torch.zeros(
                uniq.shape[0], dtype=torch.float64, device=device
            ).index_add_(0, inv, probs.reshape(-1)[flat_valid].to(torch.float64))
            out.append((uniq, sums))

    def _read_cached_keys(self, kv_cache: torch.Tensor) -> torch.Tensor | None:
        """Return the cache tensor viewed as
        [num_blocks, block_size, num_kv_heads, head_dim], or None if the
        layout is not recognized.

        The resolved KV cache layout (``KVCacheConfig.kv_cache_layout``)
        determines the physical axis order of the per-layer view exactly.
        Without it, the two standard 4-D full-attention layouts are
        disambiguated by the block_size axis position (ambiguous when
        num_kv_heads == block_size, in which case attention-mass scoring
        is disabled with a warning):
          - [blocks, kv_heads, block_size, head_dim] (FlashAttention-style)
          - [blocks, block_size, kv_heads, head_dim] (NHD-style)
        """
        if kv_cache.dim() != 4:
            if "layout" not in self._warned:
                self._warned.add("layout")
                logger.warning(
                    "RankKV score producer: unsupported KV cache tensor "
                    "shape %s (expected a 4-D full-attention layout); "
                    "attention-mass scoring disabled",
                    tuple(kv_cache.shape),
                )
            return None
        order = self._layer_view_order
        if order is not None and sorted(order) == [0, 1, 2, 3]:
            # Physical axes -> [blocks, block_size, kv_heads, head_dim].
            try:
                return kv_cache.permute(*[order.index(axis) for axis in (0, 2, 1, 3)])
            except RuntimeError:
                pass  # fall through to shape-based disambiguation
        b0, b1, b2, b3 = kv_cache.shape
        if b2 == self.block_size and b1 != self.block_size:
            # [blocks, kv_heads, block_size, head_dim]
            return kv_cache.permute(0, 2, 1, 3)
        if b1 == self.block_size and b2 != self.block_size:
            # [blocks, block_size, kv_heads, head_dim]
            return kv_cache
        if "layout" not in self._warned:
            self._warned.add("layout")
            logger.warning(
                "RankKV score producer: could not disambiguate KV cache "
                "layout %s; attention-mass scoring disabled",
                (b0, b1, b2, b3),
            )
        return None
