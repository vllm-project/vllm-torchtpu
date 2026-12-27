# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any, cast

import jax
import torch
from vllm.distributed import get_pcp_group
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.attention.backend import (
    AttentionMetadataBuilder as BaseAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    DEFAULT_SEQUENCE_LAYOUT_PROTOCOL,
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def attention_block_table_width(
    block_table: Any,
    spec: KVCacheSpec,
    vllm_config: Any,
    model_len: int | None = None,
) -> int:
    """Match allocated, rank-local kernel page ordinals, including block splits."""
    if model_len is None:
        return block_table.max_num_blocks_per_req
    pages = spec.max_num_blocks_per_req(vllm_config, model_len)
    return min(
        pages * getattr(block_table, "blocks_per_kv_block", 1),
        block_table.max_num_blocks_per_req,
    )


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "input_positions",
        "block_tables",
        "seq_lens",
        "query_start_loc",
        "request_distribution",
        "mamba_state_indices",
        "mamba_slot_read_offsets",
        "mamba_ckpt_indices",
        "mamba_request_distribution",
    ],
    meta_fields=[
        "sequence_layout_kind",
        "sequence_layout_protocol",
        "sequence_layout_version",
    ],
    drop_fields=["query_start_loc_cpu", "seq_lens_cpu"],
)
@dataclass
class AttentionMetadata:
    # (padded_total_num_scheduled_tokens,)
    input_positions: jax.Array | torch.Tensor | None
    # (max_num_seqs * max_num_blocks_per_req,)
    block_tables: jax.Array | torch.Tensor | None = None
    # (max_num_seqs,)
    seq_lens: jax.Array | torch.Tensor | None = None
    # (max_num_seqs + 1,)
    query_start_loc: jax.Array | torch.Tensor | None = None
    # (3,)
    request_distribution: jax.Array | torch.Tensor | None = None
    # (max_num_seqs,) int32 - physical slot id in the mamba kv-cache for the
    # request currently in each persistent-batch position. Compact-mamba uses
    # an explicit slot from its independent pool; unified align mode derives
    # the slot from the current entry in the device block table. None for
    # attention groups, non-mamba models, and Mamba modes whose native fallback
    # addresses block_tables[:, 0].
    mamba_state_indices: jax.Array | torch.Tensor | None = None
    # (mamba_num_blocks,) int32 — per-*slot* read offset for speculative
    # decoding with mamba layers. `mamba_slot_read_offsets[base_slot]` is
    # `num_accepted - 1` from the request's most recent verify step: the GDN
    # kernel reads the request's initial state from `base_slot + offset`
    # (the checkpoint of the last accepted token) and writes fresh
    # checkpoints starting at `base_slot`. Indexed by physical slot (not
    # batch position) so the value survives requests being rescheduled or
    # condensed. Updated on device after each sampling step; None unless the
    # model has mamba layers *and* speculative decoding is enabled.
    mamba_slot_read_offsets: jax.Array | torch.Tensor | None = None
    # `(num_reqs, num_spec + 1)` source block per checkpoint. Unified pool
    # with speculative decoding only; None elsewhere, where the sole
    # checkpoint is the request's own state block.
    mamba_ckpt_indices: jax.Array | torch.Tensor | None = None
    # (3,) int32 — GDN-specific request distribution, same format as
    # `request_distribution` but with the first segment covering all
    # *windowed* sequences (plain decodes and speculative verify windows of
    # up to num_spec + 1 tokens) instead of only 1-token decodes. The
    # persistent batch is ordered [decode][verify][prefill/mixed] so both
    # segmentations hold at once: ragged paged attention keeps its 1-token
    # decode front segment while the GDN kernel runs its windowed mode over
    # the first two groups. None unless the model has mamba layers and spec
    # decoding is enabled.
    mamba_request_distribution: jax.Array | torch.Tensor | None = None
    sequence_layout_kind: str = SequenceLayoutKind.ALL.value
    sequence_layout_protocol: str = DEFAULT_SEQUENCE_LAYOUT_PROTOCOL
    sequence_layout_version: int = 1

    query_start_loc_cpu: Any = field(init=False)
    seq_lens_cpu: Any = field(init=False)


@dataclass
class AttentionMetadataBuilderContext:
    """Per-call inputs the TPU metadata builder reads from the runner.

    Stashed on TPUModelRunner before invoking _build_attention_metadata so
    builder.build() can pick them up. Only fields TPU populates differently from
    the parent runner (seq_lens / query_start_loc) live in TPU's own _cpu
    staging tensors, not parent's CpuGpuBuffers) or that have no
    `CommonAttentionMetadata` equivalent (num_reqs, use_max_model_len,
    start_index, request_distribution, position_ids_override) live here.
    """

    num_reqs: int
    start_index: int
    use_max_model_len: bool
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    request_distribution: torch.Tensor
    position_ids_override: torch.Tensor | None = None
    # Compact-mamba per-request recurrent-slot ids (device int32, length =
    # target_num_reqs). Only the mamba group's builder reads it; None when the
    # model has no mamba layers. See AttentionMetadata.mamba_state_indices.
    mamba_state_indices: torch.Tensor | None = None
    # Spec decode with mamba layers only; see the AttentionMetadata fields of
    # the same names. Only the mamba group's builder reads them.
    mamba_slot_read_offsets: torch.Tensor | None = None
    # State checkpoints per request on the unified pool (num_spec + 1, each
    # its own block). 1 means a single state per request, so the builder
    # emits no `mamba_ckpt_indices`.
    mamba_ckpt_window: int = 1
    mamba_request_distribution: torch.Tensor | None = None
    # Unified pool + spec decode only: the runner seeds this with an empty
    # list and each mamba group's builder appends the per-request state
    # block ids it derived from its block table, so the post-sampling
    # read-offset scatter can address every group's state block (groups
    # allocate distinct blocks, unlike the compact pool's shared slots).
    unified_mamba_state_indices: list[torch.Tensor] | None = None
    sequence_layout_descriptor: SequenceLayoutDescriptor = (
        DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
    )
    # Per-chunk cache of the shared mamba row-offset plan, keyed by
    # (target_block_size, target_num_blocks) -> (state_index, ckpt_index,
    # ckpt_in_row). Valid only because every context is constructed fresh
    # per chunk: the plan derives from this chunk's seq_lens/ckpt_window,
    # which the key deliberately omits. Do not reuse a context across
    # chunks.
    mamba_row_plans: dict[
        tuple[int, int], tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    ] = field(default_factory=dict)
    # Per-chunk batched block-table upload: kv_cache_group_id -> flat device
    # view into one staged H2D transfer (`stage_block_table_uploads`); None
    # means each build() uploads its own table (standalone builds, tests).
    staged_block_tables: dict | None = None
    # Per-chunk batched unified-pool mamba indices: kv_cache_group_id ->
    # (state_indices, ckpt_indices | None) from the single
    # `_staged_walk_products_compiled` program; None -> per-group fallback.
    staged_mamba_products: dict | None = None


def _staged_walk_products(
    staged_dev: torch.Tensor,
    seq_lens: torch.Tensor,
    table_geom: tuple,
    mamba_geom: tuple,
    ckpt_window: int,
) -> tuple:
    """Splits the staged flat block-table buffer into per-group tables and
    derives unified-pool mamba state and checkpoint indices."""
    outs = []
    for off, n, t in table_geom:
        outs.append(staged_dev[off : off + n * t].clone())
    states = []
    ckpts = []
    if mamba_geom:
        active = seq_lens > 0
        for ti, t, bs in mamba_geom:
            off, n, _ = table_geom[ti]
            tbl = staged_dev[off : off + n * t].view(n, t)
            state_offsets = torch.clamp((seq_lens - 1) // bs, min=0, max=t - 1).to(
                torch.int64
            )
            gathered = torch.gather(tbl, 1, state_offsets.unsqueeze(1)).squeeze(1)
            states.append(torch.where(active, gathered, torch.zeros_like(gathered)))
            if ckpt_window > 1:
                ckpt_offsets = state_offsets.unsqueeze(1) + torch.arange(
                    ckpt_window, device=seq_lens.device, dtype=torch.int64
                ).unsqueeze(0)
                in_row = (ckpt_offsets < t) & active.unsqueeze(1)
                safe = torch.where(in_row, ckpt_offsets, torch.zeros_like(ckpt_offsets))
                ckpts.append(torch.gather(tbl, 1, safe) * in_row)
    return tuple(outs) + tuple(states) + tuple(ckpts)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _staged_walk_products_compiled(
    staged_dev: torch.Tensor,
    seq_lens: torch.Tensor,
    table_geom: tuple,
    mamba_geom: tuple,
    ckpt_window: int,
) -> tuple:
    """One device program for everything the metadata walk consumes:
    per-group block-table splits (graph outputs are distinct buffers, so no
    per-group eager clone) plus the unified-pool mamba state/checkpoint
    gathers. `table_geom` is `((offset, num_reqs, num_blocks), ...)` in walk
    order; `mamba_geom` is `((table_geom_index, num_blocks, block_size),
    ...)`; both are static per padding bucket. Returns `tables... +
    states... + (ckpts... if ckpt_window > 1)`. Issued for every staged walk
    (dummy runs included) so warmup and lockstep ranks dispatch the same
    program sequence.
    """
    return _staged_walk_products(
        staged_dev, seq_lens, table_geom, mamba_geom, ckpt_window
    )


# Default cap on the number of recycled H2D host buffers registered on a runner.
# Each metadata walk calls `zeros_h2d_source` at most twice (once for the
# batched block table in `stage_block_table_uploads` / `build()`, and once for
# compact Mamba slot indices in `_build_mamba_state_indices`). With MTP /
# speculative decoding (`num_speculative_tokens` up to ~5), one decode step runs
# 1 target walk + up to (K + 1) draft walks (+ 1 optional DP dummy walk) ~= 8
# walks (16 buffers). Because draft walks run after the step's input-staging
# fence is recorded, two consecutive decode steps can hold buffers in flight or
# in the free list at once (~32 buffers); 64 gives a 2x generous upper bound.
#
# TODO: Extract this non-blocking H2D host-buffer staging, fence-lifetime
# tracking, and recycling pool into a dedicated standalone class/module in a
# future refactor instead of spreading the state across `TPUModelRunner` and
# `attention_metadata`.
_DEFAULT_MAX_H2D_BUFFERS = 64


def _noop_release() -> None:
    pass


def stage_h2d_upload(runner: Any, host: torch.Tensor) -> torch.Tensor:
    """`host.to(runner.device, non_blocking=True)`, keeping `host` alive until
    the runner's next input-staging fence has been synchronized.

    TorchTPU reads the CPU source asynchronously without holding a reference
    to it, so a per-call buffer would otherwise be freed (and its memory
    reused) while the transfer is still in flight. The runner moves the
    `(host, release_cb)` entry from `_unfenced_h2d_sources` to
    `_fenced_h2d_sources` when it records the fence and invokes `release_cb`
    once that fence has been waited on. Only buffers registered on `runner`
    by `zeros_h2d_source` are recycled into `_free_h2d_sources`; one-off
    tensors use a no-op callback and are dropped after synchronization.
    """
    assert host.is_contiguous()
    if id(host) in runner._registered_h2d_sources:

        def release_cb() -> None:
            _recycle_h2d_source(runner, host)
    else:
        release_cb = _noop_release
    runner._unfenced_h2d_sources.append((host, release_cb))
    return host.to(runner.device, non_blocking=True)


def _recycle_h2d_source(runner: Any, host: torch.Tensor) -> None:
    """Return a `zeros_h2d_source` buffer no transfer reads to the free list."""
    key = (host.numel(), host.dtype)
    free = runner._free_h2d_sources.pop(key, None)
    if free is None:
        free = []
    free.append(host)
    runner._free_h2d_sources[key] = free


def _stage_unless_unchanged(
    runner: Any,
    walk: tuple,
    host: torch.Tensor,
    active_spans: tuple[tuple[int, int, int, int, int], ...] | None = None,
) -> torch.Tensor:
    """TPU_REUSE_UNCHANGED_BLOCK_TABLES: `stage_h2d_upload(runner, host)`,
    reusing ``walk``'s previous upload while its packed block tables repeat
    (they change only when a request gains or loses a block). The device
    tables are only read downstream.

    When ``active_spans`` is given as ``(offset, rows_padded, cols, active_r,
    active_c)`` per packed entry, compares and snapshots only the active
    non-zero prefix rectangles via ``torch.equal`` (no multi-MiB ``tobytes()``
    allocation per step, and instant early-exit on miss).
    """
    if not envs.TPU_REUSE_UNCHANGED_BLOCK_TABLES:
        return stage_h2d_upload(runner, host)
    reuse = getattr(runner, "_staged_block_tables_reuse", None)
    if reuse is None:
        reuse = runner._staged_block_tables_reuse = {}
    if active_spans is not None:
        sig = (host.dtype, host.numel(), active_spans)
        prev = reuse.get(walk)
        if prev is not None and prev[0] == sig:
            matched = True
            for (off, nr, nc, ar, ac), prev_rect in zip(active_spans, prev[1]):
                if ar > 0 and ac > 0:
                    cur_rect = host[off : off + nr * nc].view(nr, nc)[:ar, :ac]
                    if not torch.equal(cur_rect, prev_rect):
                        matched = False
                        break
            if matched:
                if id(host) in runner._registered_h2d_sources:
                    _recycle_h2d_source(runner, host)
                return prev[2]
        dev = stage_h2d_upload(runner, host)
        # Snapshot only the active rectangles; reuse existing buffers if same shape.
        prev_rects = prev[1] if (prev is not None and prev[0] == sig) else None
        saved_rects: list[torch.Tensor | None] = []
        for idx, (off, nr, nc, ar, ac) in enumerate(active_spans):
            if ar > 0 and ac > 0:
                cur_rect = host[off : off + nr * nc].view(nr, nc)[:ar, :ac]
                if prev_rects is not None and prev_rects[idx] is not None:
                    prev_rects[idx].copy_(cur_rect)
                    saved_rects.append(prev_rects[idx])
                else:
                    saved_rects.append(cur_rect.contiguous().clone())
            else:
                saved_rects.append(None)
        reuse[walk] = (sig, tuple(saved_rects), dev)
        return dev

    sig_flat = (host.dtype, host.numel())
    prev = reuse.get(walk)
    if prev is not None and prev[0] == sig_flat and torch.equal(host, prev[1]):
        if id(host) in runner._registered_h2d_sources:
            _recycle_h2d_source(runner, host)
        return prev[2]
    dev = stage_h2d_upload(runner, host)
    if prev is not None and prev[0] == sig_flat:
        prev[1].copy_(host)
        saved_flat = prev[1]
    else:
        saved_flat = host.clone()
    reuse[walk] = (sig_flat, saved_flat, dev)
    return dev


def _fast_reuse_lookup(
    runner: Any, ctx: Any, entries: list, num_reqs_padded: int
) -> torch.Tensor | tuple | None:
    """TPU_HOST_PREP_REUSE (with TPU_REUSE_UNCHANGED_BLOCK_TABLES): the walk's
    previous upload when its staged buffer would repeat, decided before the
    buffer is built. The padded buffer is a function of the layout
    (num_reqs_padded, each group's width), the live row count and the live
    rows of each group's CPU table (padding rows stay zero; a dummy run is all
    zeros), so those make the key: a hit skips zeroing, packing and comparing
    the full staged buffer, and returns the same device tensor that path would.
    Returns the cached tensor on a hit, ("miss", key) on a miss (the caller
    uploads and records it), None when off."""
    if not (envs.TPU_HOST_PREP_REUSE and envs.TPU_REUSE_UNCHANGED_BLOCK_TABLES):
        return None
    from vllm_torchtpu.runner.kernel_block_table import block_table_version

    dummy = ctx.position_ids_override is not None
    parts: list = [num_reqs_padded, -1 if dummy else ctx.num_reqs]
    for gid, block_table_obj, target_num_blocks in entries:
        parts.append((gid, target_num_blocks))
        if not dummy:
            version = (
                block_table_version(block_table_obj)
                if envs.TPU_HOST_PREP_REUSE_VERSION
                else None
            )
            if version is not None:
                # TPU_HOST_PREP_REUSE_VERSION: the rows changed iff a mutator ran.
                parts.append((id(block_table_obj), version, ctx.start_index))
                continue
            source = block_table_obj.get_cpu_tensor()
            live = source[
                ctx.start_index : ctx.start_index + ctx.num_reqs, :target_num_blocks
            ]
            parts.append((source.dtype, live.numpy().tobytes()))
    key = tuple(parts)
    cache = getattr(runner, "_staged_block_tables_fast", None)
    if cache is None:
        cache = runner._staged_block_tables_fast = {}
    prev = cache.get(tuple(e[0] for e in entries))
    if prev is not None and prev[0] == key:
        logger.warning_once(
            "TPU_HOST_PREP_REUSE=1 on: staged block-table upload reused by the live-row key."
        )
        return prev[1]
    return ("miss", key)


def _acquire_h2d_source(
    runner: Any,
    numel: int,
    dtype: torch.dtype = torch.int32,
    max_buffers: int = _DEFAULT_MAX_H2D_BUFFERS,
) -> tuple[torch.Tensor, Any]:
    """Like `zeros_h2d_source`, but returns ``(buf, dirty_meta)`` without
    unconditionally zeroing a recycled buffer so callers that overwrite most
    of the buffer can zero only the shrinking delta region.

    ``dirty_meta`` is ``()`` for a freshly zero-allocated buffer, ``None`` if
    unknown (must be zeroed before use), or the caller's saved metadata tag.
    """
    dirty_map = getattr(runner, "_h2d_dirty_bounds", None)
    if dirty_map is None:
        dirty_map = runner._h2d_dirty_bounds = {}
    free = runner._free_h2d_sources.get((numel, dtype))
    if free:
        buf = free.pop()
        if id(buf) in runner._registered_h2d_sources:
            return buf, dirty_map.get(id(buf))
        buf.zero_()
        dirty_meta: Any = ()
    else:
        buf = torch.zeros((numel,), dtype=dtype, device="cpu", pin_memory=PIN_MEMORY)
        dirty_meta = ()
    if len(runner._registered_h2d_sources) >= max_buffers:
        for old_key, old_free in list(runner._free_h2d_sources.items()):
            if old_free:
                evicted = old_free.pop(0)
                if not old_free:
                    del runner._free_h2d_sources[old_key]
                runner._registered_h2d_sources.discard(id(evicted))
                dirty_map.pop(id(evicted), None)
                break
    if len(runner._registered_h2d_sources) < max_buffers:
        runner._registered_h2d_sources.add(id(buf))
    return buf, dirty_meta


def zeros_h2d_source(
    runner: Any,
    numel: int,
    dtype: torch.dtype = torch.int32,
    max_buffers: int = _DEFAULT_MAX_H2D_BUFFERS,
) -> torch.Tensor:
    """Return a zeroed 1D CPU buffer of `(numel, dtype)`, recycling one
    released by `_wait_input_staging_fence` when available.

    Buffers up to `max_buffers` are registered in `runner._registered_h2d_sources`
    so `stage_h2d_upload` recycles them into `runner._free_h2d_sources` once the
    fence synchronizes. When `max_buffers` is reached, the least-recently-used
    buffer in `runner._free_h2d_sources` is popped and unregistered before
    registering the new buffer, bounding both `_registered_h2d_sources` and
    `_free_h2d_sources`.
    """
    dirty_map = getattr(runner, "_h2d_dirty_bounds", None)
    free = runner._free_h2d_sources.get((numel, dtype))
    if free:
        buf = free.pop().zero_()
        if dirty_map is not None:
            dirty_map[id(buf)] = None
        if id(buf) in runner._registered_h2d_sources:
            return buf
    else:
        buf = torch.zeros((numel,), dtype=dtype, device="cpu", pin_memory=PIN_MEMORY)
    if len(runner._registered_h2d_sources) >= max_buffers:
        for old_key, old_free in list(runner._free_h2d_sources.items()):
            if old_free:
                evicted = old_free.pop(0)
                if not old_free:
                    del runner._free_h2d_sources[old_key]
                runner._registered_h2d_sources.discard(id(evicted))
                if dirty_map is not None:
                    dirty_map.pop(id(evicted), None)
                break
    if len(runner._registered_h2d_sources) < max_buffers:
        runner._registered_h2d_sources.add(id(buf))
    if dirty_map is not None:
        dirty_map[id(buf)] = None
    return buf


class AttentionMetadataBuilder(BaseAttentionMetadataBuilder):
    """Single shared metadata builder for every TPU attention group."""

    def __init__(
        self, kv_cache_spec, layer_names, vllm_config, device, runner, kv_cache_group_id
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.runner = runner
        self.kv_cache_group_id = kv_cache_group_id
        self.is_mamba_group = isinstance(kv_cache_spec, MambaSpec)
        self.target_block_size = self.kv_cache_spec.block_size
        if self.is_mamba_group:
            try:
                cp_world_size = get_pcp_group().world_size
            except Exception:
                cp_world_size = 1
            self.target_block_size *= cp_world_size
        # Only mamba/GDN layers consume physical state slot ids; attention
        # groups leave AttentionMetadata.mamba_state_indices None.

    def _mamba_row_plan(
        self, ctx: AttentionMetadataBuilderContext, target_num_blocks: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Row offsets into a mamba block table, cached and shared across groups.

        Mamba groups share identical sequence lengths, block sizes, and checkpoint
        geometry. Deriving row offset indices once per (block_size, target_num_blocks)
        allows all mamba groups to share the plan, leaving only per-group gathers.
        """
        key = (self.target_block_size, target_num_blocks)
        plan = ctx.mamba_row_plans.get(key)
        if plan is not None:
            return plan

        is_active = (ctx.seq_lens > 0).unsqueeze(1)
        state_offsets = torch.clamp(
            (ctx.seq_lens - 1) // self.target_block_size,
            min=0,
            max=target_num_blocks - 1,
        ).to(torch.int64)
        state_index = state_offsets.unsqueeze(1)

        ckpt_index: torch.Tensor | None = None
        in_row: torch.Tensor | None = None
        if ctx.mamba_ckpt_window > 1:
            # Spec decoding: the manager allocates `window - 1` checkpoint
            # blocks right after the positional state block, so checkpoint t
            # is the row entry `state_offsets + t`.
            ckpt_offsets = state_index + torch.arange(
                ctx.mamba_ckpt_window,
                device=state_offsets.device,
                dtype=state_offsets.dtype,
            ).unsqueeze(0)
            # A row too short for the group would alias checkpoints onto one
            # block; clamp to the null block and let the caller zero those
            # columns via `in_row`.
            in_row = (ckpt_offsets < target_num_blocks) & is_active
            ckpt_index = torch.where(
                in_row, ckpt_offsets, torch.zeros_like(ckpt_offsets)
            )

        plan = (state_index, ckpt_index, in_row)
        ctx.mamba_row_plans[key] = plan
        return plan

    def _block_table_geometry(
        self, ctx: AttentionMetadataBuilderContext
    ) -> tuple[Any, int]:
        """The (block_table_obj, target_num_blocks) this group's build() uses.

        Shared with `stage_block_table_uploads`, which must pack each group's
        rows with exactly the width the group's build() will slice back out.
        """
        runner = self.runner
        block_table_obj = runner.input_batch.block_table[self.kv_cache_group_id]
        if ctx.use_max_model_len:
            target_num_blocks = block_table_obj.max_num_blocks_per_req
        else:
            assert runner.most_model_len is not None
            spec = self.kv_cache_spec
            first_spec = (
                spec.first_spec if isinstance(spec, UniformTypeKVCacheSpecs) else spec
            )
            if isinstance(first_spec, AttentionSpec):
                target_num_blocks = attention_block_table_width(
                    block_table_obj,
                    self.kv_cache_spec,
                    self.vllm_config,
                    runner.most_model_len,
                )
            else:
                target_num_blocks = cdiv(runner.most_model_len, self.target_block_size)
            if self.is_mamba_group and ctx.mamba_ckpt_window > 1:
                # Speculative decoding: the manager appends
                # `num_speculative_blocks` (= window - 1) checkpoint blocks
                # after the request's positional state block, so a mamba row
                # is that much wider than the positional part alone. This
                # mirrors `MambaSpec.max_num_blocks_per_req`, which the
                # use_max_model_len branch above already gets for free.
                # Without it the row stops short of the checkpoint group and
                # `in_row` below silently redirects checkpoints to the null
                # block, costing rollback accuracy with no error.
                target_num_blocks = min(
                    target_num_blocks + ctx.mamba_ckpt_window - 1,
                    block_table_obj.max_num_blocks_per_req,
                )
        return block_table_obj, target_num_blocks

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        runner = self.runner
        ctx = runner._attn_metadata_builder_ctx
        target_num_reqs = common_attn_metadata.num_reqs
        block_table_obj, target_num_blocks = self._block_table_geometry(ctx)

        # `position_ids` is only used for the dummy run in dummy runs, where we
        # want to use fixed position IDs instead of copying from the CPU tensor
        # that gets updated every step.
        staged = (
            ctx.staged_block_tables.get(self.kv_cache_group_id)
            if ctx.staged_block_tables is not None
            else None
        )
        if staged is not None:
            # The walk pre-uploaded every group's table in one batched
            # transfer; see `stage_block_table_uploads`.
            block_tables_dev = staged
            input_positions = (
                ctx.position_ids_override
                if ctx.position_ids_override is not None
                else runner.position_ids
            )
        elif ctx.position_ids_override is not None:
            block_tables_dev = torch.zeros(
                (target_num_reqs * target_num_blocks,), dtype=torch.int32
            ).to(runner.device)
            input_positions = ctx.position_ids_override
        else:
            # Per-call buffer: a later chunk or draft walk must not overwrite a
            # table whose upload is still in flight (see `stage_h2d_upload`).
            flat = zeros_h2d_source(runner, target_num_reqs * target_num_blocks)
            block_tables = flat.view(target_num_reqs, target_num_blocks)
            source_block_tables = block_table_obj.get_cpu_tensor()
            block_tables[: ctx.num_reqs, :target_num_blocks] = source_block_tables[
                ctx.start_index : ctx.start_index + ctx.num_reqs, :target_num_blocks
            ]
            # Flatten on CPU before H2D to avoid device-side
            # as_strided/reshape materialization on every decode step.
            block_tables_dev = stage_h2d_upload(runner, flat)
            input_positions = runner.position_ids

        mamba_ckpt_indices = None
        if not self.is_mamba_group:
            mamba_state_indices = None
        elif ctx.mamba_state_indices is not None:
            # Default compact-mamba path: the runner provides a per-request
            # physical slot id from the compact slot pool.
            mamba_state_indices = ctx.mamba_state_indices
        elif runner._unified_kv_layout:
            # The pool keys mamba state by vLLM block ids in every cache
            # mode (it has no compact slot pool). Derive the current physical
            # state
            # slot on device from the zero-padded `block_tables_dev` (padded
            # tail rows resolve to the null block, never a stale id — the
            # GDN op scans the full length every step), avoiding a
            # D2H -> CPU gather -> H2D dependency.
            staged_products = (
                ctx.staged_mamba_products.get(self.kv_cache_group_id)
                if ctx.staged_mamba_products is not None
                else None
            )
            if staged_products is not None:
                # Derived in the single `_staged_walk_products_compiled`
                # program alongside the staged tables.
                mamba_state_indices, mamba_ckpt_indices = staged_products
            else:
                block_tables_2d = block_tables_dev.reshape(
                    target_num_reqs, target_num_blocks
                )
                # Everything but the gathers is shared with the other mamba
                # groups; see `_mamba_row_plan`.
                state_index, ckpt_index, ckpt_in_row = self._mamba_row_plan(
                    ctx, target_num_blocks
                )
                gathered_state_indices = torch.gather(
                    block_tables_2d,
                    dim=1,
                    index=state_index,
                ).squeeze(1)
                mamba_state_indices = torch.where(
                    ctx.seq_lens > 0,
                    gathered_state_indices,
                    torch.zeros_like(gathered_state_indices),
                )
                if ckpt_index is not None:
                    mamba_ckpt_indices = torch.gather(
                        block_tables_2d,
                        dim=1,
                        index=ckpt_index,
                    ) * cast(torch.Tensor, ckpt_in_row)
            if ctx.unified_mamba_state_indices is not None:
                # Spec decode: expose this group's state blocks for the
                # post-sampling read-offset scatter.
                ctx.unified_mamba_state_indices.append(mamba_state_indices)
        else:
            mamba_state_indices = None

        if self.is_mamba_group:
            mamba_slot_read_offsets = ctx.mamba_slot_read_offsets
            mamba_request_distribution = ctx.mamba_request_distribution
        else:
            mamba_slot_read_offsets = None
            mamba_request_distribution = None

        return AttentionMetadata(
            input_positions=input_positions,
            block_tables=block_tables_dev,
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            request_distribution=ctx.request_distribution,
            mamba_state_indices=mamba_state_indices,
            mamba_slot_read_offsets=mamba_slot_read_offsets,
            mamba_ckpt_indices=mamba_ckpt_indices,
            mamba_request_distribution=mamba_request_distribution,
            sequence_layout_kind=ctx.sequence_layout_descriptor.kind.value,
            sequence_layout_protocol=(ctx.sequence_layout_descriptor.protocol),
            sequence_layout_version=ctx.sequence_layout_descriptor.version,
        )


def stage_block_table_uploads(
    runner: Any,
    ctx: AttentionMetadataBuilderContext,
    num_reqs_padded: int,
    gids: set[int] | None = None,
) -> None:
    """One batched H2D transfer for every block table a walk will build.

    Packs all participating groups' rows into one CPU buffer owned by this
    walk, transfers once, and hands each group's build() a flat view of its
    region via `ctx.staged_block_tables` (instead of one small per-group H2D
    per build). `gids` limits staging to a subset of groups; None stages every
    group. Dummy runs stage the same layout zero-filled so warmup dispatches
    the program sequence serving will. Views die with the per-chunk context.
    """
    if not runner.attn_groups:
        # Pre-initialization dummy runs build metadata before the KV cache
        # groups exist; each build() synthesizes its own table there.
        return

    # Walk in the same order the builds will, deduping shared group ids.
    entries: list[tuple[int, Any, int]] = []
    entry_builders: list[Any] = []
    seen: set[int] = set()
    for group_list in runner.attn_groups:
        for group in group_list:
            builder = group.metadata_builders[0]
            gid = builder.kv_cache_group_id
            if gid in seen or (gids is not None and gid not in gids):
                continue
            seen.add(gid)
            block_table_obj, target_num_blocks = builder._block_table_geometry(ctx)
            entries.append((gid, block_table_obj, target_num_blocks))
            entry_builders.append(builder)
    if not entries:
        return

    walk_gids = tuple(e[0] for e in entries)
    staged_dev = _fast_reuse_lookup(runner, ctx, entries, num_reqs_padded)
    fast_key = None
    if isinstance(staged_dev, tuple):
        fast_key, staged_dev = staged_dev[1], None
    if staged_dev is None:
        total = sum(num_reqs_padded * tnb for _, _, tnb in entries)
        # Per-walk buffer: TorchTPU reads the CPU source until the async H2D
        # drains, so a later chunk or draft walk must not refill a shared scratch
        # (see `stage_h2d_upload`). Track dirty (rows, cols) per recycled buffer
        # to skip multi-MiB full-buffer zero_() and copy only active block cols.
        flat, prev_dirty = _acquire_h2d_source(runner, total)
        geom_sig = tuple((num_reqs_padded, tnb) for _, _, tnb in entries)
        if prev_dirty == ():
            prev_bounds = [(0, 0)] * len(entries)
        elif (
            isinstance(prev_dirty, tuple)
            and len(prev_dirty) == 2
            and prev_dirty[0] == geom_sig
        ):
            prev_bounds = list(prev_dirty[1])
        else:
            flat.zero_()
            prev_bounds = [(0, 0)] * len(entries)

        new_bounds: list[tuple[int, int]] = []
        active_spans: list[tuple[int, int, int, int, int]] = []
        offset = 0
        for idx, (_, block_table_obj, target_num_blocks) in enumerate(entries):
            rows = flat[offset : offset + num_reqs_padded * target_num_blocks].view(
                num_reqs_padded, target_num_blocks
            )
            prev_r, prev_c = prev_bounds[idx]
            if ctx.position_ids_override is None and ctx.num_reqs > 0:
                active_r = ctx.num_reqs
                source = block_table_obj.get_cpu_tensor()
                nbr = getattr(block_table_obj, "num_blocks_per_row", None)
                if nbr is not None and len(nbr) >= ctx.start_index + active_r:
                    max_nbr = int(
                        nbr[ctx.start_index : ctx.start_index + active_r].max()
                    )
                    if max_nbr > 0:
                        active_c = min(target_num_blocks, max_nbr)
                    elif bool(
                        source[
                            ctx.start_index : ctx.start_index + active_r, 0
                        ].any()
                    ):
                        active_c = target_num_blocks
                    else:
                        active_c = 0
                else:
                    active_c = target_num_blocks
                if active_c > 0:
                    rows[:active_r, :active_c] = source[
                        ctx.start_index : ctx.start_index + active_r, :active_c
                    ]
                if prev_c > active_c:
                    rows[:active_r, active_c:prev_c] = 0
                if prev_r > active_r and prev_c > 0:
                    rows[active_r:prev_r, :prev_c] = 0
            else:
                # Dummy runs (or 0-req batches) keep the zeroed buffer: null blocks.
                active_r = 0
                active_c = 0
                if prev_r > 0 and prev_c > 0:
                    rows[:prev_r, :prev_c] = 0
            new_bounds.append((active_r, active_c))
            active_spans.append(
                (offset, num_reqs_padded, target_num_blocks, active_r, active_c)
            )
            offset += num_reqs_padded * target_num_blocks

        runner._h2d_dirty_bounds[id(flat)] = (geom_sig, tuple(new_bounds))

        staged_dev = _stage_unless_unchanged(
            runner,
            walk_gids,
            flat,
            active_spans=tuple(active_spans),
        )
        if fast_key is not None:
            runner._staged_block_tables_fast[walk_gids] = (fast_key, staged_dev)

    # One compiled program splits the staged tensor into per-group tables
    # and derives every unified-pool mamba group's state/checkpoint indices
    # (replaces one micro-program per group per step).
    table_geom: list[tuple[int, int, int]] = []
    offset = 0
    for _, _, target_num_blocks in entries:
        table_geom.append((offset, num_reqs_padded, target_num_blocks))
        offset += num_reqs_padded * target_num_blocks

    # Mirror of build()'s branch order: the compact path
    # (ctx.mamba_state_indices) wins, otherwise the unified layout derives
    # per-group indices — which is what this precompute batches.
    unified_mamba = ctx.mamba_state_indices is None and runner._unified_kv_layout
    mamba_geom: list[tuple[int, int, int]] = []
    mamba_entry_indices: list[int] = []
    if unified_mamba:
        for i, builder in enumerate(entry_builders):
            if builder.is_mamba_group:
                mamba_geom.append((i, table_geom[i][2], builder.target_block_size))
                mamba_entry_indices.append(i)

    if len(entries) == 1 and not mamba_geom:
        # Exactly one group with no mamba derivation: the flat upload is
        # already the complete table view; avoid launching an unnecessary
        # device clone program.
        gid, _, target_num_blocks = entries[0]
        length = num_reqs_padded * target_num_blocks
        ctx.staged_block_tables = {gid: staged_dev[:length]}
        return

    if staged_dev.device.type == "tpu":
        products = _staged_walk_products_compiled(
            staged_dev,
            ctx.seq_lens,
            tuple(table_geom),
            tuple(mamba_geom),
            ctx.mamba_ckpt_window,
        )
    else:
        products = _staged_walk_products(
            staged_dev,
            ctx.seq_lens,
            tuple(table_geom),
            tuple(mamba_geom),
            ctx.mamba_ckpt_window,
        )

    n_tables = len(entries)
    n_mamba = len(mamba_geom)
    ctx.staged_block_tables = {
        gid: products[i] for i, (gid, _, _) in enumerate(entries)
    }
    if n_mamba:
        states = products[n_tables : n_tables + n_mamba]
        has_ckpt = ctx.mamba_ckpt_window > 1
        ckpts = products[n_tables + n_mamba :] if has_ckpt else (None,) * n_mamba
        ctx.staged_mamba_products = {
            entries[ei][0]: (states[j], ckpts[j] if has_ckpt else None)
            for j, ei in enumerate(mamba_entry_indices)
        }
