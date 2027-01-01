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
import weakref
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
    MambaSpec,
)

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.core.kv_cache_compat import (
    KVCacheGroupEntry,
    get_mamba_num_prefill_checkpoint_blocks,
    get_mamba_num_speculative_blocks,
    group_max_num_blocks_per_req,
    group_representative_entry,
    is_uniform_type_spec,
)
from vllm_torchtpu.layers.core.block_table_delta import BlockTableDeltaStager
from vllm_torchtpu.layers.core.pcp_metadata import PcpMetadata


def attention_block_table_width(
    block_table: Any,
    group: KVCacheGroupEntry,
    vllm_config: Any,
    model_len: int | None = None,
) -> int:
    """Match allocated, rank-local kernel page ordinals, including block splits."""
    if model_len is None:
        return block_table.max_num_blocks_per_req
    pages = group_max_num_blocks_per_req(group, vllm_config, model_len)
    return min(
        pages * getattr(block_table, "blocks_per_kv_block", 1),
        block_table.max_num_blocks_per_req,
    )


@dataclass(frozen=True)
class HostScheduleSnapshot:
    """Immutable host-side scheduling tuples for host-side planning.

    Carried on `AttentionMetadata.host_schedule` and excluded from JAX pytree
    leaves via `drop_fields`. Intended strictly for host code running outside
    Dynamo/XLA-compiled forwards (reading per-step tuples inside compiled code
    would specialize on batch values and trigger recompilation) and before any
    JAX pytree flatten/unflatten boundary.
    """

    # Cumulative query token offsets in the flattened batch; length
    # `target_num_reqs + 1`, with padding slots repeating the last end offset.
    query_start_loc: tuple[int, ...]
    # Total sequence lengths after this step (`num_computed + scheduled`);
    # length `target_num_reqs`, zero-padded for inactive slots. Under
    # `async_scheduling` with speculative decoding, holds the optimistic host
    # `seq_lens_np` prior to device-side rejected-token subtraction.
    seq_lens: tuple[int, ...]
    # Original prompt lengths (excluding generated tokens); length
    # `target_num_reqs`, zero-padded for inactive slots.
    prompt_lens: tuple[int, ...]
    # 0-based token positions where SWA bounded replay starts (0 when inactive);
    # length `target_num_reqs`, zero-padded for inactive slots.
    replay_starts: tuple[int, ...]

    @classmethod
    def zeros(cls, num_reqs: int) -> HostScheduleSnapshot:
        """Return an all-zero snapshot representing 0 active requests."""
        zeros = (0,) * num_reqs
        return cls(
            query_start_loc=(0,) * (num_reqs + 1),
            seq_lens=zeros,
            prompt_lens=zeros,
            replay_starts=zeros,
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
        "mamba_prefill_ckpt_offsets",
        "mamba_prefill_ckpt_indices",
        "pcp_metadata",
    ],
    meta_fields=[
        "use_pcp_streaming",
    ],
    drop_fields=["query_start_loc_cpu", "seq_lens_cpu", "host_schedule"],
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
    # (max_num_seqs,) int32: per-request internal prefill checkpoint offset in
    # logical query tokens (0 if none). None when prefill checkpoints are off.
    mamba_prefill_ckpt_offsets: jax.Array | torch.Tensor | None = None
    # (max_num_seqs,) int32: this mamba group's block for the internal prefill
    # checkpoint (-1 if none). Present iff the group declares prefill
    # checkpoint blocks and mamba_prefill_ckpt_offsets is set.
    mamba_prefill_ckpt_indices: jax.Array | torch.Tensor | None = None
    # PCP manager only (see `runner/pcp/manager.py`); None elsewhere.
    pcp_metadata: PcpMetadata | None = None
    use_pcp_streaming: bool = False

    query_start_loc_cpu: Any = field(init=False)
    seq_lens_cpu: Any = field(init=False)
    # Host-side scheduling snapshot on non-PCP steps and idle
    # dp_lockstep non-PCP dummy runs (all-zero) for HostScheduleModel;
    # init=False so dataclasses.replace() (e.g. Eagle3 draft loops) resets it
    # to None instead of copying a stale target snapshot, and drop_fields
    # excludes it across JAX pytree flatten/unflatten.
    host_schedule: HostScheduleSnapshot | None = field(default=None, init=False)


@dataclass
class AttentionMetadataBuilderContext:
    """Per-call inputs the TPU metadata builder reads from the runner.

    Stashed on TPUModelRunner before invoking _build_attention_metadata so
    builder.build() can pick them up. Only fields TPU populates differently from
    the parent runner (seq_lens / query_start_loc) live in TPU's own _cpu
    staging tensors, not parent's CpuGpuBuffers) or that have no
    `CommonAttentionMetadata` equivalent (num_reqs, use_max_model_len,
    start_index, request_distribution, position_ids_override, host_schedule)
    live here.
    """

    num_reqs: int
    start_index: int
    use_max_model_len: bool
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    request_distribution: torch.Tensor
    position_ids_override: torch.Tensor | None = None
    host_schedule: HostScheduleSnapshot | None = None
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
    # Two-slot GDN checkpoints (window 2): four-column checkpoint rows, and
    # each request's boundary position in `mamba_window_boundary`
    # (docs/developers_guide/model_directories.md, "Two-slot GDN checkpoints").
    mamba_two_slot_ckpts: bool = False
    mamba_window_boundary: torch.Tensor | None = None
    mamba_request_distribution: torch.Tensor | None = None
    # Device int32 (target_num_reqs,); populated on main-model steps and dummy
    # runs when GDN layers declare prefill checkpoint blocks.
    mamba_prefill_ckpt_offsets: torch.Tensor | None = None
    # Unified pool + spec decode only: the runner seeds this with an empty
    # list and each mamba group's builder appends the per-request state
    # block ids it derived from its block table, so the post-sampling
    # read-offset scatter can address every group's state block (groups
    # allocate distinct blocks, unlike the compact pool's shared slots).
    unified_mamba_state_indices: list[torch.Tensor] | None = None
    use_pcp_streaming: bool = False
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
    # (state_indices, ckpt_indices | None, prefill_ckpt_indices | None) from
    # the single `_staged_walk_products_compiled` program; None -> per-group
    # fallback.
    staged_mamba_products: dict | None = None


def _gather_prefill_ckpt_ids(
    table: torch.Tensor,
    state_cols: torch.Tensor,
    offsets: torch.Tensor,
    num_speculative_blocks: int,
) -> torch.Tensor:
    """Gathers each row's prefill checkpoint block ID, or -1 if unreserved.

    When reserved, the checkpoint block sits at column state_col - 1 (where
    state_col = (seq_len - 1) // B). A row is masked to -1 when:
    - offsets == 0 (which also masks padded rows with stale seq_lens) or
      state_col == 0.
    - The column holds the null block (0), meaning MambaManager did not
      reserve a checkpoint on this step (e.g. non-final chunks under
      prefix_cache_retention_interval=0 in vLLM #59175).
    - The block ID at state_col - 1 also appears in
      [state_col, state_col + num_speculative_blocks]. Because the worker's
      block table is append-only, a speculative block that MambaManager
      relocated from state_col - 1 into the new state/speculative tail still
      lingers at its old column in the worker table.
    """
    num_cols = table.shape[1]
    cols = state_cols - 1
    has_ckpt = (offsets > 0) & (cols >= 0)
    safe = torch.where(has_ckpt, cols, torch.zeros_like(cols))
    ids = torch.gather(table, 1, safe.unsqueeze(1)).squeeze(1)
    tail_cols = state_cols.unsqueeze(1) + torch.arange(
        num_speculative_blocks + 1, device=table.device, dtype=state_cols.dtype
    ).unsqueeze(0)
    in_row = tail_cols < num_cols
    tail = torch.gather(table, 1, torch.where(in_row, tail_cols, num_cols - 1))
    moved = ((tail == ids.unsqueeze(1)) & in_row).any(dim=1)
    reserved = has_ckpt & (ids != 0) & ~moved
    return torch.where(reserved, ids, torch.full_like(ids, -1))


def _two_slot_boundary_plan(
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_offsets: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group-independent boundary columns of the two-slot checkpoint rows: the
    column of the block the window's boundary completes, whether it is written
    (a boundary strictly inside), and the position it needs (-1 if none)."""
    n = seq_lens.shape[0]
    query_lens = query_start_loc[1 : n + 1] - query_start_loc[:n]
    start = seq_lens - query_lens
    boundary = (start // block_size + 1) * block_size
    reached = (seq_lens > 0) & (query_lens > 0) & (boundary <= seq_lens)
    pos = torch.where(reached, boundary - 1 - start, torch.full_like(start, -1))
    inside = reached & (boundary < seq_lens) & (state_offsets >= 1)
    col = torch.minimum(start.to(state_offsets.dtype) // block_size, state_offsets - 1)
    return col.clamp(min=0), inside, pos


def _two_slot_ckpt_rows(
    tbl: torch.Tensor, pair: torch.Tensor, boundary_plan: tuple
) -> torch.Tensor:
    """Two-slot checkpoint rows of one mamba group: the pair's blocks, the
    block a boundary inside the window completes (0 if none) and the
    window position whose state it needs (-1 if none)."""
    col, inside, pos = boundary_plan
    block = torch.gather(tbl, 1, col.unsqueeze(1)) * inside.unsqueeze(1)
    return torch.cat([pair, block, pos.to(pair.dtype).unsqueeze(1)], dim=1)


def _staged_walk_products(
    staged_dev: torch.Tensor,
    seq_lens: torch.Tensor,
    table_geom: tuple,
    mamba_geom: tuple,
    ckpt_window: int,
    prefill_ckpt_offsets: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    two_slot: bool = False,
) -> tuple:
    """Splits the staged flat block-table buffer into per-group tables and
    derives unified-pool mamba state and checkpoint indices."""
    outs = []
    for off, n, t in table_geom:
        outs.append(staged_dev[off : off + n * t].clone())
    states = []
    ckpts = []
    window_boundary = []
    prefill_ckpts = []
    if mamba_geom:
        active = seq_lens > 0
        for ti, t, bs, prefill_ckpt_spec_blocks in mamba_geom:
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
                ckpt = torch.gather(tbl, 1, safe) * in_row
                if two_slot:
                    assert query_start_loc is not None
                    plan = _two_slot_boundary_plan(
                        seq_lens, query_start_loc, state_offsets, bs
                    )
                    ckpt = _two_slot_ckpt_rows(tbl, ckpt, plan)
                    if not window_boundary:
                        window_boundary.append(plan[2])
                ckpts.append(ckpt)
            if (
                prefill_ckpt_offsets is not None
                and prefill_ckpt_spec_blocks is not None
            ):
                prefill_ckpts.append(
                    _gather_prefill_ckpt_ids(
                        tbl,
                        state_offsets,
                        prefill_ckpt_offsets,
                        prefill_ckpt_spec_blocks,
                    )
                )
    return (
        tuple(outs)
        + tuple(states)
        + tuple(ckpts)
        + tuple(window_boundary)
        + tuple(prefill_ckpts)
    )


@tpu_compile
def _staged_walk_products_compiled(
    staged_dev: torch.Tensor,
    seq_lens: torch.Tensor,
    table_geom: tuple,
    mamba_geom: tuple,
    ckpt_window: int,
    prefill_ckpt_offsets: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    two_slot: bool = False,
) -> tuple:
    """Fused device program for per-group block-table splits and unified-pool
    mamba state/checkpoint gathers.

    - table_geom: ((offset, num_reqs, num_blocks), ...) in walk order.
    - mamba_geom: ((table_geom_index, num_blocks, block_size,
      prefill_ckpt_spec_blocks), ...), where prefill_ckpt_spec_blocks is the
      group's speculative block count when it declares prefill checkpoints and
      None otherwise. Both geoms are static per padding bucket.
    - Returns: tables + states + (ckpts if ckpt_window > 1) + (with
      two_slot, the requests' window boundary positions) + (prefill_ckpts
      for declaring groups if prefill_ckpt_offsets is given).

    Issued for every staged walk, dummy runs included, so warmup and lockstep
    ranks dispatch the same program sequence.
    """
    return _staged_walk_products(
        staged_dev,
        seq_lens,
        table_geom,
        mamba_geom,
        ckpt_window,
        prefill_ckpt_offsets,
        query_start_loc,
        two_slot,
    )


# Default cap on the number of recycled H2D host buffers registered on a runner.
# Each metadata walk calls `zeros_h2d_source` at most twice (once for the
# batched block table in `stage_block_table_uploads` / `build()`, and once for
# compact Mamba slot indices in `_build_mamba_state_indices`). With MTP /
# speculative decoding (`num_speculative_tokens` up to ~5), one decode step runs
# 1 target walk + up to (K + 1) draft walks (+ 1 optional DP dummy walk) ~= 8
# walks (16 buffers). When `SamplingParams.logprob_token_ids` is active,
# `token_id_logprobs.stage_chunk_inputs` registers 2-3 more buffers per chunk
# (`target_ids`, `valid_mask`, and optional `use_custom`), up to ~19 buffers
# per step. Because draft walks run after the step's input-staging fence is
# recorded, two consecutive decode steps can hold buffers in flight or in the
# free list at once (~38 buffers); 64 still provides comfortable headroom.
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
    recycle = id(host) in runner._registered_h2d_sources
    if recycle:
        key = (host.numel(), host.dtype)

        def release_cb() -> None:
            free = runner._free_h2d_sources.pop(key, None)
            if free is None:
                free = []
            free.append(host)
            runner._free_h2d_sources[key] = free
    else:
        release_cb = _noop_release
    runner._unfenced_h2d_sources.append((host, release_cb))
    return host.to(runner.device, non_blocking=True)


def retain_h2d_source(runner: Any, host: torch.Tensor) -> None:
    """Keep `host` alive until the runner's next input-staging fence has been
    synchronized, for a host tensor that code outside the runner may upload
    with `non_blocking=True` (see `stage_h2d_upload`)."""
    runner._unfenced_h2d_sources.append((host, _noop_release))


# Host tensors that their owner keeps alive and never rewrites, keyed by `id()`.
_persistent_h2d_sources: weakref.WeakValueDictionary[int, torch.Tensor] = (
    weakref.WeakValueDictionary()
)


def persistent_h2d_source(host: torch.Tensor) -> torch.Tensor:
    """Returns `host`, registered as a tensor its owner keeps alive and never
    rewrites, so code that did not create it may upload it with
    `non_blocking=True` (see `is_persistent_h2d_source`)."""
    _persistent_h2d_sources[id(host)] = host
    return host


def is_persistent_h2d_source(host: torch.Tensor) -> bool:
    """Whether `host` was registered by `persistent_h2d_source`."""
    return _persistent_h2d_sources.get(id(host)) is host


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
    free = runner._free_h2d_sources.get((numel, dtype))
    if free:
        buf = free.pop().zero_()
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
                break
    if len(runner._registered_h2d_sources) < max_buffers:
        runner._registered_h2d_sources.add(id(buf))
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
        # Store num_speculative_blocks for groups declaring prefill checkpoints
        # (None otherwise) so _gather_prefill_ckpt_ids knows how many trailing
        # speculative columns to scan for relocated blocks.
        kv_group = runner.kv_cache_config.kv_cache_groups[kv_cache_group_id]
        kv_entry = group_representative_entry(kv_group)
        self.prefill_ckpt_spec_blocks: int | None = (
            get_mamba_num_speculative_blocks(kv_entry)
            if self.is_mamba_group
            and get_mamba_num_prefill_checkpoint_blocks(kv_entry) > 0
            else None
        )
        self.has_prefill_ckpt_blocks = self.prefill_ckpt_spec_blocks is not None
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
        self, use_max_model_len: bool, mamba_ckpt_window: int
    ) -> tuple[Any, int]:
        """The (block_table_obj, target_num_blocks) this group's build() uses.

        Shared with `block_table_walk_plan`, which must pack each group's
        rows with exactly the width the group's build() will slice back out.
        """
        runner = self.runner
        block_table_obj = runner.input_batch.block_table[self.kv_cache_group_id]
        if use_max_model_len:
            target_num_blocks = block_table_obj.max_num_blocks_per_req
        else:
            assert runner.most_model_len is not None
            spec = self.kv_cache_spec
            first_spec = spec.first_spec if is_uniform_type_spec(spec) else spec
            if isinstance(first_spec, AttentionSpec):
                kv_group = runner.kv_cache_config.kv_cache_groups[
                    self.kv_cache_group_id
                ]
                target_num_blocks = attention_block_table_width(
                    block_table_obj,
                    kv_group,
                    self.vllm_config,
                    runner.most_model_len,
                )
            else:
                target_num_blocks = cdiv(runner.most_model_len, self.target_block_size)
            if self.is_mamba_group and mamba_ckpt_window > 1:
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
                    target_num_blocks + mamba_ckpt_window - 1,
                    block_table_obj.max_num_blocks_per_req,
                )
        return block_table_obj, target_num_blocks

    def _active_block_table_columns(
        self, ctx: AttentionMetadataBuilderContext, target_num_blocks: int
    ) -> int:
        """Columns of this walk's rows that the CPU staging copies.

        The power-of-2 bucket covering the active requests' largest block
        index; the device tensor keeps its static `target_num_blocks` width.
        Every column with incremental block-table uploads off.
        """
        if not model_features.current().incremental_block_table_upload:
            return target_num_blocks
        seq_lens_cpu = (
            ctx.host_schedule.seq_lens if ctx.host_schedule is not None else None
        )
        if (
            seq_lens_cpu is None
            and ctx.seq_lens is not None
            and ctx.seq_lens.device.type == "cpu"
        ):
            seq_lens_cpu = ctx.seq_lens
        if seq_lens_cpu is None or ctx.num_reqs <= 0 or target_num_blocks <= 16:
            return target_num_blocks
        max_seq_len = int(max(seq_lens_cpu[: ctx.num_reqs]))
        if max_seq_len <= 0:
            return min(16, target_num_blocks)
        needed_blocks = cdiv(max_seq_len, self.target_block_size)
        if self.is_mamba_group and ctx.mamba_ckpt_window > 1:
            needed_blocks += ctx.mamba_ckpt_window - 1
        bucket_cols = 1 << max(4, (needed_blocks - 1).bit_length())
        return min(target_num_blocks, bucket_cols)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        runner = self.runner
        ctx = runner._attn_metadata_builder_ctx
        target_num_reqs = common_attn_metadata.num_reqs
        block_table_obj, target_num_blocks = self._block_table_geometry(
            ctx.use_max_model_len, ctx.mamba_ckpt_window
        )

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
            block_tables_dev = stage_h2d_upload(
                runner, zeros_h2d_source(runner, target_num_reqs * target_num_blocks)
            )
            input_positions = ctx.position_ids_override
        else:
            # Per-call buffer: a later chunk or draft walk must not overwrite a
            # table whose upload is still in flight (see `stage_h2d_upload`).
            flat = zeros_h2d_source(runner, target_num_reqs * target_num_blocks)
            block_tables = flat.view(target_num_reqs, target_num_blocks)
            # Head-tail PCP layers read block tables inside pcp_metadata.
            # TODO: Evaluate if we want to derive split/replicated block
            # tables for pcpmanager from md.blocktable
            if runner.pcp_manager is None or not runner.pcp_manager.uses_pcp_metadata:
                active_cols = self._active_block_table_columns(ctx, target_num_blocks)
                source_block_tables = block_table_obj.get_cpu_tensor()
                block_tables[: ctx.num_reqs, :active_cols] = source_block_tables[
                    ctx.start_index : ctx.start_index + ctx.num_reqs, :active_cols
                ]
            # Flatten on CPU before H2D to avoid device-side
            # as_strided/reshape materialization on every decode step.
            block_tables_dev = stage_h2d_upload(runner, flat)
            input_positions = runner.position_ids

        mamba_ckpt_indices = None
        mamba_prefill_ckpt_indices = None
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
                (
                    mamba_state_indices,
                    mamba_ckpt_indices,
                    mamba_prefill_ckpt_indices,
                ) = staged_products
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
                if ctx.mamba_two_slot_ckpts and mamba_ckpt_indices is not None:
                    boundary_plan = _two_slot_boundary_plan(
                        ctx.seq_lens,
                        ctx.query_start_loc,
                        state_index.squeeze(1),
                        self.target_block_size,
                    )
                    mamba_ckpt_indices = _two_slot_ckpt_rows(
                        block_tables_2d, mamba_ckpt_indices, boundary_plan
                    )
                    ctx.mamba_window_boundary = boundary_plan[2]
                if (
                    ctx.mamba_prefill_ckpt_offsets is not None
                    and self.prefill_ckpt_spec_blocks is not None
                ):
                    mamba_prefill_ckpt_indices = _gather_prefill_ckpt_ids(
                        block_tables_2d,
                        state_index.squeeze(1),
                        ctx.mamba_prefill_ckpt_offsets,
                        self.prefill_ckpt_spec_blocks,
                    )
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
        mamba_prefill_ckpt_offsets = (
            ctx.mamba_prefill_ckpt_offsets if self.has_prefill_ckpt_blocks else None
        )
        if mamba_prefill_ckpt_offsets is not None:
            assert mamba_prefill_ckpt_indices is not None, (
                "Prefill checkpoints need the unified KV pool."
            )

        pcp_metadata = (
            None
            if runner.pcp_manager is None
            else runner.pcp_manager.build_metadata(
                runner=runner,
                block_table_obj=block_table_obj,
                target_num_reqs=target_num_reqs,
                target_num_blocks=target_num_blocks,
            )
        )

        metadata = AttentionMetadata(
            input_positions=input_positions,
            block_tables=block_tables_dev,
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            request_distribution=ctx.request_distribution,
            mamba_state_indices=mamba_state_indices,
            mamba_slot_read_offsets=mamba_slot_read_offsets,
            mamba_ckpt_indices=mamba_ckpt_indices,
            mamba_request_distribution=mamba_request_distribution,
            pcp_metadata=pcp_metadata,
            mamba_prefill_ckpt_offsets=mamba_prefill_ckpt_offsets,
            mamba_prefill_ckpt_indices=mamba_prefill_ckpt_indices,
            use_pcp_streaming=ctx.use_pcp_streaming,
        )
        metadata.host_schedule = ctx.host_schedule
        return metadata


@dataclass(frozen=True)
class BlockTableWalkPlan:
    """The staged layout of one block-table walk, in build order.

    - entries: (kv_cache_group_id, block_table_obj, target_num_blocks) per
      staged group, shared group ids deduplicated.

    See `_staged_walk_products_compiled` for `table_geom` and `mamba_geom`.
    """

    entries: tuple[tuple[int, Any, int], ...]
    table_geom: tuple[tuple[int, int, int], ...]
    mamba_geom: tuple[tuple[int, int, int, int | None], ...]
    total: int

    @property
    def gids(self) -> tuple[int, ...]:
        return tuple(gid for gid, _, _ in self.entries)

    @property
    def single_table(self) -> bool:
        """One group and no mamba derivation: the flat upload is the table."""
        return len(self.entries) == 1 and not self.mamba_geom


def block_table_walk_plan(
    runner: Any,
    use_max_model_len: bool,
    mamba_ckpt_window: int,
    num_reqs_padded: int,
    gids: set[int] | None = None,
    *,
    compact_slot_ids: bool,
) -> BlockTableWalkPlan | None:
    """The layout `stage_block_table_uploads` stages for a walk.

    `gids` limits the walk to a subset of groups; None walks every group.
    `compact_slot_ids` says whether the builders get compact mamba slot ids,
    which win in build(); without them, the unified layout derives each
    mamba group's indices from its staged table. Returns None when no group
    participates.
    """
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
            block_table_obj, target_num_blocks = builder._block_table_geometry(
                use_max_model_len, mamba_ckpt_window
            )
            entries.append((gid, block_table_obj, target_num_blocks))
            entry_builders.append(builder)
    if not entries:
        return None

    table_geom: list[tuple[int, int, int]] = []
    offset = 0
    for _, _, target_num_blocks in entries:
        table_geom.append((offset, num_reqs_padded, target_num_blocks))
        offset += num_reqs_padded * target_num_blocks

    mamba_geom: list[tuple[int, int, int, int | None]] = []
    # Mirror of build()'s branch order: compact slot ids win, otherwise the
    # unified layout derives per-group indices, which the walk program
    # batches.
    if runner._unified_kv_layout and not compact_slot_ids:
        for i, builder in enumerate(entry_builders):
            if builder.is_mamba_group:
                mamba_geom.append(
                    (
                        i,
                        table_geom[i][2],
                        builder.target_block_size,
                        builder.prefill_ckpt_spec_blocks,
                    )
                )
    return BlockTableWalkPlan(
        entries=tuple(entries),
        table_geom=tuple(table_geom),
        mamba_geom=tuple(mamba_geom),
        total=offset,
    )


def split_staged_walk_products(
    gids: tuple[int, ...],
    mamba_geom: tuple[tuple[int, int, int, int | None], ...],
    mamba_ckpt_window: int,
    with_prefill_ckpts: bool,
    products: tuple,
    two_slot: bool = False,
) -> tuple[dict[int, torch.Tensor], dict[int, tuple] | None, torch.Tensor | None]:
    """Maps the outputs of `_staged_walk_products` back to group ids.

    Returns ({gid: table}, {gid: (state, ckpt | None, prefill_ckpt | None)},
    window_boundary), the second None without mamba entries and the third
    None unless `two_slot` and `mamba_ckpt_window > 1`, the only case in
    which `_staged_walk_products` emits a window boundary.
    `with_prefill_ckpts` and `two_slot` say whether the products were
    computed with prefill checkpoint offsets and with two-slot checkpoint
    rows.
    """
    n_tables = len(gids)
    n_mamba = len(mamba_geom)
    tables = {gid: products[i] for i, gid in enumerate(gids)}
    if not n_mamba:
        return tables, None, None
    states = products[n_tables : n_tables + n_mamba]
    rest = products[n_tables + n_mamba :]
    window_boundary = None
    if mamba_ckpt_window > 1:
        ckpts = rest[:n_mamba]
        rest = rest[n_mamba:]
        if two_slot:
            window_boundary = rest[0]
            rest = rest[1:]
    else:
        ckpts = (None,) * n_mamba
    # Prefill checkpoint ids follow, one per group that declares them.
    prefill_ckpts = iter(rest)
    mamba_products: dict[int, tuple] = {}
    for j, (entry_index, _, _, prefill_ckpt_spec_blocks) in enumerate(mamba_geom):
        prefill_ckpt = (
            next(prefill_ckpts)
            if with_prefill_ckpts and prefill_ckpt_spec_blocks is not None
            else None
        )
        mamba_products[gids[entry_index]] = (states[j], ckpts[j], prefill_ckpt)
    return tables, mamba_products, window_boundary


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

    plan = block_table_walk_plan(
        runner,
        ctx.use_max_model_len,
        ctx.mamba_ckpt_window,
        num_reqs_padded,
        gids,
        compact_slot_ids=ctx.mamba_state_indices is not None,
    )
    if plan is None:
        return

    staged_dev = _stage_packed_tables(runner, ctx, plan, num_reqs_padded)

    if plan.single_table:
        # Exactly one group with no mamba derivation: the flat upload is
        # already the complete table view; avoid launching an unnecessary
        # device clone program.
        gid, _, target_num_blocks = plan.entries[0]
        length = plan.table_geom[0][1] * target_num_blocks
        ctx.staged_block_tables = {gid: staged_dev[:length]}
        return

    # One compiled program splits the staged tensor into per-group tables
    # and derives every unified-pool mamba group's state/checkpoint indices
    # (replaces one micro-program per group per step).
    two_slot = ctx.mamba_two_slot_ckpts and ctx.mamba_ckpt_window > 1
    walk = (
        _staged_walk_products_compiled
        if staged_dev.device.type == "tpu"
        else _staged_walk_products
    )
    products = walk(
        staged_dev,
        ctx.seq_lens,
        plan.table_geom,
        plan.mamba_geom,
        ctx.mamba_ckpt_window,
        ctx.mamba_prefill_ckpt_offsets,
        ctx.query_start_loc if two_slot else None,
        two_slot,
    )
    tables, mamba_products, window_boundary = split_staged_walk_products(
        plan.gids,
        plan.mamba_geom,
        ctx.mamba_ckpt_window,
        ctx.mamba_prefill_ckpt_offsets is not None,
        products,
        two_slot,
    )
    ctx.staged_block_tables = tables
    if mamba_products is not None:
        ctx.staged_mamba_products = mamba_products
    if window_boundary is not None:
        ctx.mamba_window_boundary = window_boundary


def _get_stager(runner: Any) -> BlockTableDeltaStager:
    stager = getattr(runner, "_block_table_delta_stager", None)
    if not isinstance(stager, BlockTableDeltaStager):
        stager = BlockTableDeltaStager()
        runner._block_table_delta_stager = stager
    return stager


def _walk_builders(runner: Any, plan: BlockTableWalkPlan) -> list[Any]:
    """Each staged entry's metadata builder, matching `block_table_walk_plan`
    (the first builder of each group id in walk order)."""
    by_gid: dict[int, Any] = {}
    for group_list in runner.attn_groups:
        for group in group_list:
            builder = group.metadata_builders[0]
            by_gid.setdefault(builder.kv_cache_group_id, builder)
    return [by_gid[gid] for gid in plan.gids]


def _stage_packed_tables(
    runner: Any,
    ctx: AttentionMetadataBuilderContext,
    plan: BlockTableWalkPlan,
    num_reqs_padded: int,
) -> torch.Tensor:
    """The device copy of every entry's rows, packed in walk order.

    With the shared feature `incremental_block_table_upload`, walks that run
    the products program (whose outputs are fresh buffers, so the kept copy is
    never handed to a consumer that could donate it) keep the packed buffer on
    device and upload only changed entries (`block_table_delta.py`).
    """
    entries = list(plan.entries)
    incremental = model_features.current().incremental_block_table_upload
    is_dummy = ctx.position_ids_override is not None
    fill = not is_dummy and (
        runner.pcp_manager is None or not runner.pcp_manager.uses_pcp_metadata
    )
    if incremental and fill:
        builders = _walk_builders(runner, plan)
        active_cols = [
            builder._active_block_table_columns(ctx, tnb)
            for builder, (_, _, tnb) in zip(builders, entries, strict=True)
        ]
    else:
        active_cols = [tnb for _, _, tnb in entries]
    stager = None
    key = None
    if not plan.single_table and incremental and (is_dummy or fill):
        stager = _get_stager(runner)
        if not is_dummy:
            key = stager.layout_key(entries, num_reqs_padded, ctx.start_index)
            staged = stager.try_stage(
                key,
                entries,
                active_cols,
                ctx.start_index,
                ctx.num_reqs,
                num_reqs_padded,
            )
            if staged is not None:
                return staged

    # Per-walk buffer: TorchTPU reads the CPU source until the async H2D
    # drains, so a later chunk or draft walk must not refill a shared scratch
    # (see `stage_h2d_upload`).
    flat = zeros_h2d_source(runner, plan.total)
    # Head-tail PCP layers read block tables inside pcp_metadata.
    if fill:
        for (_, block_table_obj, _), (offset, padded_rows, tnb), cols in zip(
            entries, plan.table_geom, active_cols, strict=True
        ):
            rows = flat[offset : offset + padded_rows * tnb].view(padded_rows, tnb)
            source = block_table_obj.get_cpu_tensor()
            rows[: ctx.num_reqs, :cols] = source[
                ctx.start_index : ctx.start_index + ctx.num_reqs, :cols
            ]
    # Dummy runs keep the zeroed buffer: same staged layout, null blocks.

    staged_dev = stage_h2d_upload(runner, flat)
    if stager is not None and is_dummy:
        stager.warm(staged_dev)
    elif stager is not None and key is not None:
        stager.record_full(
            key,
            entries,
            active_cols,
            ctx.start_index,
            ctx.num_reqs,
            num_reqs_padded,
            flat,
            staged_dev,
        )
    return staged_dev
