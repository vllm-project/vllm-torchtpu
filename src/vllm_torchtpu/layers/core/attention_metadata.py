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
import numpy as np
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
from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.layers.core.pcp_metadata import PcpMetadata
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    DEFAULT_SEQUENCE_LAYOUT_PROTOCOL,
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
    is_pcp_streaming_attention_metadata,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import l6_fskip as _l6_fskip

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
        "sequence_layout_kind",
        "sequence_layout_protocol",
        "sequence_layout_version",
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
    sequence_layout_kind: str = SequenceLayoutKind.ALL.value
    sequence_layout_protocol: str = DEFAULT_SEQUENCE_LAYOUT_PROTOCOL
    sequence_layout_version: int = 1
    use_pcp_streaming: bool = False

    query_start_loc_cpu: Any = field(init=False)
    seq_lens_cpu: Any = field(init=False)
    # Host-side scheduling snapshot on SequenceLayoutKind.ALL steps and idle
    # dp_lockstep ALL-layout dummy runs (all-zero) for HostScheduleModel;
    # init=False so dataclasses.replace() (e.g. Eagle3 draft loops) resets it
    # to None instead of copying a stale target snapshot, and drop_fields
    # excludes it across JAX pytree flatten/unflatten.
    host_schedule: HostScheduleSnapshot | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        # Transitional bridge: derive use_pcp_streaming from legacy
        # sequence_layout_* fields until all callers set it directly and the
        # legacy fields are removed.
        if not self.use_pcp_streaming:
            self.use_pcp_streaming = is_pcp_streaming_attention_metadata(self)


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
    sequence_layout_descriptor: SequenceLayoutDescriptor = (
        DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
    )
    # Explicit streaming-PCP flag forwarded to AttentionMetadata; while False,
    # AttentionMetadata.__post_init__ still falls back to
    # sequence_layout_descriptor.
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
    # q38 L6-STEADY (runner/l6_steady.py), set by `_prepare_inputs` only with
    # the steady lever on, for a step's single target chunk: this chunk's host
    # sequence lengths (num_computed + num_scheduled, numpy int64) and the
    # largest async rejected-draft subtraction, which bound the device
    # seq_lens to [hi - K, hi]. None everywhere else (draft and dummy walks).
    steady_seq_lens_hi: Any = None
    steady_max_rejected: int = 0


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


def _staged_walk_products(
    staged_dev: torch.Tensor,
    seq_lens: torch.Tensor,
    table_geom: tuple,
    mamba_geom: tuple,
    ckpt_window: int,
    prefill_ckpt_offsets: torch.Tensor | None = None,
    include_tables: bool = True,
    class_gather: bool = False,
) -> tuple:
    """Splits the staged flat block-table buffer into per-group tables and
    derives unified-pool mamba state and checkpoint indices. Without
    `include_tables` only the mamba indices are returned (the caller still
    holds the tables of an identical earlier upload)."""
    outs = []
    if include_tables:
        for off, n, t in table_geom:
            outs.append(staged_dev[off : off + n * t].clone())
    if mamba_geom and not class_gather:
        # One gather per mamba group (VLLM_TPU_STAGED_WALK_CLASS_GATHER off).
        states_g = []
        ckpts_g = []
        prefill_ckpts_g = []
        active = seq_lens > 0
        for ti, t, bs, prefill_ckpt_spec_blocks in mamba_geom:
            off, n, _ = table_geom[ti]
            tbl = staged_dev[off : off + n * t].view(n, t)
            state_offsets = torch.clamp((seq_lens - 1) // bs, min=0, max=t - 1).to(
                torch.int64
            )
            gathered = torch.gather(tbl, 1, state_offsets.unsqueeze(1)).squeeze(1)
            states_g.append(torch.where(active, gathered, torch.zeros_like(gathered)))
            if ckpt_window > 1:
                ckpt_offsets = state_offsets.unsqueeze(1) + torch.arange(
                    ckpt_window, device=seq_lens.device, dtype=torch.int64
                ).unsqueeze(0)
                in_row = (ckpt_offsets < t) & active.unsqueeze(1)
                safe = torch.where(in_row, ckpt_offsets, torch.zeros_like(ckpt_offsets))
                ckpts_g.append(torch.gather(tbl, 1, safe) * in_row)
            if (
                prefill_ckpt_offsets is not None
                and prefill_ckpt_spec_blocks is not None
            ):
                prefill_ckpts_g.append(
                    _gather_prefill_ckpt_ids(
                        tbl,
                        state_offsets,
                        prefill_ckpt_offsets,
                        prefill_ckpt_spec_blocks,
                    )
                )
        return tuple(outs) + tuple(states_g) + tuple(ckpts_g) + tuple(prefill_ckpts_g)
    states: list = [None] * len(mamba_geom)
    ckpts: list = [None] * len(mamba_geom)
    prefill_ckpts_slots: list = [None] * len(mamba_geom)
    if mamba_geom:
        active = seq_lens > 0
        device = seq_lens.device
        # Groups sharing (num_blocks, block_size) share every row offset, so
        # each such class is one gather over the flat staged buffer instead
        # of one gather per group.
        classes: dict[tuple[int, int], list[int]] = {}
        for j, (_, t, bs, _) in enumerate(mamba_geom):
            classes.setdefault((t, bs), []).append(j)
        for (t, bs), members in classes.items():
            n = table_geom[mamba_geom[members[0]][0]][1]
            # Flat offset of row r of member g: table offset + r * t.
            bases = torch.tensor(
                [table_geom[mamba_geom[j][0]][0] for j in members],
                device=device,
                dtype=torch.int64,
            ).unsqueeze(1) + (
                torch.arange(n, device=device, dtype=torch.int64) * t
            ).unsqueeze(0)
            state_offsets = torch.clamp((seq_lens - 1) // bs, min=0, max=t - 1).to(
                torch.int64
            )
            gathered = staged_dev[bases + state_offsets.unsqueeze(0)]
            gathered = torch.where(
                active.unsqueeze(0), gathered, torch.zeros_like(gathered)
            )
            ck: torch.Tensor | None = None
            if ckpt_window > 1:
                ckpt_offsets = state_offsets.unsqueeze(1) + torch.arange(
                    ckpt_window, device=device, dtype=torch.int64
                ).unsqueeze(0)
                in_row = (ckpt_offsets < t) & active.unsqueeze(1)
                safe = torch.where(in_row, ckpt_offsets, torch.zeros_like(ckpt_offsets))
                ck = staged_dev[bases.unsqueeze(2) + safe.unsqueeze(0)] * in_row
            # Clone each slice: a sliced graph output is a view into the
            # class's [G, ...] buffer, and the model programs compiled for a
            # standalone [n] input reject the larger backing buffer
            # (RuntimeProgramInputMismatch).
            for k, j in enumerate(members):
                states[j] = gathered[k].clone()
                if ck is not None:
                    ckpts[j] = ck[k].clone()
                prefill_ckpt_spec_blocks = mamba_geom[j][3]
                if (
                    prefill_ckpt_offsets is not None
                    and prefill_ckpt_spec_blocks is not None
                ):
                    off = table_geom[mamba_geom[j][0]][0]
                    tbl = staged_dev[off : off + n * t].view(n, t)
                    prefill_ckpts_slots[j] = _gather_prefill_ckpt_ids(
                        tbl,
                        state_offsets,
                        prefill_ckpt_offsets,
                        prefill_ckpt_spec_blocks,
                    )
    if ckpt_window <= 1:
        ckpts = []
    prefill_ckpts = [p for p in prefill_ckpts_slots if p is not None]
    return tuple(outs) + tuple(states) + tuple(ckpts) + tuple(prefill_ckpts)


@helper_compile("staged_walk_products")
def _staged_walk_products_compiled(
    staged_dev: torch.Tensor,
    seq_lens: torch.Tensor,
    table_geom: tuple,
    mamba_geom: tuple,
    ckpt_window: int,
    prefill_ckpt_offsets: torch.Tensor | None = None,
    include_tables: bool = True,
    class_gather: bool = False,
) -> tuple:
    """Fused device program for per-group block-table splits and unified-pool
    mamba state/checkpoint gathers.

    - table_geom: ((offset, num_reqs, num_blocks), ...) in walk order.
    - mamba_geom: ((table_geom_index, num_blocks, block_size,
      prefill_ckpt_spec_blocks), ...), where prefill_ckpt_spec_blocks is the
      group's speculative block count when it declares prefill checkpoints and
      None otherwise. Both geoms are static per padding bucket.
    - Returns: tables + states + (ckpts if ckpt_window > 1) + (prefill_ckpts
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
        include_tables,
        class_gather,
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
    _l6_fskip.S.n += 1
    return host.to(runner.device, non_blocking=True)


def retain_h2d_source(runner: Any, host: torch.Tensor) -> None:
    """Keep `host` alive until the runner's next input-staging fence has been
    synchronized, for a host tensor that code outside the runner may upload
    with `non_blocking=True` (see `stage_h2d_upload`)."""
    runner._unfenced_h2d_sources.append((host, _noop_release))


def _acquire_h2d_source(
    runner: Any,
    numel: int,
    dtype: torch.dtype = torch.int32,
    max_buffers: int = _DEFAULT_MAX_H2D_BUFFERS,
    *,
    zero: bool = True,
) -> torch.Tensor:
    """Return a 1D CPU buffer of `(numel, dtype)`, recycling one released by
    `_wait_input_staging_fence` when available."""
    free = runner._free_h2d_sources.get((numel, dtype))
    if free:
        buf = free.pop()
        if zero:
            buf.zero_()
        if id(buf) in runner._registered_h2d_sources:
            return buf
    else:
        alloc = torch.zeros if zero else torch.empty
        buf = alloc((numel,), dtype=dtype, device="cpu", pin_memory=PIN_MEMORY)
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
    return _acquire_h2d_source(runner, numel, dtype, max_buffers, zero=True)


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
        self.prefill_ckpt_spec_blocks: int | None = (
            kv_cache_spec.num_speculative_blocks
            if self.is_mamba_group and kv_cache_spec.num_prefill_checkpoint_blocks > 0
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
            # Head-tail PCP layers read block tables inside pcp_metadata.
            # TODO: Evaluate if we want to derive split/replicated block
            # tables for pcpmanager from md.blocktable
            if runner.pcp_manager is None or not runner.pcp_manager.uses_pcp_metadata:
                source_block_tables = block_table_obj.get_cpu_tensor()
                block_tables[: ctx.num_reqs, :target_num_blocks] = source_block_tables[
                    ctx.start_index : ctx.start_index + ctx.num_reqs, :target_num_blocks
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
            sequence_layout_kind=ctx.sequence_layout_descriptor.kind.value,
            sequence_layout_protocol=(ctx.sequence_layout_descriptor.protocol),
            sequence_layout_version=ctx.sequence_layout_descriptor.version,
            use_pcp_streaming=ctx.use_pcp_streaming,
        )
        metadata.host_schedule = ctx.host_schedule
        return metadata


# VLLM_TPU_BLOCK_TABLE_STAGE_INC (and its compatibility alias VLLM_TPU_PAM_INCR):
# with either flag on, the BlockTable patch below records, per BlockTable, the
# rows each mutation touched (`_q38_dirty`; `_q38_dirty_all` after clear()), so
# the staged pack can copy just those rows into a fence-tracked pool of pinned
# host buffers without an extra full-buffer copy.
# `_BLOCK_TABLE_VERSION` is bumped by every BlockTable mutation that can change
# a row's contents, so L6-STEADY can tell an unchanged table set in O(1) without
# walking every table.
_BLOCK_TABLE_VERSION = [0]

# Read at import; tests may set the module globals or call sync_stage_inc_flag().
_STAGE_INC = bool(envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC or envs.VLLM_TPU_PAM_INCR)
_STAGE_INC_CHECK = [envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK]
_STAGE_INC_STATS = {"inc": 0, "full": 0, "rows": 0, "logged": False}
_INC_LOG_EVERY = 10000
_INC_MAX_BUFS = 4


def sync_stage_inc_flag() -> bool:
    """Refresh `_STAGE_INC` from environment flags."""
    global _STAGE_INC
    _STAGE_INC = bool(envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC or envs.VLLM_TPU_PAM_INCR)
    return _STAGE_INC


def stage_inc_enabled() -> bool:
    """Whether incremental block-table staging is enabled
    (`VLLM_TPU_BLOCK_TABLE_STAGE_INC` or its alias `VLLM_TPU_PAM_INCR`)."""
    return bool(_STAGE_INC)


def _mark_row(bt: Any, row: int) -> None:
    dirty = bt.__dict__.get("_q38_dirty")
    if dirty is None:
        dirty = bt._q38_dirty = set()
    dirty.add(int(row))


def _mark_two_rows(bt: Any, row_a: int, row_b: int) -> None:
    dirty = bt.__dict__.get("_q38_dirty")
    if dirty is None:
        dirty = bt._q38_dirty = set()
    dirty.add(int(row_a))
    dirty.add(int(row_b))


def _patch_block_table_cls_dirty(block_table_cls: Any) -> None:
    if getattr(block_table_cls, "_q38_dirty_patch", False):
        return

    orig_append = block_table_cls.append_row
    orig_add = block_table_cls.add_row
    orig_clear_row = block_table_cls.clear_row
    orig_move = block_table_cls.move_row
    orig_swap = block_table_cls.swap_row
    orig_clear = block_table_cls.clear

    @functools.wraps(orig_append)
    def append_row(self, block_ids, row_idx):
        if block_ids:
            _BLOCK_TABLE_VERSION[0] += 1
            if _STAGE_INC:
                _mark_row(self, row_idx)
        return orig_append(self, block_ids, row_idx)

    @functools.wraps(orig_add)
    def add_row(self, block_ids, row_idx):
        _BLOCK_TABLE_VERSION[0] += 1
        if _STAGE_INC:
            _mark_row(self, row_idx)
        return orig_add(self, block_ids, row_idx)

    @functools.wraps(orig_clear_row)
    def clear_row(self, row_idx):
        _BLOCK_TABLE_VERSION[0] += 1
        if _STAGE_INC:
            _mark_row(self, row_idx)
        return orig_clear_row(self, row_idx)

    @functools.wraps(orig_move)
    def move_row(self, src, tgt):
        _BLOCK_TABLE_VERSION[0] += 1
        if _STAGE_INC:
            _mark_two_rows(self, src, tgt)
        return orig_move(self, src, tgt)

    @functools.wraps(orig_swap)
    def swap_row(self, src, tgt):
        _BLOCK_TABLE_VERSION[0] += 1
        if _STAGE_INC:
            _mark_two_rows(self, src, tgt)
        return orig_swap(self, src, tgt)

    @functools.wraps(orig_clear)
    def clear(self):
        _BLOCK_TABLE_VERSION[0] += 1
        if _STAGE_INC:
            self._q38_dirty_all = True
        return orig_clear(self)

    block_table_cls.append_row = append_row
    block_table_cls.add_row = add_row
    block_table_cls.clear_row = clear_row
    block_table_cls.move_row = move_row
    block_table_cls.swap_row = swap_row
    block_table_cls.clear = clear
    block_table_cls._q38_dirty_patch = True


def _install_block_table_dirty_tracking() -> None:
    from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
        BlockTable as VendoredBlockTable,
    )

    _patch_block_table_cls_dirty(VendoredBlockTable)


_install_block_table_dirty_tracking()


def _bt_numpy(bt: Any) -> Any:
    if hasattr(bt, "get_numpy_array"):
        return bt.get_numpy_array()
    return bt.get_cpu_tensor().numpy()


def _inc_upload(runner: Any, flat: torch.Tensor) -> torch.Tensor:
    """Upload a packed pinned host buffer asynchronously.

    When the runner tracks staging fences (`_unfenced_h2d_sources`), `flat` is
    handed directly to `stage_h2d_upload` without an extra host copy; the
    caller marks the owning pool buffer `in_flight` until
    `_wait_input_staging_fence` releases it so later walks pick another buffer.
    """
    if hasattr(runner, "_unfenced_h2d_sources"):
        return stage_h2d_upload(runner, flat)
    _l6_fskip.S.n += 1
    return flat.to(runner.device, non_blocking=True)


def _new_inc_buf() -> dict[str, Any]:
    return {
        "t": None,
        "old": None,
        "flat": None,
        "geom": None,
        "n": 0,
        "pending": None,
        "views": (),
        "dev": None,
        "in_flight": False,
    }


def _inc_state(runner: Any) -> dict[str, Any]:
    st = runner.__dict__.get("_bt_inc_pool")
    if st is None:
        st = {"bufs": [], "last": None}
        runner.__dict__["_bt_inc_pool"] = st
    return st


def _drain_dirty_into_bufs(entries: Any, bufs: list[dict[str, Any]]) -> None:
    """Drain per-table dirty marks and propagate them to every warm buffer."""
    for _, bt, _ in entries:
        bt_dict = bt.__dict__
        d = bt_dict.get("_q38_dirty")
        dirty_copy = set(d) if d else None
        if d:
            d.clear()
        dirty_all = bool(bt_dict.pop("_q38_dirty_all", False))
        if not dirty_all and not dirty_copy:
            continue
        bt_id = id(bt)
        for buf in bufs:
            pend = buf["pending"]
            if pend is None or bt_id not in pend:
                continue
            if dirty_all:
                buf["pending"] = None
            elif dirty_copy:
                pend[bt_id] |= dirty_copy


def _upload_inc_buf(
    runner: Any, buf: dict[str, Any], flat: torch.Tensor
) -> torch.Tensor:
    staged_dev = _inc_upload(runner, flat)
    unfenced = runner.__dict__.get("_unfenced_h2d_sources")
    if unfenced and unfenced[-1][0] is flat:
        orig_cb = unfenced[-1][1]
        buf["in_flight"] = True

        def _release_buf() -> None:
            buf["in_flight"] = False
            orig_cb()

        unfenced[-1] = (flat, _release_buf)
    buf["dev"] = staged_dev
    return staged_dev


def _record_inc_stats(copied: int) -> None:
    st = _STAGE_INC_STATS
    st["inc"] += 1
    st["rows"] += copied
    if not st["logged"] or st["inc"] % _INC_LOG_EVERY == 0:
        st["logged"] = True
        logger.info(
            "Block-table staging: incremental: %d incremental packs, "
            "%d full, %d rows copied",
            st["inc"],
            st["full"],
            st["rows"],
        )


def _check_against_full(ctx, entries, num_reqs_padded, flat) -> None:
    """VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK: rebuild the full pack and require
    the incremental buffer to match it byte for byte."""
    ref = torch.zeros_like(flat)
    ref_np = ref.numpy()
    start, n = ctx.start_index, ctx.num_reqs
    offset = 0
    for _, block_table_obj, target_num_blocks in entries:
        rows = ref_np[offset : offset + num_reqs_padded * target_num_blocks].reshape(
            num_reqs_padded, target_num_blocks
        )
        rows[:n] = _bt_numpy(block_table_obj)[start : start + n, :target_num_blocks]
        offset += num_reqs_padded * target_num_blocks
    if not torch.equal(ref, flat):
        bad = int((ref != flat).sum())
        raise RuntimeError(
            f"BT-INC: incremental block-table pack differs from the full pack in "
            f"{bad} entries (a block-table write bypassed BlockTable's methods?); "
            "unset VLLM_TPU_BLOCK_TABLE_STAGE_INC / VLLM_TPU_PAM_INCR"
        )


def _pack_and_upload_inc(
    runner: Any,
    ctx: Any,
    entries: Any,
    num_reqs_padded: int,
    table_geom: list[tuple[int, int, int]] | None = None,
    stage_key: Any = None,
    *,
    upload_reuse: bool | None = None,
) -> torch.Tensor:
    """Row-incremental block-table staging pack using a fence-tracked pool of
    pinned host buffers.

    Combines per-table dirty-row tracking, zero-copy H2D uploads (picking a
    non-in-flight buffer whenever a previous upload is still pending),
    incremental handling of `num_reqs` growth/shrink within the same padded
    bucket, and upload skipping when no visible row changed.
    """
    _install_block_table_dirty_tracking()
    if table_geom is None:
        table_geom = []
        offset = 0
        for _, _, tnb in entries:
            table_geom.append((offset, num_reqs_padded, tnb))
            offset += num_reqs_padded * tnb
    if upload_reuse is None:
        upload_reuse = bool(getattr(envs, "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE", False))

    pcp_manager = getattr(runner, "pcp_manager", None)
    uses_pcp = pcp_manager is not None and bool(
        getattr(pcp_manager, "uses_pcp_metadata", False)
    )
    if ctx.position_ids_override is not None or uses_pcp:
        return _pack_and_upload(
            runner, ctx, entries, num_reqs_padded, table_geom, stage_key
        )

    start, n = ctx.start_index, ctx.num_reqs
    bts = tuple(bt for _, bt, _ in entries)
    srcs = tuple(_bt_numpy(bt) for bt in bts)
    src_ptrs = tuple(s.ctypes.data for s in srcs)
    tnbs = tuple(tnb for _, _, tnb in entries)
    total = num_reqs_padded * sum(tnbs)
    geom = (
        tuple(id(bt) for bt in bts),
        src_ptrs,
        tnbs,
        num_reqs_padded,
        start,
        total,
    )

    st = _inc_state(runner)
    bufs = st["bufs"]
    _drain_dirty_into_bufs(entries, bufs)

    # Fast path: if the most recent buffer already matches this geometry and
    # num_reqs with no visible dirty rows, reuse its device tensor without
    # mutating the host buffer (safe even while in flight).
    last = st["last"]
    if (
        last is not None
        and last["geom"] == geom
        and last["pending"] is not None
        and last["n"] == n
        and last["dev"] is not None
    ):
        lo, hi = start, start + n
        pend = last["pending"]
        if not any(any(lo <= r < hi for r in pend[id(bt)]) for bt in bts):
            for d in pend.values():
                d.clear()
            if _STAGE_INC_CHECK[0] > 0:
                _STAGE_INC_CHECK[0] -= 1
                _check_against_full(ctx, entries, num_reqs_padded, last["flat"])
            staged_dev = last["dev"]
            if upload_reuse and stage_key is not None:
                runner._block_table_stage_prev = (
                    table_geom,
                    None,
                    staged_dev,
                    stage_key,
                )
            _record_inc_stats(0)
            return staged_dev

    # Pick a non-in-flight buffer, preferring a warm one matching this geometry.
    buf = None
    if (
        last is not None
        and not last["in_flight"]
        and last["geom"] == geom
        and last["pending"] is not None
    ):
        buf = last
    else:
        for cand in bufs:
            if (
                not cand["in_flight"]
                and cand["geom"] == geom
                and cand["pending"] is not None
            ):
                buf = cand
                break
    if buf is None:
        for cand in bufs:
            if not cand["in_flight"]:
                buf = cand
                break
    if buf is None:
        if len(bufs) < _INC_MAX_BUFS:
            buf = _new_inc_buf()
            bufs.append(buf)
        else:
            return _pack_and_upload(
                runner, ctx, entries, num_reqs_padded, table_geom, stage_key
            )

    if buf["geom"] == geom and buf["pending"] is not None:
        n_b = buf["n"]
        lo = min(n, n_b)
        pend = buf["pending"]
        copied = 0
        for bt, (dst, src) in zip(bts, buf["views"]):
            d = pend[id(bt)]
            if d:
                rows = sorted(p for p in (r - start for r in d) if 0 <= p < lo)
                if len(rows) > 1:
                    idx = np.asarray(rows, dtype=np.intp)
                    dst[idx] = src[idx]
                elif rows:
                    r0 = rows[0]
                    dst[r0] = src[r0]
                copied += len(rows)
            if n > n_b:
                dst[n_b:n] = src[n_b:n]
                copied += n - n_b
            elif n < n_b:
                dst[n:n_b] = 0
        for d in pend.values():
            d.clear()
        buf["n"] = n
        flat = buf["flat"]
        if _STAGE_INC_CHECK[0] > 0:
            _STAGE_INC_CHECK[0] -= 1
            _check_against_full(ctx, entries, num_reqs_padded, flat)
        changed = copied > 0 or n != n_b or buf["dev"] is None
        staged_dev = _upload_inc_buf(runner, buf, flat) if changed else buf["dev"]
        st["last"] = buf
        if upload_reuse and stage_key is not None:
            runner._block_table_stage_prev = (table_geom, None, staged_dev, stage_key)
        _record_inc_stats(copied)
        return staged_dev

    # Full pack into `buf`.
    t = buf["t"]
    if t is None or t.numel() < total:
        buf["old"] = t
        t = buf["t"] = torch.zeros(
            (total,), dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
        )
    flat = t[:total]
    flat.zero_()
    flat_np = flat.numpy()
    views = []
    offset = 0
    for (_, _, tnb), src in zip(entries, srcs):
        dst = flat_np[offset : offset + num_reqs_padded * tnb].reshape(
            num_reqs_padded, tnb
        )
        dst[:n] = src[start : start + n, :tnb]
        views.append((dst, src[start:, :tnb]))
        offset += num_reqs_padded * tnb
    buf.update(
        flat=flat,
        geom=geom,
        n=n,
        pending={id(bt): set() for bt in bts},
        views=tuple(views),
    )
    staged_dev = _upload_inc_buf(runner, buf, flat)
    st["last"] = buf
    if upload_reuse and stage_key is not None:
        runner._block_table_stage_prev = (table_geom, None, staged_dev, stage_key)
    _STAGE_INC_STATS["full"] += 1
    return staged_dev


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

    # Walk in the same order the builds will, deduping shared group ids. The
    # result depends only on the groups and the walk's geometry inputs, so
    # VLLM_TPU_STAGE_ENTRIES_CACHE keeps it instead of re-walking every step.
    entries_key = (
        id(runner.attn_groups),
        id(runner.input_batch),
        ctx.use_max_model_len,
        ctx.mamba_ckpt_window,
        None if gids is None else frozenset(gids),
    )
    cached_entries = (
        runner.__dict__.get("_stage_entries_cache")
        if envs.VLLM_TPU_STAGE_ENTRIES_CACHE
        else None
    )
    if cached_entries is not None and cached_entries[0] == entries_key:
        entries, entry_builders = cached_entries[1], cached_entries[2]
    else:
        entries = []
        entry_builders = []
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
        if envs.VLLM_TPU_STAGE_ENTRIES_CACHE:
            runner._stage_entries_cache = (entries_key, entries, entry_builders)
    if not entries:
        return

    # In steady decode most steps change no table at all. When no BlockTable
    # was mutated since the last staged walk and the walk's geometry is the
    # same, the previous upload is still exact: skip re-packing and the H2D.
    table_geom: list[tuple[int, int, int]] = []
    offset = 0
    for _, _, target_num_blocks in entries:
        table_geom.append((offset, num_reqs_padded, target_num_blocks))
        offset += num_reqs_padded * target_num_blocks
    stage_key = (
        tuple((id(bt), getattr(bt, "version", 0)) for _, bt, _ in entries),
        ctx.start_index,
        ctx.num_reqs,
        tuple(table_geom),
    )
    prev = runner.__dict__.get("_block_table_stage_prev")
    reused_key = None
    if (
        envs.VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE
        and ctx.position_ids_override is None
        and prev is not None
        and prev[3] == stage_key
    ):
        staged_dev = prev[2]
        reused_key = stage_key
    else:
        staged_dev = (
            _pack_and_upload_inc(
                runner,
                ctx,
                entries,
                num_reqs_padded,
                table_geom,
                stage_key,
                upload_reuse=envs.VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE,
            )
            if _STAGE_INC
            else _pack_and_upload(
                runner, ctx, entries, num_reqs_padded, table_geom, stage_key
            )
        )
    _issue_walk_products(
        runner,
        ctx,
        entries,
        entry_builders,
        num_reqs_padded,
        table_geom,
        staged_dev,
        reused_key,
    )


def _pack_and_upload(runner, ctx, entries, num_reqs_padded, table_geom, stage_key):
    total = sum(num_reqs_padded * tnb for _, _, tnb in entries)
    # Per-walk buffer: TorchTPU reads the CPU source until the async H2D
    # drains, so a later chunk or draft walk must not refill a shared scratch
    # (see `stage_h2d_upload`).
    flat = zeros_h2d_source(runner, total)

    # Head-tail PCP layers read block tables inside pcp_metadata.
    if ctx.position_ids_override is None and (
        runner.pcp_manager is None or not runner.pcp_manager.uses_pcp_metadata
    ):
        offset = 0
        for _, block_table_obj, target_num_blocks in entries:
            rows = flat[offset : offset + num_reqs_padded * target_num_blocks].view(
                num_reqs_padded, target_num_blocks
            )
            source = block_table_obj.get_cpu_tensor()
            rows[: ctx.num_reqs] = source[
                ctx.start_index : ctx.start_index + ctx.num_reqs, :target_num_blocks
            ]
            offset += num_reqs_padded * target_num_blocks
    # Dummy runs keep the zeroed buffer: same staged layout, null blocks.

    # In steady decode the tables change only when a request crosses a block,
    # so most steps would re-upload the same buffer and the walk program would
    # wait on it. Reuse the previous upload when geometry and contents match;
    # the device copy is read-only (every consumer gets the walk program's
    # outputs).
    prev = runner.__dict__.get("_block_table_stage_prev")
    if (
        envs.VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE
        and prev is not None
        and prev[0] == table_geom
        and prev[1] is not None
        and torch.equal(prev[1], flat)
    ):
        staged_dev = prev[2]
    else:
        staged_dev = stage_h2d_upload(runner, flat)
    if envs.VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE:
        # Dummy runs (zero-filled) never key a reuse.
        key = stage_key if ctx.position_ids_override is None else None
        runner._block_table_stage_prev = (table_geom, flat.clone(), staged_dev, key)
    return staged_dev


def _issue_walk_products(
    runner,
    ctx,
    entries,
    entry_builders,
    num_reqs_padded,
    table_geom,
    staged_dev,
    reused_key=None,
):
    # One compiled program splits the staged tensor into per-group tables
    # and derives every unified-pool mamba group's state/checkpoint indices
    # (replaces one micro-program per group per step).
    # Mirror of build()'s branch order: the compact path
    # (ctx.mamba_state_indices) wins, otherwise the unified layout derives
    # per-group indices — which is what this precompute batches.
    unified_mamba = ctx.mamba_state_indices is None and runner._unified_kv_layout
    mamba_geom: list[tuple[int, int, int, int | None]] = []
    mamba_entry_indices: list[int] = []
    if unified_mamba:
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
                mamba_entry_indices.append(i)

    if len(entries) == 1 and not mamba_geom:
        # Exactly one group with no mamba derivation: the flat upload is
        # already the complete table view; avoid launching an unnecessary
        # device clone program.
        gid, _, target_num_blocks = entries[0]
        length = num_reqs_padded * target_num_blocks
        ctx.staged_block_tables = {gid: staged_dev[:length]}
        return

    walk = (
        _staged_walk_products_compiled
        if staged_dev.device.type == "tpu"
        else _staged_walk_products
    )
    args = (
        staged_dev,
        ctx.seq_lens,
        tuple(table_geom),
        tuple(mamba_geom),
        ctx.mamba_ckpt_window,
        ctx.mamba_prefill_ckpt_offsets,
    )
    # The upload was reused outright, so the previous walk's table outputs
    # (read-only device tensors) are still exact: derive only the mamba
    # indices, which follow seq_lens, instead of re-emitting every table.
    cached = runner.__dict__.get("_block_table_stage_tables")
    if (
        reused_key is not None
        and mamba_geom
        and cached is not None
        and cached[0] == reused_key
    ):
        ctx.staged_block_tables = cached[1]
        products = walk(*args, False, envs.VLLM_TPU_STAGED_WALK_CLASS_GATHER)
        n_tables = 0
    else:
        products = walk(*args, True, envs.VLLM_TPU_STAGED_WALK_CLASS_GATHER)
        n_tables = len(entries)
        ctx.staged_block_tables = {
            gid: products[i] for i, (gid, _, _) in enumerate(entries)
        }
        if envs.VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE:
            prev = runner.__dict__.get("_block_table_stage_prev")
            if ctx.position_ids_override is None and prev is not None:
                runner._block_table_stage_tables = (prev[3], ctx.staged_block_tables)
            elif mamba_geom:
                # Dummy runs warm the tables-free variant serving reuses.
                walk(*args, False, envs.VLLM_TPU_STAGED_WALK_CLASS_GATHER)
    n_mamba = len(mamba_geom)
    if n_mamba:
        states = products[n_tables : n_tables + n_mamba]
        rest = products[n_tables + n_mamba :]
        if ctx.mamba_ckpt_window > 1:
            ckpts = rest[:n_mamba]
            rest = rest[n_mamba:]
        else:
            ckpts = (None,) * n_mamba
        # Prefill checkpoint ids follow, one per group that declares them.
        prefill_ckpts = iter(rest)
        ctx.staged_mamba_products = {}
        for j, ei in enumerate(mamba_entry_indices):
            prefill_ckpt = (
                next(prefill_ckpts)
                if ctx.mamba_prefill_ckpt_offsets is not None
                and mamba_geom[j][3] is not None
                else None
            )
            ctx.staged_mamba_products[entries[ei][0]] = (
                states[j],
                ckpts[j],
                prefill_ckpt,
            )
