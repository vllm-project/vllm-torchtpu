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
"""Boundary states of decode-filled mamba blocks under speculative decoding.

In mamba align mode a verify window starting at ``start`` writes checkpoint
t, the state after ``start + t + 1`` tokens, to the block t columns past its
state block. The block a boundary T completes therefore holds checkpoint 0 of
the last window that ended inside it, a few tokens short of T, yet the
scheduler hashes it once T tokens are confirmed and prefix hits resume from
it. After sampling, checkpoint ``T - 1 - start`` is copied into it instead
(the counterpart of upstream vLLM's align-mode ``postprocess_mamba``).

Whether a row reaches T depends on its accepted count, known only on device.
``plan_copies`` therefore stages every verify row whose window can reach a
boundary, and ``copy_states`` chooses the copies on device, in one compiled
program, once the chunk is sampled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.custom_ops.mamba_state_copy_op import (
    _apply_pool_copies,
)
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class SpecBoundaryPlan(NamedTuple):
    """One chunk's verify rows whose accepted tokens may reach a mamba block
    boundary (`plan_copies`)."""

    # Device `(row, boundary, num_scheduled, blocks...)` per candidate.
    entries: torch.Tensor
    # The chunk's device sequence lengths this step, one per batch row.
    seq_lens: torch.Tensor
    # Logical tokens per mamba block-table column.
    block_size: int


def _spec_boundary_pairs_impl(
    entries: torch.Tensor,
    seq_lens: torch.Tensor,
    read_offsets: torch.Tensor,
    block_size: int,
    width: int,
    split: int,
    group_sets: tuple[int, ...],
    bucket_lens: tuple[int, ...],
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Pool-block source and destination ids of the boundary copies, one
    `(src, dst)` per pool-buffer set; the null block where a candidate's
    accepted tokens stop short of its boundary.

    `entries` rows are `(row, boundary, num_scheduled, blocks...)`, with
    `width` block ids per mamba group starting at the boundary's own column.
    `seq_lens` and `read_offsets` hold, per batch row, the sequence length
    this step and the accepted drafts. Each manager block fans out to `split`
    consecutive pool blocks; `group_sets[g]` is the buffer set of mamba group
    g, a set's pairs are its groups' in group order, and each set's `(src,
    dst)` is zero-padded to `bucket_lens[key]` on the `8 * 4^k` copy ladder so
    `_copy_mamba_state_blocks` hits the precompiled quiescent-pool programs.
    """
    rows = entries[:, 0].long()
    seq_lens = seq_lens.index_select(0, rows)
    num_valid = read_offsets.index_select(0, rows) + 1
    boundary = entries[:, 1]
    start = seq_lens - entries[:, 2]
    reached = (start < boundary) & (boundary <= start + num_valid)
    # Checkpoint t, the state after t + 1 window tokens, lies t columns past
    # the column of the window's last token.
    col = (
        (seq_lens - 1) // block_size
        + (boundary - 1 - start)
        - (boundary // block_size - 1)
    )
    blocks = entries[:, 3:].reshape(entries.shape[0], -1, width).transpose(0, 1)
    index = col.clamp(0, width - 1).view(1, -1, 1).expand(blocks.shape[0], -1, 1)
    src = blocks.gather(2, index).squeeze(2)
    dst = blocks[:, :, 0]
    copy = reached & (col >= 0) & (col < width) & (src != 0) & (dst != 0) & (src != dst)
    null = torch.zeros_like(src)
    src = torch.where(copy, src, null)
    dst = torch.where(copy, dst, null)
    if split > 1:
        # A null pair fans out to (j, j) self-copies, which move nothing.
        j = torch.arange(split, dtype=src.dtype, device=src.device)
        src = (src.unsqueeze(2) * split + j).flatten(1)
        dst = (dst.unsqueeze(2) * split + j).flatten(1)
    group_lists = tuple(
        [g for g, k in enumerate(group_sets) if k == key]
        for key in range(max(group_sets) + 1)
    )

    def _pad_set(cat: torch.Tensor, target_len: int) -> torch.Tensor:
        if cat.shape[0] < target_len:
            return torch.nn.functional.pad(cat, (0, target_len - cat.shape[0]))
        return cat

    return tuple(
        (
            _pad_set(torch.cat([src[g] for g in groups]), target_len),
            _pad_set(torch.cat([dst[g] for g in groups]), target_len),
        )
        for groups, target_len in zip(group_lists, bucket_lens)
    )


_spec_boundary_pairs_compiled = tpu_compile(_spec_boundary_pairs_impl)


def _spec_boundary_pairs(
    entries: torch.Tensor,
    seq_lens: torch.Tensor,
    read_offsets: torch.Tensor,
    block_size: int,
    width: int,
    split: int,
    group_sets: tuple[int, ...],
    bucket_lens: tuple[int, ...],
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    fn = (
        _spec_boundary_pairs_compiled
        if entries.device.type == "tpu"
        else _spec_boundary_pairs_impl
    )
    return fn(
        entries,
        seq_lens,
        read_offsets,
        block_size,
        width,
        split,
        group_sets,
        bucket_lens,
    )


def enabled(runner: TPUModelRunner) -> bool:
    """Whether verify steps write boundary states into the blocks they
    complete: speculative decoding on the unified pool in align mode,
    with block hashes (prefix caching or a KV connector) to reuse them.
    Two-slot checkpoints have no per-position states to copy: their verify
    windows write the boundary states themselves.
    """
    return (
        runner.mamba_slot_read_offsets is not None
        and runner._mamba_ckpt_window > 1
        and bool(runner._mamba_copy_plan)
        and (
            runner.cache_config.enable_prefix_caching
            or runner.vllm_config.kv_transfer_config is not None
        )
        and not runner._two_slot_ckpts
    )


def _blocks_per_group(runner: TPUModelRunner) -> int:
    """Block ids staged per candidate and mamba group: the boundary's own
    column and one more per window checkpoint."""
    return runner._mamba_ckpt_window + 1


def entries_shape(runner: TPUModelRunner, num_candidates: int) -> tuple[int, int]:
    """Shape of the entries `plan_copies` stages for `num_candidates`.

    Rows pad up the copy ladder, bounded by max_num_reqs, so serving stages
    only the shapes warmup runs; columns are `(row, boundary, num_scheduled)`
    and each mamba group's block ids.
    """
    rows = min(
        runner._bucket_len(num_candidates), max(num_candidates, runner.max_num_reqs)
    )
    return rows, 3 + len(runner._mamba_copy_plan) * _blocks_per_group(runner)


def plan_copies(
    runner: TPUModelRunner,
    scheduler_output: SchedulerOutput,
    start_index: int,
    num_reqs: int,
    seq_lens: torch.Tensor,
) -> SpecBoundaryPlan | None:
    """Stage this chunk's candidates for `copy_states`; None when no row's
    window can reach a boundary.

    A candidate carries its boundary, the block ids from the boundary's
    column on, and its device sequence length (under async scheduling the
    host count runs ahead by up to num_speculative_tokens rejected drafts).
    """
    if not enabled(runner):
        return None
    spec_tokens = scheduler_output.scheduled_spec_decode_tokens
    if not spec_tokens:
        return None
    block_size = runner._mamba_column_stride()
    slack = 0
    if runner.scheduler_config.async_scheduling:
        assert runner.speculative_config is not None
        slack = runner.speculative_config.num_speculative_tokens
    num_computed = runner.input_batch.num_computed_tokens_cpu
    req_ids = runner.input_batch.req_ids
    candidates: list[tuple[int, int, int]] = []
    for i in range(num_reqs):
        req_id = req_ids[start_index + i]
        if not spec_tokens.get(req_id):
            continue
        computed = int(num_computed[start_index + i])
        scheduled = scheduler_output.num_scheduled_tokens[req_id]
        boundary = (max(computed - slack, 0) // block_size + 1) * block_size
        while boundary <= computed + scheduled:
            candidates.append((i, boundary, scheduled))
            boundary += block_size
    if not candidates:
        return None

    width = _blocks_per_group(runner)
    n = len(candidates)
    host = torch.zeros(entries_shape(runner, n), dtype=torch.int32)
    host[:n, :3] = torch.tensor(candidates, dtype=torch.int32)
    for g, (gid, _) in enumerate(runner._mamba_copy_plan):
        bt = runner.input_batch.block_table[gid].get_cpu_tensor()
        row_width = bt.shape[1]
        base = 3 + g * width
        for e, (i, boundary, _) in enumerate(candidates):
            first = boundary // block_size - 1
            last = min(first + width, row_width)
            host[e, base : base + last - first] = bt[start_index + i, first:last]
    return SpecBoundaryPlan(
        entries=stage_h2d_upload(runner, host),
        seq_lens=seq_lens,
        block_size=block_size,
    )


def cached_num_reqs_scalar(
    runner: TPUModelRunner, num_reqs: int, dtype: torch.dtype
) -> torch.Tensor:
    """Return a cached read-only 0-d device scalar for ``num_reqs``."""
    cache: dict[tuple[str, torch.dtype, int], torch.Tensor] | None = getattr(
        runner, "_cached_num_reqs_scalars", None
    )
    if cache is None:
        cache = {}
        runner._cached_num_reqs_scalars = cache  # type: ignore[attr-defined]
    device = torch.device(runner.device)
    key = (str(device), dtype, int(num_reqs))
    tensor = cache.get(key)
    if tensor is None:
        tensor = torch.tensor(int(num_reqs), dtype=dtype, device=device)
        cache[key] = tensor
    return tensor


def _update_read_offsets_impl(
    read_offsets: torch.Tensor,
    stacked_groups: torch.Tensor,
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
) -> torch.Tensor:
    """Post-verify mamba read-offset scatter for every mamba group in one
    program. ``stacked_groups`` is ``[G, width]``, ``next_tokens`` is the
    rejection sampler output (``[>= num_reqs, K+1]``, ``INVALID_TOKEN_ID``-
    padded), and ``num_reqs`` is a 0-d int32 tensor entering as a value, not a
    shape, so every live count in the same padded bucket shares one program."""
    width = stacked_groups.shape[1]
    rows = next_tokens.shape[0]
    if rows >= width:
        nt = next_tokens[:width]
    else:
        nt = torch.nn.functional.pad(
            next_tokens, (0, 0, 0, width - rows), value=INVALID_TOKEN_ID
        )
    num_valid = (nt != INVALID_TOKEN_ID).sum(dim=1, dtype=torch.int32)
    valid = (
        torch.arange(width, dtype=torch.int32, device=read_offsets.device) < num_reqs
    )
    offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0).to(read_offsets.dtype)
    num_groups = stacked_groups.shape[0]
    indices = stacked_groups.reshape(-1).long()
    values = offsets.repeat(num_groups) if num_groups > 1 else offsets
    read_offsets.index_put_((indices,), values)
    return offsets


def _update_read_offsets_from_groups_impl(
    read_offsets: torch.Tensor,
    group_indices: list[torch.Tensor],
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
) -> torch.Tensor:
    stacked = (
        torch.stack(group_indices)
        if len(group_indices) > 1
        else group_indices[0].unsqueeze(0)
    )
    return _update_read_offsets_impl(read_offsets, stacked, next_tokens, num_reqs)


def _boundary_bucket_lens(
    runner: TPUModelRunner,
    rows: int,
    group_sets: list[int] | tuple[int, ...],
) -> tuple[int, ...]:
    num_sets = max(group_sets) + 1
    group_counts = [0] * num_sets
    for key in group_sets:
        group_counts[key] += 1
    split = runner._pool_block_split
    return tuple(runner._bucket_len(rows * count * split) for count in group_counts)


def _update_and_copy_boundary_impl(
    read_offsets: torch.Tensor,
    group_indices: list[torch.Tensor],
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
    entries: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    width: int,
    split: int,
    group_sets: tuple[int, ...],
    bucket_lens: tuple[int, ...],
    flat_pools: list[torch.Tensor],
    buffer_set_sizes: tuple[int, ...],
) -> torch.Tensor:
    offsets = _update_read_offsets_from_groups_impl(
        read_offsets, group_indices, next_tokens, num_reqs
    )
    pairs = _spec_boundary_pairs_impl(
        entries, seq_lens, offsets, block_size, width, split, group_sets, bucket_lens
    )
    pos = 0
    for size, (src, dst) in zip(buffer_set_sizes, pairs):
        _apply_pool_copies(flat_pools[pos : pos + size], src, dst)
        pos += size
    return offsets


_update_read_offsets_from_groups_compiled = tpu_compile(
    _update_read_offsets_from_groups_impl
)
_update_and_copy_boundary_compiled = tpu_compile(_update_and_copy_boundary_impl)


def _group_buffer_sets(
    runner: TPUModelRunner,
) -> tuple[list[list[torch.Tensor]], list[int]]:
    # Groups whose layers share the same raw buffers are copied by one program.
    set_of: dict[tuple[int, ...], int] = {}
    buffer_sets: list[list[torch.Tensor]] = []
    group_sets: list[int] = []
    for _, raws in runner._mamba_copy_plan:
        key = set_of.setdefault(tuple(id(raw) for raw in raws), len(set_of))
        if key == len(buffer_sets):
            buffer_sets.append(raws)
        group_sets.append(key)
    return buffer_sets, group_sets


def update_offsets_and_copy_states(
    runner: TPUModelRunner,
    mamba_indices: list[torch.Tensor] | None,
    next_tokens: torch.Tensor | None,
    num_reqs: int,
    plan: SpecBoundaryPlan | None,
) -> bool:
    """Fused post-verify mamba read-offset update + boundary state copies.

    Collapses ``stack(mamba_indices)``, the 0-d ``num_reqs`` H2D upload,
    ``_update_read_offsets``, ``_spec_boundary_pairs``, and all disjoint
    ``copy_mamba_state_blocks`` buffer-set launches into one compiled program.
    Returns ``True`` when handled, or ``False`` to fall back to the unfused
    path (e.g. ``bm_pool_layout`` row copies or overlapping buffer sets).
    """
    if (
        runner.mamba_slot_read_offsets is None
        or not mamba_indices
        or next_tokens is None
        or getattr(getattr(runner, "drafter", None), "bucketed_drafts", False)
        is not True
        or runner.bm_pool_layout is not None
    ):
        return False
    num_reqs_dev = cached_num_reqs_scalar(runner, num_reqs, torch.int32)
    is_tpu = runner.mamba_slot_read_offsets.device.type == "tpu"
    if plan is None:
        fn = (
            _update_read_offsets_from_groups_compiled
            if is_tpu
            else _update_read_offsets_from_groups_impl
        )
        fn(runner.mamba_slot_read_offsets, mamba_indices, next_tokens, num_reqs_dev)
        return True
    buffer_sets, group_sets = _group_buffer_sets(runner)
    flat_pools = [pool for raws in buffer_sets for pool in raws]
    if len({id(pool) for pool in flat_pools}) != len(flat_pools):
        return False
    buffer_set_sizes = tuple(len(raws) for raws in buffer_sets)
    fused_fn = (
        _update_and_copy_boundary_compiled if is_tpu else _update_and_copy_boundary_impl
    )
    bucket_lens = _boundary_bucket_lens(runner, int(plan.entries.shape[0]), group_sets)
    fused_fn(
        runner.mamba_slot_read_offsets,
        mamba_indices,
        next_tokens,
        num_reqs_dev,
        plan.entries,
        plan.seq_lens,
        plan.block_size,
        _blocks_per_group(runner),
        runner._pool_block_split,
        tuple(group_sets),
        bucket_lens,
        flat_pools,
        buffer_set_sizes,
    )
    return True


def copy_states(
    runner: TPUModelRunner,
    plan: SpecBoundaryPlan | None,
    read_offsets: torch.Tensor | None,
) -> None:
    """Copy each boundary state this verify chunk reached into the block
    that boundary completes, for every mamba group.

    `read_offsets` are the chunk's accepted drafts per batch row, as
    `TPUModelRunner._update_mamba_slot_read_offsets` returns them. Runs right
    after sampling, before any later step can hash, free or reuse the block;
    the request still owns it, since the manager frees a state block only
    once later tokens are processed.
    """
    if plan is None:
        return
    assert read_offsets is not None
    buffer_sets, group_sets = _group_buffer_sets(runner)
    split = runner._pool_block_split
    bucket_lens = _boundary_bucket_lens(runner, int(plan.entries.shape[0]), group_sets)
    pairs = _spec_boundary_pairs(
        plan.entries,
        plan.seq_lens,
        read_offsets,
        plan.block_size,
        _blocks_per_group(runner),
        split,
        tuple(group_sets),
        bucket_lens,
    )
    for raws, (src, dst) in zip(buffer_sets, pairs):
        runner._copy_mamba_state_blocks(raws, src, dst)
