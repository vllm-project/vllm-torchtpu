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
"""Decode-mode RPA schedule built with array ops.

`schedule.generate_rpa_metadata` walks sequence -> query block -> KV block on
the scalar core and stores every task's DMA descriptors one word at a time.
For a decode batch each sequence holds one query block, so task t's sequence
and KV block follow from a prefix sum over the sequences' KV block counts,
and every descriptor is an elementwise function of them and of the task's
page-table row. This module computes the same descriptors as vector ops, laid
out exactly as the kernel lays them out in HBM (task t in step t // batch_size,
lane t % batch_size; full chunks back to back), with the same step totals and
step count. Entries the attention kernel never reads hold zeros or masked
values: those past the step count, and the fetch words of every new-token
entry but the first in the SEQ_ALONG_LANE layout.
"""

import dataclasses

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, schedule, utils


def unsupported(
    cfgs: configs.RpaConfigs,
    computer_cls: type[schedule.BaseMetadataComputer] = schedule.BaseMetadataComputer,
    extra_scalars=(),
) -> str | None:
    """Why `generate_rpa_metadata` does not reproduce the kernel for `cfgs`, or
    None if it does: decode mode with one query block per sequence, no sliding
    window, context parallelism or attention scope."""
    if (
        computer_cls is not schedule.BaseMetadataComputer
        or extra_scalars
        or cfgs.serve.cp_group_size is not None
    ):
        return "context parallelism"
    if cfgs.mode != configs.RpaCase.DECODE:
        return f"{cfgs.mode.name} mode"
    if cfgs.bq_sz < cfgs.serve.decode_query_size:
        return (
            f"query block {cfgs.bq_sz} below decode_query_size "
            f"{cfgs.serve.decode_query_size}"
        )
    if cfgs.model.sliding_window is not None:
        return "sliding window"
    if cfgs.serve.attention_scope != configs.AttentionScope.FULL:
        return f"attention scope {cfgs.serve.attention_scope.name}"
    return None


def supported(
    cfgs: configs.RpaConfigs,
    computer_cls: type[schedule.BaseMetadataComputer] = schedule.BaseMetadataComputer,
    extra_scalars=(),
) -> bool:
    """Whether `generate_rpa_metadata` reproduces the kernel for `cfgs`."""
    return unsupported(cfgs, computer_cls, extra_scalars) is None


def _cdiv(a, b):
    return (a + b - 1) // b


def generate_rpa_metadata(
    cu_q_lens: jax.Array,
    q_offsets: jax.Array,
    kv_cache_lens: jax.Array,
    kv_new_lens: jax.Array,
    distribution: jax.Array,
    page_indices: jax.Array,
    cfgs: configs.RpaConfigs,
) -> schedule.RpaSchedule:
    """Same read contents as `schedule.generate_rpa_metadata` for `supported`
    configs, given the kernel's own preconditions: the decode range's sequences
    carry at most bq_sz queries and their KV fits their page table row."""
    assert supported(cfgs)
    serve = cfgs.serve
    out = schedule.BaseMetadataComputer.get_rpa_schedule(
        cfgs, multiplier=cfgs.max_schedule_size_multiplier
    )
    batch = cfgs.batch_size
    num_seqs = serve.num_seqs
    pages_per_seq = serve.pages_per_seq
    bkv, bq, page = cfgs.bkv_sz, cfgs.bq_sz, serve.page_size
    bkv_p = cfgs.bkv_p
    align = cfgs.kv_token_align
    i32 = jnp.int32
    # A sequence spans at most max_k KV blocks of its page table row, so only
    # the first tasks_ub task slots (whole steps) can be written.
    max_k = _cdiv(pages_per_seq * page, bkv)
    tasks_ub = min(out.s_idx.data.shape[0], _cdiv(num_seqs * max_k, batch) * batch)

    # Per sequence: the decode range holds one query block per live sequence
    # (q_len <= bq_sz), attending KV blocks [0, end_k).
    seq = jnp.arange(num_seqs, dtype=i32)
    q_start = cu_q_lens[:-1].astype(i32)
    q_end = cu_q_lens[1:].astype(i32)
    q_len = q_end - q_start
    k_len = kv_cache_lens + kv_new_lens
    num_k = _cdiv(k_len, bkv)
    q_sz = jnp.clip(q_len, 0, bq)
    if cfgs.model.causal:
        end_k = jnp.minimum(num_k, (q_offsets + q_sz - 1) // bkv + 1)
    else:
        end_k = num_k
    live = (seq < distribution[0]) & (q_len > 0)
    tasks = jnp.where(live, jnp.maximum(end_k, 0), 0)
    ends = jnp.cumsum(tasks)
    starts = ends - tasks
    total = ends[-1]

    # Task t: its sequence s (first one whose tasks end after t) and KV block.
    t = jnp.arange(tasks_ub, dtype=i32)
    owner = jnp.searchsorted(ends, t, side="right").astype(i32)
    owner = jnp.minimum(owner, num_seqs - 1)

    def at(v):
        return jnp.take(v.astype(i32), owner)

    s = owner
    k = t - at(starts)
    valid = t < total
    t_q_start, t_q_end = at(q_start), at(q_end)
    t_cache, t_new, t_end_k = at(kv_cache_lens), at(kv_new_lens), at(end_k)

    def keep(v):
        return jnp.where(valid.reshape(valid.shape + (1,) * (v.ndim - 1)), v, 0)

    q_sz_task = jnp.clip(t_q_end - t_q_start, 0, bq)
    kv_len_start = k * bkv
    kv_left = t_cache + t_new - kv_len_start
    if serve.skip_kv_update:
        kv_left_frm_cache = kv_left
    else:
        kv_left_frm_cache = jnp.maximum(t_cache - kv_len_start, 0)

    # Physical pages of each task's KV block and of the page after it, read
    # from the task's table row. Columns past the row repeat its last page, as
    # the kernel clamps them.
    col = k[:, None] * bkv_p + jnp.arange(bkv_p + 1, dtype=i32)[None, :]
    col = jnp.clip(col, 0, pages_per_seq - 1)
    pages = jnp.take(page_indices, s[:, None] * pages_per_seq + col)

    def page_of(token_in_block):
        """Physical page holding a token offset of the task's KV block."""
        col = (token_in_block >> serve.page_size_log2)[:, None]
        return jnp.take_along_axis(pages, col, axis=1)[:, 0]

    # Cached-page DMAs, one row per task with the (src, dst, size) words of its
    # pages side by side: [tasks, 3 * pages].
    col_dst = jnp.arange(cfgs.bkv_p_cache, dtype=i32) << serve.page_size_log2
    cache_sz = utils.align_to(
        jnp.clip(kv_left_frm_cache[:, None] - col_dst[None, :], 0, page), align
    )
    dma_kv_cache = keep(
        jnp.stack(
            [
                pages[:, : cfgs.bkv_p_cache],
                jnp.broadcast_to(col_dst, cache_sz.shape),
                cache_sz,
            ],
            axis=-1,
        ).reshape(tasks_ub, -1)
    )
    # Tokens the step totals count per task (`schedule._compute_waits`).
    kv_in = jnp.sum(cache_sz, axis=1)

    kv_left_frm_new = kv_left - kv_left_frm_cache
    bkv_sz_cache = jnp.minimum(kv_left_frm_cache, bkv)
    new_sz = jnp.minimum(bkv - bkv_sz_cache, kv_left_frm_new)
    q_wb = jnp.maximum(0, kv_len_start - t_cache) // bq
    do_writeback = ((new_sz > 0) & (q_wb == 0)).astype(i32)
    new_src = t_q_end - kv_left_frm_new

    # New-token entries: (dst_vmem, dma_sz) as the kernel walks them.
    entries = []
    if cfgs.bkv_p_new < bkv_p:
        curr_vmem, curr_rem = bkv_sz_cache, new_sz
        for _ in range(cfgs.bkv_p_new):
            slot_start = (curr_vmem // page) * page
            dma_sz = jnp.minimum(curr_rem, slot_start + page - curr_vmem)
            dma_sz = jnp.where(curr_rem > 0, dma_sz, 0)
            entries.append((curr_vmem, dma_sz))
            curr_vmem = curr_vmem + dma_sz
            curr_rem = jnp.maximum(0, curr_rem - dma_sz)
    else:
        for i in range(max(bkv_p, cfgs.bkv_p_new)):
            slot_start = i * page
            dst = jnp.maximum(slot_start, bkv_sz_cache)
            end_in_slot = jnp.minimum(slot_start + page, bkv_sz_cache + new_sz)
            entries.append((dst, jnp.maximum(0, end_in_slot - dst)))
    assert len(entries) == cfgs.bkv_p_new
    words = []  # each entry's struct words in offset order, entries side by side
    kv_out = jnp.zeros_like(new_sz)
    zeros = jnp.zeros_like(new_sz)
    for i, (dst_vmem, dma_sz) in enumerate(entries):
        page_id = page_of(dst_vmem)
        p_off = (kv_len_start + dst_vmem) & serve.page_size_mask
        if serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            fetch_hbm = fetch_vmem = fetch_val = zeros
            if i == 0:
                # One DMA moves all new tokens: entry 0 carries it.
                src_lead = new_src % align
                fetch_hbm = new_src - src_lead
                fetch_vmem = utils.align_to(bkv_sz_cache, align)
                fetch_val = jnp.where(
                    new_sz > 0, utils.align_to(src_lead + new_sz, align), 0
                )
            lead = p_off % align
            wb_val = jnp.where(dma_sz > 0, utils.align_to(lead + dma_sz, align), 0)
            words += [
                fetch_hbm,
                fetch_vmem,
                (page_id << serve.page_size_log2) | (p_off - lead),  # wb_hbm
                dst_vmem - lead,  # wb_vmem
                fetch_val | (wb_val << 16),  # flags
            ]
            kv_in = kv_in + fetch_val
            kv_out = kv_out + jnp.where(do_writeback == 1, wb_val, 0)
        else:
            # Struct words: wb_hbm, fetch_hbm, fetch_vmem (= wb_vmem), flags.
            dst_hbm = (page_id << serve.page_size_log2) | p_off
            words += [dst_hbm, new_src, dst_vmem, dma_sz]
            kv_in = kv_in + dma_sz
            kv_out = kv_out + jnp.where(do_writeback == 1, dma_sz, 0)
    assert len(words) == cfgs.dma_kv_new_size * cfgs.bkv_p_new
    dma_kv_new = keep(jnp.stack(words, axis=-1))
    dma_q = keep(jnp.stack([t_q_start, q_sz_task], axis=-1))
    is_last_k = keep((k == t_end_k - 1).astype(i32))
    q_sz_kept = keep(q_sz_task)

    # Step totals over each step's lanes.
    chunk = cfgs.dma_wait_chunk_bytes

    def per_step(v):
        return jnp.sum(keep(v).reshape(tasks_ub // batch, batch), axis=1)

    o_out = per_step(jnp.where(is_last_k == 1, q_sz_kept, 0))

    def leaf(spec, value, fill=0):
        """The leaf's buffer: these task slots' words, then `fill` (never read)."""
        flat = value.reshape(-1).astype(i32)
        pad = spec.data.shape[0] - flat.shape[0]
        return dataclasses.replace(
            spec, data=jnp.pad(flat, (0, pad), constant_values=fill)
        )

    return schedule.RpaSchedule(
        s_idx=leaf(out.s_idx, jnp.where(valid, s, -1), fill=-1),
        q_idx=leaf(out.q_idx, jnp.zeros_like(s)),
        k_idx=leaf(out.k_idx, keep(k)),
        is_last_k=leaf(out.is_last_k, is_last_k),
        do_writeback=leaf(out.do_writeback, keep(do_writeback)),
        dma_q=leaf(out.dma_q, dma_q),
        dma_kv_cache=leaf(out.dma_kv_cache, dma_kv_cache),
        dma_kv_new=leaf(out.dma_kv_new, dma_kv_new),
        total_wait_kv_in=leaf(
            out.total_wait_kv_in, per_step(kv_in) * cfgs.kv_bytes_per_token // chunk
        ),
        total_wait_kv_out=leaf(
            out.total_wait_kv_out, per_step(kv_out) * cfgs.kv_bytes_per_token // chunk
        ),
        total_wait_q_in=leaf(
            out.total_wait_q_in, per_step(q_sz_kept) * cfgs.q_bytes_per_token // chunk
        ),
        total_wait_o_out=leaf(
            out.total_wait_o_out, o_out * cfgs.o_bytes_per_token // chunk
        ),
        total_wait_lse_out=leaf(
            out.total_wait_lse_out, o_out * cfgs.lse_bytes_per_token // chunk
        ),
        actual_steps=_cdiv(total, batch).astype(i32).reshape(1),
        cfgs=cfgs,
    )
