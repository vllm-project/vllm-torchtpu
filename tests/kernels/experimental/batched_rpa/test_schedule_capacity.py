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
"""The HBM schedule is sized for the shape's worst case, and the schedule
kernel never writes past it (rpa_kernel reads it with bounds checks off)."""

import dataclasses
import inspect
from types import SimpleNamespace
from unittest import mock

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import on_chip
from vllm_torchtpu.core.pp_chunks import schedule_pairs
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    schedule,
    schedule_cp,
    wrapper,
)

_MULT = configs.RpaConfigs.max_schedule_size_multiplier


def _stand_in(
    mode,
    num_seqs,
    tokens,
    bq,
    bkv,
    batch,
    pages=2050,
    ub=128,
    scope=configs.AttentionScope.FULL,
    window=None,
):
    serve = SimpleNamespace(
        num_seqs=num_seqs,
        total_q_tokens=tokens,
        pages_per_seq=pages,
        page_size=128,
        max_schedule_size_multiplier=16,
        attention_scope=scope,
        decode_query_size=1,
    )
    return SimpleNamespace(
        serve=serve,
        model=SimpleNamespace(causal=True, sliding_window=window),
        mode=mode,
        bq_sz=bq,
        bkv_sz=bkv,
        batch_size=batch,
        max_steps_ub=ub,
    )


def _mult(*args, **kwargs):
    return _MULT.fget(_stand_in(*args, **kwargs))


def test_multiplier_covers_the_worst_case_pairs():
    # DCP=1 MIXED at 32 seqs: (8192/1024 + 32) q-blocks x 257 KV blocks of a
    # 262400-token block table = 10280 pairs; 16 x 128 x 2 = 4096 overflowed.
    m = _mult(configs.RpaCase.MIXED, 32, 8192, 1024, 1024, 2)
    assert m == 41 and m * 128 * 2 >= (8 + 32) * 257
    # DECODE: one q-block per sequence; the serving value already covers it.
    assert _mult(configs.RpaCase.DECODE, 32, 8192, 4, 4096, 8) == 16
    # Capped; past the cap the kernel drops steps instead of writing OOB.
    assert _mult(configs.RpaCase.MIXED, 1024, 1 << 20, 16, 16, 1) == 128


@pytest.mark.parametrize(
    ("scope", "batch", "chunks"),
    [
        # 64 sequences x 65 KV blocks of a 262,400-token block table over 8
        # lanes: 520 steps, 5 chunks. All 256 sequences would give 17.
        (configs.AttentionScope.FULL, 8, 5),
        # 64 sequences x the 2 KV blocks their new tokens can span, 1 lane:
        # 128 steps, 1 chunk. All 256 sequences would give 4.
        (configs.AttentionScope.NEW_TOKENS_ONLY, 1, 1),
    ],
)
def test_the_worst_case_counts_no_more_sequences_than_tokens(scope, batch, chunks):
    """A 64-token DECODE call padded to 256 sequences has at most 64
    sequences with a token; the others schedule no step."""
    cfgs = _stand_in(configs.RpaCase.DECODE, 256, 64, 4, 4096, batch, scope=scope)
    assert configs.worst_case_schedule_chunks(cfgs) == chunks


def test_a_sliding_window_bounds_the_kv_blocks_of_every_q_block():
    """256 DECODE sequences of 131,072 tokens (128-token pages) under a
    1,024-token window, 512-token KV blocks, 8 lanes and 384 steps per chunk:
    each 1-token q block visits at most cdiv(1024 + 1 - 2, 512) + 1 = 3 KV
    blocks, so 96 steps fill 1 chunk; the block table bound gives 22."""
    args = (configs.RpaCase.DECODE, 256, 256, 1, 512, 8)
    shape = dict(pages=1024, ub=384)
    no_window = _stand_in(*args, **shape)
    assert configs.worst_case_schedule_chunks(no_window) == 22
    window = _stand_in(*args, **shape, window=1024)
    assert configs.worst_case_schedule_chunks(window) == 1


def test_a_window_bound_q_block_gets_a_schedule_for_all_its_steps(monkeypatch):
    """Runs the schedule kernel in Pallas TPU interpret mode on TPU7x's chip
    info: 48 DECODE sequences of 4 new tokens under a 127-token window with
    128-token KV blocks, each placed so that its q block visits
    cdiv(127 + 4 - 2, 128) + 1 = 3 KV blocks, the most a window allows. The
    schedule is sized by the worst case alone, in 128-step chunks: 144 steps
    take 2 chunks, all scheduled. A window bound one block short gives 1
    chunk, and the steps past it are dropped."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    num_seqs, q_len, window, blk, page, pages_per_seq = 48, 4, 127, 128, 16, 512
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=page,
        total_q_tokens=num_seqs * q_len,
        num_page_indices=num_seqs * pages_per_seq,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        decode_query_size=q_len,
        # Size the schedule by the worst case alone, in chunks of the fewest
        # steps (one lane group).
        max_schedule_size_multiplier=1,
        smem_fraction_limit_for_schedule_generation=1e-3,
    )
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=q_len, bq_c_sz=q_len, bkv_sz=blk, batch_size=1),
        model=configs.ModelConfigs(
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=1.0,
            soft_cap=None,
            sliding_window=window,
        ),
        serve=serve,
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=64 << 20,
    )
    assert cfgs.max_steps_ub == 128
    # Sequence i's new tokens start at 128 * (i + 1) + 125: they end in the
    # next KV block, and the first one's window starts at the last token of
    # the block before, so the q block visits 3 KV blocks.
    cache = blk * np.arange(1, num_seqs + 1) + blk - 3
    steps = 3 * num_seqs
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    out = schedule.generate_rpa_metadata(
        i32(np.arange(num_seqs + 1) * q_len),  # cu_q_lens
        i32(cache),  # q_offsets: the new tokens follow the cache
        i32(cache),  # kv_cache_lens
        i32(np.full(num_seqs, q_len)),  # kv_new_lens
        i32([num_seqs, num_seqs, num_seqs]),  # distribution: all DECODE
        jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32),  # page_indices
        cfgs,
        interpret=pltpu.InterpretParams(),
    )
    assert int(jax.device_get(out.actual_steps)[0]) == steps
    assert configs.worst_case_schedule_chunks(cfgs) == 2


def test_drafted_rows_past_the_block_table_get_a_schedule_for_all_steps(
    monkeypatch,
):
    """A drafter's rows run past the block table by up to decode_query_size
    tokens (the runner's _draft_attention_calls). Runs the schedule kernel
    in Pallas TPU interpret mode on TPU7x's chip info: 127 DECODE sequences
    (of 128 slots) of 4 queries, each after a cache that fills its block
    table of 128 tokens, so each q block visits that table's KV block and
    the one past it: 254 steps on one lane. The worst case counts the 4
    tokens past the table, so 2 chunks of 128 steps hold them all; counting
    only the table gives 1, and the steps past it are dropped."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    num_seqs, live, q_len, blk, page, pages_per_seq = 128, 127, 4, 128, 16, 8
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=page,
        total_q_tokens=num_seqs * q_len,
        num_page_indices=num_seqs * pages_per_seq,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        decode_query_size=q_len,
        # Size the schedule by the worst case alone, in chunks of the fewest
        # steps (one lane group).
        max_schedule_size_multiplier=1,
        smem_fraction_limit_for_schedule_generation=1e-3,
    )
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=q_len, bq_c_sz=q_len, bkv_sz=blk, batch_size=1),
        model=configs.ModelConfigs(
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=1.0,
            soft_cap=None,
            sliding_window=None,
        ),
        serve=serve,
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=64 << 20,
    )
    table = pages_per_seq * page
    steps = 2 * live
    assert table == blk and cfgs.max_steps_ub == 128 and steps > 128
    cache = np.full(live, table)
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    out = schedule.generate_rpa_metadata(
        i32(np.concatenate([np.arange(live + 1) * q_len, [live * q_len]])),
        i32(np.concatenate([cache, [0]])),  # q_offsets: the new tokens follow
        i32(np.concatenate([cache, [0]])),  # kv_cache_lens
        i32(np.concatenate([np.full(live, q_len), [0]])),  # kv_new_lens
        i32([live, live, live]),  # distribution: all DECODE
        jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32),  # page_indices
        cfgs,
        interpret=pltpu.InterpretParams(),
    )
    assert int(jax.device_get(out.actual_steps)[0]) == steps
    got = [
        np.asarray(jax.device_get(idx.data)).reshape(-1)[:steps].tolist()
        for idx in (out.s_idx, out.k_idx)
    ]
    assert list(zip(*got)) == [(s, k) for s in range(live) for k in (0, 1)]
    assert configs.worst_case_schedule_chunks(cfgs) == 2


def test_the_schedule_holds_a_drafted_kv_block_past_the_block_table(monkeypatch):
    """On TPU7x's chip info, DECODE at 64 sequences of 4-token verify windows
    (Eagle3 or DFlash with 3 draft tokens) over 2,048 pages of 128 tokens,
    32 q / 2 KV heads of 256, bf16 queries and cache, NHD: the block table
    alone fills 16 chunks, 32,768 pairs. A drafter's row that runs one KV
    tile past the table needs 32,832, which schedule_capacity's 128 chunks
    hold, so the runner does not count it; the schedule the kernel
    allocates must hold it too."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    num_seqs, dqs, pages_per_seq, page = 64, 4, 2048, 128
    shape = dict(num_q_heads=32, num_kv_heads=2, head_dim=256)
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=page,
        total_q_tokens=num_seqs * dqs,
        num_page_indices=num_seqs * pages_per_seq,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        decode_query_size=dqs,
    )
    model = configs.ModelConfigs(**shape, mask_value=0.0)
    vmem = info.vmem_capacity_bytes
    decode, _ = wrapper.calculate_block_sizes(model, serve, vmem, decode_query_size=dqs)
    cfgs = configs.RpaConfigs(
        block=decode,
        model=model,
        serve=serve,
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=vmem,
    )
    table = pages_per_seq * page
    chunk = cfgs.max_steps_ub * cfgs.batch_size
    assert num_seqs * (table // cfgs.bkv_sz) == 16 * chunk == 32768
    # Eagle3's later draft steps (1 query, up to K - 1 = 2 tokens past the
    # table) and a DFlash block (K + 1 = 4 queries and tokens past it).
    for q, past in ((1, 2), (dqs, dqs)):
        need = schedule_pairs(
            np.full(num_seqs, q),
            np.full(num_seqs, table + past),
            cfgs.bq_sz,
            cfgs.bkv_sz,
        )
        assert need == 32832
        pairs, _, _ = wrapper.schedule_capacity(
            mode=configs.RpaCase.DECODE,
            **shape,
            num_seqs=num_seqs,
            pages_per_seq=pages_per_seq,
            page_size=page,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.bfloat16,
            vmem_limit_bytes=vmem,
            decode_query_size=dqs,
        )
        assert need <= pairs
        assert need <= cfgs.max_schedule_size_multiplier * chunk


def test_a_non_causal_window_q_block_visits_every_kv_block_after_its_start(
    monkeypatch,
):
    """Runs the schedule kernel in Pallas TPU interpret mode on TPU7x's chip
    info: 8 non-causal MIXED sequences of 1,024 new tokens under a 4-token
    window, with 128-token query and KV blocks. The window is symmetric, but
    the schedule visits every KV block from the one holding a q block's
    first window start to the sequence's last (get_end_k_idx): q block j
    visits blocks max(0, j - 1) to 7, also the blocks after its queries, 43
    steps a sequence and 344 in all, in that order. The worst case counts
    every q block over the whole block table (5 chunks of 128 steps), which
    holds them all. The causal window bound gives 2 chunks (so does the
    serving value, doubled for a non-causal MIXED pass), and the steps past
    256 would be dropped."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    num_seqs, q_len, window, blk, page, pages_per_seq = 8, 1024, 4, 128, 16, 64
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=page,
        total_q_tokens=num_seqs * q_len,
        num_page_indices=num_seqs * pages_per_seq,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        # Size the schedule by the worst case (or the serving value of one
        # chunk, doubled), in chunks of the fewest steps (one lane group).
        max_schedule_size_multiplier=1,
        smem_fraction_limit_for_schedule_generation=1e-3,
    )
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=blk, bq_c_sz=blk, bkv_sz=blk, batch_size=1),
        model=configs.ModelConfigs(
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=1.0,
            soft_cap=None,
            sliding_window=window,
            causal=False,
        ),
        serve=serve,
        mode=configs.RpaCase.MIXED,
        vmem_limit_bytes=64 << 20,
    )
    blocks = q_len // blk
    # q block j's first query is token j * blk; its window starts window - 1
    # tokens before it.
    visits = [
        (j, k)
        for j in range(blocks)
        for k in range(max(0, j * blk - window + 1) // blk, blocks)
    ]
    steps = num_seqs * len(visits)
    assert cfgs.max_steps_ub == 128 and steps == 344
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    out = schedule.generate_rpa_metadata(
        i32(np.arange(num_seqs + 1) * q_len),  # cu_q_lens
        i32(np.zeros(num_seqs)),  # q_offsets: no cached tokens
        i32(np.zeros(num_seqs)),  # kv_cache_lens
        i32(np.full(num_seqs, q_len)),  # kv_new_lens
        i32([0, 0, num_seqs]),  # distribution: all MIXED
        jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32),  # page_indices
        cfgs,
        interpret=pltpu.InterpretParams(),
    )
    assert int(jax.device_get(out.actual_steps)[0]) == steps
    got = [
        np.asarray(jax.device_get(idx.data)).reshape(-1)[:steps].tolist()
        for idx in (out.s_idx, out.q_idx, out.k_idx)
    ]
    want = [(s, j, k) for s in range(num_seqs) for j, k in visits]
    assert list(zip(*got)) == want
    assert configs.worst_case_schedule_chunks(cfgs) == 5
    causal = dataclasses.replace(
        cfgs, model=dataclasses.replace(cfgs.model, causal=True)
    )
    assert configs.worst_case_schedule_chunks(causal) == 2 and steps > 2 * 128


@pytest.mark.parametrize(
    ("mode", "tokens", "bq", "bkv", "batch"),
    [
        (configs.RpaCase.DECODE, 64, 4, 4096, 8),
        (configs.RpaCase.MIXED, 2048, 256, 1024, 2),
    ],
)
def test_the_dcp4_decode_legs_new_token_pass_keeps_16_chunks(
    mode, tokens, bq, bkv, batch
):
    """The new-token pass of a TP8 + DCP4 decode leg (16 sequences, a
    262,144-token context over 4 ranks: 512 pages of 128 per rank, at most
    2,048 tokens per step) needs far fewer than the serving value's 16
    chunks."""
    new_tokens = configs.AttentionScope.NEW_TOKENS_ONLY
    assert _mult(mode, 16, tokens, bq, bkv, batch, pages=512, scope=new_tokens) == 16


def test_a_dcp_new_token_pass_gets_a_schedule_for_all_its_steps(monkeypatch):
    """The new-token pass (NEW_TOKENS_ONLY) under context parallelism visits
    the KV blocks of the sequence's new tokens at their global positions,
    which can span more blocks than the rank-local block table: one
    8,192-token sequence over a 1,024-token local table (CP 8) takes 528
    steps of 256-token blocks. The schedule must hold all of them; one sized
    for the local table drops the steps past it. Runs the schedule kernel in
    Pallas TPU interpret mode on TPU7x's chip info."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    tokens, cp, page, pages_per_seq, blk = 8192, 8, 16, 64, 256
    serve = configs.ServingConfigs(
        num_seqs=1,
        page_size=page,
        total_q_tokens=tokens,
        num_page_indices=pages_per_seq,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        cp_group_size=cp,
        attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY,
        return_lse=True,
        # Size the schedule by the worst case alone, without the serving
        # value's 16 chunks.
        max_schedule_size_multiplier=1,
    )
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=blk, bq_c_sz=blk, bkv_sz=blk, batch_size=1),
        model=configs.ModelConfigs(
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=1.0,
            soft_cap=None,
            sliding_window=None,
        ),
        serve=serve,
        mode=configs.RpaCase.MIXED,
        vmem_limit_bytes=64 << 20,
    )
    # q block j of the new tokens visits KV blocks 0..j: 32 * 33 / 2 steps.
    steps = (tokens // blk) * (tokens // blk + 1) // 2
    assert pages_per_seq * page * cp == tokens and steps > cfgs.max_steps_ub
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    out = schedule.generate_rpa_metadata(
        i32([0, tokens]),  # cu_q_lens
        i32([0]),  # q_offsets: no cached tokens
        i32([0]),  # kv_cache_lens
        i32([tokens]),  # kv_new_lens
        i32([0, 0, 1]),  # distribution: one MIXED sequence
        jnp.arange(pages_per_seq, dtype=jnp.int32),  # rank-local page_indices
        cfgs,
        computer_cls=schedule_cp.CPMetadataComputer,
        extra_scalars=(i32([1]),),  # cp_rank
        interpret=pltpu.InterpretParams(),
    )
    assert int(jax.device_get(out.actual_steps)[0]) == steps


@pytest.mark.parametrize(
    "interpret",
    [
        pytest.param(True, id="interpret"),
        pytest.param(False, id="tpu", marks=pytest.mark.tpu_test),
    ],
)
def test_schedule_overflow_is_dropped_not_written_out_of_bounds(monkeypatch, interpret):
    """One 16-token q block over 600 KV blocks of 16 tokens schedules 600
    (q block, KV block) pairs, 300 steps on 2 lanes, while the HBM schedule
    holds one chunk of 128 steps: the second chunk and the remainder must be
    dropped, not written past the schedule. In Pallas TPU interpret mode (on
    TPU7x's chip info) a write past the HBM schedule raises."""
    if interpret:
        info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    # Checked here, not in a skipif, so collection starts no JAX backend.
    elif jax.default_backend() != "tpu":
        pytest.skip("Mosaic lowering (dynamic DMA sizes)")
    monkeypatch.setattr(
        configs.RpaConfigs, "max_schedule_size_multiplier", property(lambda s: 1)
    )
    page, kv_blocks = 16, 600
    serve = configs.ServingConfigs(
        num_seqs=1,
        page_size=page,
        total_q_tokens=page,
        num_page_indices=kv_blocks,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        # Chunks of the fewest steps (one lane group).
        smem_fraction_limit_for_schedule_generation=1e-3,
    )
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=page, bq_c_sz=page, bkv_sz=page, batch_size=2),
        model=configs.ModelConfigs(
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=1.0,
            soft_cap=None,
            sliding_window=None,
        ),
        serve=serve,
        mode=configs.RpaCase.MIXED,
        vmem_limit_bytes=64 << 20,
    )
    capacity, batch = cfgs.max_steps_ub, cfgs.batch_size
    # The schedule overflows once inside the loop (the second full chunk)
    # and once at the end (the remainder).
    assert capacity == 128 and kv_blocks > 2 * capacity * batch
    ctx = (kv_blocks - 1) * page
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    out = schedule.generate_rpa_metadata(
        i32([0, page]),  # cu_q_lens
        i32([ctx]),  # q_offsets: the new tokens follow the cache
        i32([ctx]),  # kv_cache_lens
        i32([page]),  # kv_new_lens
        i32([0, 0, 1]),  # distribution: one MIXED sequence
        jnp.arange(kv_blocks, dtype=jnp.int32),  # page_indices
        cfgs,
        interpret=pltpu.InterpretParams() if interpret else False,
    )
    assert int(jax.device_get(out.actual_steps)[0]) == capacity
    # The HBM schedule holds exactly the first `capacity` steps, in order: the
    # overflowing chunks were dropped, not written over (or past) them.
    s_idx = np.asarray(jax.device_get(out.s_idx.data)).reshape(capacity, batch)
    k_idx = np.asarray(jax.device_get(out.k_idx.data)).reshape(capacity, batch)
    assert (s_idx == 0).all()
    np.testing.assert_array_equal(
        k_idx, np.arange(capacity * batch).reshape(capacity, batch)
    )


def test_padding_rows_after_the_live_rows_cannot_displace_their_steps(monkeypatch):
    """A DFlash draft forward pads its rows to a draft bucket, and the
    padding rows (one block of queries over one block of KV each) follow the
    live rows. Here 2 live rows of one 16-token q block over 128 KV blocks of
    16 tokens fill the HBM schedule of 128 steps on 2 lanes exactly, and 3
    padding rows of 1 pair each follow them: the schedule keeps every live
    step, in order, and drops only the padding rows' steps (in Pallas TPU
    interpret mode, on TPU7x's chip info). So counting the live rows bounds
    what the step needs."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    monkeypatch.setattr(
        configs.RpaConfigs, "max_schedule_size_multiplier", property(lambda s: 1)
    )
    page, live, padding, kv_blocks = 16, 2, 3, 128
    num_seqs = live + padding
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=page,
        total_q_tokens=num_seqs * page,
        num_page_indices=num_seqs * kv_blocks,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        # Chunks of the fewest steps (one lane group).
        smem_fraction_limit_for_schedule_generation=1e-3,
    )
    cfgs = configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=page, bq_c_sz=page, bkv_sz=page, batch_size=2),
        model=configs.ModelConfigs(
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=1.0,
            soft_cap=None,
            sliding_window=None,
        ),
        serve=serve,
        mode=configs.RpaCase.MIXED,
        vmem_limit_bytes=64 << 20,
    )
    capacity, batch = cfgs.max_steps_ub, cfgs.batch_size
    assert capacity == 128 and live * kv_blocks == capacity * batch
    ctx = (kv_blocks - 1) * page
    i32 = lambda x: jnp.asarray(x, jnp.int32)  # noqa: E731
    out = schedule.generate_rpa_metadata(
        i32([i * page for i in range(num_seqs + 1)]),  # cu_q_lens: a block each
        i32([ctx] * live + [0] * padding),  # q_offsets
        i32([ctx] * live + [0] * padding),  # kv_cache_lens
        i32([page] * num_seqs),  # kv_new_lens
        i32([0, 0, num_seqs]),  # distribution: every row MIXED
        jnp.arange(num_seqs * kv_blocks, dtype=jnp.int32),  # page_indices
        cfgs,
        interpret=pltpu.InterpretParams(),
    )
    assert int(jax.device_get(out.actual_steps)[0]) == capacity
    s_idx = np.asarray(jax.device_get(out.s_idx.data)).reshape(-1)
    k_idx = np.asarray(jax.device_get(out.k_idx.data)).reshape(-1)
    np.testing.assert_array_equal(s_idx, np.repeat(np.arange(live), kv_blocks))
    np.testing.assert_array_equal(k_idx, np.tile(np.arange(kv_blocks), live))


class _UncheckedScalars:
    """Per-sequence scalars read the way rpa_kernel reads SMEM, without
    bounds checks: a negative index has no entry, so it raises here instead
    of wrapping to the last entry as a numpy array would."""

    def __init__(self, values):
        self.values = values

    def __getitem__(self, idx):
        if int(idx) < 0:
            raise IndexError(f"scalar read at index {int(idx)}")
        return self.values[int(idx)]


# One step, two lanes: lane 0 holds sequence 1's KV block 2, lane 1 is padded
# (s_idx -1). Sequence 1 has 300 cached tokens and 4 new ones.
_PADDED_STEP = SimpleNamespace(
    s_idx=np.array([[1, -1]]), q_idx=np.array([[0, 0]]), k_idx=np.array([[2, 0]])
)
_LANES = SimpleNamespace(
    batch_size=2,
    bq_sz=16,
    bkv_sz=128,
    serve=SimpleNamespace(
        skip_kv_update=False, attention_scope=configs.AttentionScope.CACHE_ONLY
    ),
)


def test_stitch_metadata_reads_no_scalar_at_a_padded_lane():
    meta = kernel.fetch_stitch_metadata(
        0,
        _PADDED_STEP,
        _UncheckedScalars([0, 4, 8]),  # cu_q_lens
        _UncheckedScalars([7, 300]),  # kv_cache_lens
        _UncheckedScalars([4, 4]),  # kv_new_lens
        cfgs=_LANES,
    )
    # Lane 0: KV tokens 256..303 are 44 cached and 4 new ones; the new ones
    # start at query 4 of the step. The padded lane gets zeros.
    assert [int(x) for x in meta.bkv_sz_frm_cache] == [44, 0]
    assert [int(x) for x in meta.bkv_sz_frm_new] == [4, 0]
    assert [int(x) for x in meta.new_kv_len_start] == [4, 0]


def test_compute_metadata_reads_no_scalar_at_a_padded_lane():
    meta = kernel.fetch_compute_metadata(
        0,
        _PADDED_STEP,
        _UncheckedScalars([7, 300]),  # q_offsets
        _UncheckedScalars([7, 300]),  # kv_cache_lens (read by CACHE_ONLY)
        cfgs=_LANES,
    )
    assert [int(x) for x in meta.causal_offset] == [256 - 300, 0]
    assert meta.local_k_end is not None
    assert [int(x) for x in meta.local_k_end] == [300 - 256, 0]


@pytest.mark.parametrize(("num_seqs", "warns"), [(8, False), (1024, True)])
def test_a_worst_case_past_the_cap_warns_at_trace_time(monkeypatch, num_seqs, warns):
    """1M-token block tables: 8 sequences fit the HBM schedule; 1024 do not,
    and the wrapper says so once while tracing instead of dropping steps
    silently."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    calls = []
    monkeypatch.setattr(
        wrapper,
        "logger",
        SimpleNamespace(warning_once=lambda msg, *args: calls.append((msg, args))),
    )
    pages_per_seq, page, tokens = 8192, 128, 1024
    kv_shape = wrapper.get_kv_cache_shape(
        num_seqs * pages_per_seq, page, 1, 256, jnp.float8_e4m3fn
    )

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    jax.make_jaxpr(
        lambda *a: wrapper.ragged_paged_attention(*a, sm_scale=1 / 16, k_scale=1.0)
    )(
        spec((tokens, 4, 256), jnp.bfloat16),
        spec((tokens, 1, 256), jnp.float8_e4m3fn),
        spec((tokens, 1, 256), jnp.float8_e4m3fn),
        spec(kv_shape, jnp.float8_e4m3fn),
        spec((num_seqs,), jnp.int32),
        spec((num_seqs * pages_per_seq,), jnp.int32),
        spec((num_seqs + 1,), jnp.int32),
        spec((3,), jnp.int32),
    )
    assert bool(calls) == warns, calls
    for msg, (_, need, _, cap) in calls:
        assert need > cap == configs.MAX_SCHEDULE_CHUNKS
        assert "the worst-case batch for this shape needs" in msg


def _traced_configs(num_q_heads, num_seqs, pages_per_seq, tokens, **call_kwargs):
    """The configs of the kernel calls the wrapper traces on TPU7x, in
    order, for `tokens` bf16 queries of `num_q_heads` heads and an fp8 cache
    of one KV head of 256 in `num_seqs` slots of `pages_per_seq` pages of
    128, with `call_kwargs`. It traces the wrapper's own body (not its jit
    cache), so every call reaches generate_rpa_metadata."""
    traced = []
    generate = schedule.generate_rpa_metadata

    def spy(*args, cfgs, **kwargs):
        traced.append(cfgs)
        return generate(*args, cfgs=cfgs, **kwargs)

    layout = call_kwargs.get("kv_layout", configs.KVLayout.HEAD_ALONG_SUBLANE)
    kv_shape = wrapper.get_kv_cache_shape(
        num_seqs * pages_per_seq, 128, 1, 256, jnp.float8_e4m3fn, kv_layout=layout
    )
    spec = jax.ShapeDtypeStruct
    body = inspect.unwrap(wrapper.ragged_paged_attention)
    with on_chip(), mock.patch.object(schedule, "generate_rpa_metadata", spy):
        jax.make_jaxpr(
            lambda *a: body(*a, sm_scale=1 / 16, k_scale=1.0, **call_kwargs)
        )(
            spec((tokens, num_q_heads, 256), jnp.bfloat16),
            spec((tokens, 1, 256), jnp.float8_e4m3fn),
            spec((tokens, 1, 256), jnp.float8_e4m3fn),
            spec(kv_shape, jnp.float8_e4m3fn),
            spec((num_seqs,), jnp.int32),
            spec((num_seqs * pages_per_seq,), jnp.int32),
            spec((num_seqs + 1,), jnp.int32),
            spec((3,), jnp.int32),
        )
    return traced


@pytest.mark.parametrize(
    ("num_seqs", "decode_query_size", "causal"),
    [
        pytest.param(8, 1, True, id="8-1"),
        pytest.param(1024, 1, True, id="1024-1"),
        pytest.param(1024, 4, True, id="1024-4"),
        pytest.param(8, 1, False, id="8-1-non-causal"),
        pytest.param(1024, 1, False, id="1024-1-non-causal"),
    ],
)
def test_schedule_capacity_is_the_hbm_schedule_where_a_step_can_overflow(
    num_seqs, decode_query_size, causal
):
    """The runner bounds a step by schedule_capacity's pairs. For 1,024
    sequences of 1M-token block tables, a shape past the cap, they are
    exactly the pairs the traced call's HBM schedule holds, with its tiles,
    also with 4-token verify windows in the DECODE kernel, and for a
    non-causal call, whose MIXED schedule doubles the serving multiplier
    and is still at the cap. For 8 sequences, whose worst case fits, they
    cover that worst case, so no step that fits is refused."""
    pages_per_seq, page = 8192, 128
    traced = _traced_configs(
        4,
        num_seqs,
        pages_per_seq,
        1024,
        decode_query_size=decode_query_size,
        use_causal_mask=causal,
    )
    assert [cfgs.mode for cfgs in traced] == [
        configs.RpaCase.DECODE,
        configs.RpaCase.MIXED,
    ]
    for cfgs in traced:
        with on_chip():
            pairs, bq, bkv = wrapper.schedule_capacity(
                mode=cfgs.mode,
                num_q_heads=4,
                num_kv_heads=1,
                head_dim=256,
                num_seqs=num_seqs,
                pages_per_seq=pages_per_seq,
                page_size=page,
                dtype_q=jnp.bfloat16,
                dtype_kv=jnp.float8_e4m3fn,
                decode_query_size=decode_query_size,
            )
            lanes = cfgs.max_steps_ub * cfgs.batch_size
            held = cfgs.max_schedule_size_multiplier * lanes
            worst = configs.worst_case_schedule_chunks(cfgs) * lanes
        assert (bq, bkv) == (cfgs.bq_sz, cfgs.bkv_sz)
        if num_seqs == 1024:
            assert worst > held == configs.MAX_SCHEDULE_CHUNKS * lanes
            assert pairs == held
        else:
            assert worst <= held <= pairs


@pytest.mark.parametrize(
    ("tuned_tiles", "decode_batch_size", "tokens"),
    [(True, 4, 1024), (True, 8, 512), (False, 4, 1024)],
    ids=["tuned-4-lanes", "tuned-512-tokens", "4-lanes"],
)
def test_schedule_capacity_plans_the_calls_tuned_tiles_and_lanes(
    tuned_tiles, decode_batch_size, tokens
):
    """A layer whose kernel runs with tuned_tiles or another
    decode_batch_size gets other tiles and lanes than the defaults, so a
    caller that sizes a check with schedule_capacity must give it the same
    tile_options.
    At 1,024 sequences of 1M-token block tables, where the HBM schedule of
    either mode is at the cap, schedule_capacity given the call's options
    and token count returns the traced call's tiles and exactly its HBM
    schedule's pairs, and the defaults' capacity differs."""
    num_seqs, pages_per_seq, page = 1024, 8192, 128
    layout = configs.KVLayout.SEQ_ALONG_LANE
    options = configs.TileOptions(
        decode_batch_size=decode_batch_size, tuned_tiles=tuned_tiles
    )
    traced = _traced_configs(
        4, num_seqs, pages_per_seq, tokens, kv_layout=layout, tile_options=options
    )
    assert [cfgs.mode for cfgs in traced] == [
        configs.RpaCase.DECODE,
        configs.RpaCase.MIXED,
    ]
    shape = dict(
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=256,
        num_seqs=num_seqs,
        pages_per_seq=pages_per_seq,
        page_size=page,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        kv_layout=layout,
    )
    with on_chip():
        planned = [
            wrapper.schedule_capacity(
                mode=cfgs.mode, tile_options=options, total_q_tokens=tokens, **shape
            )
            for cfgs in traced
        ]
        default = [
            wrapper.schedule_capacity(mode=cfgs.mode, **shape) for cfgs in traced
        ]
        lanes = [cfgs.max_steps_ub * cfgs.batch_size for cfgs in traced]
        multipliers = [cfgs.max_schedule_size_multiplier for cfgs in traced]
    assert multipliers == [configs.MAX_SCHEDULE_CHUNKS] * 2
    for (pairs, bq, bkv), cfgs, held in zip(planned, traced, lanes, strict=True):
        assert (bq, bkv) == (cfgs.bq_sz, cfgs.bkv_sz)
        assert pairs == configs.MAX_SCHEDULE_CHUNKS * held
    assert planned != default


def test_a_tuned_plan_holds_for_calls_of_no_more_tokens():
    """With the tuned tiles, schedule_capacity clamps the MIXED query tile
    to total_q_tokens, so its count holds for calls of no more tokens. On
    TPU7x, with 6 q / 1 KV head of 256, bf16 queries and an fp8
    SEQ_ALONG_LANE cache in pages of 128, traced calls of 512 and 1,024
    tokens take query tiles of 512 and 768 (KV tile 768). A plan at 1,024
    tokens counts every row of either call as that call schedules it. A plan
    at 512 tokens counts 3 pairs for 1,000 tokens behind 1, which the
    1,024-token call schedules in 4, so it does not hold for that call. A
    plan at 0 tokens has one MXU width (256), which divides both calls'
    query tiles, and counts no fewer pairs than either call schedules for
    any of its rows."""
    q_heads, num_seqs, pages_per_seq, page = 6, 8, 64, 128
    layout = configs.KVLayout.SEQ_ALONG_LANE
    tuned = configs.TileOptions(tuned_tiles=True)
    tiles = {}
    for tokens in (512, 1024):
        traced = _traced_configs(
            q_heads,
            num_seqs,
            pages_per_seq,
            tokens,
            kv_layout=layout,
            tile_options=tuned,
        )
        (mixed,) = [c for c in traced if c.mode == configs.RpaCase.MIXED]
        tiles[tokens] = (mixed.bq_sz, mixed.bkv_sz)
    assert tiles == {512: (512, 768), 1024: (768, 768)}

    def planned(tokens):
        with on_chip():
            _, bq, bkv = wrapper.schedule_capacity(
                mode=configs.RpaCase.MIXED,
                num_q_heads=q_heads,
                num_kv_heads=1,
                head_dim=256,
                num_seqs=num_seqs,
                pages_per_seq=pages_per_seq,
                page_size=page,
                dtype_q=jnp.bfloat16,
                dtype_kv=jnp.float8_e4m3fn,
                kv_layout=layout,
                tile_options=tuned,
                total_q_tokens=tokens,
            )
        return bq, bkv

    # (new tokens, KV length) of causal rows, each as long as a call allows.
    rows = {
        512: [(512, 512), (500, 501), (300, 2048), (257, 8192)],
        1024: [(1024, 1024), (1000, 1001), (769, 4096), (600, 8000)],
    }

    def count(row, bq, bkv):
        return schedule_pairs([row[0]], [row[1]], bq, bkv)

    t1, t2 = 512, 1024
    assert planned(t2) == tiles[t2]
    for tokens in (t1, t2):
        for row in rows[tokens]:
            assert count(row, *planned(t2)) == count(row, *tiles[tokens])
    assert planned(t1) == tiles[t1]
    assert count((1000, 1001), *planned(t1)) == 3
    assert count((1000, 1001), *tiles[t2]) == 4
    assert planned(0) == (256, 768)
    for tokens in (t1, t2):
        for row in rows[tokens]:
            assert count(row, *planned(0)) >= count(row, *tiles[tokens])
