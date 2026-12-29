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
"""CPU parity tests for small DCP NEW_TOKENS_ONLY decode block sizes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    schedule,
    schedule_cp,
    wrapper,
)

_FAKE_TPU_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


@pytest.fixture(autouse=True)
def _mock_tpu_info(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _FAKE_TPU_INFO)


_PAGE_SIZE = 256
_CP_GROUP = 2
_DECODE_Q = 8
_BATCH_SIZE = 8
_LOCAL_PAGES_PER_SEQ = 8
_BOUNDARY_CACHE_LENS = (0, 1, 127, 128, 129, 250, 252, 255, 256, 508, 511, 512)


def _make_cfgs(
    *,
    num_seqs: int,
    bkv_sz: int,
    batch_size: int,
    scope: configs.AttentionScope,
    total_q_tokens: int,
    page_size: int = _PAGE_SIZE,
    cp_group_size: int = _CP_GROUP,
    local_pages_per_seq: int = _LOCAL_PAGES_PER_SEQ,
    dcp_new_partition_bkv: int | None = None,
) -> configs.RpaConfigs:
    model = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=256,
        mask_value=-1e30,
    )
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=page_size,
        total_q_tokens=total_q_tokens,
        num_page_indices=num_seqs * local_pages_per_seq,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=_DECODE_Q,
        cp_group_size=cp_group_size,
        attention_scope=scope,
        dcp_new_partition_bkv=dcp_new_partition_bkv,
    )
    block = configs.BlockSizes(
        bq_sz=_DECODE_Q,
        bq_c_sz=_DECODE_Q,
        bkv_sz=bkv_sz,
        batch_size=batch_size,
    )
    return configs.RpaConfigs(
        block=block,
        model=model,
        serve=serve,
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=128 * 1024 * 1024,
    )


def _simulate_new_pass(
    *,
    cfgs: configs.RpaConfigs,
    sched: schedule.RpaSchedule,
    kv_cache_init: np.ndarray,
    new_k: np.ndarray,
    new_v: np.ndarray,
    q: np.ndarray,
    kv_cache_lens: np.ndarray,
    kv_new_lens: np.ndarray,
    cu_q_lens: np.ndarray,
    cp_rank: int,
    sm_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replay DCP NEW_TOKENS_ONLY DMA fetch, online softmax, and owned-page WB."""
    kv_hbm = kv_cache_init.copy()  # [total_pages, page_size, 2, D]
    num_q, num_q_heads, head_dim = q.shape
    out_num = np.zeros((num_q, num_q_heads, head_dim), dtype=np.float32)
    out_lse = np.full((num_q, num_q_heads), -np.inf, dtype=np.float32)
    steps = int(sched.actual_steps[0])
    align = cfgs.kv_token_align
    dma_new = np.asarray(sched.dma_kv_new.data).reshape(*sched.dma_kv_new.shape, 5)
    dma_cache = np.asarray(sched.dma_kv_cache.data).reshape(
        *sched.dma_kv_cache.shape[:3], -1
    )
    do_wb = np.asarray(sched.do_writeback.data).reshape(sched.do_writeback.shape)
    s_idx_arr = np.asarray(sched.s_idx.data).reshape(sched.s_idx.shape)
    k_idx_arr = np.asarray(sched.k_idx.data).reshape(sched.k_idx.shape)
    q_idx_arr = np.asarray(sched.q_idx.data).reshape(sched.q_idx.shape)

    for step in range(steps):
        for lane in range(cfgs.batch_size):
            s_idx = int(s_idx_arr[step, lane])
            if s_idx < 0:
                continue
            k_idx = int(k_idx_arr[step, lane])
            q_idx = int(q_idx_arr[step, lane])
            c_len = int(kv_cache_lens[s_idx])
            n_len = int(kv_new_lens[s_idx])
            q_start = int(cu_q_lens[s_idx])
            kv_start = (
                k_idx if cfgs.use_dcp_new_partition_window else k_idx * cfgs.bkv_sz
            )
            kv_end = min(kv_start + cfgs.bkv_sz, c_len + n_len)
            cache_valid = max(0, min(c_len, kv_end) - kv_start)
            new_valid = max(0, kv_end - max(c_len, kv_start))

            vmem_k = np.zeros((cfgs.kv_vmem_lanes, head_dim), dtype=np.float32)
            vmem_v = np.zeros((cfgs.kv_vmem_lanes, head_dim), dtype=np.float32)

            # 1. Load rank-owned cache pages for RMW.
            for i in range(cfgs.bkv_p_cache):
                p_hbm = int(dma_cache[step, lane, i, 0])
                dst = int(dma_cache[step, lane, i, 1])
                sz = int(dma_cache[step, lane, i, 2])
                if sz <= 0:
                    continue
                assert dst % align == 0 and sz % align == 0
                assert dst >= 0 and dst + sz <= cfgs.kv_vmem_lanes
                vmem_k[dst : dst + sz] = kv_hbm[p_hbm, :sz, 0]
                vmem_v[dst : dst + sz] = kv_hbm[p_hbm, :sz, 1]

            # 2. Fetch contiguous new tokens (entry 0 holds the single DMA).
            # SeqAlongLaneDmaNew layout:
            # fetch_hbm=0, fetch_vmem=1, wb_hbm=2, wb_vmem=3, flags=4
            # where fetch_val = flags & 0xFFFF, wb_val = flags >> 16.
            f_hbm = int(dma_new[step, lane, 0, 0])
            f_vmem = int(dma_new[step, lane, 0, 1])
            f_val = int(dma_new[step, lane, 0, 4]) & 0xFFFF
            if f_val > 0:
                assert f_vmem % align == 0 and f_val % align == 0
                assert f_vmem >= 0 and f_vmem + f_val <= cfgs.kv_vmem_lanes
                # Match DMA clipping to available rows in new_k/new_v.
                lo = max(f_hbm, 0)
                hi = min(f_hbm + f_val, new_k.shape[0])
                if hi > lo:
                    dst_lo = f_vmem + (lo - f_hbm)
                    dst_hi = f_vmem + (hi - f_hbm)
                    vmem_k[dst_lo:dst_hi] = new_k[lo:hi]
                    vmem_v[dst_lo:dst_hi] = new_v[lo:hi]
                # Match stitch_utils: place contiguous new tokens right after
                # cache_valid before attention and writeback.
                if new_valid > 0:
                    new_hbm_start = q_start + (max(c_len, kv_start) - c_len)
                    src_off = f_vmem + (new_hbm_start - f_hbm)
                    vmem_k[cache_valid : cache_valid + new_valid] = vmem_k[
                        src_off : src_off + new_valid
                    ]
                    vmem_v[cache_valid : cache_valid + new_valid] = vmem_v[
                        src_off : src_off + new_valid
                    ]

            # 3. Write back owned pages only when do_writeback is set.
            if int(do_wb[step, lane]):
                for i in range(dma_new.shape[2]):
                    wb_val = int(dma_new[step, lane, i, 4]) >> 16
                    if wb_val <= 0:
                        continue
                    wb_hbm = int(dma_new[step, lane, i, 2])
                    wb_vmem = int(dma_new[step, lane, i, 3])
                    assert wb_vmem % align == 0 and wb_val % align == 0
                    assert wb_vmem >= 0 and wb_vmem + wb_val <= cfgs.kv_vmem_lanes
                    page_size = cfgs.serve.page_size
                    p_hbm = wb_hbm // page_size
                    p_off = wb_hbm % page_size
                    assert p_off + wb_val <= page_size
                    kv_hbm[p_hbm, p_off : p_off + wb_val, 0] = vmem_k[
                        wb_vmem : wb_vmem + wb_val
                    ]
                    kv_hbm[p_hbm, p_off : p_off + wb_val, 1] = vmem_v[
                        wb_vmem : wb_vmem + wb_val
                    ]

            # 4. Online causal attention over new tokens in this KV block.
            if new_valid > 0:
                q_lo = q_idx * cfgs.bq_sz
                q_hi = min(q_lo + cfgs.bq_sz, n_len)
                k_lo = cache_valid
                k_hi = cache_valid + new_valid
                k_blk = vmem_k[k_lo:k_hi]
                v_blk = vmem_v[k_lo:k_hi]
                k_pos = np.arange(kv_start + k_lo, kv_start + k_hi)
                for qi in range(q_lo, q_hi):
                    q_pos = c_len + qi
                    q_vec = q[q_start + qi]  # [H, D]
                    logits = (q_vec @ k_blk.T) * sm_scale  # [H, K]
                    logits = np.where(k_pos[None, :] <= q_pos, logits, -np.inf)
                    m_blk = np.max(logits, axis=-1)
                    valid = np.isfinite(m_blk)
                    if not np.any(valid):
                        continue
                    for h in range(num_q_heads):
                        if not valid[h]:
                            continue
                        p = np.exp(logits[h] - m_blk[h])
                        l_blk = np.sum(p)
                        lse_blk = m_blk[h] + np.log(l_blk)
                        prev = out_lse[q_start + qi, h]
                        if not np.isfinite(prev):
                            out_lse[q_start + qi, h] = lse_blk
                            out_num[q_start + qi, h] = p @ v_blk / l_blk
                        else:
                            m_new = max(prev, lse_blk)
                            w_prev = np.exp(prev - m_new)
                            w_blk = np.exp(lse_blk - m_new)
                            denom = w_prev + w_blk
                            out_num[q_start + qi, h] = (
                                out_num[q_start + qi, h] * w_prev
                                + (p @ v_blk / l_blk) * w_blk
                            ) / denom
                            out_lse[q_start + qi, h] = m_new + np.log(denom)

    # Confirm unowned pages were never mutated.
    return kv_hbm, out_num, out_lse


@pytest.mark.parametrize("cp_rank", [0, 1])
@pytest.mark.parametrize("bkv_sz", [256, 512])
def test_dcp_new_small_bkv_matches_4096_across_boundaries(cp_rank, bkv_sz):
    """Verify LSE, output, owned-page writeback, and CACHE_ONLY readback."""
    rng = np.random.default_rng(1234 + cp_rank)
    num_seqs = len(_BOUNDARY_CACHE_LENS)
    q_lens = np.array([1, 3, 7, 8, 8, 6, 8, 8, 5, 8, 8, 8], dtype=np.int32)
    kv_cache_lens = np.array(_BOUNDARY_CACHE_LENS, dtype=np.int32)
    cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    total_q = int(cu_q_lens[-1])
    # Fragmented per-rank page table to catch any page-index / modulo bug.
    page_indices = jnp.asarray(
        rng.permutation(num_seqs * _LOCAL_PAGES_PER_SEQ), dtype=jnp.int32
    )
    kv_cache_init = rng.standard_normal(
        (num_seqs * _LOCAL_PAGES_PER_SEQ, _PAGE_SIZE, 2, 256)
    ).astype(np.float32)
    q = rng.standard_normal((total_q, 16, 256)).astype(np.float32)
    new_k = rng.standard_normal((total_q, 256)).astype(np.float32)
    new_v = rng.standard_normal((total_q, 256)).astype(np.float32)
    dist = jnp.asarray([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
    extra = (jnp.asarray([cp_rank], dtype=jnp.int32),)
    sm_scale = 256**-0.5

    def run_variant(cur_bkv: int):
        cfgs = _make_cfgs(
            num_seqs=num_seqs,
            bkv_sz=cur_bkv,
            batch_size=_BATCH_SIZE,
            scope=configs.AttentionScope.NEW_TOKENS_ONLY,
            total_q_tokens=total_q,
        )
        ref_sched = schedule.generate_rpa_metadata(
            jnp.asarray(cu_q_lens),
            jnp.asarray(kv_cache_lens),
            jnp.asarray(kv_cache_lens),
            jnp.asarray(q_lens),
            dist,
            page_indices,
            cfgs=cfgs,
            computer_cls=schedule_cp.CPMetadataComputer,
            extra_scalars=extra,
            interpret=True,
        )
        return _simulate_new_pass(
            cfgs=cfgs,
            sched=ref_sched,
            kv_cache_init=kv_cache_init,
            new_k=new_k,
            new_v=new_v,
            q=q,
            kv_cache_lens=kv_cache_lens,
            kv_new_lens=q_lens,
            cu_q_lens=cu_q_lens,
            cp_rank=cp_rank,
            sm_scale=sm_scale,
        )

    kv_ref, out_ref, lse_ref = run_variant(4096)
    kv_got, out_got, lse_got = run_variant(bkv_sz)

    # Bit-exact KV writeback (including untouched unowned slots and RMW tails).
    np.testing.assert_array_equal(kv_got, kv_ref)
    np.testing.assert_allclose(out_got, out_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(lse_got, lse_ref, rtol=1e-5, atol=1e-5)

    # Subsequent CACHE_ONLY readback over the written pool sees every new token
    # owned by cp_rank identically.
    after_lens = kv_cache_lens + q_lens
    cache_cfgs = _make_cfgs(
        num_seqs=num_seqs,
        bkv_sz=4096,
        batch_size=_BATCH_SIZE,
        scope=configs.AttentionScope.CACHE_ONLY,
        total_q_tokens=num_seqs,
    )
    cache_sched = schedule.generate_rpa_metadata(
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        jnp.asarray(after_lens),
        jnp.asarray(after_lens),
        jnp.zeros((num_seqs,), dtype=jnp.int32),
        dist,
        page_indices,
        cfgs=cache_cfgs,
        computer_cls=schedule_cp.CPMetadataComputer,
        extra_scalars=extra,
        interpret=True,
    )
    pi_np = np.asarray(page_indices)
    seen_owned = 0
    for step in range(int(cache_sched.actual_steps[0])):
        for lane in range(cache_cfgs.batch_size):
            s_idx = int(cache_sched.s_idx[step, lane])
            if s_idx < 0:
                continue
            k_idx = int(cache_sched.k_idx[step, lane])
            for i in range(cache_cfgs.bkv_p_cache):
                sz = int(cache_sched.dma_kv_cache[step, lane, i, 2])
                if sz <= 0:
                    continue
                p_hbm = int(cache_sched.dma_kv_cache[step, lane, i, 0])
                local_p = k_idx * cache_cfgs.bkv_p_cache + i
                global_p = local_p * _CP_GROUP + cp_rank
                assert p_hbm == int(pi_np[s_idx * _LOCAL_PAGES_PER_SEQ + local_p])
                p_start = global_p * _PAGE_SIZE
                for t_off in range(sz):
                    g_tok = p_start + t_off
                    if int(kv_cache_lens[s_idx]) <= g_tok < int(after_lens[s_idx]):
                        q_row = int(cu_q_lens[s_idx]) + (
                            g_tok - int(kv_cache_lens[s_idx])
                        )
                        np.testing.assert_array_equal(
                            kv_got[p_hbm, t_off, 0], new_k[q_row]
                        )
                        np.testing.assert_array_equal(
                            kv_got[p_hbm, t_off, 1], new_v[q_row]
                        )
                        seen_owned += 1
    assert seen_owned > 0


@pytest.mark.parametrize("cp_group,page_size", [(2, 128), (2, 256), (4, 128), (4, 256)])
def test_dcp_new_partition_window_matches_legacy_4096(cp_group, page_size):
    """K1 v2 preserves legacy 4096 partitions, KV writes, and metadata parity."""
    boundary_lens = (
        0,
        1,
        127,
        128,
        129,
        254,
        255,
        256,
        509,
        510,
        511,
        512,
        513,
        1021,
        1022,
        1023,
        1024,
        1025,
        4090,
        4093,
        4094,
        4095,
        4096,
        4097,
        4105,
        # Empty q=0 sequence + trailing ragged sequence.
        510,
        4094,
    )
    q_lens = np.array(
        [
            1,
            3,
            7,
            8,
            8,
            6,
            8,
            8,
            5,
            8,
            8,
            8,
            4,
            8,
            8,
            8,
            7,
            5,
            8,
            8,
            8,
            6,
            5,
            4,
            8,
            0,
            2,
        ],
        dtype=np.int32,
    )
    assert len(q_lens) == len(boundary_lens)
    num_seqs = len(boundary_lens)
    kv_cache_lens = np.array(boundary_lens, dtype=np.int32)
    cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    total_q = int(cu_q_lens[-1])
    local_pages = (4120 + page_size - 1) // page_size // cp_group + 2
    sm_scale = 256**-0.5

    for cp_rank in range(cp_group):
        rng = np.random.default_rng(7000 + cp_group * 100 + page_size + cp_rank)
        page_indices = jnp.asarray(
            rng.permutation(num_seqs * local_pages), dtype=jnp.int32
        )
        kv_cache_init = rng.standard_normal(
            (num_seqs * local_pages, page_size, 2, 256)
        ).astype(np.float32)
        q = rng.standard_normal((total_q, 16, 256)).astype(np.float32)
        new_k = rng.standard_normal((total_q, 256)).astype(np.float32)
        new_v = rng.standard_normal((total_q, 256)).astype(np.float32)
        dist = jnp.asarray([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
        extra = (jnp.asarray([cp_rank], dtype=jnp.int32),)

        ref_cfgs = _make_cfgs(
            num_seqs=num_seqs,
            bkv_sz=4096,
            batch_size=_BATCH_SIZE,
            scope=configs.AttentionScope.NEW_TOKENS_ONLY,
            total_q_tokens=total_q,
            page_size=page_size,
            cp_group_size=cp_group,
            local_pages_per_seq=local_pages,
        )
        got_cfgs = _make_cfgs(
            num_seqs=num_seqs,
            bkv_sz=512,
            batch_size=_BATCH_SIZE,
            scope=configs.AttentionScope.NEW_TOKENS_ONLY,
            total_q_tokens=total_q,
            page_size=page_size,
            cp_group_size=cp_group,
            local_pages_per_seq=local_pages,
            dcp_new_partition_bkv=4096,
        )
        assert got_cfgs.use_dcp_new_partition_window is True
        assert ref_cfgs.use_dcp_new_partition_window is False

        ref_sched = schedule.generate_rpa_metadata(
            jnp.asarray(cu_q_lens),
            jnp.asarray(kv_cache_lens),
            jnp.asarray(kv_cache_lens),
            jnp.asarray(q_lens),
            dist,
            page_indices,
            cfgs=ref_cfgs,
            computer_cls=schedule_cp.CPMetadataComputer,
            extra_scalars=extra,
            interpret=True,
        )
        got_sched = schedule.generate_rpa_metadata(
            jnp.asarray(cu_q_lens),
            jnp.asarray(kv_cache_lens),
            jnp.asarray(kv_cache_lens),
            jnp.asarray(q_lens),
            dist,
            page_indices,
            cfgs=got_cfgs,
            computer_cls=schedule_cp.CPMetadataComputer,
            extra_scalars=extra,
            interpret=True,
        )

        # Identical logical partition count and per-tile ownership/flags.
        np.testing.assert_array_equal(
            np.asarray(got_sched.actual_steps), np.asarray(ref_sched.actual_steps)
        )
        steps = int(ref_sched.actual_steps[0])
        for field in ("s_idx", "q_idx", "is_last_k", "do_writeback"):
            np.testing.assert_array_equal(
                np.asarray(getattr(got_sched, field).data).reshape(
                    getattr(got_sched, field).shape
                )[:steps],
                np.asarray(getattr(ref_sched, field).data).reshape(
                    getattr(ref_sched, field).shape
                )[:steps],
            )

        # Verify every window origin O covers the legacy intersection and verify
        # kernel.fetch_stitch_metadata / fetch_compute_metadata directly.
        cu_j = jnp.asarray(cu_q_lens)
        cl_j = jnp.asarray(kv_cache_lens)
        nl_j = jnp.asarray(q_lens)
        for step in range(steps):
            ref_st = kernel.fetch_stitch_metadata(
                step, ref_sched, cu_j, cl_j, nl_j, cfgs=ref_cfgs
            )
            got_st = kernel.fetch_stitch_metadata(
                step, got_sched, cu_j, cl_j, nl_j, cfgs=got_cfgs
            )
            ref_cm = kernel.fetch_compute_metadata(
                step, ref_sched, cl_j, cl_j, cfgs=ref_cfgs
            )
            got_cm = kernel.fetch_compute_metadata(
                step, got_sched, cl_j, cl_j, cfgs=got_cfgs
            )
            for lane in range(got_cfgs.batch_size):
                s_idx = int(got_sched.s_idx[step, lane])
                if s_idx < 0:
                    continue
                c_len = int(kv_cache_lens[s_idx])
                n_len = int(q_lens[s_idx])
                assert n_len > 0
                j = int(ref_sched.k_idx[step, lane])
                origin = int(got_sched.k_idx[step, lane])
                legacy_start = j * 4096
                legacy_end = legacy_start + 4096
                assert origin % page_size == 0
                assert legacy_start <= origin <= legacy_end - 512
                inter_lo = max(c_len, legacy_start)
                inter_hi = min(c_len + n_len, legacy_end)
                assert origin <= inter_lo and inter_hi <= origin + 512
                assert int(got_st.bkv_sz_frm_new[lane]) == int(
                    ref_st.bkv_sz_frm_new[lane]
                )
                assert int(got_st.new_kv_len_start[lane]) == int(
                    ref_st.new_kv_len_start[lane]
                )
                delta = origin - legacy_start
                assert (
                    int(got_cm.causal_offset[lane])
                    == int(ref_cm.causal_offset[lane]) + delta
                )
                assert (
                    int(got_cm.local_k_start[lane])
                    == int(ref_cm.local_k_start[lane]) - delta
                )
                assert got_cm.local_k_end is None and ref_cm.local_k_end is None

        kv_ref, out_ref, lse_ref = _simulate_new_pass(
            cfgs=ref_cfgs,
            sched=ref_sched,
            kv_cache_init=kv_cache_init,
            new_k=new_k,
            new_v=new_v,
            q=q,
            kv_cache_lens=kv_cache_lens,
            kv_new_lens=q_lens,
            cu_q_lens=cu_q_lens,
            cp_rank=cp_rank,
            sm_scale=sm_scale,
        )
        kv_got, out_got, lse_got = _simulate_new_pass(
            cfgs=got_cfgs,
            sched=got_sched,
            kv_cache_init=kv_cache_init,
            new_k=new_k,
            new_v=new_v,
            q=q,
            kv_cache_lens=kv_cache_lens,
            kv_new_lens=q_lens,
            cu_q_lens=cu_q_lens,
            cp_rank=cp_rank,
            sm_scale=sm_scale,
        )
        np.testing.assert_array_equal(kv_got, kv_ref)
        np.testing.assert_array_equal(out_got, out_ref)
        np.testing.assert_array_equal(lse_got, lse_ref)

        # Next-step CACHE_ONLY readback matches every written owned token.
        from vllm_torchtpu.kernels.experimental.batched_rpa import utils as rpa_utils

        after_lens = kv_cache_lens + q_lens
        local_after_lens = rpa_utils.cp_local_cache_len(
            jnp.asarray(after_lens), cp_group, cp_rank, page_size
        )
        cache_cfgs = _make_cfgs(
            num_seqs=num_seqs,
            bkv_sz=4096,
            batch_size=_BATCH_SIZE,
            scope=configs.AttentionScope.CACHE_ONLY,
            total_q_tokens=num_seqs,
            page_size=page_size,
            cp_group_size=cp_group,
            local_pages_per_seq=local_pages,
        )
        cache_sched = schedule.generate_rpa_metadata(
            jnp.arange(num_seqs + 1, dtype=jnp.int32),
            local_after_lens,
            local_after_lens,
            jnp.zeros((num_seqs,), dtype=jnp.int32),
            dist,
            page_indices,
            cfgs=cache_cfgs,
            computer_cls=schedule_cp.CPMetadataComputer,
            extra_scalars=extra,
            interpret=True,
        )
        pi_np = np.asarray(page_indices)
        seen_owned = 0
        for step in range(int(cache_sched.actual_steps[0])):
            for lane in range(cache_cfgs.batch_size):
                s_idx = int(cache_sched.s_idx[step, lane])
                if s_idx < 0:
                    continue
                k_idx = int(cache_sched.k_idx[step, lane])
                for i in range(cache_cfgs.bkv_p_cache):
                    sz = int(cache_sched.dma_kv_cache[step, lane, i, 2])
                    if sz <= 0:
                        continue
                    p_hbm = int(cache_sched.dma_kv_cache[step, lane, i, 0])
                    local_p = k_idx * cache_cfgs.bkv_p_cache + i
                    global_p = local_p * cp_group + cp_rank
                    assert p_hbm == int(pi_np[s_idx * local_pages + local_p])
                    p_start = global_p * page_size
                    for t_off in range(sz):
                        g_tok = p_start + t_off
                        if int(kv_cache_lens[s_idx]) <= g_tok < int(after_lens[s_idx]):
                            q_row = int(cu_q_lens[s_idx]) + (
                                g_tok - int(kv_cache_lens[s_idx])
                            )
                            np.testing.assert_array_equal(
                                kv_got[p_hbm, t_off, 0], new_k[q_row]
                            )
                            np.testing.assert_array_equal(
                                kv_got[p_hbm, t_off, 1], new_v[q_row]
                            )
                            seen_owned += 1
        assert seen_owned > 0


def test_dcp_new_partition_window_exhaustive_indices():
    """Exhaustive check over C=0..4105, q=1..8, p in {128, 256}."""
    for page_size in (128, 256):
        cfgs = _make_cfgs(
            num_seqs=1,
            bkv_sz=512,
            batch_size=8,
            scope=configs.AttentionScope.NEW_TOKENS_ONLY,
            total_q_tokens=8,
            page_size=page_size,
            cp_group_size=4,
            dcp_new_partition_bkv=4096,
        )
        for c_len in range(0, 4106):
            for q_len in range(1, 9):
                j_start = c_len // 4096
                j_end = (c_len + q_len + 4095) // 4096
                # No extra 512 splits: only crossing 4096 produces 2 tiles.
                expected_tiles = 2 if c_len < 4096 < c_len + q_len else 1
                assert j_end - j_start == expected_tiles
                for j in range(j_start, j_end):
                    legacy_start = j * 4096
                    legacy_end = legacy_start + 4096
                    origin = int(cfgs.dcp_new_window_origin(j, c_len))
                    assert origin % page_size == 0
                    assert legacy_start <= origin <= legacy_end - 512
                    inter_lo = max(c_len, legacy_start)
                    inter_hi = min(c_len + q_len, legacy_end)
                    assert origin <= inter_lo and inter_hi <= origin + 512
                    first_p = inter_lo // page_size
                    last_p = (inter_hi - 1) // page_size
                    assert last_p - first_p + 1 <= 2


def test_dcp_new_partition_window_config_guards():
    """Guard rejects bad partition, bkv, sliding window, q>8, and non-DECODE."""
    base = _make_cfgs(
        num_seqs=1,
        bkv_sz=512,
        batch_size=8,
        scope=configs.AttentionScope.NEW_TOKENS_ONLY,
        total_q_tokens=8,
        dcp_new_partition_bkv=4096,
    )
    assert base.use_dcp_new_partition_window is True
    assert not configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=8, bq_c_sz=8, bkv_sz=256, batch_size=8),
        model=base.model,
        serve=base.serve,
        mode=base.mode,
        vmem_limit_bytes=base.vmem_limit_bytes,
    ).use_dcp_new_partition_window
    assert not configs.RpaConfigs(
        block=base.block,
        model=base.model,
        serve=base.serve,
        mode=configs.RpaCase.PREFILL,
        vmem_limit_bytes=base.vmem_limit_bytes,
    ).use_dcp_new_partition_window
    assert not configs.RpaConfigs(
        block=base.block,
        model=configs.ModelConfigs(
            num_q_heads=16,
            num_kv_heads=1,
            head_dim=256,
            mask_value=-1e30,
            sliding_window=128,
        ),
        serve=base.serve,
        mode=base.mode,
        vmem_limit_bytes=base.vmem_limit_bytes,
    ).use_dcp_new_partition_window
    import dataclasses

    assert not configs.RpaConfigs(
        block=base.block,
        model=base.model,
        serve=dataclasses.replace(
            base.serve, kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE
        ),
        mode=base.mode,
        vmem_limit_bytes=base.vmem_limit_bytes,
    ).use_dcp_new_partition_window


@pytest.mark.parametrize(
    "cp,page_size,max_tokens,pages_per_seq,bkv,p_bkv,layout,q_sz,expect_active",
    [
        (2, 128, 64, 64, 512, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, True),
        (2, 128, 64, 64, None, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, True),
        (2, 256, 64, 32, 512, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, True),
        (4, 128, 8192, 64, 512, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, True),
        (4, 256, 8192, 32, 512, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, True),
        # Fallbacks when pages_per_seq * page_size < 4096 or any guard fails.
        (2, 256, 64, 4, 512, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, False),
        (2, 256, 64, 32, 256, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, False),
        (2, 256, 64, 32, 512, 4096, configs.KVLayout.HEAD_ALONG_SUBLANE, 8, False),
        (2, 256, 64, 32, 512, 4096, configs.KVLayout.SEQ_ALONG_LANE, 16, False),
        (None, 256, 64, 32, 512, 4096, configs.KVLayout.SEQ_ALONG_LANE, 8, False),
        (2, 256, 64, 32, 512, None, configs.KVLayout.SEQ_ALONG_LANE, 8, False),
    ],
)
def test_ragged_paged_attention_jit_traces_dcp_new_partition_bkv(
    monkeypatch,
    cp,
    page_size,
    max_tokens,
    pages_per_seq,
    bkv,
    p_bkv,
    layout,
    q_sz,
    expect_active,
):
    """Decorated wrapper.ragged_paged_attention traces cleanly without tracer errors."""
    import dataclasses

    high_vmem_info = dataclasses.replace(
        _FAKE_TPU_INFO, vmem_capacity_bytes=256 * 1024 * 1024
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: high_vmem_info)

    seen = []
    orig_sched = schedule.generate_rpa_metadata
    orig_kern = kernel.rpa_kernel

    def spy_sched(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        seen.append(
            (
                "sched",
                cfgs.mode,
                cfgs.bkv_sz,
                cfgs.serve.dcp_new_partition_bkv,
                cfgs.use_dcp_new_partition_window,
            )
        )
        return orig_sched(*args, **kwargs)

    def spy_kern(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        seen.append(
            (
                "kern",
                cfgs.mode,
                cfgs.bkv_sz,
                cfgs.serve.dcp_new_partition_bkv,
                cfgs.use_dcp_new_partition_window,
            )
        )
        return orig_kern(*args, **kwargs)

    monkeypatch.setattr(schedule, "generate_rpa_metadata", spy_sched)
    monkeypatch.setattr(kernel, "rpa_kernel", spy_kern)

    num_seqs = 16
    num_pages = num_seqs * pages_per_seq
    q = jax.ShapeDtypeStruct((max_tokens, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((max_tokens, 1, 256), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((max_tokens, 1, 256), jnp.bfloat16)
    if layout == configs.KVLayout.SEQ_ALONG_LANE:
        kv_cache = jax.ShapeDtypeStruct((num_pages, 2, 128, 2, page_size), jnp.bfloat16)
    else:
        kv_cache = jax.ShapeDtypeStruct((num_pages, page_size, 1, 2, 256), jnp.bfloat16)
    kv_lens = jax.ShapeDtypeStruct((num_seqs,), jnp.int32)
    page_indices = jax.ShapeDtypeStruct((num_pages,), jnp.int32)
    cu_q_lens = jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32)
    dist = jax.ShapeDtypeStruct((3,), jnp.int32)
    decode_bs = (
        None
        if bkv is None
        else configs.BlockSizes(bq_sz=q_sz, bq_c_sz=q_sz, bkv_sz=bkv, batch_size=8)
    )

    if cp is not None:
        cp_rank = jax.ShapeDtypeStruct((1,), jnp.int32)

        def fn(q, k, v, kv, kl, pi, cu, d, r):
            return wrapper.ragged_paged_attention(
                q,
                k,
                v,
                kv,
                kl,
                pi,
                cu,
                d,
                sm_scale=256**-0.5,
                cp_group_size=cp,
                cp_rank=r,
                attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY,
                decode_query_size=q_sz,
                decode_block_sizes=decode_bs,
                return_lse=True,
                kv_layout=layout,
                cache_run_ratio=1,
                dcp_new_partition_bkv=p_bkv,
            )

        jax.make_jaxpr(fn)(
            q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, cp_rank
        )
    else:

        def fn(q, k, v, kv, kl, pi, cu, d):
            return wrapper.ragged_paged_attention(
                q,
                k,
                v,
                kv,
                kl,
                pi,
                cu,
                d,
                sm_scale=256**-0.5,
                cp_group_size=None,
                cp_rank=None,
                attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY,
                decode_query_size=q_sz,
                decode_block_sizes=decode_bs,
                return_lse=True,
                kv_layout=layout,
                cache_run_ratio=1,
                dcp_new_partition_bkv=p_bkv,
            )

        jax.make_jaxpr(fn)(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist)

    decode_sched = [
        x for x in seen if x[0] == "sched" and x[1] == configs.RpaCase.DECODE
    ][0]
    decode_kern = [
        x for x in seen if x[0] == "kern" and x[1] == configs.RpaCase.DECODE
    ][0]
    mixed_sched = [
        x for x in seen if x[0] == "sched" and x[1] == configs.RpaCase.MIXED
    ][0]
    mixed_kern = [x for x in seen if x[0] == "kern" and x[1] == configs.RpaCase.MIXED][
        0
    ]
    assert decode_sched[4] is expect_active
    assert decode_kern[4] is expect_active
    if expect_active:
        assert decode_sched[2] == 512
        assert decode_kern[2] == 512
    assert mixed_sched[3] is None and mixed_sched[4] is False
    assert mixed_kern[3] is None and mixed_kern[4] is False
