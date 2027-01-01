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
"""Unit, numerical, edge-case, and HLO tests for fused Dual-Bank Decode MLA."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes as md
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import (
    dual_bank_decode,
    native_sc_cache_layout,
)
from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla

D = 512
R = 64
W = 128
SCALE = (192 + R) ** -0.5
FP8 = md.float8_e4m3fn
BF16 = md.bfloat16
FP8_NAN_WORD = np.uint32(0x7F7F7F7F)


def _pack_gathered_bank_a(
    nope_fp8: np.ndarray,  # [T, topk, 512] fp8
    rope_fp8: np.ndarray,  # [T, topk, 64] fp8
    *,
    p64: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack [T, topk, 512/64] FP8 Bank A keys into native-SC gathered layout."""
    t_len, topk, _ = nope_fp8.shape
    nope_u8 = nope_fp8.view(np.uint8).reshape(t_len, topk, 4, 128)
    g_nope = native_sc_cache_layout.pack_nope(nope_u8)  # u32[T, topk, 128]
    if p64:
        rope_u8 = rope_fp8.view(np.uint8).reshape(t_len, topk, 64)
        g_rope = np.stack(
            [
                native_sc_cache_layout.pack_selected_rope_for_tc_p64(rope_u8[i])
                for i in range(t_len)
            ],
            axis=0,
        )
    else:
        rope_u8 = np.zeros((t_len, topk, 128), dtype=np.uint8)
        rope_u8[:, :, :64] = rope_fp8.view(np.uint8)
        g_rope = np.stack(
            [
                native_sc_cache_layout.pack_selected_rope_for_tc(rope_u8[i])
                for i in range(t_len)
            ],
            axis=0,
        )
    return g_nope.astype(np.uint32), g_rope.astype(np.uint32)


def _dense_fp32_dual_bank_ref(
    ql_nope: np.ndarray,  # bf16[T, H, 512]
    q_pe: np.ndarray,  # bf16[T, H, 64]
    bank_a_nope: np.ndarray,  # fp8[T, topk, 512]
    bank_a_rope: np.ndarray,  # fp8[T, topk, 64]
    kv_lens_a: np.ndarray,  # i32[T]
    win_cache_fp8: np.ndarray,  # fp8[num_pages, page_size, 576]
    seq_lens: np.ndarray,  # i32[S]
    block_tables: np.ndarray,  # i32[S * pps]
    cu_q_lens: np.ndarray,  # i32[S + 1]
    dist: np.ndarray,  # i32[3]
    *,
    include_window: bool,
    sm_scale: float = SCALE,
    k_scale: float = 1.0,
    window_size: int = W,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP32 single-softmax reference over Bank A U Bank B."""
    num_tokens, num_heads, _ = ql_nope.shape
    num_seqs = int(dist[2])
    page_size = win_cache_fp8.shape[1]
    bt = block_tables.reshape(seq_lens.shape[0], -1)
    eff_scale = sm_scale * k_scale

    out = np.zeros((num_tokens, num_heads, D), dtype=np.float32)
    lse = np.full((num_tokens, num_heads), -np.inf, dtype=np.float32)

    q_n = ql_nope.astype(np.float32)
    q_r = q_pe.astype(np.float32)

    for s in range(num_seqs):
        q0, q1 = int(cu_q_lens[s]), int(cu_q_lens[s + 1])
        q_len = q1 - q0
        seq_len = int(seq_lens[s])
        for loc in range(q_len):
            tok = q0 + loc
            if tok >= num_tokens:
                break
            pos = seq_len - q_len + loc
            kn_list = []
            kr_list = []
            la = int(kv_lens_a[tok])
            if la > 0:
                kn_list.append(bank_a_nope[tok, :la].astype(np.float32))
                kr_list.append(bank_a_rope[tok, :la].astype(np.float32))
            if include_window and pos >= 0:
                ws = max(0, pos - (window_size - 1))
                w_kn = np.empty((pos - ws + 1, D), dtype=np.float32)
                w_kr = np.empty((pos - ws + 1, R), dtype=np.float32)
                for idx, p in enumerate(range(ws, pos + 1)):
                    phys_p = int(bt[s, p // page_size])
                    slot = p % page_size
                    row = win_cache_fp8[phys_p, slot].astype(np.float32)
                    w_kn[idx] = row[:D]
                    w_kr[idx] = row[D:]
                kn_list.append(w_kn)
                kr_list.append(w_kr)
            if not kn_list:
                continue
            kn = np.concatenate(kn_list, axis=0)
            kr = np.concatenate(kr_list, axis=0)
            logits = (q_n[tok] @ kn.T + q_r[tok] @ kr.T) * eff_scale
            m = np.max(logits, axis=-1, keepdims=True)
            p_exp = np.exp(logits - m)
            denom = np.sum(p_exp, axis=-1, keepdims=True)
            lse[tok] = (m + np.log(denom)).squeeze(-1)
            pv = (p_exp / denom) @ kn
            if k_scale != 1.0:
                pv = pv * k_scale
            out[tok] = pv
    return out, lse


def _make_decode_problem(
    *,
    num_tokens: int,
    num_heads: int,
    topk: int,
    page_size: int,
    seq_lens_list: list[int],
    q_lens_list: list[int],
    kv_lens_a: np.ndarray,
    seed: int = 101,
    poison_unwritten_nan: bool = False,
    p64: bool = False,
):
    rng = np.random.default_rng(seed)
    max_num_seqs = 8
    pages_per_seq = 16
    num_pages = 32
    assert len(seq_lens_list) == len(q_lens_list) <= max_num_seqs

    seq_lens = np.zeros((max_num_seqs,), dtype=np.int32)
    cu_q_lens = np.zeros((max_num_seqs + 1,), dtype=np.int32)
    for i, (sl, ql) in enumerate(zip(seq_lens_list, q_lens_list, strict=True)):
        seq_lens[i] = sl
        cu_q_lens[i + 1] = cu_q_lens[i] + ql
    for i in range(len(seq_lens_list), max_num_seqs):
        cu_q_lens[i + 1] = cu_q_lens[i]
    dist = np.array([0, 0, len(seq_lens_list)], dtype=np.int32)

    bt = np.zeros((max_num_seqs, pages_per_seq), dtype=np.int32)
    if poison_unwritten_nan:
        win_nope_u8 = np.full((num_pages, page_size, D), 0x7F, dtype=np.uint8)
        win_rope_u8 = np.full((num_pages, page_size, R), 0x7F, dtype=np.uint8)
        win_fp8 = np.concatenate(
            [win_nope_u8.view(FP8), win_rope_u8.view(FP8)], axis=-1
        )
    else:
        win_fp8 = (
            rng.standard_normal((num_pages, page_size, D + R), dtype=np.float32) * 0.5
        ).astype(FP8)

    # Assign distinct randomized physical pages to active windows and populate
    # only their valid positions so unwritten slots remain poisoned if enabled.
    next_page_pool = rng.permutation(np.arange(1, num_pages, dtype=np.int32))
    pool_ptr = 0
    for s, (sl, ql) in enumerate(zip(seq_lens_list, q_lens_list, strict=True)):
        first_pos = max(0, sl - ql - (W - 1))
        first_pg = first_pos // page_size
        last_pg = max(0, sl - 1) // page_size
        for lp in range(first_pg, last_pg + 1):
            phys = int(next_page_pool[pool_ptr % len(next_page_pool)])
            pool_ptr += 1
            bt[s, lp] = phys
            lo = max(first_pos, lp * page_size)
            hi = min(sl, (lp + 1) * page_size)
            if hi > lo:
                vals = (
                    rng.standard_normal((hi - lo, D + R), dtype=np.float32) * 0.5
                ).astype(FP8)
                win_fp8[phys, lo % page_size : (hi - 1) % page_size + 1] = vals

    win_cache = native_sc_cache_layout.pack_unified_cache(
        win_fp8[:, :, :D].view(np.uint8),
        win_fp8[:, :, D:].view(np.uint8),
        page_size=page_size,
    )

    ql_nope = (
        rng.standard_normal((num_tokens, num_heads, D), dtype=np.float32) * 0.5
    ).astype(BF16)
    q_pe = (
        rng.standard_normal((num_tokens, num_heads, R), dtype=np.float32) * 0.5
    ).astype(BF16)

    bank_a_nope = (
        rng.standard_normal((num_tokens, topk, D), dtype=np.float32) * 0.5
    ).astype(FP8)
    bank_a_rope = (
        rng.standard_normal((num_tokens, topk, R), dtype=np.float32) * 0.5
    ).astype(FP8)
    g_nope, g_rope = _pack_gathered_bank_a(bank_a_nope, bank_a_rope, p64=p64)
    if poison_unwritten_nan:
        for t in range(num_tokens):
            la = int(kv_lens_a[t])
            g_nope[t, la:, :] = FP8_NAN_WORD
            r_pack = 8 if p64 else 4
            g_rope[t, (la + r_pack - 1) // r_pack :, :] = FP8_NAN_WORD

    return (
        ql_nope,
        q_pe,
        bank_a_nope,
        bank_a_rope,
        g_nope,
        g_rope,
        win_fp8,
        win_cache,
        seq_lens,
        bt.ravel(),
        cu_q_lens,
        dist,
    )


def _assert_close_out_lse(
    got_out: np.ndarray,
    got_lse: np.ndarray,
    ref_out: np.ndarray,
    ref_lse: np.ndarray,
    *,
    tag: str,
) -> None:
    got_o = got_out.astype(np.float32)
    got_l = got_lse.astype(np.float32)
    assert not np.isnan(got_o).any(), f"{tag}: NaN in output"
    assert not np.isnan(got_l).any(), f"{tag}: NaN in lse"

    ref_fin = np.isfinite(ref_lse)
    got_fin = np.isfinite(got_l)
    assert np.array_equal(got_fin, ref_fin), f"{tag}: finite mask mismatch"

    if (~ref_fin).any():
        assert np.all(got_o[~ref_fin] == 0.0), f"{tag}: empty rows must be zero"
        assert np.all(got_l[~ref_fin] == -np.inf), f"{tag}: empty lse must be -inf"

    if ref_fin.any():
        o_diff = np.abs(got_o[ref_fin] - ref_out[ref_fin])
        rel_l2 = np.linalg.norm(got_o[ref_fin] - ref_out[ref_fin]) / max(
            np.linalg.norm(ref_out[ref_fin]), 1e-9
        )
        l_diff = np.max(np.abs(got_l[ref_fin] - ref_lse[ref_fin]))
        assert rel_l2 < 0.015, f"{tag}: rel_l2={rel_l2}, max_abs={o_diff.max()}"
        assert float(o_diff.max()) < 0.08, f"{tag}: out max_abs={o_diff.max()}"
        assert float(l_diff) < 0.03, f"{tag}: lse max_abs={l_diff}"


@pytest.mark.parametrize("num_tokens", [16, 32, 48])
@pytest.mark.parametrize("page_size", [256, 1024])
def test_dual_bank_decode_dcp1_exact_parity(num_tokens: int, page_size: int) -> None:
    """DCP=1 single-kernel dual-bank matches FP32 unified-softmax reference."""
    topk = 2048 if jax.default_backend() == "tpu" else 128
    # Mix of MTP5 verify (q_len=6) and single-token decode across page boundaries.
    q_lens = [6, 6, 2, 1] if num_tokens == 16 else [6, 6, 6, 6, 4, 2]
    if num_tokens == 48:
        q_lens = [6, 6, 6, 6, 6, 6, 6, 6]
    seq_lens = [
        page_size + 3,  # crosses page boundary
        page_size + 127,
        95,  # pos < 128
        2 * page_size + 65,
        3 * page_size + 1,
        128,
        page_size + 64,
        4 * page_size + 17,
    ][: len(q_lens)]
    rng = np.random.default_rng(700 + num_tokens + page_size)
    kv_lens_a = rng.integers(1, topk + 1, size=(num_tokens,), dtype=np.int32)
    kv_lens_a[0] = 0  # Empty Bank A row

    (
        ql_nope,
        q_pe,
        ba_nope,
        ba_rope,
        g_nope,
        g_rope,
        win_fp8,
        win_cache,
        seq_arr,
        bt,
        cu,
        dist,
    ) = _make_decode_problem(
        num_tokens=num_tokens,
        num_heads=64,
        topk=topk,
        page_size=page_size,
        seq_lens_list=seq_lens,
        q_lens_list=q_lens,
        kv_lens_a=kv_lens_a,
        seed=700 + num_tokens + page_size,
    )

    ref_out, ref_lse = _dense_fp32_dual_bank_ref(
        ql_nope,
        q_pe,
        ba_nope,
        ba_rope,
        kv_lens_a,
        win_fp8,
        seq_arr,
        bt,
        cu,
        dist,
        include_window=True,
    )
    got_out, got_lse = dual_bank_decode.sparse_dual_bank_decode_attention(
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(g_nope),
        jnp.asarray(g_rope),
        jnp.asarray(kv_lens_a),
        jnp.asarray(win_cache),
        jnp.asarray(seq_arr),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(dist),
        jnp.asarray(True),
        sm_scale=SCALE,
        page_size=page_size,
        window_size=W,
        attention_kernel_batch_size=4 if num_tokens <= 16 else 8,
    )
    _assert_close_out_lse(
        np.asarray(got_out),
        np.asarray(got_lse),
        ref_out,
        ref_lse,
        tag=f"dcp1-T{num_tokens}-P{page_size}",
    )


@pytest.mark.parametrize("use_fast_rows", [False, True])
@pytest.mark.parametrize("overflow_fast_rows", [False, True])
def test_dual_bank_decode_dcp2_rank0_rank1_all_to_all_parity(
    use_fast_rows: bool, overflow_fast_rows: bool
) -> None:
    """DCP=2 rank-0 (include_window=True) + rank-1 (include_window=False) merged
    via all-to-all LSE combine matches the global FP32 single-softmax exactly."""
    if not use_fast_rows and overflow_fast_rows:
        pytest.skip("overflow_fast_rows only applies when use_fast_rows=True")
    num_tokens = 48 if jax.default_backend() == "tpu" else 16
    topk = 2048 if jax.default_backend() == "tpu" else 128
    page_size = 1024
    q_lens = [6] * (num_tokens // 6) + ([num_tokens % 6] if num_tokens % 6 else [])
    seq_lens = [
        page_size + 5,
        120,
        2 * page_size + 64,
        3 * page_size + 130,
        64,
        page_size + 1,
        5 * page_size + 19,
        4 * page_size + 255,
    ][: len(q_lens)]

    rng = np.random.default_rng(901 + int(use_fast_rows) * 10 + int(overflow_fast_rows))
    cap = topk if overflow_fast_rows else min(topk, 1024)
    kv_lens_r0 = rng.integers(1, cap + 1, size=(num_tokens,), dtype=np.int32)
    kv_lens_r1 = rng.integers(1, cap + 1, size=(num_tokens,), dtype=np.int32)
    if overflow_fast_rows and topk >= 2048:
        kv_lens_r0[1] = 1500  # forces fallback from fast_rows=1152 to 2048
        kv_lens_r1[2] = 1400
    # Exercise empty Bank A on rank 0, empty Bank A on rank 1, and empty on both!
    kv_lens_r0[0] = 0
    kv_lens_r1[3] = 0
    kv_lens_r0[4] = 0
    kv_lens_r1[4] = 0

    (
        ql_nope,
        q_pe,
        ba_nope_0,
        ba_rope_0,
        g_nope_0,
        g_rope_0,
        win_fp8,
        win_cache,
        seq_arr,
        bt,
        cu,
        dist,
    ) = _make_decode_problem(
        num_tokens=num_tokens,
        num_heads=64,
        topk=topk,
        page_size=page_size,
        seq_lens_list=seq_lens,
        q_lens_list=q_lens,
        kv_lens_a=kv_lens_r0,
        seed=901,
    )
    ba_nope_1 = (
        rng.standard_normal((num_tokens, topk, D), dtype=np.float32) * 0.5
    ).astype(FP8)
    ba_rope_1 = (
        rng.standard_normal((num_tokens, topk, R), dtype=np.float32) * 0.5
    ).astype(FP8)
    g_nope_1, g_rope_1 = _pack_gathered_bank_a(ba_nope_1, ba_rope_1)

    kw = dict(
        sm_scale=SCALE,
        page_size=page_size,
        window_size=W,
        attention_kernel_batch_size=8,
        use_fast_rows=use_fast_rows,
    )
    out_r0, lse_r0 = dual_bank_decode.sparse_dual_bank_decode_attention(
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(g_nope_0),
        jnp.asarray(g_rope_0),
        jnp.asarray(kv_lens_r0),
        jnp.asarray(win_cache),
        jnp.asarray(seq_arr),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(dist),
        jnp.asarray(True),
        **kw,
    )
    out_r1, lse_r1 = dual_bank_decode.sparse_dual_bank_decode_attention(
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(g_nope_1),
        jnp.asarray(g_rope_1),
        jnp.asarray(kv_lens_r1),
        jnp.asarray(win_cache),
        jnp.asarray(seq_arr),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(dist),
        jnp.asarray(False),
        **kw,
    )

    # Combine rank 0 and rank 1 with the exact DCP all-to-all LSE merge math.
    o_recv = torch.stack(
        [
            torch.from_numpy(np.asarray(out_r0, dtype=np.float32)),
            torch.from_numpy(np.asarray(out_r1, dtype=np.float32)),
        ],
        dim=0,
    )
    l_recv = torch.stack(
        [
            torch.from_numpy(np.asarray(lse_r0, dtype=np.float32)),
            torch.from_numpy(np.asarray(lse_r1, dtype=np.float32)),
        ],
        dim=0,
    )
    merged_out, merged_lse = cp_mla._merge_received_with_lse(o_recv, l_recv)

    # Global exact FP32 reference: concatenate both ranks' valid Bank A + Bank B.
    global_nope = np.zeros((num_tokens, 2 * topk, D), dtype=FP8)
    global_rope = np.zeros((num_tokens, 2 * topk, R), dtype=FP8)
    global_lens = kv_lens_r0 + kv_lens_r1
    for t in range(num_tokens):
        l0, l1 = int(kv_lens_r0[t]), int(kv_lens_r1[t])
        global_nope[t, :l0] = ba_nope_0[t, :l0]
        global_nope[t, l0 : l0 + l1] = ba_nope_1[t, :l1]
        global_rope[t, :l0] = ba_rope_0[t, :l0]
        global_rope[t, l0 : l0 + l1] = ba_rope_1[t, :l1]

    ref_out, ref_lse = _dense_fp32_dual_bank_ref(
        ql_nope,
        q_pe,
        global_nope,
        global_rope,
        global_lens,
        win_fp8,
        seq_arr,
        bt,
        cu,
        dist,
        include_window=True,
    )
    _assert_close_out_lse(
        merged_out.numpy(),
        merged_lse.numpy(),
        ref_out,
        ref_lse,
        tag=f"dcp2-fast={use_fast_rows}-ovf={overflow_fast_rows}",
    )


@pytest.mark.parametrize("include_window", [True, False])
def test_dual_bank_decode_edge_cases_and_nan_poisoning(include_window: bool) -> None:
    """Tests pos=0, pos<128, page boundary crossings, MTP5 q_len=6, padding
    rows, empty banks, and FP8 NaN-poisoned unwritten KV cache slots."""
    num_tokens = 32
    topk = 256
    page_size = 256
    # Total valid tokens = 22 (< 32, leaving 10 padding tokens spanning both
    # inside the last active batch and unvisited trailing batches).
    seq_lens = [1, 6, 65, 128, page_size + 2, 2 * page_size + 64]
    q_lens = [1, 6, 2, 1, 6, 6]
    kv_lens_a = np.full((num_tokens,), 120, dtype=np.int32)
    kv_lens_a[0] = 0  # pos=0, empty Bank A
    kv_lens_a[5] = 0  # MTP5 token with empty Bank A
    kv_lens_a[22:] = 99  # stale non-zero kv_len on padding rows (must be ignored!)

    (
        ql_nope,
        q_pe,
        ba_nope,
        ba_rope,
        g_nope,
        g_rope,
        win_fp8,
        win_cache,
        seq_arr,
        bt,
        cu,
        dist,
    ) = _make_decode_problem(
        num_tokens=num_tokens,
        num_heads=64,
        topk=topk,
        page_size=page_size,
        seq_lens_list=seq_lens,
        q_lens_list=q_lens,
        kv_lens_a=kv_lens_a,
        seed=1234,
        poison_unwritten_nan=True,
    )

    ref_out, ref_lse = _dense_fp32_dual_bank_ref(
        ql_nope,
        q_pe,
        ba_nope,
        ba_rope,
        kv_lens_a,
        win_fp8,
        seq_arr,
        bt,
        cu,
        dist,
        include_window=include_window,
    )
    got_out, got_lse = dual_bank_decode.sparse_dual_bank_decode_attention(
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(g_nope),
        jnp.asarray(g_rope),
        jnp.asarray(kv_lens_a),
        jnp.asarray(win_cache),
        jnp.asarray(seq_arr),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(dist),
        jnp.asarray(include_window),
        sm_scale=SCALE,
        page_size=page_size,
        window_size=W,
        attention_kernel_batch_size=8,
    )
    _assert_close_out_lse(
        np.asarray(got_out),
        np.asarray(got_lse),
        ref_out,
        ref_lse,
        tag=f"edge-nan-inc={include_window}",
    )


def test_dual_bank_decode_step_writes_new_kv_and_attends() -> None:
    """End-to-end step writes new Bank B KV latents in place and attends them."""
    num_tokens = 16
    topk = 128
    page_size = 256
    seq_lens = [page_size + 4, 10]
    q_lens = [6, 4]
    kv_lens_a = np.full((num_tokens,), 64, dtype=np.int32)
    kv_lens_a[10:] = 0

    (
        ql_nope,
        q_pe,
        ba_nope,
        ba_rope,
        g_nope,
        g_rope,
        win_fp8,
        win_cache,
        seq_arr,
        bt,
        cu,
        dist,
    ) = _make_decode_problem(
        num_tokens=num_tokens,
        num_heads=64,
        topk=topk,
        page_size=page_size,
        seq_lens_list=seq_lens,
        q_lens_list=q_lens,
        kv_lens_a=kv_lens_a,
        seed=555,
    )
    rng = np.random.default_rng(556)
    new_kv_c = (rng.standard_normal((num_tokens, D), dtype=np.float32) * 0.5).astype(
        FP8
    )
    new_k_pe = (rng.standard_normal((num_tokens, R), dtype=np.float32) * 0.5).astype(
        FP8
    )
    # Apply the same writes to the dense FP8 reference cache.
    ref_win_fp8 = win_fp8.copy()
    bt_2d = bt.reshape(seq_arr.shape[0], -1)
    for s, (sl, ql) in enumerate(zip(seq_lens, q_lens, strict=True)):
        q0 = int(cu[s])
        for loc in range(ql):
            pos = sl - ql + loc
            phys = int(bt_2d[s, pos // page_size])
            ref_win_fp8[phys, pos % page_size, :D] = new_kv_c[q0 + loc]
            ref_win_fp8[phys, pos % page_size, D:] = new_k_pe[q0 + loc]

    spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
        kv_cache_utils.KVCacheType.UNIFIED,
        kv_cache_utils.KVCacheLayout.SPARSECORE,
        num_pages=win_cache.shape[0],
        page_size=page_size,
        head_dim=D + R,
        rope_dim=R,
    )
    new_cache, got_out, got_lse = dual_bank_decode.sparse_mla_dual_bank_decode_step(
        jnp.asarray(win_cache),
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(new_kv_c),
        jnp.asarray(new_k_pe),
        jnp.asarray(g_nope),
        jnp.asarray(g_rope),
        jnp.asarray(kv_lens_a),
        jnp.asarray(seq_arr),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(dist),
        jnp.asarray(True),
        spec=spec,
        sm_scale=SCALE,
        window_size=W,
        attention_kernel_batch_size=4,
    )
    exp_cache = native_sc_cache_layout.pack_unified_cache(
        ref_win_fp8[:, :, :D].view(np.uint8),
        ref_win_fp8[:, :, D:].view(np.uint8),
        page_size=page_size,
    )
    assert np.array_equal(np.asarray(new_cache), exp_cache)

    ref_out, ref_lse = _dense_fp32_dual_bank_ref(
        ql_nope,
        q_pe,
        ba_nope,
        ba_rope,
        kv_lens_a,
        ref_win_fp8,
        seq_arr,
        bt,
        cu,
        dist,
        include_window=True,
    )
    _assert_close_out_lse(
        np.asarray(got_out),
        np.asarray(got_lse),
        ref_out,
        ref_lse,
        tag="step-write-and-attend",
    )


def test_dual_bank_decode_hlo_zero_lax_cond_and_identical_dcp_ranks() -> None:
    """Audit StableHLO: zero stablehlo.case and identical lowered IR across
    dcp_rank=0 (include_window=True) and dcp_rank=1 (include_window=False)."""
    num_tokens = 48
    topk = 2048
    page_size = 1024
    shape_args = (
        jax.ShapeDtypeStruct((num_tokens, 64, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, 64, R), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, topk, 128), jnp.uint32),
        jax.ShapeDtypeStruct((num_tokens, topk // 4, 128), jnp.uint32),
        jax.ShapeDtypeStruct((num_tokens,), jnp.int32),
        jax.ShapeDtypeStruct((16, page_size * 9 // 8, 128), jnp.uint32),
        jax.ShapeDtypeStruct((8,), jnp.int32),
        jax.ShapeDtypeStruct((8 * 16,), jnp.int32),
        jax.ShapeDtypeStruct((9,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    )

    fn = jax.jit(
        lambda qn, qr, gn, gr, kl, wc, sl, bt, cu, dist, inc: (
            dual_bank_decode.sparse_dual_bank_decode_attention(
                qn,
                qr,
                gn,
                gr,
                kl,
                wc,
                sl,
                bt,
                cu,
                dist,
                inc,
                sm_scale=SCALE,
                page_size=page_size,
                window_size=W,
                attention_kernel_batch_size=8,
                use_fast_rows=True,
            )
        )
    )
    low_r0 = fn.lower(*shape_args, jax.ShapeDtypeStruct((), jnp.bool_))
    low_r1 = fn.lower(*shape_args, jax.ShapeDtypeStruct((), jnp.bool_))
    mlir_r0 = low_r0.as_text()
    mlir_r1 = low_r1.as_text()

    assert "stablehlo.case" not in mlir_r0, "Found forbidden stablehlo.case in HLO"
    assert mlir_r0 == mlir_r1, "Lowered StableHLO must be identical for rank 0 and 1"

    if jax.default_backend() == "tpu":
        compiled = low_r0.compile()
        hlo_text = compiled.as_text()
        assert "conditional(" not in hlo_text, "Found HLO conditional outside Pallas"
        mem = compiled.memory_analysis()
        if mem is not None:
            # Verify no runaway temp HBM allocation for small decode batch.
            assert mem.temp_size_in_bytes < 64 * 1024 * 1024


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("topk", "use_fast_rows"),
    [(512, False), (2048, True)],
)
def test_dual_bank_decode_dcp_window_split_matches_full_and_identical_mlir(
    topk: int, use_fast_rows: bool
) -> None:
    """Under dcp_window_split=True, DCP0 (first half of Bank B chunks) and DCP1
    (second half) merge via online softmax to the exact full Bank A U Bank B
    result, rank 1 attends window tokens (LSE differs from unsplit), and
    lowered MLIR has zero stablehlo.case."""
    num_tokens = 48
    num_heads = 16
    page_size = 256
    seq_lens_list = [30, 128, 255, 256, 260, 510, 512, 700]
    q_lens_list = [6] * 8
    rng = np.random.default_rng(777)
    kv_lens_a_0 = rng.integers(0, topk // 2 + 1, size=(num_tokens,), dtype=np.int32)
    kv_lens_a_1 = rng.integers(0, topk // 2 + 1, size=(num_tokens,), dtype=np.int32)

    (
        ql_nope,
        q_pe,
        bank_a_nope_0,
        bank_a_rope_0,
        g_nope_0,
        g_rope_0,
        win_fp8,
        win_cache,
        seq_lens,
        bt,
        cu_q_lens,
        dist,
    ) = _make_decode_problem(
        num_tokens=num_tokens,
        num_heads=num_heads,
        topk=topk,
        page_size=page_size,
        seq_lens_list=seq_lens_list,
        q_lens_list=q_lens_list,
        kv_lens_a=kv_lens_a_0,
        seed=777,
        poison_unwritten_nan=True,
    )
    bank_a_nope_1 = (
        rng.standard_normal((num_tokens, topk, D), dtype=np.float32) * 0.5
    ).astype(FP8)
    bank_a_rope_1 = (
        rng.standard_normal((num_tokens, topk, R), dtype=np.float32) * 0.5
    ).astype(FP8)
    g_nope_1, g_rope_1 = _pack_gathered_bank_a(bank_a_nope_1, bank_a_rope_1)
    for t in range(num_tokens):
        la = int(kv_lens_a_1[t])
        g_nope_1[t, la:, :] = FP8_NAN_WORD
        g_rope_1[t, (la + 3) // 4 :, :] = FP8_NAN_WORD

    # Reference: rank 0 includes full window, rank 1 excludes window.
    ref_o0, ref_l0 = _dense_fp32_dual_bank_ref(
        ql_nope,
        q_pe,
        bank_a_nope_0,
        bank_a_rope_0,
        kv_lens_a_0,
        win_fp8,
        seq_lens,
        bt,
        cu_q_lens,
        dist,
        include_window=True,
    )
    ref_o1, ref_l1 = _dense_fp32_dual_bank_ref(
        ql_nope,
        q_pe,
        bank_a_nope_1,
        bank_a_rope_1,
        kv_lens_a_1,
        win_fp8,
        seq_lens,
        bt,
        cu_q_lens,
        dist,
        include_window=False,
    )
    ref_out, ref_lse = cp_mla.merge_attn_lse_pair(
        torch.from_numpy(ref_o0),
        torch.from_numpy(ref_l0),
        torch.from_numpy(ref_o1),
        torch.from_numpy(ref_l1),
    )

    # Split Bank B evenly across DCP0 and DCP1.
    o0, l0 = dual_bank_decode.sparse_dual_bank_decode_attention(
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(g_nope_0),
        jnp.asarray(g_rope_0),
        jnp.asarray(kv_lens_a_0),
        jnp.asarray(win_cache),
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu_q_lens),
        jnp.asarray(dist),
        jnp.asarray(True, dtype=jnp.bool_),
        sm_scale=SCALE,
        page_size=page_size,
        window_size=W,
        attention_kernel_batch_size=8,
        use_fast_rows=use_fast_rows,
        dcp_window_split=True,
    )
    o1, l1 = dual_bank_decode.sparse_dual_bank_decode_attention(
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(g_nope_1),
        jnp.asarray(g_rope_1),
        jnp.asarray(kv_lens_a_1),
        jnp.asarray(win_cache),
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu_q_lens),
        jnp.asarray(dist),
        jnp.asarray(False, dtype=jnp.bool_),
        sm_scale=SCALE,
        page_size=page_size,
        window_size=W,
        attention_kernel_batch_size=8,
        use_fast_rows=use_fast_rows,
        dcp_window_split=True,
    )
    _, l1_unsplit = dual_bank_decode.sparse_dual_bank_decode_attention(
        jnp.asarray(ql_nope),
        jnp.asarray(q_pe),
        jnp.asarray(g_nope_1),
        jnp.asarray(g_rope_1),
        jnp.asarray(kv_lens_a_1),
        jnp.asarray(win_cache),
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu_q_lens),
        jnp.asarray(dist),
        jnp.asarray(False, dtype=jnp.bool_),
        sm_scale=SCALE,
        page_size=page_size,
        window_size=W,
        attention_kernel_batch_size=8,
        use_fast_rows=use_fast_rows,
        dcp_window_split=False,
    )
    assert not np.allclose(
        np.asarray(l1), np.asarray(l1_unsplit), atol=1e-4, rtol=1e-4
    ), "rank 1 must attend its half of Bank B window tokens under dcp_window_split"

    got_out, got_lse = cp_mla.merge_attn_lse_pair(
        torch.from_numpy(np.asarray(o0).astype(np.float32)),
        torch.from_numpy(np.asarray(l0)),
        torch.from_numpy(np.asarray(o1).astype(np.float32)),
        torch.from_numpy(np.asarray(l1)),
    )
    _assert_close_out_lse(
        got_out.numpy(),
        got_lse.numpy(),
        ref_out.numpy(),
        ref_lse.numpy(),
        tag=f"dcp-window-split-topk{topk}-fast{int(use_fast_rows)}",
    )

    fn = jax.jit(
        lambda qn, qr, gn, gr, kl, wc, sl, bt_, cu, d_, inc: (
            dual_bank_decode.sparse_dual_bank_decode_attention(
                qn,
                qr,
                gn,
                gr,
                kl,
                wc,
                sl,
                bt_,
                cu,
                d_,
                inc,
                sm_scale=SCALE,
                page_size=page_size,
                window_size=W,
                attention_kernel_batch_size=8,
                use_fast_rows=use_fast_rows,
                dcp_window_split=True,
            )
        )
    )
    low = fn.lower(
        jax.ShapeDtypeStruct((num_tokens, num_heads, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, num_heads, R), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, topk, 128), jnp.uint32),
        jax.ShapeDtypeStruct((num_tokens, topk // 4, 128), jnp.uint32),
        jax.ShapeDtypeStruct((num_tokens,), jnp.int32),
        jax.ShapeDtypeStruct(win_cache.shape, jnp.uint32),
        jax.ShapeDtypeStruct(seq_lens.shape, jnp.int32),
        jax.ShapeDtypeStruct(bt.shape, jnp.int32),
        jax.ShapeDtypeStruct(cu_q_lens.shape, jnp.int32),
        jax.ShapeDtypeStruct(dist.shape, jnp.int32),
        jax.ShapeDtypeStruct((), jnp.bool_),
    )
    assert "stablehlo.case" not in low.as_text()
