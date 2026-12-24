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
"""Unit and numerical parity tests for Cycle-1 Dual-Bank SWA-128 + LSE merge."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels.mla import kv_cache_utils, swa_window_merge
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.layers.adapter.cp_mla_attention import (
    merge_attn_lse_pair,
    merge_rank0_window_lse,
)

LKV_DIM = 512
ROPE_DIM = 64
SM_SCALE = 1.0 / math.sqrt(LKV_DIM + ROPE_DIM)


def _quant_fp8(x: np.ndarray, k_scale: float) -> jax.Array:
    return jnp.asarray(x / k_scale, dtype=jnp.float32).astype(jnp.float8_e4m3fn)


def _dequant_f32(x: jax.Array, k_scale: float) -> np.ndarray:
    return np.asarray(x.astype(jnp.float32)) * k_scale


def _numpy_swa_window_and_merge_oracle(
    ql_nope: np.ndarray,  # [T, H, 512] f32
    q_pe: np.ndarray,  # [T, H, 64] f32
    seq_kv_nope: list[np.ndarray],  # per seq: [kv_len, 512] f32 (dequantized fp8)
    seq_kv_rope: list[np.ndarray],  # per seq: [kv_len, 64] f32 (dequantized fp8)
    prefix_out: np.ndarray,  # [T, H, 512] f32
    prefix_lse: np.ndarray,  # [T, H] f32
    seq_lens: np.ndarray,  # [S]
    cu_q_lens: np.ndarray,  # [S + 1]
    num_seqs: int,
    *,
    window_size: int,
    sm_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy reference computing Bank B SWA-W + merge_attn_lse_pair."""
    T, H, _ = ql_nope.shape
    win_out = np.zeros((T, H, LKV_DIM), dtype=np.float32)
    win_lse = np.full((T, H), -np.inf, dtype=np.float32)

    for s in range(num_seqs):
        q_start = int(cu_q_lens[s])
        q_end = int(cu_q_lens[s + 1])
        q_len = q_end - q_start
        kv_len = int(seq_lens[s])
        prefix_len = kv_len - q_len
        kn = seq_kv_nope[s]
        kr = seq_kv_rope[s]
        for r in range(q_len):
            t = q_start + r
            pos = prefix_len + r
            lo = max(0, pos - window_size + 1)
            hi = pos + 1
            k_n = kn[lo:hi]  # [W_eff, 512]
            k_r = kr[lo:hi]  # [W_eff, 64]
            scores = (ql_nope[t] @ k_n.T + q_pe[t] @ k_r.T) * sm_scale  # [H, W_eff]
            m = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - m)
            denom = np.sum(ex, axis=-1, keepdims=True)
            win_out[t] = (ex / denom) @ k_n
            win_lse[t] = (m + np.log(denom)).squeeze(-1)

    merged_t, merged_lse_t = merge_attn_lse_pair(
        torch.from_numpy(np.array(prefix_out, copy=True)),
        torch.from_numpy(np.array(prefix_lse, copy=True)),
        torch.from_numpy(win_out),
        torch.from_numpy(win_lse),
    )
    return merged_t.numpy(), merged_lse_t.numpy()


def _make_unified_spec(
    num_pages: int = 16, page_size: int = 128
) -> SparseMLAKVCacheSpec:
    return SparseMLAKVCacheSpec.create(
        KVCacheType.UNIFIED,
        KVCacheLayout.SPARSECORE,
        num_pages=num_pages,
        page_size=page_size,
        head_dim=LKV_DIM + ROPE_DIM,
        kv_packing=4,
        rope_dim=ROPE_DIM,
    )


def _populate_history_and_run_step(
    *,
    rng: np.random.Generator,
    seq_prefix_lens: list[int],
    seq_q_lens: list[int],
    total_tokens: int,
    num_heads: int,
    window_size: int = 128,
    page_size: int = 128,
    k_scale: float = 1.25,
    q_dtype: jnp.dtype = jnp.bfloat16,
    cache_layout: str = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
    empty_bank_a_tokens: set[int] | None = None,
    merge_enabled: bool | None = None,
    return_lse: bool = False,
):
    num_seqs = len(seq_q_lens)
    max_num_seqs = max(num_seqs + 2, 4)
    seq_lens_list = [p + q for p, q in zip(seq_prefix_lens, seq_q_lens)]
    max_pages_per_seq = max(
        (max(seq_lens_list, default=1) + page_size - 1) // page_size + 1, 2
    )
    total_pages = max_num_seqs * max_pages_per_seq + 4

    block_tables_2d = np.zeros((max_num_seqs, max_pages_per_seq), dtype=np.int32)
    next_page = 1
    for s in range(num_seqs):
        n_pages = (seq_lens_list[s] + page_size - 1) // page_size
        for p in range(n_pages):
            block_tables_2d[s, p] = next_page
            next_page += 1
    assert next_page <= total_pages
    block_tables = jnp.asarray(block_tables_2d.reshape(-1), jnp.int32)

    if cache_layout == sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT:
        u_spec = _make_unified_spec(total_pages, page_size)
        cache_nope: jax.Array = jnp.zeros(u_spec.shape, u_spec.jax_dtype)
        cache_rope: jax.Array | None = None
        n_spec = r_spec = None
    else:
        layout_enum = KVCacheLayout(cache_layout)
        n_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.NOPE, layout_enum, total_pages, page_size, LKV_DIM, 4
        )
        r_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.ROPE, layout_enum, total_pages, page_size, ROPE_DIM, 4
        )
        cache_nope = jnp.zeros(n_spec.shape, n_spec.jax_dtype)
        cache_rope = jnp.zeros(r_spec.shape, r_spec.jax_dtype)
        u_spec = None

    # Populate prefix history in Bank B KV cache before current step.
    seq_kv_nope_full: list[np.ndarray] = []
    seq_kv_rope_full: list[np.ndarray] = []
    curr_kv_nope_rows = np.zeros((total_tokens, LKV_DIM), dtype=np.float32)
    curr_kv_rope_rows = np.zeros((total_tokens, ROPE_DIM), dtype=np.float32)

    cu_q_lens_arr = np.zeros((max_num_seqs + 1,), dtype=np.int32)
    seq_lens_arr = np.zeros((max_num_seqs,), dtype=np.int32)

    cursor = 0
    for s in range(num_seqs):
        p_len = seq_prefix_lens[s]
        q_len = seq_q_lens[s]
        cu_q_lens_arr[s] = cursor
        cu_q_lens_arr[s + 1] = cursor + q_len
        seq_lens_arr[s] = p_len + q_len

        kn_raw = rng.normal(0.0, 0.3, (p_len + q_len, LKV_DIM)).astype(np.float32)
        kr_raw = rng.normal(0.0, 0.3, (p_len + q_len, ROPE_DIM)).astype(np.float32)
        kn_fp8 = _quant_fp8(kn_raw, k_scale)
        kr_fp8 = _quant_fp8(kr_raw, k_scale)

        seq_kv_nope_full.append(_dequant_f32(kn_fp8, k_scale))
        seq_kv_rope_full.append(_dequant_f32(kr_fp8, k_scale))

        if p_len > 0:
            p_seq_lens = np.zeros((max_num_seqs,), dtype=np.int32)
            p_seq_lens[s] = p_len
            p_cu = np.zeros((max_num_seqs + 1,), dtype=np.int32)
            p_cu[s + 1 :] = p_len
            if u_spec is not None:
                cache_nope = kv_cache_utils.update_sparse_mla_unified_kv_cache_jax(
                    cache_nope,
                    kn_fp8[:p_len],
                    kr_fp8[:p_len],
                    jnp.asarray(p_seq_lens),
                    block_tables,
                    jnp.asarray(p_cu),
                    spec=u_spec,
                )
            else:
                assert (
                    n_spec is not None and r_spec is not None and cache_rope is not None
                )
                cache_nope, cache_rope = kv_cache_utils.update_sparse_mla_kv_cache_jax(
                    cache_nope,
                    cache_rope,
                    kn_fp8[:p_len],
                    kr_fp8[:p_len],
                    jnp.asarray(p_seq_lens),
                    block_tables,
                    jnp.asarray(p_cu),
                    nope_spec=n_spec,
                    rope_spec=r_spec,
                )

        curr_kv_nope_rows[cursor : cursor + q_len] = kn_raw[p_len:]
        curr_kv_rope_rows[cursor : cursor + q_len] = kr_raw[p_len:]
        cursor += q_len

    cu_q_lens_arr[num_seqs + 1 :] = cursor
    assert cursor <= total_tokens

    kv_c_normed = _quant_fp8(curr_kv_nope_rows, k_scale)
    k_pe = _quant_fp8(curr_kv_rope_rows, k_scale)

    ql_nope = jnp.asarray(
        rng.normal(0.0, 0.3, (total_tokens, num_heads, LKV_DIM)), q_dtype
    )
    q_pe = jnp.asarray(
        rng.normal(0.0, 0.3, (total_tokens, num_heads, ROPE_DIM)), q_dtype
    )
    prefix_out = jnp.asarray(
        rng.normal(0.0, 0.25, (total_tokens, num_heads, LKV_DIM)), q_dtype
    )
    prefix_lse_np = rng.normal(2.5, 1.0, (total_tokens, num_heads)).astype(np.float32)
    if empty_bank_a_tokens:
        for t in empty_bank_a_tokens:
            prefix_lse_np[t, :] = -np.inf
    prefix_lse = jnp.asarray(prefix_lse_np, jnp.float32)

    seq_lens = jnp.asarray(seq_lens_arr, jnp.int32)
    cu_q_lens = jnp.asarray(cu_q_lens_arr, jnp.int32)
    distribution = jnp.asarray([0, num_seqs, num_seqs], jnp.int32)

    merge_arg = (
        jnp.asarray(merge_enabled, jnp.bool_) if merge_enabled is not None else None
    )
    got = swa_window_merge.mla_swa_window_lse_merge_reference(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        cache_nope,
        cache_rope,
        prefix_out,
        prefix_lse,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution,
        window_size=window_size,
        sm_scale=SM_SCALE,
        k_scale=k_scale,
        cache_layout=cache_layout,
        return_lse=return_lse,
        merge_enabled=merge_arg,
    )

    oracle_out, oracle_lse = _numpy_swa_window_and_merge_oracle(
        np.asarray(ql_nope.astype(jnp.float32)),
        np.asarray(q_pe.astype(jnp.float32)),
        seq_kv_nope_full,
        seq_kv_rope_full,
        np.asarray(prefix_out.astype(jnp.float32)),
        prefix_lse_np,
        seq_lens_arr,
        cu_q_lens_arr,
        num_seqs,
        window_size=window_size,
        sm_scale=SM_SCALE,
    )
    if merge_enabled is False:
        oracle_out = np.asarray(prefix_out.astype(jnp.float32))
        oracle_lse = prefix_lse_np

    return {
        "got": got,
        "oracle_out": oracle_out,
        "oracle_lse": oracle_lse,
        "valid_tokens": cursor,
        "inputs": (
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            cache_nope,
            cache_rope,
            prefix_out,
            prefix_lse,
            seq_lens,
            block_tables,
            cu_q_lens,
            distribution,
        ),
    }


def test_tile_schedule_and_prefix_indices_edge_cases() -> None:
    # Ragged mix including a zero-length sequence in the middle.
    cu_q_lens = jnp.asarray([0, 1, 1, 20, 52, 52], dtype=jnp.int32)
    num_seqs = jnp.asarray(4, dtype=jnp.int32)
    tile_seq, tile_q_start, tile_q_len, num_live_tiles = (
        swa_window_merge.build_swa_tile_schedule(
            cu_q_lens, num_seqs, num_tokens=64, bq=16
        )
    )
    n = int(num_live_tiles)
    # seq0: [0,1); seq1: empty; seq2: [1,17),[17,20); seq3: [20,36),[36,52)
    assert n == 5
    np.testing.assert_array_equal(np.asarray(tile_seq[:n]), [0, 2, 2, 3, 3])
    np.testing.assert_array_equal(np.asarray(tile_q_start[:n]), [0, 1, 17, 20, 36])
    np.testing.assert_array_equal(np.asarray(tile_q_len[:n]), [1, 16, 3, 16, 16])
    assert np.all(np.asarray(tile_q_len[n:]) == 0)

    # Prefix indices: seq0 prefix_len=200 -> last 127 tokens [73..199] in slots 1..127.
    # seq2 prefix_len=50 -> tokens [0..49] in slots 78..127.
    # seq3 prefix_len=0 -> all prime-scattered (in-bounds).
    seq_lens = jnp.asarray([201, 0, 69, 32, 0], dtype=jnp.int32)
    page_size = 64
    total_pages = 32
    pages_per_seq = 4
    bt = np.zeros((5, pages_per_seq), dtype=np.int32)
    bt[0] = [10, 11, 12, 13]
    bt[2] = [20, 21, 0, 0]
    bt[3] = [25, 0, 0, 0]
    phys = np.asarray(
        swa_window_merge.build_swa_prefix_indices(
            seq_lens,
            cu_q_lens,
            jnp.asarray(bt.reshape(-1)),
            num_seqs,
            window_size=128,
            prefix_pad=128,
            padded_num_seqs=16,
            page_size=page_size,
            total_num_pages=total_pages,
        )
    )
    assert phys.shape == (16, 128)
    assert np.all((phys >= 0) & (phys < total_pages * page_size))
    # Verify seq0 slot 127 -> pos 199 -> page bt[0, 3]=13, off 7 -> 13*64 + 7
    assert phys[0, 127] == 13 * 64 + 7
    # Verify seq0 slot 1 -> pos 73 -> page bt[0, 1]=11, off 9 -> 11*64 + 9
    assert phys[0, 1] == 11 * 64 + 9
    # Verify seq2 slot 127 -> pos 49 -> page bt[2, 0]=20, off 49
    assert phys[2, 127] == 20 * 64 + 49
    # Verify seq2 slot 78 -> pos 0 -> page bt[2, 0]=20, off 0
    assert phys[2, 78] == 20 * 64 + 0


@pytest.mark.parametrize("q_dtype,atol", [(jnp.float32, 1e-5), (jnp.bfloat16, 1.5e-2)])
def test_single_chunk_prefill_parity(q_dtype: jnp.dtype, atol: float) -> None:
    rng = np.random.default_rng(101)
    res = _populate_history_and_run_step(
        rng=rng,
        seq_prefix_lens=[0],
        seq_q_lens=[256],
        total_tokens=256,
        num_heads=16,
        window_size=128,
        q_dtype=q_dtype,
        return_lse=True,
    )
    got_out, got_lse = res["got"]
    np.testing.assert_allclose(
        np.asarray(got_out.astype(jnp.float32)), res["oracle_out"], atol=atol, rtol=atol
    )
    np.testing.assert_allclose(
        np.asarray(got_lse), res["oracle_lse"], atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("prefix_len", [50, 127, 128, 300])
def test_multi_chunk_prefill_crossing_swa128_boundary(prefix_len: int) -> None:
    """Prefix cache hit crossing the 128-token SWA boundary."""
    rng = np.random.default_rng(200 + prefix_len)
    res = _populate_history_and_run_step(
        rng=rng,
        seq_prefix_lens=[prefix_len],
        seq_q_lens=[256],
        total_tokens=256,
        num_heads=16,
        window_size=128,
        q_dtype=jnp.float32,
        return_lse=True,
    )
    got_out, got_lse = res["got"]
    np.testing.assert_allclose(
        np.asarray(got_out), res["oracle_out"], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(got_lse), res["oracle_lse"], atol=1e-5, rtol=1e-5
    )


def test_mixed_ragged_batch_padding_and_empty_bank_a() -> None:
    """Mixed decode + short prefill + chunked prefill + padded tail + empty Bank A."""
    rng = np.random.default_rng(303)
    res = _populate_history_and_run_step(
        rng=rng,
        seq_prefix_lens=[300, 15, 0, 180],
        seq_q_lens=[1, 17, 190, 35],
        total_tokens=256,  # 243 live tokens + 13 padded tail tokens
        num_heads=16,
        window_size=128,
        k_scale=1.5,
        q_dtype=jnp.float32,
        empty_bank_a_tokens={0, 5, 18, 150, 242},
        return_lse=True,
    )
    got_out, got_lse = res["got"]
    valid = res["valid_tokens"]
    assert valid == 243
    np.testing.assert_allclose(
        np.asarray(got_out[:valid]), res["oracle_out"][:valid], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(got_lse[:valid]), res["oracle_lse"][:valid], atol=1e-5, rtol=1e-5
    )
    # Padded tail rows must remain unchanged (no NaN / overwrite).
    prefix_out_in = res["inputs"][6]
    np.testing.assert_array_equal(
        np.asarray(got_out[valid:]), np.asarray(prefix_out_in[valid:])
    )


@pytest.mark.parametrize("seq_q_lens", [[1] * 48, [6] * 8])
def test_decode_t48_dcp2_rank0_merge_and_cross_rank_combine(
    seq_q_lens: list[int],
) -> None:
    """Decode T=48 (q_len=1 and MTP5 q_len=6) with DCP=2 rank-0 Bank B merge."""
    rng = np.random.default_rng(404 + len(seq_q_lens))
    num_seqs = len(seq_q_lens)
    seq_prefix_lens = [int(rng.integers(0, 320)) for _ in range(num_seqs)]

    # Rank 0 (merge_enabled=True) merges Bank B into rank-0 Bank A partial.
    r0 = _populate_history_and_run_step(
        rng=rng,
        seq_prefix_lens=seq_prefix_lens,
        seq_q_lens=seq_q_lens,
        total_tokens=48,
        num_heads=16,
        window_size=128,
        q_dtype=jnp.float32,
        merge_enabled=True,
        return_lse=True,
    )
    r0_out, r0_lse = r0["got"]
    np.testing.assert_allclose(
        np.asarray(r0_out), r0["oracle_out"], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(r0_lse), r0["oracle_lse"], atol=1e-5, rtol=1e-5
    )

    # Rank 1 (merge_enabled=False) leaves its Bank A partial & LSE bit-identical.
    r1 = _populate_history_and_run_step(
        rng=rng,
        seq_prefix_lens=seq_prefix_lens,
        seq_q_lens=seq_q_lens,
        total_tokens=48,
        num_heads=16,
        window_size=128,
        q_dtype=jnp.float32,
        merge_enabled=False,
        return_lse=True,
    )
    r1_out, r1_lse = r1["got"]
    np.testing.assert_array_equal(np.asarray(r1_out), np.asarray(r1["inputs"][6]))
    np.testing.assert_array_equal(np.asarray(r1_lse), np.asarray(r1["inputs"][7]))

    # Cross-rank combine of (r0, r1) matches reference merge_rank0_window_lse + combine.
    r0_ref_o, r0_ref_l = merge_rank0_window_lse(
        torch.tensor(True),
        torch.from_numpy(r0["oracle_out"]),
        torch.from_numpy(r0["oracle_lse"]),
        torch.zeros_like(torch.from_numpy(r0["oracle_out"])),
        torch.full_like(torch.from_numpy(r0["oracle_lse"]), float("-inf")),
    )
    comb_got, comb_lse_got = merge_attn_lse_pair(
        torch.from_numpy(np.asarray(r0_out)),
        torch.from_numpy(np.asarray(r0_lse)),
        torch.from_numpy(np.asarray(r1_out)),
        torch.from_numpy(np.asarray(r1_lse)),
    )
    comb_ref, comb_lse_ref = merge_attn_lse_pair(
        r0_ref_o,
        r0_ref_l,
        torch.from_numpy(np.asarray(r1["inputs"][6])),
        torch.from_numpy(np.asarray(r1["inputs"][7])),
    )
    np.testing.assert_allclose(comb_got.numpy(), comb_ref.numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        comb_lse_got.numpy(), comb_lse_ref.numpy(), atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize(
    "cache_layout",
    [
        sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT,
        sparse_mla_kernel.TENSORCORE_CACHE_LAYOUT,
    ],
)
def test_all_kv_cache_layouts_parity(cache_layout: str) -> None:
    rng = np.random.default_rng(505)
    res = _populate_history_and_run_step(
        rng=rng,
        seq_prefix_lens=[160, 40],
        seq_q_lens=[150, 100],
        total_tokens=256,
        num_heads=16,
        window_size=128,
        q_dtype=jnp.float32,
        cache_layout=cache_layout,
        return_lse=True,
    )
    got_out, got_lse = res["got"]
    valid = res["valid_tokens"]
    np.testing.assert_allclose(
        np.asarray(got_out[:valid]), res["oracle_out"][:valid], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(got_lse[:valid]), res["oracle_lse"][:valid], atol=1e-5, rtol=1e-5
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "case_name,seq_prefix_lens,seq_q_lens,total_tokens,num_heads,return_lse,merge_enabled",
    [
        ("prefill_single_1024", [0], [1024], 1024, 64, False, None),
        ("prefill_cached_boundary_1024", [300], [1024], 1024, 64, False, None),
        ("prefill_short_prefix_1024", [50, 200], [400, 624], 1024, 64, False, None),
        ("mixed_padded_1024", [256, 30, 0], [1, 17, 500], 1024, 64, False, None),
        ("decode_t48_dcp_r0", [200] * 48, [1] * 48, 48, 64, True, True),
        ("decode_t48_dcp_r1", [200] * 48, [1] * 48, 48, 64, True, False),
        ("mtp5_t48_dcp_r0", [200] * 8, [6] * 8, 48, 64, True, True),
    ],
)
def test_tpu_pallas_swa_window_lse_merge_parity(
    case_name: str,
    seq_prefix_lens: list[int],
    seq_q_lens: list[int],
    total_tokens: int,
    num_heads: int,
    return_lse: bool,
    merge_enabled: bool | None,
) -> None:
    if jax.devices()[0].platform != "tpu":
        pytest.skip("TPU Pallas kernel test requires a TPU device.")
    rng = np.random.default_rng(700 + len(case_name))
    res = _populate_history_and_run_step(
        rng=rng,
        seq_prefix_lens=seq_prefix_lens,
        seq_q_lens=seq_q_lens,
        total_tokens=total_tokens,
        num_heads=num_heads,
        window_size=128,
        q_dtype=jnp.bfloat16,
        empty_bank_a_tokens={0} if total_tokens >= 48 else None,
        merge_enabled=merge_enabled,
        return_lse=return_lse,
    )
    (
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        cache_nope,
        cache_rope,
        prefix_out,
        prefix_lse,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution,
    ) = res["inputs"]
    merge_arg = (
        jnp.asarray(merge_enabled, jnp.bool_) if merge_enabled is not None else None
    )
    got_tpu = swa_window_merge.sparse_mla_swa_window_lse_merge(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        cache_nope,
        cache_rope,
        prefix_out,
        prefix_lse,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution,
        window_size=128,
        sm_scale=SM_SCALE,
        k_scale=1.25,
        cache_layout=sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        return_lse=return_lse,
        merge_enabled=merge_arg,
    )
    valid = res["valid_tokens"]
    if return_lse:
        got_out, got_lse = got_tpu
        np.testing.assert_allclose(
            np.asarray(got_out[:valid].astype(jnp.float32)),
            res["oracle_out"][:valid],
            atol=2e-2,
            rtol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(got_lse[:valid]),
            res["oracle_lse"][:valid],
            atol=1e-2,
            rtol=1e-2,
        )
    else:
        np.testing.assert_allclose(
            np.asarray(got_tpu[:valid].astype(jnp.float32)),
            res["oracle_out"][:valid],
            atol=2e-2,
            rtol=2e-2,
        )
