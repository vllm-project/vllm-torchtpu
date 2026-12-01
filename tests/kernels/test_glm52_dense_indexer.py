# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Tests for GLM-5.2 DSV4.1 dense-v2 indexer adaptation (DCP1 prefill & DCP2 decode)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    DCP_AXIS_NAME,
    KVLayout,
    cp_local_to_global,
    streamindex_topk,
    streamindex_topk_dcp,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
    _effective_row_lengths,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection import (
    block_topk,
    glm52_dense,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import dense_logits_v2
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PackedFP8Layout,
)

HEADS = 32
HEAD_DIM = 128
TOPK = 2048
PAGE_SIZE = 1024


def _require_v7_sparsecore():
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    info = pltpu.get_tpu_info()
    if info.generation != 7 or info.sparse_core is None:
        pytest.skip("requires TPU v7 with SparseCore")


def _build_sal_cache(
    num_pages: int, *, seed: int = 42, dcp_size: int = 1
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total_pages = dcp_size * num_pages
    cache = np.zeros((total_pages, 33, 4, PAGE_SIZE), dtype=np.uint8)
    # Build a small table of finite E4M3FN bytes so every page gets distinct keys
    # in <0.3s without artificial duplicate-page ties at 1M length.
    lut_f32 = rng.standard_normal((256,), dtype=np.float32) * 0.5
    lut_u8 = np.asarray(jnp.asarray(lut_f32, dtype=jnp.float8_e4m3fn).view(jnp.uint8))
    idx = rng.integers(0, 256, size=(total_pages, 32, 4, PAGE_SIZE), dtype=np.uint8)
    cache[:, :32] = lut_u8[idx]
    cache[:, 32, 0] = rng.integers(
        124, 131, size=(total_pages, PAGE_SIZE), dtype=np.uint8
    )
    return cache


def _decode_sal_pages(cache_np: np.ndarray, page_ids: np.ndarray):
    selected = cache_np[page_ids]
    k_u8 = selected[:, :32, :, :].reshape(-1, 128, PAGE_SIZE)
    k_u8 = np.transpose(k_u8, (0, 2, 1)).reshape(-1, HEAD_DIM)
    k_f32 = np.asarray(jnp.asarray(k_u8).view(jnp.float8_e4m3fn).astype(jnp.float32))
    s_u8 = selected[:, 32, 0, :].reshape(-1).astype(np.uint32)
    s_f32 = (s_u8 << 23).view(np.float32)
    return k_f32, s_f32


# ---------------------------------------------------------------------------
# CPU contract tests (always run)
# ---------------------------------------------------------------------------


def test_default_env_flag_enabled():
    assert envs.TPU_GLM_DENSE_INDEXER_V2 is True


def test_resolve_chunk_rows_glm52_buckets():
    # DCP2 decode (512K width): decode buckets stay unchunked; T=1024 chunks to 256.
    for t in (8, 16, 32, 48, 64, 128):
        assert glm52_dense._resolve_chunk_rows(t, 524288, None) == t
    assert glm52_dense._resolve_chunk_rows(512, 524288, None) == 256
    assert glm52_dense._resolve_chunk_rows(1024, 524288, None) == 256

    # DCP1 prefill (1M width): T=1024 / 512 / 256 chunk to 256 (<= 1 GiB score buffer).
    assert glm52_dense._resolve_chunk_rows(256, 1048576, None) == 256
    assert glm52_dense._resolve_chunk_rows(512, 1048576, None) == 256
    assert glm52_dense._resolve_chunk_rows(1024, 1048576, None) == 256

    # Explicit chunk_rows is respected when it divides tokens.
    assert glm52_dense._resolve_chunk_rows(1024, 1048576, 128) == 128
    # Non-divisor explicit chunk_rows falls back to automatic sizing.
    assert glm52_dense._resolve_chunk_rows(48, 524288, 32) == 48


def test_supports_guard_rejects_invalid_inputs():
    q = jnp.zeros((48, 32, 128), dtype=jnp.float8_e4m3fn)
    cache_sal = jnp.zeros((64, 33, 4, 1024), dtype=jnp.uint8)
    page_indices = jnp.zeros((8 * 512,), dtype=jnp.int32)
    seq_lens = jnp.zeros((8,), dtype=jnp.int32)

    # Wrong layout is rejected everywhere.
    assert not glm52_dense.supports_glm52_dense_indexer(
        q,
        cache_sal,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        dcp_size=2,
    )
    # Score width <= k is rejected.
    assert not glm52_dense.supports_glm52_dense_indexer(
        q,
        cache_sal,
        jnp.zeros((8 * 2,), dtype=jnp.int32),
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
    )
    # Wrong head count is rejected.
    assert not glm52_dense.supports_glm52_dense_indexer(
        jnp.zeros((48, 64, 128), dtype=jnp.float8_e4m3fn),
        cache_sal,
        page_indices,
        seq_lens,
        k=2048,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=2,
    )


# ---------------------------------------------------------------------------
# TPU v7x functional & parity tests
# ---------------------------------------------------------------------------


@pytest.mark.tpu_test
def test_glm52_sal_raw_scores_and_block_topk_return_scores():
    _require_v7_sparsecore()
    num_pages = 64
    pages_per_seq = 48
    width = pages_per_seq * PAGE_SIZE
    cache_np = _build_sal_cache(num_pages, seed=77)
    cache = jnp.asarray(cache_np)

    rng = np.random.default_rng(78)
    T = 48
    seq_lens_list = [45056, 45059, 45061, 45064, 2048, 2050, 1025, 0]
    q = jnp.asarray(
        rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
        dtype=jnp.float8_e4m3fn,
    )
    w_np = rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32)
    weights = jnp.asarray(w_np)
    seq_lens = jnp.asarray(seq_lens_list, dtype=jnp.int32)
    cu_q_lens = jnp.asarray([0, 6, 12, 18, 24, 30, 36, 42, 42], dtype=jnp.int32)
    pt_np = np.zeros((8, pages_per_seq), dtype=np.int32)
    for i in range(7):
        pt_np[i] = (np.arange(pages_per_seq) + i * 5 + 1) % num_pages
    page_table = jnp.asarray(pt_np)
    distribution = jnp.asarray([0, 0, 7], dtype=jnp.int32)
    layout = PackedFP8Layout(num_pages, page_size=PAGE_SIZE)

    row_lengths = _effective_row_lengths(seq_lens, cu_q_lens, distribution, T, width, 1)
    offsets = cu_q_lens.at[-1].set(T)

    scores, maxima = jax.jit(
        lambda: dense_logits_v2.fp8_paged_mqa_logits(
            q,
            cache,
            weights,
            row_lengths,
            page_table,
            query_start_loc=offsets,
            max_model_len=width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
            block_maxima=8,
            visible_only=False,
            ue8m0_scale=True,
        )
    )()
    ids, score_bits = jax.jit(
        lambda: block_topk.block_topk(
            scores,
            row_lengths,
            k=TOPK,
            block_size=8,
            maxima=maxima,
            maxima_block=8,
            return_scores=True,
        )
    )()

    scores_np = np.asarray(scores)
    maxima_np = np.asarray(maxima)
    ids_np = np.asarray(ids)
    ret_scores_np = np.asarray(score_bits).view(np.float32)
    rl_np = np.asarray(row_lengths)
    q_f32 = np.asarray(q.astype(jnp.float32))

    # Trailing padding rows (42..47) must be all -1 and -inf.
    assert np.all(ids_np[42:] == -1)
    assert np.all(np.isneginf(ret_scores_np[42:]))

    for req_idx in (0, 5, 6):
        k_f32, sc_f32 = _decode_sal_pages(cache_np, pt_np[req_idx])
        for row in (req_idx * 6, req_idx * 6 + 5):
            L = int(rl_np[row])
            qk = np.einsum("hd,ld->hl", q_f32[row], k_f32[:L], optimize=True)
            ref = np.sum(np.maximum(qk, 0.0) * w_np[row, :, None], axis=0) * sc_f32[:L]
            assert np.all(np.isneginf(scores_np[row, L:]))
            n_blk = (L + 7) // 8
            pad_vis = np.pad(
                scores_np[row, :L], (0, n_blk * 8 - L), constant_values=-np.inf
            )
            np.testing.assert_array_equal(
                maxima_np[row, :n_blk], pad_vis.reshape(n_blk, 8).max(axis=1)
            )
            valid = ids_np[row][ids_np[row] >= 0]
            assert len(valid) == min(TOPK, L)
            np.testing.assert_array_equal(
                ret_scores_np[row, : len(valid)], scores_np[row, valid]
            )
            ref_top = np.argsort(-ref)[: min(TOPK, L)]
            recall = float(np.sum(ref[valid])) / max(float(np.sum(ref[ref_top])), 1e-6)
            assert recall >= 0.9999, f"row {row} recall {recall}"


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_glm52_dcp2_decode_draft_mixed_idle_and_prefill_in_decode():
    _require_v7_sparsecore()
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires >= 2 TPU devices for DCP2")
    dcp_size, interleave = 2, 4
    mesh = Mesh(np.array(devices[:dcp_size]), (DCP_AXIS_NAME,))
    repl = NamedSharding(mesh, P())

    num_local_pages = 544
    pages_per_seq = 512  # 512K/rank => 1M global
    cache_sharded = jax.device_put(
        jnp.asarray(_build_sal_cache(num_local_pages, seed=2026, dcp_size=dcp_size)),
        NamedSharding(mesh, P(DCP_AXIS_NAME)),
    )

    def make_case(seq_lens_list, q_lens_list, T, *, zeros=False, seed=11):
        rng = np.random.default_rng(seed)
        if zeros:
            q = jnp.zeros((T, HEADS, HEAD_DIM), dtype=jnp.float8_e4m3fn)
            w = jnp.zeros((T, HEADS), dtype=jnp.float32)
        else:
            q = jnp.asarray(
                rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
                dtype=jnp.float8_e4m3fn,
            )
            w = jnp.asarray(rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32))
        n = len(seq_lens_list)
        sl = np.zeros((8,), dtype=np.int32)
        sl[:n] = seq_lens_list
        cq = np.zeros((9,), dtype=np.int32)
        for i, ql in enumerate(q_lens_list):
            cq[i + 1] = cq[i] + ql
        cq[n + 1 :] = cq[n]
        pt = np.zeros((8, pages_per_seq), dtype=np.int32)
        cur = 1
        for i, s in enumerate(seq_lens_list):
            lp = min(pages_per_seq, ((s + 1) // 2 + PAGE_SIZE - 1) // PAGE_SIZE)
            for j in range(lp):
                pt[i, j] = cur % num_local_pages
                cur += 1
        dec = sum(1 for ql in q_lens_list if ql == 1)
        dist = np.array([dec, dec, n], dtype=np.int32)
        return (
            jax.device_put(q, repl),
            jax.device_put(w, repl),
            cache_sharded,
            jax.device_put(jnp.asarray(sl), repl),
            jax.device_put(jnp.asarray(pt.reshape(-1)), repl),
            jax.device_put(jnp.asarray(cq), repl),
            jax.device_put(jnp.asarray(dist), repl),
        )

    def compare(args, T, active_rows, *, slot=0, min_ov=0.99):
        assert glm52_dense.supports_glm52_dense_indexer(
            args[0],
            args[2],
            args[4],
            args[3],
            k=TOPK,
            kv_layout=KVLayout.SEQ_ALONG_LANE,
            dcp_size=dcp_size,
        )
        ref_fn = jax.jit(
            lambda *a: streamindex_topk_dcp(
                *a,
                mesh=mesh,
                k=TOPK,
                compression_ratio=1,
                dcp_size=dcp_size,
                interleave_size=interleave,
                num_kv_pages_per_block=16,
                num_queries_per_block=32,
                kv_layout=KVLayout.SEQ_ALONG_LANE,
                local_window=49152,
                glm_dcp_block_selector=True,
            )
        )
        cand_fn = jax.jit(
            lambda *a: glm52_dense.glm52_dense_indexer_dcp(
                *a,
                mesh=mesh,
                k=TOPK,
                dcp_size=dcp_size,
                interleave_size=interleave,
                scheduling_group_slot=slot,
            )
        )
        ref = np.asarray(ref_fn(*args)).reshape(dcp_size, T, TOPK)
        cand = np.asarray(cand_fn(*args)).reshape(dcp_size, T, TOPK)
        if active_rows < T:
            assert np.all(cand[:, active_rows:, :] == -1)
        for row in range(0, active_rows, max(1, active_rows // 16)):
            rg, cg = set(), set()
            for r in range(dcp_size):
                for x in ref[r, row]:
                    if x >= 0:
                        rg.add(int(cp_local_to_global(int(x), r, dcp_size, interleave)))
                for x in cand[r, row]:
                    if x >= 0:
                        cg.add(int(cp_local_to_global(int(x), r, dcp_size, interleave)))
            assert len(cg) == len(rg), f"row {row}: {len(cg)} != {len(rg)}"
            if rg:
                assert len(rg & cg) / len(rg) >= min_ov

    # 1. D1: 90K uniform MTP5 verify (T=48)
    compare(make_case([90000] * 8, [6] * 8, 48), 48, 48)
    # 2. D2: 1x1M + 7x90K mixed (T=48)
    compare(make_case([1040000] + [90000] * 7, [6] * 8, 48), 48, 48)
    # 3. MTP draft (T=8, 8x1)
    compare(make_case([90000] * 8, [1] * 8, 8), 8, 8)
    # 4. Short seq < k (512 < 2048)
    compare(make_case([512, 1024], [6, 6], 48), 48, 12, min_ov=1.0)
    # 5. Idle DP step (distribution=[0, 0, 0])
    compare(make_case([], [], 48), 48, 0)
    # 6. All-zero dummy warmup (T=48)
    compare(make_case([4096] * 8, [6] * 8, 48, zeros=True), 48, 48, min_ov=0.0)
    # 7. Prefill-in-Decode chunk (T=1024, chunked to 256 x 4)
    compare(make_case([61440], [1024], 1024), 1024, 1024, slot=3)


@pytest.mark.tpu_test
def test_glm52_dcp1_prefill_and_multilayer_scheduling_slots():
    """Verify DCP1 1M prefill (T=256/512/1024) and multi-layer slot isolation."""
    _require_v7_sparsecore()
    num_pages = 1088
    pages_per_seq = 1024  # 1M static width
    cache = jnp.asarray(_build_sal_cache(num_pages, seed=303))
    rng = np.random.default_rng(304)

    for T, seq_len in ((256, 61440), (512, 61440), (1024, 61440), (1024, 524288)):
        q = jnp.asarray(
            rng.standard_normal((T, HEADS, HEAD_DIM), dtype=np.float32) * 0.5,
            dtype=jnp.float8_e4m3fn,
        )
        w = jnp.asarray(rng.uniform(0.5, 1.5, size=(T, HEADS)).astype(np.float32))
        sl = jnp.asarray([seq_len] + [0] * 7, dtype=jnp.int32)
        cq = jnp.asarray([0, T] + [T] * 7, dtype=jnp.int32)
        pt = np.zeros((8, pages_per_seq), dtype=np.int32)
        n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pt[0, :n_pages] = (np.arange(n_pages) + 1) % num_pages
        pi = jnp.asarray(pt.reshape(-1))
        dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)

        assert glm52_dense.supports_glm52_dense_indexer(
            q, cache, pi, sl, k=TOPK, kv_layout=KVLayout.SEQ_ALONG_LANE, dcp_size=1
        )
        ref_fn = jax.jit(
            lambda q_, w_, sl_, pi_, cq_, dist_: streamindex_topk(
                q_,
                w_,
                cache,
                sl_,
                pi_,
                cq_,
                dist_,
                k=TOPK,
                compression_ratio=1,
                num_kv_pages_per_block=(2, 2, 2),
                num_queries_per_block=(1, 128, 128),
                kv_layout=KVLayout.SEQ_ALONG_LANE,
                enable_early_exit=False,
                stream_long_glm_prefill=True,
            )
        )
        ref = np.asarray(ref_fn(q, w, sl, pi, cq, dist))
        # Compile TWO layers in one jitted program with distinct scheduling_group_slot
        # to guarantee libtpu does not reject cross-layer scheduling groups.
        cand_fn = jax.jit(
            lambda q_, w_, sl_, pi_, cq_, dist_: (
                glm52_dense.glm52_dense_indexer(
                    q_, w_, cache, sl_, pi_, cq_, dist_, k=TOPK, scheduling_group_slot=0
                ),
                glm52_dense.glm52_dense_indexer(
                    q_, w_, cache, sl_, pi_, cq_, dist_, k=TOPK, scheduling_group_slot=1
                ),
            )
        )
        cand0, cand1 = cand_fn(q, w, sl, pi, cq, dist)
        cand0_np, cand1_np = np.asarray(cand0), np.asarray(cand1)
        np.testing.assert_array_equal(cand0_np, cand1_np)
        for row in range(0, T, max(1, T // 8)):
            rs = set(int(x) for x in ref[row] if x >= 0)
            cs = set(int(x) for x in cand0_np[row] if x >= 0)
            assert len(cs) == len(rs), f"T={T} row {row}: {len(cs)} != {len(rs)}"
            assert len(rs & cs) / len(rs) >= 0.99
