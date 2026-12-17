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
"""Tests for unified 576B SparseCore KV cache, scatter, sring gather, and E2E MLA."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.distributed.kv_transfer.raiden import byte_spans
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout as layout
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather


def _require_v7_tpu(test_case: unittest.TestCase) -> None:
    try:
        info = pltpu.get_tpu_info()
    except Exception:
        test_case.skipTest("Requires TPU v7x with 16-lane SparseCore")
    if info is None or info.generation != 7 or info.sparse_core is None:
        test_case.skipTest("Requires TPU v7x with 16-lane SparseCore")


class UnifiedSpecAndRaidenTest(unittest.TestCase):
    """CPU-runnable spec, golden scatter, and Raiden manifest/span tests."""

    def test_unified_spec_geometry_zero_overhead(self):
        spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
            kv_cache_utils.KVCacheType.UNIFIED,
            kv_cache_utils.KVCacheLayout.SPARSECORE,
            num_pages=16,
            page_size=256,
            head_dim=576,
            kv_packing=4,
            rope_dim=64,
        )
        self.assertEqual(spec.shape, (16, 288, 128))
        self.assertEqual(spec.jax_dtype, jnp.uint32)
        self.assertEqual(spec.token_bytes, 576)
        self.assertEqual(
            int(np.prod(spec.shape)) * 4,
            16 * 256 * 576,
        )

    def test_unified_jax_scatter_matches_split_golden(self):
        rng = np.random.default_rng(1234)
        num_pages, page_size, num_tokens = 8, 256, 37
        nope_spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
            kv_cache_utils.KVCacheType.NOPE,
            kv_cache_utils.KVCacheLayout.SPARSECORE,
            num_pages,
            page_size,
            512,
        )
        rope_spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
            kv_cache_utils.KVCacheType.ROPE,
            kv_cache_utils.KVCacheLayout.SPARSECORE,
            num_pages,
            page_size,
            64,
        )
        uni_spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
            kv_cache_utils.KVCacheType.UNIFIED,
            kv_cache_utils.KVCacheLayout.SPARSECORE,
            num_pages,
            page_size,
            576,
            rope_dim=64,
        )

        kv_c = jnp.asarray(rng.normal(0.0, 0.25, (num_tokens, 512)), jnp.float8_e4m3fn)
        k_pe = jnp.asarray(rng.normal(0.0, 0.25, (num_tokens, 64)), jnp.float8_e4m3fn)
        seq_lens = jnp.array([20, 17], jnp.int32)
        query_start_loc = jnp.array([0, 20, 37], jnp.int32)
        block_tables = jnp.array([3, 1, 5, 2], jnp.int32)

        n_out, r_out = kv_cache_utils.update_sparse_mla_kv_cache_jax(
            jnp.zeros(nope_spec.shape, jnp.uint32),
            jnp.zeros(rope_spec.shape, jnp.uint32),
            kv_c,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            nope_spec=nope_spec,
            rope_spec=rope_spec,
        )
        u_out = kv_cache_utils.update_sparse_mla_unified_kv_cache_jax(
            jnp.zeros(uni_spec.shape, jnp.uint32),
            kv_c,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            spec=uni_spec,
        )
        u_flat = np.asarray(u_out).reshape(-1, 144)
        np.testing.assert_array_equal(
            u_flat[:, :128], np.asarray(n_out).reshape(-1, 128)
        )
        np.testing.assert_array_equal(
            u_flat[:, 128:], np.asarray(r_out).reshape(-1, 16)
        )

    def test_raiden_glm_manifest_and_spans_for_unified_cache(self):
        import torch

        unified = torch.zeros((4, 288, 128), dtype=torch.uint32)
        dsa_idx = torch.zeros((4, 64, 4, 256), dtype=torch.uint8)
        manifest = rpm.build_glm_mla_pool_manifest(
            named_kv_caches={
                "model.layers.0.self_attn.attn": (unified,),
                "model.layers.0.self_attn.indexer": dsa_idx,
            },
            raw_tensors=[],
            block_size_tokens=256,
        )
        geo = manifest.geometry_by_tag()
        self.assertIn(rpm.TAG_MLA_KV, geo)
        self.assertEqual(geo[rpm.TAG_MLA_KV]["live_bytes_per_block"], 256 * 576)
        (pool,) = manifest.pools_of_class(rpm.TAG_MLA_KV)
        (region,) = pool.regions
        self.assertEqual(region.unit_bytes, 8 * 576)
        self.assertEqual(region.num_units, 32)

        reg = byte_spans.lower_glm_row_spans(
            tag=rpm.TAG_MLA_KV,
            num_tokens=300,
            transfer_rank=0,
            parallelism=1,
            page_tokens=256,
            live_bytes_per_block=256 * 576,
            row_bytes=region.unit_bytes,
            block_ids=[10, 11],
        )
        # 256 full + ceil(44/8)*8 = 48 tail tokens = 304 * 576 bytes.
        self.assertEqual(reg.declared_bytes, (256 + 48) * 576)

        dcp_reg = byte_spans.lower_glm_dcp_row_spans(
            tag=rpm.TAG_MLA_KV,
            num_tokens=256,
            page_tokens=256,
            live_bytes_per_block=256 * 576,
            row_bytes=region.unit_bytes,
            block_ids=[10],
            dst_dcp_size=2,
            interleave_tokens=8,
        )
        self.assertEqual(dcp_reg.declared_bytes, 256 * 576)


@pytest.mark.tpu_test
class UnifiedSparseCoreTpuTest(unittest.TestCase):
    """Hardware bit-exactness tests for unified scatter, sring gather, and E2E MLA."""

    def setUp(self):
        super().setUp()
        _require_v7_tpu(self)

    def test_unified_scatter_pallas_matches_jax_golden_and_dcp(self):
        rng = np.random.default_rng(77)
        num_pages, page_size, num_tokens = 16, 256, 48
        spec = kv_cache_utils.SparseMLAKVCacheSpec.create(
            kv_cache_utils.KVCacheType.UNIFIED,
            kv_cache_utils.KVCacheLayout.SPARSECORE,
            num_pages,
            page_size,
            576,
            rope_dim=64,
        )
        kv_c = jnp.asarray(rng.normal(0.0, 0.25, (num_tokens, 512)), jnp.float8_e4m3fn)
        k_pe = jnp.asarray(rng.normal(0.0, 0.25, (num_tokens, 64)), jnp.float8_e4m3fn)
        seq_lens = jnp.array([25, 23], jnp.int32)
        qsl = jnp.array([0, 25, 48], jnp.int32)
        bt = jnp.array([4, 2, 7, 1], jnp.int32)
        init = jnp.zeros(spec.shape, jnp.uint32)

        got = kv_cache_utils.update_sparse_mla_unified_kv_cache(
            init, kv_c, k_pe, seq_lens, bt, qsl, spec=spec
        )
        want = kv_cache_utils.update_sparse_mla_unified_kv_cache_jax(
            init, kv_c, k_pe, seq_lens, bt, qsl, spec=spec
        )
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

        for rank in (0, 1):
            got_d = kv_cache_utils.update_sparse_mla_unified_kv_cache_dcp(
                init,
                kv_c,
                k_pe,
                seq_lens,
                bt,
                qsl,
                jnp.int32(rank),
                spec=spec,
                dcp_size=2,
                interleave_size=8,
            )
            want_d = kv_cache_utils.update_sparse_mla_unified_kv_cache_dcp_jax(
                init,
                kv_c,
                k_pe,
                seq_lens,
                bt,
                qsl,
                jnp.int32(rank),
                spec=spec,
                dcp_size=2,
                interleave_size=8,
            )
            np.testing.assert_array_equal(np.asarray(got_d), np.asarray(want_d))

    def test_sring_and_fallback_bit_exact_unified_and_dual_with_live(self):
        rng = np.random.default_rng(99)
        pages, ps = 16, 256
        nope_u8 = rng.integers(0, 256, (pages, ps, 4, 128), dtype=np.uint8)
        rope_u8 = rng.integers(0, 256, (pages, ps, 64), dtype=np.uint8)
        nope_sc = jnp.asarray(layout.pack_nope(nope_u8))
        rope_sc = jnp.asarray(layout.pack_rope_packed(rope_u8))
        uni_sc = jnp.asarray(layout.pack_unified_cache(nope_u8, rope_u8, ps))
        flat_nope = layout.flatten_nope_rows(np.asarray(nope_sc))
        flat_rope_u8 = rope_u8.reshape(-1, 64)
        flat_rope_128 = np.pad(flat_rope_u8, ((0, 0), (0, 64)))

        for T, K in ((64, 2048), (48, 2048), (8, 2048), (2, 2048)):
            out_size = T * K
            idx_np = rng.integers(0, pages * ps, (T, K), dtype=np.int32)
            idx = jnp.asarray(idx_np)
            sel = idx_np.reshape(-1)
            exp_nope = flat_nope[sel]
            exp_rope_s128 = layout.pack_selected_rope_for_tc(flat_rope_128[sel])
            exp_rope_p64 = layout.pack_selected_rope_for_tc_p64(flat_rope_u8[sel])

            for unified in (True, False):
                for ring_slots in (4, 0):
                    for p64 in (False, True):
                        gn, gr = native_sc_gather.dsa_gather_native_sc(
                            uni_sc if unified else nope_sc,
                            None if unified else rope_sc,
                            idx,
                            out_size=out_size,
                            ring_slots=ring_slots,
                            pack_rope_p64=p64,
                        )
                        np.testing.assert_array_equal(np.asarray(gn), exp_nope)
                        np.testing.assert_array_equal(
                            np.asarray(gr), exp_rope_p64 if p64 else exp_rope_s128
                        )

            # Dynamic num_live_indices partial ragged tests (including 0 & non-aligned)
            for live_n in (0, 128, 3000, out_size // 2 + 128, out_size):
                for unified in (True, False):
                    for p64 in (False, True):
                        gn, gr = native_sc_gather.dsa_gather_native_sc(
                            uni_sc if unified else nope_sc,
                            None if unified else rope_sc,
                            idx,
                            out_size=out_size,
                            ring_slots=4,
                            num_live_indices=jnp.int32(live_n),
                            pack_rope_p64=p64,
                        )
                        if live_n > 0:
                            np.testing.assert_array_equal(
                                np.asarray(gn)[:live_n], exp_nope[:live_n]
                            )
                            pack = 8 if p64 else 4
                            groups = live_n // pack
                            exp_r = exp_rope_p64 if p64 else exp_rope_s128
                            np.testing.assert_array_equal(
                                np.asarray(gr)[:groups], exp_r[:groups]
                            )

    def test_e2e_sparse_ragged_paged_attention_unified_and_p64_parity(self):
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(2026), 3)
        pages, ps, T, H, K = 32, 256, 64, 32, 2048
        nope_fp8 = (
            jax.random.normal(k1, (pages, ps, 512), jnp.bfloat16) * 0.25
        ).astype(jnp.float8_e4m3fn)
        nope_u32 = jax.lax.bitcast_convert_type(
            nope_fp8.reshape(pages, ps, 128, 4), jnp.uint32
        )
        rope_bf16 = jax.random.normal(k2, (pages, ps, 32), jnp.bfloat16) * 0.25
        rope_flat = jax.lax.bitcast_convert_type(
            rope_bf16.reshape(pages * ps, 16, 2), jnp.uint32
        )
        rope_u32 = rope_flat.reshape(pages, ps // 8, 128)
        uni_u32 = jnp.concatenate(
            [nope_u32.reshape(pages * ps, 128), rope_flat], axis=1
        ).reshape(pages, ps * 9 // 8, 128)
        q = jax.random.normal(k3, (T, H, 576), jnp.bfloat16) * 0.25
        rng = np.random.default_rng(55)
        topk = jnp.asarray(rng.integers(0, pages * ps, (T, K), dtype=np.int32))
        cu_q = jnp.array([0, T], jnp.int32)
        dist = jnp.array([0, 1, 1], jnp.int32)

        ref = sparse_mla.sparse_ragged_paged_attention(
            q,
            nope_u32,
            rope_u32,
            topk,
            None,
            cu_q,
            dist,
            sm_scale=0.125,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            sparsecore_gather_ring_slots=0,
            sparsecore_pack_rope_p64=False,
        )
        ref_np = np.asarray(ref, dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(ref_np)))

        ref_cap = sparse_mla.sparse_ragged_paged_attention(
            q,
            nope_u32,
            rope_u32,
            topk,
            None,
            cu_q,
            dist,
            sm_scale=0.125,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            sparsecore_gather_ring_slots=0,
            sparsecore_pack_rope_p64=False,
            topk_cap=512,
        )
        ref_cap_np = np.asarray(ref_cap, dtype=np.float32)

        for cache_layout, n_arg, r_arg in (
            (sparse_mla.SPARSECORE_CACHE_LAYOUT, nope_u32, rope_u32),
            (sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT, uni_u32, None),
        ):
            for p64 in (False, True):
                for cap, expected_np in ((None, ref_np), (512, ref_cap_np)):
                    got = sparse_mla.sparse_ragged_paged_attention(
                        q,
                        n_arg,
                        r_arg,
                        topk,
                        None,
                        cu_q,
                        dist,
                        sm_scale=0.125,
                        cache_layout=cache_layout,
                        sparsecore_gather_ring_slots=4,
                        sparsecore_pack_rope_p64=p64,
                        topk_cap=cap,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(got, dtype=np.float32), expected_np
                    )

    def test_e2e_unified_with_use_live_rows_dcp_decode_parity(self):
        """Fused Unified 576B + src_sem sring + live_row_counts + TC fast_rows."""
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(4589), 4)
        pages, ps, T, H, K = 32, 256, 48, 64, 2048
        nope_fp8 = (
            jax.random.normal(k1, (pages, ps, 512), jnp.bfloat16) * 0.25
        ).astype(jnp.float8_e4m3fn)
        nope_u32 = jax.lax.bitcast_convert_type(
            nope_fp8.reshape(pages, ps, 128, 4), jnp.uint32
        )
        rope_bf16 = jax.random.normal(k2, (pages, ps, 32), jnp.bfloat16) * 0.25
        rope_flat = jax.lax.bitcast_convert_type(
            rope_bf16.reshape(pages * ps, 16, 2), jnp.uint32
        )
        rope_u32 = rope_flat.reshape(pages, ps // 8, 128)
        uni_u32 = jnp.concatenate(
            [nope_u32.reshape(pages * ps, 128), rope_flat], axis=1
        ).reshape(pages, ps * 9 // 8, 128)

        q_nope = jax.random.normal(k3, (T, H, 512), jnp.bfloat16) * 0.25
        q_pe = jax.random.normal(k4, (T, H, 64), jnp.bfloat16) * 0.25

        rng = np.random.default_rng(4573)
        topk_np = np.full((T, K), -1, dtype=np.int32)
        # Mix short, half-live (~1024), and overflow (>1152) rows to exercise
        # both fast_rows=1152 and full-width paths plus quarter-batch live skip.
        live_lens = np.concatenate(
            [
                rng.integers(1, 1025, size=40),
                np.array([1, 64, 512, 1024, 1152, 1153, 1600, 2048]),
            ]
        )
        for r, ln in enumerate(live_lens):
            topk_np[r, :ln] = rng.integers(0, pages * ps, size=ln, dtype=np.int32)
        topk = jnp.asarray(topk_np)
        cu_q = jnp.arange(T + 1, dtype=jnp.int32)
        dist = jnp.array([T, T, T], jnp.int32)

        ref_out, ref_lse = sparse_mla.sparse_ragged_paged_attention(
            q_nope,
            nope_u32,
            rope_u32,
            topk,
            None,
            cu_q,
            dist,
            sm_scale=0.125,
            return_lse=True,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            attention_kernel_batch_size=8,
            sparsecore_gather_ring_slots=4,
            use_live_rows=False,
            q_pe=q_pe,
            lse_lane_dense=True,
        )
        for cache_layout, n_arg, r_arg in (
            (sparse_mla.SPARSECORE_CACHE_LAYOUT, nope_u32, rope_u32),
            (sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT, uni_u32, None),
        ):
            got_out, got_lse = sparse_mla.sparse_ragged_paged_attention(
                q_nope,
                n_arg,
                r_arg,
                topk,
                None,
                cu_q,
                dist,
                sm_scale=0.125,
                return_lse=True,
                cache_layout=cache_layout,
                attention_kernel_batch_size=8,
                sparsecore_gather_ring_slots=4,
                use_live_rows=True,
                q_pe=q_pe,
                lse_lane_dense=True,
            )
            np.testing.assert_array_equal(
                np.asarray(got_out, dtype=np.float32),
                np.asarray(ref_out, dtype=np.float32),
            )
            np.testing.assert_array_equal(
                np.asarray(got_lse, dtype=np.float32),
                np.asarray(ref_lse, dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
