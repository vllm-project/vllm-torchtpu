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
"""CPU unit tests for Sparse MLA TurboQuant 4-bit + DCP8 + Raiden KV transfer."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.kv_transfer.raiden import byte_spans as rbs
from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
from vllm_torchtpu.layers.adapter.attention import (
    PallasMLAttentionBackend,
    VllmTPUDeepseekV32IndexerBackend,
)
from vllm_torchtpu.layers.adapter.turboquant_attention import (
    check_turboquant_config,
    set_active_turboquant_preset,
)
from vllm_torchtpu.layers.core import attention_interface
from vllm_torchtpu.layers.core import turboquant as tq
from vllm_torchtpu.kv_cache_spec_normalizer import normalize_kv_cache_specs_for_tpu


def _mock_cfg(**kw: Any) -> Any:
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=kw.get("cache_dtype", "turboquant_4bit_nc"),
            block_size=kw.get("block_size", 256),
            user_specified_block_size=kw.get("user_specified_block_size", True),
            enable_prefix_caching=kw.get("enable_prefix_caching", True),
            mamba_cache_mode=kw.get("mamba_cache_mode", "align"),
            mamba_block_size=None,
            kv_cache_dtype_skip_layers=[],
        ),
        model_config=SimpleNamespace(
            use_mla=kw.get("use_mla", True),
            hf_text_config=SimpleNamespace(
                index_topk=kw.get("index_topk", 2048),
                kv_lora_rank=kw.get("kv_lora_rank", 512),
            ),
            get_head_size=lambda: kw.get("head_size", 128),
            is_hybrid=False,
            max_model_len=kw.get("max_model_len", 131072),
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=kw.get("pcp", 1),
            decode_context_parallel_size=kw.get("dcp", 8),
            cp_kv_cache_interleave_size=kw.get("interleave", 4),
        ),
    )


def test_check_turboquant_config_sparse_mla_dcp():
    check_turboquant_config(_mock_cfg(dcp=8, interleave=4, block_size=256))
    with pytest.raises(ValueError, match="multiple of 4"):
        check_turboquant_config(_mock_cfg(dcp=8, interleave=2, block_size=256))
    with pytest.raises(ValueError, match="divisible by"):
        check_turboquant_config(_mock_cfg(dcp=8, interleave=64, block_size=96))
    with pytest.raises(NotImplementedError, match="DCP"):
        check_turboquant_config(_mock_cfg(use_mla=False, dcp=2, block_size=64))


@pytest.mark.parametrize("packed_rope_env", [False, True])
def test_kv_cache_spec_normalization_and_page_bytes_with_packed_rope_env(
    monkeypatch: pytest.MonkeyPatch, packed_rope_env: bool
):
    monkeypatch.setattr(envs, "TPU_SPARSE_MLA_PACKED_ROPE", packed_rope_env)
    monkeypatch.setattr(envs, "TPU_SPARSE_MLA_NOPE_LAYOUT", "sparsecore")
    monkeypatch.setattr(envs, "TPU_SPARSE_MLA_ROPE_LAYOUT", "sparsecore")
    set_active_turboquant_preset("turboquant_4bit_nc")

    nope_spec, rope_spec = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        num_blocks=10,
        block_size=256,
        head_size=576,
        cache_dtype_str="turboquant_4bit_nc",
    )
    assert nope_spec.shape == (10, 128, 128)
    assert nope_spec.torch_dtype == torch.uint32
    assert rope_spec.shape == (10, 64, 128)
    assert rope_spec.torch_dtype == torch.uint32
    assert rope_spec.packed_rope is False

    mla_page = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        256, 1, 576, torch.uint8
    )
    monkeypatch.setattr(envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", False)
    monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", "sal")
    idx_page = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        256, 1, 128, torch.uint8
    )
    assert mla_page == 256 * 384  # 98,304 B
    assert idx_page == 256 * 132  # 33,792 B
    # Total per-token footprint: 384 + 132 = 516 B vs 708 B (packed-RoPE FP8)
    # and 772 B (padded-RoPE FP8).
    assert (mla_page + idx_page) // 256 == 516

    raw_specs = {
        "model.layers.0.self_attn.attn": MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.uint8,
            cache_dtype_str="turboquant_4bit_nc",
            page_size_padded=mla_page,
            num_head_slots=1,
            state_content_bytes=mla_page // 256,
        ),
        "model.layers.0.self_attn.indexer.k_cache": MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8,
            page_size_padded=idx_page,
            num_head_slots=1,
            state_content_bytes=idx_page // 256,
        ),
    }
    norm = normalize_kv_cache_specs_for_tpu(
        raw_specs,
        torch.uint8,
        attention_backend=PallasMLAttentionBackend,
    )
    mla_norm = norm["model.layers.0.self_attn.attn"]
    idx_norm = norm["model.layers.0.self_attn.indexer.k_cache"]
    assert mla_norm.head_size == 576
    assert mla_norm.page_size_bytes == 98304
    assert idx_norm.page_size_bytes == 33792


def test_raiden_pool_manifest_fingerprint_and_dcp8_byte_spans():
    num_blocks = 16
    block_size = 256
    kv_caches: dict[str, Any] = {}
    for layer_idx in range(2):
        prefix = f"model.layers.{layer_idx}.self_attn"
        nope = torch.empty((num_blocks, 128, 128), dtype=torch.int32)
        rope = torch.empty((num_blocks, 64, 128), dtype=torch.int32)
        idx = torch.empty((num_blocks, 33, 4, block_size), dtype=torch.uint8)
        kv_caches[f"{prefix}.attn"] = (nope, rope)
        kv_caches[f"{prefix}.indexer.k_cache"] = idx

    manifest = rpm.build_glm_mla_pool_manifest(
        named_kv_caches=kv_caches,
        raw_tensors=(),
        block_size_tokens=block_size,
        indexer_seq_along_lane=True,
        nope_tokens_per_row=2,
    )
    assert len(manifest.pools) == 6
    by_tag = manifest.geometry_by_tag()
    assert by_tag[rpm.TAG_MLA_NOPE]["live_bytes_per_block"] == 65536
    assert by_tag[rpm.TAG_MLA_ROPE]["live_bytes_per_block"] == 32768
    assert by_tag[rpm.TAG_DSA_IDX]["live_bytes_per_block"] == 33792

    def fake_layout_getter(t: torch.Tensor):
        if t.ndim == 3:
            return ((2, 1, 0), ((8, 128),), 32)
        return ((3, 2, 1, 0), ((4, 128), (4, 1)), 8)

    fp, payload = rlf.measured_glm_layout_fingerprint(
        manifest,
        page_tokens=block_size,
        indexer_seq_along_lane=True,
        nope_tokens_per_row=2,
        layout_getter=fake_layout_getter,
        package_version=lambda _: "0.0.0",
    )
    assert isinstance(fp, str) and len(fp) == 64
    assert payload["layouts"][rpm.TAG_MLA_NOPE]["page_shape"] == [128, 1, 128]
    # Mismatched nope_tokens_per_row=1 on a 2-tokens/row manifest must fail closed!
    with pytest.raises(RuntimeError, match="page geometry"):
        rlf.measured_glm_layout_fingerprint(
            manifest,
            page_tokens=block_size,
            indexer_seq_along_lane=True,
            nope_tokens_per_row=1,
            layout_getter=fake_layout_getter,
            package_version=lambda _: "0.0.0",
        )

    # DCP8 identity spans (1P1D symmetric DCP=8).
    id_reg = rbs.lower_glm_dcp_identity_spans(
        tag="mla.nope.l0",
        num_tokens=4096,
        page_tokens=block_size,
        dcp_size=8,
        dcp_rank=3,
        live_bytes_per_block=65536,
        block_ids=[5, 9],
    )
    assert id_reg.declared_bytes == 2 * 65536
    assert all(s.dst_unit_ordinal == 3 for s in id_reg.spans)

    # DCP8 row spans (generalized chunking: 4 tokens / 2 tokens_per_row * 512 B = 1024 B).
    chunk_b = rbs.glm_dcp_chunk_bytes(
        page_tokens=256,
        live_bytes_per_block=65536,
        row_bytes=512,
        interleave_tokens=4,
    )
    assert chunk_b == 1024
    row_reg = rbs.lower_glm_dcp_row_spans(
        tag="mla.nope.l0",
        num_tokens=512,
        page_tokens=256,
        live_bytes_per_block=65536,
        row_bytes=512,
        block_ids=[2, 7],
        dst_dcp_size=8,
        interleave_tokens=4,
    )
    assert row_reg.declared_bytes == 128 * 1024

    # Negative controls:
    # 1) Default nope_tokens_per_row=1 rejects 128-row SparseCore nope when block_size=256.
    with pytest.raises(rpm.ManifestError, match="nope rows 128 do not match"):
        rpm.build_glm_mla_pool_manifest(
            named_kv_caches=kv_caches,
            raw_tensors=(),
            block_size_tokens=block_size,
            indexer_seq_along_lane=True,
        )
    # 2) 4D TensorCore mla.nope with 128 rows != 256 is rejected even if nope_tokens_per_row=2.
    bad_4d = {
        "model.layers.0.self_attn.attn": (
            torch.empty((num_blocks, 128, 4, 128), dtype=torch.uint8),
            torch.empty((num_blocks, 64, 4, 128), dtype=torch.uint8),
        )
    }
    with pytest.raises(rpm.ManifestError, match="nope rows 128 do not match"):
        rpm.build_glm_mla_pool_manifest(
            named_kv_caches=bad_4d,
            raw_tensors=(),
            block_size_tokens=256,
            nope_tokens_per_row=2,
        )
    # 3) 3D with 64 rows (4 tokens/row) is rejected under nope_tokens_per_row=2.
    bad_3d = {
        "model.layers.0.self_attn.attn": (
            torch.empty((num_blocks, 64, 128), dtype=torch.int32),
            torch.empty((num_blocks, 64, 128), dtype=torch.int32),
        )
    }
    with pytest.raises(rpm.ManifestError, match="nope rows\\*2"):
        rpm.build_glm_mla_pool_manifest(
            named_kv_caches=bad_3d,
            raw_tensors=(),
            block_size_tokens=256,
            nope_tokens_per_row=2,
        )


def test_pack_lane_dense_and_kv_write_in_gather_64word_nope():
    rng = np.random.default_rng(7)
    tables = tq.make_mla_latent_tables()
    latent = jnp.asarray(rng.standard_normal((12, 512)), jnp.bfloat16)
    k_pe = jnp.asarray(rng.standard_normal((12, 64)), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    codes, rope_row = attention_interface._tq_pack_sparse_mla_latent(
        latent, k_pe, tables
    )
    assert codes.shape == (12, 256) and rope_row.shape == (12, 66)

    nope_dense = attention_interface._pack_lane_dense(codes, 256)
    rope_dense = attention_interface._pack_lane_dense(rope_row, 128)
    assert nope_dense.shape == (12, 128) and nope_dense.dtype == jnp.uint32
    assert rope_dense.shape == (12, 128) and rope_dense.dtype == jnp.uint32

    nope_ref = kv_cache_utils.pack_tokens(codes, 256)
    rope_ref = kv_cache_utils.pack_tokens(rope_row, 128)
    np.testing.assert_array_equal(np.asarray(nope_dense[:, :64]), np.asarray(nope_ref))
    np.testing.assert_array_equal(np.asarray(nope_dense[:, 64:]), 0)
    np.testing.assert_array_equal(np.asarray(rope_dense[:, :32]), np.asarray(rope_ref))
    np.testing.assert_array_equal(np.asarray(rope_dense[:, 32:]), 0)

    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE, KVCacheLayout.SPARSECORE, 8, 256, 256
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout.SPARSECORE, 8, 256, 66
    )
    assert attention_interface.kv_write_in_gather_supported(
        nope_spec, rope_spec, num_tokens=12, topk=2048
    )
    dst = jnp.arange(12, dtype=jnp.int32)
    packed_write = native_sc_gather.pack_write_rows(dst, nope_dense, rope_dense)
    assert packed_write.shape == (3 * 16, 128)
    packed_from_64 = native_sc_gather.pack_write_rows(dst, nope_ref, rope_ref)
    np.testing.assert_array_equal(np.asarray(packed_write), np.asarray(packed_from_64))

    # Guard checks in dsa_gather_native_sc for narrow NoPE.
    dummy_nope = jnp.zeros((2, 128, 128), jnp.uint32)
    dummy_rope = jnp.zeros((2, 64, 128), jnp.uint32)
    dummy_idx = jnp.zeros((1, 64), jnp.int32)
    with pytest.raises(ValueError, match="packed_out"):
        native_sc_gather.dsa_gather_native_sc(
            dummy_nope,
            dummy_rope,
            dummy_idx,
            out_size=64,
            packed_out=True,
            nope_words=64,
        )


def test_tq_split_entry_adaptive_slice_sz_matches_exact_tile(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify DCP live_widths `slice_sz` slicing on oversized VMEM buffers."""
    from vllm_torchtpu.kernels.mla.sparse import turboquant as sparse_tq

    def cpu_tpu_bitcast(x: jax.Array, dtype: Any) -> jax.Array:
        dt = jnp.dtype(dtype)
        if dt.itemsize == x.dtype.itemsize:
            return jax.lax.bitcast_convert_type(x, dt)
        # uint32/int32 [rows, 128] -> 1-byte [rows * 4, 128] sublane-interleaved.
        y = jax.lax.bitcast_convert_type(x, dt)
        return y.transpose(0, 2, 1).reshape(x.shape[0] * 4, x.shape[1])

    class _MockRef:
        def __init__(self, arr: jax.Array):
            self._arr = arr
            self.at = self

        def __getitem__(self, idx: Any) -> Any:
            if idx is Ellipsis:
                return self._arr
            if isinstance(idx, tuple) and hasattr(idx[0], "start"):
                s0 = slice(int(idx[0].start), int(idx[0].start) + int(idx[0].size))
                return _MockRef(self._arr[s0, idx[1]])
            return _MockRef(self._arr[idx])

    monkeypatch.setattr(sparse_tq.pltpu, "bitcast", cpu_tpu_bitcast)
    monkeypatch.setattr(
        sparse_tq.pltpu, "reciprocal", lambda x, approx=True: jnp.reciprocal(x), raising=False
    )
    monkeypatch.setattr(
        sparse_tq.pl, "reciprocal", lambda x, approx=True: jnp.reciprocal(x)
    )

    rng = np.random.default_rng(19)
    bkv_sz = 256
    slice_sz = 64
    kv_len = jnp.int32(47)
    tables = tq.make_mla_latent_tables()
    latent = jnp.asarray(rng.standard_normal((bkv_sz, 512)), jnp.bfloat16)
    k_pe = jnp.asarray(rng.standard_normal((bkv_sz, 64)), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    codes, rope_row = attention_interface._tq_pack_sparse_mla_latent(
        latent, k_pe, tables
    )
    n_words = kv_cache_utils.pack_tokens(codes, 256)
    r_words = kv_cache_utils.pack_tokens(rope_row, 128)
    low_16 = jnp.uint32(0x0000FFFF)
    nope_pairs = []
    for p_i in range(0, bkv_sz, 2):
        x_s, y_s = native_sc_gather._delta_swap(
            n_words[p_i : p_i + 1], n_words[p_i + 1 : p_i + 2], 16, low_16
        )
        nope_pairs.append(jnp.concatenate([x_s, y_s], axis=-1))
    nope_full = jnp.concatenate(nope_pairs, axis=0)
    rope_quads = []
    for q_i in range(0, bkv_sz, 4):
        t_quad = native_sc_gather.transpose_quad(
            [r_words[q_i + j : q_i + j + 1] for j in range(4)]
        )
        rope_quads.append(jnp.concatenate(t_quad, axis=-1))
    rope_full = jnp.concatenate(rope_quads, axis=0)

    q_nope = jnp.asarray(rng.standard_normal((16, 512)) * 0.2, jnp.bfloat16)
    q_pe_128 = jnp.asarray(rng.standard_normal((16, 128)) * 0.2, jnp.bfloat16)

    out_sliced, l_sliced, m_sliced = sparse_tq.tq_split_entry(
        _MockRef(nope_full),
        _MockRef(rope_full),
        q_nope,
        q_pe_128,
        kv_len,
        bkv_sz=bkv_sz,
        rope_scale=0.75,
        sm_scale=576**-0.5,
        q_dtype=jnp.bfloat16,
        o_dim=512,
        slice_sz=slice_sz,
    )
    out_exact, l_exact, m_exact = sparse_tq.tq_split_entry(
        _MockRef(nope_full[: slice_sz // 2]),
        _MockRef(rope_full[: slice_sz // 4]),
        q_nope,
        q_pe_128,
        kv_len,
        bkv_sz=slice_sz,
        rope_scale=0.75,
        sm_scale=576**-0.5,
        q_dtype=jnp.bfloat16,
        o_dim=512,
        slice_sz=None,
    )
    assert not np.isnan(np.asarray(out_sliced)).any()
    np.testing.assert_array_equal(np.asarray(out_sliced), np.asarray(out_exact))
    np.testing.assert_array_equal(np.asarray(l_sliced), np.asarray(l_exact))
    np.testing.assert_array_equal(np.asarray(m_sliced), np.asarray(m_exact))


def test_dcp8_interleaved_scatter_and_hadamard_commutes_with_lse_merge():
    """8-rank DCP interleaved cache scatter + Hadamard-folded Q/UV + LSE merge."""
    rng = np.random.default_rng(42)
    dcp_size = 8
    interleave_size = 4
    page_size = 256
    num_pages_per_rank = 2
    cache_tokens = 320  # spans >1 page across the 8*256=2048 virtual page
    q_tokens = 6
    num_heads = 16
    qk_nope_dim = 192
    v_head_dim = 256
    sm_scale = (512 + 64) ** -0.5
    k_scale = 0.85

    tables = tq.make_mla_latent_tables()
    h_mat = jnp.asarray(tables.hadamard, dtype=jnp.float32)

    latent = jnp.asarray(rng.standard_normal((cache_tokens, 512)), jnp.bfloat16)
    k_pe = jnp.asarray(
        rng.standard_normal((cache_tokens, 64)) / k_scale, jnp.float32
    ).astype(jnp.float8_e4m3fn)
    codes_swapped, rope_row = attention_interface._tq_pack_sparse_mla_latent(
        latent, k_pe, tables
    )

    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE, KVCacheLayout.SPARSECORE, num_pages_per_rank, page_size, 256
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout.SPARSECORE, num_pages_per_rank, page_size, 66
    )
    seq_lens = jnp.array([cache_tokens], jnp.int32)
    block_tables = jnp.array([0, 1], jnp.int32)
    query_start_loc = jnp.array([0, cache_tokens], jnp.int32)

    rank_caches = []
    for r in range(dcp_size):
        n_r, p_r = kv_cache_utils.update_sparse_mla_kv_cache_dcp_jax(
            jnp.zeros(nope_spec.shape, nope_spec.jax_dtype),
            jnp.zeros(rope_spec.shape, nope_spec.jax_dtype),
            codes_swapped,
            rope_row,
            seq_lens,
            block_tables,
            query_start_loc,
            jnp.int32(r),
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
        )
        rank_caches.append((n_r, p_r))

    # Build random Q, W_UK_T, W_UV and fold Hadamard H into W_UK_T and W_UV.
    q_nope_raw = jnp.asarray(
        rng.standard_normal((q_tokens, num_heads, qk_nope_dim)) * 0.2, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((q_tokens, num_heads, 64)) * 0.2, jnp.bfloat16
    )
    w_uk_t = jnp.asarray(
        rng.standard_normal((num_heads, qk_nope_dim, 512)) * 0.08, jnp.float32
    )
    w_uv = jnp.asarray(
        rng.standard_normal((num_heads, 512, v_head_dim)) * 0.08, jnp.float32
    )
    w_uk_t_rot = jnp.einsum("hqd,de->hqe", w_uk_t, h_mat)
    w_uv_rot = jnp.einsum("de,hev->hdv", h_mat, w_uv)

    ql_nope_unrot = jnp.einsum("thq,hqd->thd", q_nope_raw.astype(jnp.float32), w_uk_t)
    ql_nope_rot = jnp.einsum("thq,hqd->thd", q_nope_raw.astype(jnp.float32), w_uk_t_rot)

    # Reconstruct rotated-basis latents from each rank's physical SparseCore words
    # via the exact delta-swap + SWAR fp8 nibble unpack path used on TPU.
    codes_raw, norm_bytes = tq.quantize_mla_latent(latent, tables)
    dequant_orig = tq.dequant_mla_latent_ref(codes_raw, norm_bytes, tables)
    k_pe_f32 = k_pe.astype(jnp.float32) * k_scale

    # Select top-k positions per query token; force token 0 to have positions on
    # only a subset of DCP ranks so empty-rank LSE = -inf is exercised!
    topk = 64
    global_topk = np.zeros((q_tokens, topk), dtype=np.int32)
    even_rank_positions = [
        p for p in range(cache_tokens) if ((p // interleave_size) % dcp_size) in (0, 2, 5)
    ]
    global_topk[0] = rng.choice(even_rank_positions, size=topk, replace=False)
    for t in range(1, q_tokens):
        global_topk[t] = rng.choice(cache_tokens, size=topk, replace=False)

    # Helper: unpack a rank's SparseCore NoPE & RoPE caches at local token indices.
    low_16 = jnp.uint32(0x0000FFFF)

    def gather_and_unpack_rank(n_cache, r_cache, local_idx_list):
        # Pad to even count for pair delta-swap, and multiple of 4 for rope quad.
        pad_len = ((max(len(local_idx_list), 1) + 3) // 4) * 4
        padded_idx = list(local_idx_list) + [0] * (pad_len - len(local_idx_list))
        n_flat = n_cache.reshape(-1, 64)
        r_flat = r_cache.reshape(-1, 32)
        # Pair delta-swap on NoPE 64-word rows -> 128-word rows -> uint8 -> SWAR FP8.
        nope_pairs = []
        for p_i in range(0, pad_len, 2):
            x = n_flat[padded_idx[p_i] : padded_idx[p_i] + 1]
            y = n_flat[padded_idx[p_i + 1] : padded_idx[p_i + 1] + 1]
            x_s, y_s = native_sc_gather._delta_swap(x, y, 16, low_16)
            nope_pairs.append(jnp.concatenate([x_s, y_s], axis=-1))
        nope_u32 = jnp.concatenate(nope_pairs, axis=0)
        fp8_lo, fp8_hi = tq.unpack_mla_fp8_nibbles_u32(nope_u32)
        # Note: on CPU `bitcast_convert_type` of uint32(N, 128) -> uint8(N, 128, 4)
        # has byte lanes in the trailing axis; transpose (0, 2, 1) matches TPU's
        # `pltpu.bitcast(..., jnp.uint8)` sublane-interleaved byte order!
        lo_bytes = (
            jax.lax.bitcast_convert_type(fp8_lo, jnp.float8_e4m3fn)
            .transpose(0, 2, 1)
            .reshape(pad_len, 256)
        )
        hi_bytes = (
            jax.lax.bitcast_convert_type(fp8_hi, jnp.float8_e4m3fn)
            .transpose(0, 2, 1)
            .reshape(pad_len, 256)
        )
        k_rot_unit = jnp.concatenate([lo_bytes, hi_bytes], axis=-1).astype(jnp.float32)

        # Quad transpose on RoPE 32-word rows.
        rope_quads = []
        for q_i in range(0, pad_len, 4):
            quad = [r_flat[padded_idx[q_i + j] : padded_idx[q_i + j] + 1] for j in range(4)]
            t_quad = native_sc_gather.transpose_quad(quad)
            rope_quads.append(jnp.concatenate(t_quad, axis=-1))
        rope_u32 = jnp.concatenate(rope_quads, axis=0)
        rope_u8 = (
            jax.lax.bitcast_convert_type(rope_u32, jnp.uint8)
            .transpose(0, 2, 1)
            .reshape(pad_len, 128)
        )
        norm_f32 = tq._bf16_u16_to_f32_vreg(
            rope_u8[:, 64:65].astype(jnp.uint32),
            rope_u8[:, 65:66].astype(jnp.uint32),
        )
        pe_fp8 = jax.lax.bitcast_convert_type(rope_u8[:, :64], jnp.float8_e4m3fn)
        return (
            (k_rot_unit * norm_f32)[: len(local_idx_list)],
            (pe_fp8.astype(jnp.float32) * k_scale)[: len(local_idx_list)],
        )

    partials = np.zeros((dcp_size, q_tokens, num_heads, 512), dtype=np.float32)
    lses = np.full((dcp_size, q_tokens, num_heads), -np.inf, dtype=np.float32)
    virtual_page_size = page_size * dcp_size
    cycle = dcp_size * interleave_size

    for r in range(dcp_size):
        n_r, p_r = rank_caches[r]
        for t in range(q_tokens):
            local_indices = []
            for pos in global_topk[t]:
                offset = int(pos) % virtual_page_size
                owner = (offset % cycle) // interleave_size
                if owner == r:
                    vpage = int(pos) // virtual_page_size
                    local_page = int(block_tables[vpage]) % num_pages_per_rank
                    slot = (offset // cycle) * interleave_size + (offset % interleave_size)
                    local_indices.append(local_page * page_size + slot)
            if not local_indices:
                continue
            k_rot, pe_r = gather_and_unpack_rank(n_r, p_r, local_indices)
            s = (
                jnp.einsum("hd,kd->hk", ql_nope_rot[t], k_rot)
                + jnp.einsum("hd,kd->hk", q_pe[t].astype(jnp.float32), pe_r)
            ) * sm_scale
            m = jnp.max(s, axis=-1, keepdims=True)
            p = jnp.exp(s - m)
            l_sum = jnp.sum(p, axis=-1, keepdims=True)
            partials[r, t] = np.asarray(jnp.einsum("hk,kd->hd", p, k_rot) / l_sum)
            lses[r, t] = np.asarray((m + jnp.log(l_sum))[:, 0])

    # Verify token 0 genuinely had empty DCP ranks with LSE = -inf.
    assert np.isneginf(lses[1, 0]).all()

    # Cross-rank LSE merge + rotated W_UV projection:
    max_lse = np.max(lses, axis=0, keepdims=True)
    weights = np.where(np.isfinite(lses), np.exp(lses - max_lse), 0.0)
    weights = weights / np.sum(weights, axis=0, keepdims=True)
    merged_rot = np.sum(partials * weights[..., None], axis=0)
    out_dcp = jnp.einsum("thd,hdv->thv", jnp.asarray(merged_rot), w_uv_rot)

    # Single-rank golden on dequantized original-basis latents + unrotated W_UK_T/W_UV:
    k_gold_nope = dequant_orig[global_topk]
    k_gold_pe = k_pe_f32[global_topk]
    s_gold = (
        jnp.einsum("thd,tkd->thk", ql_nope_unrot, k_gold_nope)
        + jnp.einsum("thd,tkd->thk", q_pe.astype(jnp.float32), k_gold_pe)
    ) * sm_scale
    p_gold = jax.nn.softmax(s_gold, axis=-1)
    agg_gold = jnp.einsum("thk,tkd->thd", p_gold, k_gold_nope)
    out_gold = jnp.einsum("thd,hdv->thv", agg_gold, w_uv)

    a_gold = np.asarray(out_dcp).reshape(-1, v_head_dim)
    b_gold = np.asarray(out_gold).reshape(-1, v_head_dim)
    cos_gold = np.sum(a_gold * b_gold, axis=-1) / (
        np.linalg.norm(a_gold, axis=-1) * np.linalg.norm(b_gold, axis=-1)
    )
    assert float(cos_gold.min()) > 0.99999, cos_gold.min()
    np.testing.assert_allclose(
        np.asarray(out_dcp), np.asarray(out_gold), rtol=5e-3, atol=5e-3
    )

    # Also compare against unquantized BF16 latent MLA reference:
    s_bf16 = (
        jnp.einsum("thd,tkd->thk", ql_nope_unrot, latent.astype(jnp.float32)[global_topk])
        + jnp.einsum("thd,tkd->thk", q_pe.astype(jnp.float32), k_gold_pe)
    ) * sm_scale
    agg_bf16 = jnp.einsum(
        "thk,tkd->thd", jax.nn.softmax(s_bf16, axis=-1), latent.astype(jnp.float32)[global_topk]
    )
    out_bf16 = jnp.einsum("thd,hdv->thv", agg_bf16, w_uv)
    a = np.asarray(out_dcp).reshape(-1, v_head_dim)
    b = np.asarray(out_bf16).reshape(-1, v_head_dim)
    cos = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    assert float(cos.mean()) > 0.99, cos.mean()


def test_offload_namespace_isolates_turboquant_presets():
    from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

    def _ns_cfg(cache_dtype: str) -> Any:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                model="zai-org/GLM-5.1", revision=None, quantization="fp8"
            ),
            cache_config=SimpleNamespace(
                prefix_caching_hash_algo="sha256", cache_dtype=cache_dtype
            ),
        )

    common = dict(
        kernel_block_size=256,
        per_block_shape={(256, 1, 576), (256, 1, 132)},
        kv_dtype={"torch.uint8"},
        device_block_size=256,
        world_size=8,
        num_kv_cache_groups=2,
        num_kv_cache_tensors=156,
        cp_geometry=(1, 8, 4),
    )
    ns_tq4 = derive_offload_namespace(_ns_cfg("turboquant_4bit_nc"), **common)
    ns_k8v4 = derive_offload_namespace(_ns_cfg("turboquant_k8v4"), **common)
    ns_fp8 = derive_offload_namespace(_ns_cfg("fp8"), **common)
    assert len({ns_tq4, ns_k8v4, ns_fp8}) == 3

