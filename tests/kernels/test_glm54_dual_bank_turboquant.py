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
"""Unit and TPU parity tests for GLM-5.4 Dual-Bank Sparse MLA TurboQuant."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.layers.adapter.cp_mla_attention import (
    merge_attn_lse_pair,
    merge_rank0_window_lse,
)
from vllm_torchtpu.layers.core import attention_interface
from vllm_torchtpu.layers.core import turboquant as tq

NOPE_DIM = 512
ROPE_DIM = 64
PAGE_SIZE = 256
SM_SCALE = (NOPE_DIM + ROPE_DIM) ** -0.5


def _skip_if_not_tpu(min_devices: int = 1) -> None:
    devices = jax.devices()
    if devices[0].platform != "tpu":
        pytest.skip("SparseCore gather requires a TPU")
    if len(devices) < min_devices:
        pytest.skip(f"Requires >= {min_devices} TPU devices, found {len(devices)}")


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    af = np.asarray(a, np.float32).reshape(-1, a.shape[-1])
    bf = np.asarray(b, np.float32).reshape(-1, b.shape[-1])
    return np.sum(af * bf, -1) / (
        np.linalg.norm(af, axis=-1) * np.linalg.norm(bf, axis=-1) + 1e-12
    )


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-12))


def _dual_bank_fp32_ref(
    q_nope: np.ndarray,
    q_pe: np.ndarray,
    k_nope_a: np.ndarray,
    k_pe_a: np.ndarray,
    topk_a: np.ndarray,
    k_nope_b: np.ndarray,
    k_pe_b: np.ndarray,
    window_b: np.ndarray,
    k_scale: float,
) -> np.ndarray:
    """Exact unified FP32 softmax over [Bank A topk, Bank B causal window]."""
    q_f = np.concatenate([q_nope, q_pe], axis=-1).astype(np.float32)
    ka_all = np.concatenate(
        [k_nope_a.astype(np.float32), k_pe_a.astype(np.float32) * k_scale], axis=-1
    )
    kb_all = np.concatenate(
        [k_nope_b.astype(np.float32), k_pe_b.astype(np.float32) * k_scale], axis=-1
    )

    T, H, _ = q_f.shape
    out = np.zeros((T, H, NOPE_DIM), dtype=np.float32)
    for t in range(T):
        idx_a = topk_a[t]
        idx_a = idx_a[idx_a >= 0]
        idx_b = window_b[t]
        idx_b = idx_b[idx_b >= 0]
        k_cat = np.concatenate([ka_all[idx_a], kb_all[idx_b]], axis=0)
        scores = (q_f[t] @ k_cat.T) * SM_SCALE
        m = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - m)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        out[t] = probs @ k_cat[:, :NOPE_DIM]
    return out


def test_glm54_config_and_sliding_window_mla_spec_under_turboquant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GlmLoopConfig/GlmLoopMTP + DCP2 pass TQ validation; SWA MLA spec stays MLA."""
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    from vllm_torchtpu import envs as tpu_envs
    from vllm_torchtpu.kv_cache_spec_normalizer import (
        _is_deepseek_v32_indexer_spec,
        _normalize_one_spec,
    )
    from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend
    from vllm_torchtpu.layers.adapter.turboquant_config import (
        check_turboquant_sparse_mla_config,
    )
    from vllm_torchtpu.models.vllm.glm_loop.config import GlmLoopTextConfig

    monkeypatch.setattr(tpu_envs, "TPU_SPARSE_MLA_NOPE_LAYOUT", "sparsecore")
    monkeypatch.setattr(tpu_envs, "TPU_SPARSE_MLA_ROPE_LAYOUT", "sparsecore")

    for model_type, dcp_size in (
        ("glm_loop", 1),
        ("glm_loop_text", 2),
        ("glm_loop_mtp", 2),
    ):
        hf_text = GlmLoopTextConfig()
        hf_text.model_type = model_type
        cfg: Any = SimpleNamespace(
            cache_config=SimpleNamespace(
                cache_dtype="turboquant_4bit_nc",
                user_specified_block_size=True,
                block_size=128,
                kv_cache_dtype_skip_layers=[],
                kv_offloading_size=None,
            ),
            model_config=SimpleNamespace(
                use_mla=True,
                hf_text_config=hf_text,
            ),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=dcp_size,
            ),
            kv_transfer_config=None,
        )
        check_turboquant_sparse_mla_config(cfg)

    swa_tq_spec = SlidingWindowMLASpec(
        block_size=256,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="turboquant_4bit_nc",
        sliding_window=128,
        dcp_sharded=False,
        page_size_padded=256 * 320,
        num_head_slots=1,
        state_content_bytes=320,
    )
    assert not _is_deepseek_v32_indexer_spec(swa_tq_spec)
    norm_spec = _normalize_one_spec(
        swa_tq_spec,
        torch.float8_e4m3fn,
        attention_backend=cast(Any, PallasMLAttentionBackend),
    )
    assert isinstance(norm_spec, SlidingWindowMLASpec)
    assert norm_spec.dtype == torch.uint8
    assert norm_spec.sliding_window == 128


def test_later_cycle_mla_copies_tq_weights_rotated_flag() -> None:
    """Cycle 1 aliases Cycle 0's H_512-folded weights without rotating a second time."""
    from torch.nn import Parameter

    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMLAAttention,
    )

    rng = np.random.default_rng(42)
    w_uk_orig = torch.from_numpy(
        rng.standard_normal((2, 16, NOPE_DIM)).astype(np.float32)
    )
    w_uv_orig = torch.from_numpy(
        rng.standard_normal((2, NOPE_DIM, 16)).astype(np.float32)
    )

    src = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    torch.nn.Module.__init__(src)
    src.W_UK_T = Parameter(w_uk_orig.clone(), requires_grad=False)
    src.W_UV = Parameter(w_uv_orig.clone(), requires_grad=False)
    src._fold_tq_hadamard()
    src._tpu_mla_weights_processed = True
    assert src._tq_weights_rotated is True

    dst = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    torch.nn.Module.__init__(dst)
    dst.__dict__["loop_source_mla_attn"] = src
    dst.loop_swa_window = 128
    dst.impl = SimpleNamespace(
        dcp_size=1,
        _build_sparse_mla_prefix_read_lse_op=lambda _layer: "prefix_op",
        _build_sparse_mla_window_lse_op=lambda _layer, _win: "window_op",
    )

    dst.process_weights_after_loading()
    assert dst._tq_weights_rotated is True
    assert dst.W_UK_T is src.W_UK_T
    assert dst.W_UV is src.W_UV
    # Verify H_512 was folded exactly once (not twice back to identity)
    h = torch.from_numpy(tq.make_mla_latent_tables().hadamard)
    np.testing.assert_allclose(
        dst.W_UK_T.numpy(), (w_uk_orig @ h).numpy(), rtol=1e-4, atol=1e-4
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tq_prerotated", [False, True], ids=["runtime_rot", "folded"])
def test_glm54_dual_bank_turboquant_tpu_parity(tq_prerotated: bool) -> None:
    """Dual-Bank (Bank A read-only Cycle 0 TQ + Bank B SWA-128 TQ) parity on TPU."""
    _skip_if_not_tpu(min_devices=1)
    rng = np.random.default_rng(101 if tq_prerotated else 102)
    cache_tokens = 1024
    query_tokens = 32
    topk = 256
    window_size = 128
    num_heads = 8
    k_scale = 0.85
    pages = cache_tokens // PAGE_SIZE
    tables = tq.make_mla_latent_tables()
    hadamard = jnp.asarray(tables.hadamard)
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("model",))

    nope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        pages,
        PAGE_SIZE,
        tq.MLA_TQ_NOPE_BYTES,
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout.SPARSECORE, pages, PAGE_SIZE, ROPE_DIM + 2
    )

    outliers = 1 + 3 * (rng.random(NOPE_DIM) < 0.02)
    latent_a = jnp.asarray(
        rng.standard_normal((cache_tokens, NOPE_DIM)) * outliers, jnp.bfloat16
    )
    k_pe_a = jnp.asarray(
        rng.standard_normal((cache_tokens, ROPE_DIM)) / k_scale, jnp.float32
    ).astype(jnp.float8_e4m3fn)
    latent_b = jnp.asarray(
        rng.standard_normal((cache_tokens, NOPE_DIM)) * outliers, jnp.bfloat16
    )
    k_pe_b = jnp.asarray(
        rng.standard_normal((cache_tokens, ROPE_DIM)) / k_scale, jnp.float32
    ).astype(jnp.float8_e4m3fn)

    page_table_a = jnp.asarray(rng.permutation(pages).astype(np.int32))
    page_table_b = jnp.asarray(rng.permutation(pages).astype(np.int32))

    # Populate Bank A (Cycle 0 full KV cache) with all cache_tokens.
    codes_a, rope_row_a = attention_interface._tq_pack_sparse_mla_latent(
        latent_a, k_pe_a, tables
    )
    nope_a, rope_a = kv_cache_utils.update_sparse_mla_kv_cache(
        jnp.zeros(nope_spec.shape, nope_spec.jax_dtype),
        jnp.zeros(rope_spec.shape, rope_spec.jax_dtype),
        codes_a,
        rope_row_a,
        jnp.array([cache_tokens], jnp.int32),
        page_table_a,
        jnp.array([0, cache_tokens], jnp.int32),
        nope_spec=nope_spec,
        rope_spec=rope_spec,
    )

    # Pre-populate Bank B (Cycle 1 SWA-128) with the prefix before the last
    # query_tokens; the window op will write the last query_tokens.
    prefix_len = cache_tokens - query_tokens
    codes_b_pre, rope_row_b_pre = attention_interface._tq_pack_sparse_mla_latent(
        latent_b[:prefix_len], k_pe_b[:prefix_len], tables
    )
    nope_b, rope_b = kv_cache_utils.update_sparse_mla_kv_cache(
        jnp.zeros(nope_spec.shape, nope_spec.jax_dtype),
        jnp.zeros(rope_spec.shape, rope_spec.jax_dtype),
        codes_b_pre,
        rope_row_b_pre,
        jnp.array([prefix_len], jnp.int32),
        page_table_b,
        jnp.array([0, prefix_len], jnp.int32),
        nope_spec=nope_spec,
        rope_spec=rope_spec,
    )

    ql_nope = jnp.asarray(
        rng.standard_normal((query_tokens, num_heads, NOPE_DIM)), jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((query_tokens, num_heads, ROPE_DIM)), jnp.bfloat16
    )
    ql_nope_in = (
        tq.rotate(ql_nope, hadamard).astype(ql_nope.dtype) if tq_prerotated else ql_nope
    )
    topk_a = jnp.asarray(
        np.stack(
            [
                rng.choice(cache_tokens, size=topk, replace=False)
                for _ in range(query_tokens)
            ]
        ).astype(np.int32)
    )
    seq_lens = jnp.array([cache_tokens], jnp.int32)
    q_start = jnp.array([0, query_tokens], jnp.int32)
    req_dist = jnp.array([0, 1, 1], jnp.int32)

    # Bank A: read-only Cycle 0 TQ attention returning (prefix_out, prefix_lse)
    prefix_out, prefix_lse = attention_interface.sparse_mla_attention(
        ql_nope_in,
        q_pe,
        None,
        None,
        nope_a,
        rope_a,
        topk_a,
        seq_lens,
        page_table_a,
        q_start,
        req_dist,
        mesh,
        nope_spec,
        rope_spec,
        sm_scale=SM_SCALE,
        k_scale=k_scale,
        tq_tables=tables,
        tq_prerotated=tq_prerotated,
        skip_kv_update=True,
        return_lse=True,
    )
    prefix_out, prefix_lse = jax.block_until_ready((prefix_out, prefix_lse))

    # Bank B: write/read Cycle 1 SWA-128 TQ attention returning (nope, rope, out, lse)
    new_nope_b, new_rope_b, win_out, win_lse = attention_interface.sparse_mla_attention(
        ql_nope_in,
        q_pe,
        latent_b[prefix_len:],
        k_pe_b[prefix_len:],
        nope_b,
        rope_b,
        None,
        seq_lens,
        page_table_b,
        q_start,
        req_dist,
        mesh,
        nope_spec,
        rope_spec,
        sm_scale=SM_SCALE,
        k_scale=k_scale,
        tq_tables=tables,
        tq_prerotated=tq_prerotated,
        skip_kv_update=False,
        return_lse=True,
        window_size=window_size,
    )
    new_nope_b, new_rope_b, win_out, win_lse = jax.block_until_ready(
        (new_nope_b, new_rope_b, win_out, win_lse)
    )
    assert not bool(jnp.isnan(prefix_out).any())
    assert not bool(jnp.isnan(win_out).any())

    # Merge Bank A and Bank B in the (possibly rotated) latent basis
    merged_t, merged_lse = merge_attn_lse_pair(
        torch.from_numpy(np.asarray(prefix_out, np.float32)),
        torch.from_numpy(np.asarray(prefix_lse, np.float32)),
        torch.from_numpy(np.asarray(win_out, np.float32)),
        torch.from_numpy(np.asarray(win_lse, np.float32)),
    )
    merged = merged_t.numpy()
    assert not np.isnan(merged).any()
    assert not np.isnan(merged_lse.numpy()).any()
    if tq_prerotated:
        # Unrotate ONCE after merge (emulating folded H_512 @ W_UV)
        merged = np.asarray(tq.rotate(jnp.asarray(merged), hadamard), np.float32)

    # Build exact FP32 dequantized Dual-Bank reference
    codes_a_raw, norm_a = tq.quantize_mla_latent(latent_a, tables)
    dq_a = np.asarray(tq.dequant_mla_latent_ref(codes_a_raw, norm_a, tables))
    codes_b_raw, norm_b = tq.quantize_mla_latent(latent_b, tables)
    dq_b = np.asarray(tq.dequant_mla_latent_ref(codes_b_raw, norm_b, tables))
    win_idx = np.asarray(
        kv_cache_utils.build_causal_window_indices(
            query_tokens, seq_lens, q_start, window_size
        )
    )
    ref_dq = _dual_bank_fp32_ref(
        np.asarray(ql_nope),
        np.asarray(q_pe),
        dq_a,
        np.asarray(k_pe_a),
        np.asarray(topk_a),
        dq_b,
        np.asarray(k_pe_b),
        win_idx,
        k_scale,
    )
    ref_raw = _dual_bank_fp32_ref(
        np.asarray(ql_nope),
        np.asarray(q_pe),
        np.asarray(latent_a),
        np.asarray(k_pe_a),
        np.asarray(topk_a),
        np.asarray(latent_b),
        np.asarray(k_pe_b),
        win_idx,
        k_scale,
    )

    cos_dq = _cos(merged, ref_dq)
    rel_l2_dq = _rel_l2(merged, ref_dq)
    cos_raw = _cos(merged, ref_raw)
    print(
        f"[Dual-Bank TQ prerotated={tq_prerotated}] "
        f"vs_dequant: min_cos={cos_dq.min():.6f}, mean_cos={cos_dq.mean():.6f}, "
        f"rel_l2={rel_l2_dq:.6f} | vs_raw: mean_cos={cos_raw.mean():.6f}"
    )
    assert cos_dq.min() > 0.995
    assert rel_l2_dq < 0.05
    assert cos_raw.mean() > 0.98


@pytest.mark.tpu_test
def test_glm54_dual_bank_dcp2_turboquant_tpu_parity() -> None:
    """DCP=2 Dual-Bank TQ (Bank A DCP read-only + Bank B SWA-128 + rank0 merge)."""
    _skip_if_not_tpu(min_devices=2)
    rng = np.random.default_rng(203)
    dcp_size = 2
    interleave_size = 4
    cache_tokens = 1024
    query_tokens = 32
    topk = 256
    window_size = 128
    num_heads = 8
    k_scale = 0.9
    pages_per_rank = (cache_tokens // dcp_size) // PAGE_SIZE
    pages_full = cache_tokens // PAGE_SIZE
    tables = tq.make_mla_latent_tables()
    hadamard = jnp.asarray(tables.hadamard)
    mesh_dcp = Mesh(np.asarray(jax.devices()[:dcp_size]), ("dcp",))
    mesh_single = Mesh(np.asarray(jax.devices()[:1]), ("model",))

    nope_spec_dcp = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        pages_per_rank,
        PAGE_SIZE,
        tq.MLA_TQ_NOPE_BYTES,
    )
    rope_spec_dcp = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        pages_per_rank,
        PAGE_SIZE,
        ROPE_DIM + 2,
    )
    nope_spec_b = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        pages_full,
        PAGE_SIZE,
        tq.MLA_TQ_NOPE_BYTES,
    )
    rope_spec_b = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        pages_full,
        PAGE_SIZE,
        ROPE_DIM + 2,
    )

    outliers = 1 + 3 * (rng.random(NOPE_DIM) < 0.02)
    latent_a = jnp.asarray(
        rng.standard_normal((cache_tokens, NOPE_DIM)) * outliers, jnp.bfloat16
    )
    k_pe_a = jnp.asarray(
        rng.standard_normal((cache_tokens, ROPE_DIM)) / k_scale, jnp.float32
    ).astype(jnp.float8_e4m3fn)
    latent_b = jnp.asarray(
        rng.standard_normal((cache_tokens, NOPE_DIM)) * outliers, jnp.bfloat16
    )
    k_pe_b = jnp.asarray(
        rng.standard_normal((cache_tokens, ROPE_DIM)) / k_scale, jnp.float32
    ).astype(jnp.float8_e4m3fn)

    # Virtual page table for DCP (each rank owns positions interleaved by block)
    block_tables_dcp = jnp.arange(pages_per_rank, dtype=jnp.int32)
    page_table_b = jnp.asarray(rng.permutation(pages_full).astype(np.int32))

    # Populate Bank A across DCP=2 via shard_map write
    codes_a, rope_row_a = attention_interface._tq_pack_sparse_mla_latent(
        latent_a, k_pe_a, tables
    )
    # Build per-rank sharded caches
    nope_init = jnp.zeros(
        (dcp_size * nope_spec_dcp.shape[0], *nope_spec_dcp.shape[1:]),
        nope_spec_dcp.jax_dtype,
    )
    rope_init = jnp.zeros(
        (dcp_size * rope_spec_dcp.shape[0], *rope_spec_dcp.shape[1:]),
        rope_spec_dcp.jax_dtype,
    )
    seq_lens = jnp.array([cache_tokens], jnp.int32)
    q_start_full = jnp.array([0, cache_tokens], jnp.int32)
    req_dist = jnp.array([0, 1, 1], jnp.int32)

    from jax.experimental import shard_map
    from jax.sharding import PartitionSpec as P

    cache_pspec = attention_interface.sparse_mla_cache_partition_spec(dcp_size, "dcp")

    def _write_dcp(kn, kr, ca, ra):
        return attention_interface.sparse_mla_write_kv_shard(
            kn,
            kr,
            ca,
            ra,
            seq_lens,
            block_tables_dcp,
            q_start_full,
            nope_spec=nope_spec_dcp,
            rope_spec=rope_spec_dcp,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            dcp_axis_name="dcp",
        )

    nope_a_dcp, rope_a_dcp = jax.jit(
        shard_map.shard_map(
            _write_dcp,
            mesh=mesh_dcp,
            in_specs=(cache_pspec, cache_pspec, P(None, None), P(None, None)),
            out_specs=(cache_pspec, cache_pspec),
            check_rep=False,
        )
    )(nope_init, rope_init, codes_a, rope_row_a)

    # Split global topk into rank-local DCP coordinates
    global_topk = np.stack(
        [
            rng.choice(cache_tokens, size=topk, replace=False)
            for _ in range(query_tokens)
        ]
    ).astype(np.int32)
    local_topk_ranks = []
    for r in range(dcp_size):
        rows = np.full((query_tokens, topk), -1, dtype=np.int32)
        for t in range(query_tokens):
            owned = []
            for pos in global_topk[t]:
                chunk = pos // interleave_size
                if chunk % dcp_size == r:
                    local_pos = (chunk // dcp_size) * interleave_size + (
                        pos % interleave_size
                    )
                    owned.append(local_pos)
            rows[t, : len(owned)] = owned
        local_topk_ranks.append(rows)
    local_topk_dcp = jnp.asarray(np.concatenate(local_topk_ranks, axis=0))

    # Populate Bank B prefix
    prefix_len = cache_tokens - query_tokens
    codes_b_pre, rope_row_b_pre = attention_interface._tq_pack_sparse_mla_latent(
        latent_b[:prefix_len], k_pe_b[:prefix_len], tables
    )
    nope_b, rope_b = kv_cache_utils.update_sparse_mla_kv_cache(
        jnp.zeros(nope_spec_b.shape, nope_spec_b.jax_dtype),
        jnp.zeros(rope_spec_b.shape, rope_spec_b.jax_dtype),
        codes_b_pre,
        rope_row_b_pre,
        jnp.array([prefix_len], jnp.int32),
        page_table_b,
        jnp.array([0, prefix_len], jnp.int32),
        nope_spec=nope_spec_b,
        rope_spec=rope_spec_b,
    )

    ql_nope = jnp.asarray(
        rng.standard_normal((query_tokens, num_heads, NOPE_DIM)), jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((query_tokens, num_heads, ROPE_DIM)), jnp.bfloat16
    )
    ql_nope_rot = tq.rotate(ql_nope, hadamard).astype(ql_nope.dtype)
    q_start = jnp.array([0, query_tokens], jnp.int32)

    # Bank A DCP=2 read-only TQ
    p_out_dcp, p_lse_dcp = attention_interface.sparse_mla_attention_dcp(
        ql_nope_rot,
        q_pe,
        None,
        None,
        nope_a_dcp,
        rope_a_dcp,
        local_topk_dcp,
        None,
        block_tables_dcp,
        q_start,
        req_dist,
        mesh_dcp,
        nope_spec_dcp,
        rope_spec_dcp,
        sm_scale=SM_SCALE,
        k_scale=k_scale,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        tq_tables=tables,
        tq_prerotated=True,
        skip_kv_update=True,
    )
    p_out_dcp, p_lse_dcp = jax.block_until_ready((p_out_dcp, p_lse_dcp))

    # Bank B replicated SWA-128 TQ
    _, _, win_out, win_lse = attention_interface.sparse_mla_attention(
        ql_nope_rot,
        q_pe,
        latent_b[prefix_len:],
        k_pe_b[prefix_len:],
        nope_b,
        rope_b,
        None,
        seq_lens,
        page_table_b,
        q_start,
        req_dist,
        mesh_single,
        nope_spec_b,
        rope_spec_b,
        sm_scale=SM_SCALE,
        k_scale=k_scale,
        tq_tables=tables,
        tq_prerotated=True,
        skip_kv_update=False,
        return_lse=True,
        window_size=window_size,
    )
    win_out, win_lse = jax.block_until_ready((win_out, win_lse))

    # Merge Bank B on rank 0, leave rank 1 untouched, then DCP combine
    p_out_np = np.asarray(p_out_dcp, np.float32)
    p_lse_np = np.asarray(p_lse_dcp, np.float32)
    w_out_t = torch.from_numpy(np.asarray(win_out, np.float32))
    w_lse_t = torch.from_numpy(np.asarray(win_lse, np.float32))

    r0_o, r0_l = merge_rank0_window_lse(
        torch.tensor(True),
        torch.from_numpy(p_out_np[:query_tokens]),
        torch.from_numpy(p_lse_np[:query_tokens]),
        w_out_t,
        w_lse_t,
    )
    r1_o, r1_l = merge_rank0_window_lse(
        torch.tensor(False),
        torch.from_numpy(p_out_np[query_tokens:]),
        torch.from_numpy(p_lse_np[query_tokens:]),
        w_out_t,
        w_lse_t,
    )
    combined_t, _ = merge_attn_lse_pair(r0_o, r0_l, r1_o, r1_l)
    combined = np.asarray(
        tq.rotate(jnp.asarray(combined_t.numpy()), hadamard), np.float32
    )

    # Exact FP32 dequantized Dual-Bank reference
    codes_a_raw, norm_a = tq.quantize_mla_latent(latent_a, tables)
    dq_a = np.asarray(tq.dequant_mla_latent_ref(codes_a_raw, norm_a, tables))
    codes_b_raw, norm_b = tq.quantize_mla_latent(latent_b, tables)
    dq_b = np.asarray(tq.dequant_mla_latent_ref(codes_b_raw, norm_b, tables))
    win_idx = np.asarray(
        kv_cache_utils.build_causal_window_indices(
            query_tokens, seq_lens, q_start, window_size
        )
    )
    ref_dq = _dual_bank_fp32_ref(
        np.asarray(ql_nope),
        np.asarray(q_pe),
        dq_a,
        np.asarray(k_pe_a),
        global_topk,
        dq_b,
        np.asarray(k_pe_b),
        win_idx,
        k_scale,
    )
    ref_raw = _dual_bank_fp32_ref(
        np.asarray(ql_nope),
        np.asarray(q_pe),
        np.asarray(latent_a),
        np.asarray(k_pe_a),
        global_topk,
        np.asarray(latent_b),
        np.asarray(k_pe_b),
        win_idx,
        k_scale,
    )

    cos_dq = _cos(combined, ref_dq)
    rel_l2_dq = _rel_l2(combined, ref_dq)
    cos_raw = _cos(combined, ref_raw)
    print(
        f"[Dual-Bank DCP=2 TQ folded] "
        f"vs_dequant: min_cos={cos_dq.min():.6f}, mean_cos={cos_dq.mean():.6f}, "
        f"rel_l2={rel_l2_dq:.6f} | vs_raw: mean_cos={cos_raw.mean():.6f}"
    )
    assert cos_dq.min() > 0.995
    assert rel_l2_dq < 0.05
    assert cos_raw.mean() > 0.98
