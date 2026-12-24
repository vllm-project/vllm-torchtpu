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
"""CPU & TPU parity tests for GLM-5.4 P1-5 / OPT-D5 norm/RoPE/FP8-quant/MLP fusions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels import rmsnorm_fp8
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op


def _cosine_and_max_abs(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f))
    cos = float(np.dot(a_f, b_f) / denom) if denom > 0 else 1.0
    max_abs = float(np.max(np.abs(a_f - b_f)))
    return cos, max_abs


def _make_fp8_linear_weights(
    rng: np.random.Generator, k: int, n: int
) -> tuple[jax.Array, jax.Array]:
    w_f32 = (rng.standard_normal((k, n)) / np.sqrt(float(k))).astype(np.float32)
    abs_max = np.maximum(np.max(np.abs(w_f32), axis=0), 1e-6)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    w_s = (abs_max / fp8_max).astype(np.float32)
    w_q = jnp.asarray(w_f32 / w_s[None, :]).astype(jnp.float8_e4m3fn)
    return w_q, jnp.asarray(w_s, dtype=jnp.float32)


def _unfused_rmsnorm_ref(x: jax.Array, gamma: jax.Array, eps: float) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    return (x_f32 * jax.lax.rsqrt(var + eps) * gamma.astype(jnp.float32)).astype(
        jnp.bfloat16
    )


def _unfused_add_rmsnorm_ref(
    x: jax.Array, res: jax.Array, gamma: jax.Array, eps: float
) -> tuple[jax.Array, jax.Array]:
    new_res = (x.astype(jnp.float32) + res.astype(jnp.float32)).astype(jnp.bfloat16)
    x_f32 = new_res.astype(jnp.float32)
    var = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    normed = (x_f32 * jax.lax.rsqrt(var + eps) * gamma.astype(jnp.float32)).astype(
        jnp.bfloat16
    )
    return normed, new_res


def _unfused_gated_mlp_ref(
    x: jax.Array,
    w13_q: jax.Array,
    w13_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    *,
    quantize_activation: bool = True,
) -> jax.Array:
    gate_up = xla_quantized_matmul(
        x, w13_q, w13_s, quantize_activation=quantize_activation
    )
    gate, up = jnp.split(gate_up, 2, axis=-1)
    silu = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    mid = silu * up
    return xla_quantized_matmul(
        mid, w2_q, w2_s, quantize_activation=quantize_activation
    )


@pytest.mark.parametrize(
    ("num_tokens", "seq_lens", "query_start_loc"),
    [
        # Decode T=48 (8 sequences x 6 MTP rows)
        (48, [88064] * 8, [0, 6, 12, 18, 24, 30, 36, 42, 48]),
        # Decode T=48 with empty sequences and trailing padding
        (48, [100, 200, 0, 500, 1024, 64, 0, 128], [0, 6, 12, 12, 18, 24, 30, 30, 36]),
        # Prefill T=1024 chunked across 4 sequences with padding
        (1024, [49152, 50176, 51200, 52224], [0, 256, 512, 768, 1000]),
        # Prefill T=1024 single full sequence
        (1024, [61440], [0, 1024]),
    ],
)
def test_row_positions_vectorized_matches_searchsorted(
    num_tokens: int, seq_lens: list[int], query_start_loc: list[int]
) -> None:
    sl = jnp.asarray(seq_lens, dtype=jnp.int32)
    qsl = jnp.asarray(query_start_loc, dtype=jnp.int32)
    tok, seq_id, pos, valid = kv_cache_utils._row_positions(num_tokens, sl, qsl)

    # Exact searchsorted reference
    ref_tok = jnp.arange(num_tokens, dtype=jnp.int32)
    ref_seq_id = jnp.searchsorted(qsl[1:], ref_tok, side="right").astype(jnp.int32)
    ref_valid = ref_tok < qsl[-1]
    ref_seq_id = jnp.minimum(ref_seq_id, sl.shape[0] - 1)
    ref_q_len = qsl[ref_seq_id + 1] - qsl[ref_seq_id]
    ref_pos = sl[ref_seq_id] - ref_q_len + (ref_tok - qsl[ref_seq_id])

    assert np.array_equal(np.asarray(tok), np.asarray(ref_tok))
    assert np.array_equal(np.asarray(seq_id), np.asarray(ref_seq_id))
    assert np.array_equal(np.asarray(pos), np.asarray(ref_pos))
    assert np.array_equal(np.asarray(valid), np.asarray(ref_valid))


@pytest.mark.parametrize("num_tokens", [48, 1024])
@pytest.mark.parametrize("w8a16_max_rows", [0, 64])
def test_fused_add_rmsnorm_fp8_linear_and_dual_parity(
    num_tokens: int, w8a16_max_rows: int
) -> None:
    rng = np.random.default_rng(42 + num_tokens + w8a16_max_rows)
    k, n1, n2 = 512, 256, 128
    x = jnp.asarray(rng.standard_normal((num_tokens, k))).astype(jnp.bfloat16)
    res = jnp.asarray(rng.standard_normal((num_tokens, k))).astype(jnp.bfloat16)
    gamma = jnp.asarray(rng.uniform(0.5, 1.5, size=(k,))).astype(jnp.bfloat16)
    w1_q, w1_s = _make_fp8_linear_weights(rng, k, n1)
    w2_q, w2_s = _make_fp8_linear_weights(rng, k, n2)
    eps = 1e-5
    quant_act = not (0 < num_tokens <= w8a16_max_rows)

    normed_ref, res_ref = _unfused_add_rmsnorm_ref(x, res, gamma, eps)
    out1_ref = xla_quantized_matmul(
        normed_ref, w1_q, w1_s, quantize_activation=quant_act
    )
    out2_ref = xla_quantized_matmul(
        normed_ref, w2_q, w2_s, quantize_activation=quant_act
    )

    out1_single, res_single = rmsnorm_fp8.fused_add_rmsnorm_fp8_linear(
        x, res, gamma, w1_q, w1_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )
    out1_dual, out2_dual, res_dual = rmsnorm_fp8.fused_add_rmsnorm_fp8_dual_linear(
        x, res, gamma, w1_q, w1_s, w2_q, w2_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )

    assert np.array_equal(np.asarray(res_single), np.asarray(res_ref))
    assert np.array_equal(np.asarray(res_dual), np.asarray(res_ref))
    for got, ref in (
        (out1_single, out1_ref),
        (out1_dual, out1_ref),
        (out2_dual, out2_ref),
    ):
        cos, max_abs = _cosine_and_max_abs(np.asarray(got), np.asarray(ref))
        assert cos >= 0.9999, f"cos={cos}, max_abs={max_abs}"
        assert max_abs <= 5e-2, f"max_abs={max_abs}"


@pytest.mark.parametrize("num_tokens", [48, 1024])
@pytest.mark.parametrize("w8a16_max_rows", [0, 64])
def test_fused_rmsnorm_fp8_linear_and_dual_parity(
    num_tokens: int, w8a16_max_rows: int
) -> None:
    rng = np.random.default_rng(77 + num_tokens + w8a16_max_rows)
    k, n1, n2 = 256, 512, 256
    x = jnp.asarray(rng.standard_normal((num_tokens, k))).astype(jnp.bfloat16)
    gamma = jnp.asarray(rng.uniform(0.5, 1.5, size=(k,))).astype(jnp.bfloat16)
    w1_q, w1_s = _make_fp8_linear_weights(rng, k, n1)
    w2_q, w2_s = _make_fp8_linear_weights(rng, k, n2)
    eps = 1e-5
    quant_act = not (0 < num_tokens <= w8a16_max_rows)

    normed_ref = rmsnorm_fp8._rmsnorm(x, gamma, eps, 0.0)
    out1_ref = xla_quantized_matmul(
        normed_ref, w1_q, w1_s, quantize_activation=quant_act
    )
    out2_ref = xla_quantized_matmul(
        normed_ref, w2_q, w2_s, quantize_activation=quant_act
    )

    out1_single = rmsnorm_fp8.fused_rmsnorm_fp8_linear(
        x, gamma, w1_q, w1_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )
    out1_dual, out2_dual = rmsnorm_fp8.fused_rmsnorm_fp8_dual_linear(
        x, gamma, w1_q, w1_s, w2_q, w2_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )

    for got, ref in (
        (out1_single, out1_ref),
        (out1_dual, out1_ref),
        (out2_dual, out2_ref),
    ):
        cos, max_abs = _cosine_and_max_abs(np.asarray(got), np.asarray(ref))
        assert cos >= 0.9999, f"cos={cos}, max_abs={max_abs}"
        assert max_abs <= 5e-2, f"max_abs={max_abs}"


@pytest.mark.parametrize("num_tokens", [48, 1024])
@pytest.mark.parametrize("w8a16_max_rows", [0, 64])
def test_fused_shared_expert_and_dense_gated_mlp_parity(
    num_tokens: int, w8a16_max_rows: int
) -> None:
    rng = np.random.default_rng(123 + num_tokens + w8a16_max_rows)
    k, inter = 512, 256
    x = jnp.asarray(rng.standard_normal((num_tokens, k))).astype(jnp.bfloat16)
    res = jnp.asarray(rng.standard_normal((num_tokens, k))).astype(jnp.bfloat16)
    gamma = jnp.asarray(rng.uniform(0.5, 1.5, size=(k,))).astype(jnp.bfloat16)
    w13_q, w13_s = _make_fp8_linear_weights(rng, k, 2 * inter)
    w2_q, w2_s = _make_fp8_linear_weights(rng, inter, k)
    eps = 1e-5
    quant_act = not (0 < num_tokens <= w8a16_max_rows)

    normed_ref, res_ref = _unfused_add_rmsnorm_ref(x, res, gamma, eps)
    mlp_ref = _unfused_gated_mlp_ref(
        normed_ref, w13_q, w13_s, w2_q, w2_s, quantize_activation=quant_act
    )

    # Path 1: Dense fused Add+RMSNorm+GatedMLP
    dense_out, dense_res = rmsnorm_fp8.fused_add_rmsnorm_fp8_gated_mlp(
        x, res, gamma, w13_q, w13_s, w2_q, w2_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )
    assert np.array_equal(np.asarray(dense_res), np.asarray(res_ref))
    cos, max_abs = _cosine_and_max_abs(np.asarray(dense_out), np.asarray(mlp_ref))
    assert cos >= 0.9999 and max_abs <= 5e-2, f"dense cos={cos}, max_abs={max_abs}"

    # Path 2: MoE Add+RMSNorm -> (bf16, x_q, x_s, res) -> Pre-quantized Shared MLP
    normed_got, x_q_u8, x_s, moe_res = rmsnorm_fp8.fused_add_rmsnorm_bf16_and_fp8_quant(
        x, res, gamma, eps=eps, w8a16_max_rows=w8a16_max_rows
    )
    cos_norm, max_norm = _cosine_and_max_abs(
        np.asarray(normed_got), np.asarray(normed_ref)
    )
    assert cos_norm >= 0.99999 and max_norm <= 5e-2, (
        f"norm cos={cos_norm}, max_abs={max_norm}"
    )
    assert np.array_equal(np.asarray(moe_res), np.asarray(res_ref))
    shared_out = rmsnorm_fp8.fused_prequantized_fp8_gated_mlp(
        normed_got,
        x_q_u8,
        x_s,
        w13_q,
        w13_s,
        w2_q,
        w2_s,
        w8a16_max_rows=w8a16_max_rows,
    )
    cos, max_abs = _cosine_and_max_abs(np.asarray(shared_out), np.asarray(mlp_ref))
    assert cos >= 0.9999 and max_abs <= 5e-2, f"shared cos={cos}, max_abs={max_abs}"

    # Path 3: Standalone fused_fp8_gated_mlp
    standalone_out = rmsnorm_fp8.fused_fp8_gated_mlp(
        normed_ref, w13_q, w13_s, w2_q, w2_s, w8a16_max_rows=w8a16_max_rows
    )
    cos, max_abs = _cosine_and_max_abs(np.asarray(standalone_out), np.asarray(mlp_ref))
    assert cos >= 0.9999 and max_abs <= 5e-2, f"standalone cos={cos}, max_abs={max_abs}"


@pytest.mark.parametrize("num_tokens", [48, 1024])
def test_mla_token_major_bmm_and_fused_w_uv_o_proj_parity(num_tokens: int) -> None:
    rng = np.random.default_rng(99 + num_tokens)
    h, d_nope, k_kv, v_dim, hidden = 8, 192, 512, 256, 512
    q_nope = jnp.asarray(rng.standard_normal((num_tokens, h, d_nope))).astype(
        jnp.bfloat16
    )
    w_uk = jnp.asarray(rng.standard_normal((h, d_nope, k_kv)) * 0.05).astype(
        jnp.bfloat16
    )
    ql_ref = jnp.einsum(
        "thd,hdk->thk", q_nope.astype(jnp.float32), w_uk.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    ql_got = fp8_linear_op._mla_batched_token_major_dot_jax(q_nope, w_uk)
    cos, max_abs = _cosine_and_max_abs(np.asarray(ql_got), np.asarray(ql_ref))
    assert cos >= 0.99999 and max_abs <= 2e-2, f"w_uk cos={cos}, max_abs={max_abs}"

    attn_out = jnp.asarray(rng.standard_normal((num_tokens, h, k_kv))).astype(
        jnp.bfloat16
    )
    w_uv = jnp.asarray(rng.standard_normal((h, k_kv, v_dim)) * 0.05).astype(
        jnp.bfloat16
    )
    o_w_q, o_w_s = _make_fp8_linear_weights(rng, h * v_dim, hidden)

    uv_ref = (
        jnp.einsum(
            "thk,hkd->thd", attn_out.astype(jnp.float32), w_uv.astype(jnp.float32)
        )
        .astype(jnp.bfloat16)
        .reshape(num_tokens, h * v_dim)
    )
    o_ref = xla_quantized_matmul(uv_ref, o_w_q, o_w_s, quantize_activation=True)
    o_got = fp8_linear_op._mla_w_uv_and_o_proj_jax(attn_out, w_uv, o_w_q, o_w_s, 0)
    cos, max_abs = _cosine_and_max_abs(np.asarray(o_got), np.asarray(o_ref))
    assert cos >= 0.9999 and max_abs <= 5e-2, f"w_uv_o cos={cos}, max_abs={max_abs}"


@pytest.mark.parametrize("num_tokens", [48, 1024])
@pytest.mark.parametrize("w8a16_max_rows", [0, 64])
def test_fused_rmsnorm_bf16_fp8_and_prequant_or_w8a16_parity(
    num_tokens: int, w8a16_max_rows: int
) -> None:
    """Layer-0 full-indexer BF16 wk + FP8 qkv_a shared norm path (W8A8 & W8A16)."""
    rng = np.random.default_rng(77 + num_tokens + w8a16_max_rows)
    k, n_qkv = 512, 256
    x = jnp.asarray(rng.standard_normal((num_tokens, k)) * 0.5).astype(jnp.bfloat16)
    gamma = jnp.asarray(rng.uniform(0.5, 1.5, size=(k,))).astype(jnp.bfloat16)
    w_q, w_s = _make_fp8_linear_weights(rng, k, n_qkv)
    eps = 1e-5

    normed_ref = _unfused_rmsnorm_ref(x, gamma, eps)
    use_w8a16 = 0 < num_tokens <= w8a16_max_rows
    y_ref = xla_quantized_matmul(
        normed_ref, w_q, w_s, quantize_activation=not use_w8a16
    )

    normed_got, x_q, x_s = rmsnorm_fp8.fused_rmsnorm_bf16_and_fp8_quant(
        x, gamma, eps=eps, w8a16_max_rows=w8a16_max_rows
    )
    y_got = rmsnorm_fp8.prequantized_or_w8a16_fp8_matmul(
        normed_got, x_q, x_s, w_q, w_s, w8a16_max_rows=w8a16_max_rows
    )
    cos_norm, max_norm = _cosine_and_max_abs(
        np.asarray(normed_got), np.asarray(normed_ref)
    )
    assert cos_norm >= 0.99999 and max_norm <= 5e-2, (
        f"norm cos={cos_norm}, max_abs={max_norm}"
    )
    cos, max_abs = _cosine_and_max_abs(np.asarray(y_got), np.asarray(y_ref))
    assert cos >= 0.9995 and max_abs <= 1e-1, f"cos={cos}, max_abs={max_abs}"


@pytest.mark.parametrize(("num_tokens", "num_heads"), [(48, 32), (256, 16)])
def test_fused_sparse_q_split_parity_and_tpu_lowering(
    num_tokens: int, num_heads: int
) -> None:
    """Fused Pallas `q_b -> (ql_nope, q_pe)` matches reference and lowers for TPU."""
    from vllm_torchtpu.kernels.mla.sparse.fused_q import (
        LANES,
        can_use_fused_sparse_q_split,
        fused_sparse_q_split,
    )

    assert not can_use_fused_sparse_q_split(48, 32, 192, 64, 512)
    assert can_use_fused_sparse_q_split(1024, 64, 192, 64, 512)

    nope, rope, lkv = 192, 64, 512
    rng = np.random.default_rng(123 + num_tokens + num_heads)
    q = jnp.asarray(
        rng.standard_normal((num_tokens, num_heads * (nope + rope)))
    ).astype(jnp.bfloat16)
    w_uk = jnp.asarray(rng.standard_normal((num_heads, nope, lkv)) * 0.05).astype(
        jnp.bfloat16
    )
    ang = rng.uniform(0.0, 6.0, size=(num_tokens, rope // 2)).astype(np.float32)
    cos = jnp.asarray(np.cos(ang), dtype=jnp.float32)
    sin = jnp.asarray(np.sin(ang), dtype=jnp.float32)
    c = jnp.repeat(cos, 2, axis=-1)
    s = jnp.stack((-sin, sin), axis=-1).reshape(num_tokens, rope)

    # Verify TPU Mosaic lowering statically (works on CPU without a TPU device).
    q_sds = jax.ShapeDtypeStruct(q.shape, jnp.bfloat16)
    cs_sds = jax.ShapeDtypeStruct((num_tokens, LANES), jnp.float32)
    w_sds = jax.ShapeDtypeStruct(w_uk.shape, jnp.bfloat16)
    jax.jit(fused_sparse_q_split).trace(q_sds, cs_sds, cs_sds, w_sds).lower(
        lowering_platforms=("tpu",)
    )

    # Verify numerical parity via CPU interpret / live TPU execution.
    interpret = jax.default_backend() != "tpu"
    pad = ((0, 0), (0, LANES - rope))
    ql_got, pe_got = fused_sparse_q_split(
        q, jnp.pad(c, pad), jnp.pad(s, pad), w_uk, interpret=interpret
    )

    q3 = q.reshape(num_tokens, num_heads, nope + rope)
    ql_ref = jnp.einsum(
        "thd,hdk->thk",
        q3[..., :nope].astype(jnp.float32),
        w_uk.astype(jnp.float32),
    ).astype(jnp.bfloat16)
    qp = q3[..., nope:]
    even = (jnp.arange(rope) % 2) == 0
    sw = jnp.where(even, jnp.roll(qp, -1, axis=-1), jnp.roll(qp, 1, axis=-1))
    pe_ref = (
        qp.astype(jnp.float32) * c[:, None, :] + sw.astype(jnp.float32) * s[:, None, :]
    ).astype(jnp.bfloat16)

    cos_n, max_n = _cosine_and_max_abs(np.asarray(ql_got), np.asarray(ql_ref))
    cos_p, max_p = _cosine_and_max_abs(np.asarray(pe_got), np.asarray(pe_ref))
    assert cos_n >= 0.99999 and max_n <= 2e-2, f"nope cos={cos_n}, max={max_n}"
    assert cos_p >= 0.99999 and max_p <= 2e-2, f"pe cos={cos_p}, max={max_p}"


def test_dcp_head_major_dim0_collectives_bit_exact() -> None:
    """Head-major dim=0 DCP gather and LSE reduce-scatter match dim=1 bit-for-bit."""
    from vllm_torchtpu.distributed import dcp_comm
    from vllm_torchtpu.layers.adapter import cp_mla_attention

    torch.manual_seed(42)
    world, t, h_local, lkv, rope = 2, 48, 32, 512, 64
    q_nope_all = torch.randn((world, t, h_local, lkv), dtype=torch.bfloat16)
    q_pe_all = torch.randn((world, t, h_local, rope), dtype=torch.bfloat16)

    class _Dim0Group:
        def __init__(self, peers: list[torch.Tensor], rank: int):
            self.world_size = len(peers)
            self.rank_in_group = rank
            self._peers = peers

        def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            return torch.cat(self._peers, dim=0)

    peers_hm = [
        torch.cat([q_nope_all[r].transpose(0, 1), q_pe_all[r].transpose(0, 1)], dim=-1)
        for r in range(world)
    ]
    got_nope, got_pe = cp_mla_attention._all_gather_q_nope_pe_heads_dim0(
        q_nope_all[0], q_pe_all[0], lkv, _Dim0Group(peers_hm, 0)
    )
    ref_nope = torch.cat([q_nope_all[r] for r in range(world)], dim=1)
    ref_pe = torch.cat([q_pe_all[r] for r in range(world)], dim=1)
    assert torch.equal(got_nope, ref_nope)
    assert torch.equal(got_pe, ref_pe)

    # Verify _cp_lse_ag_out_rs_dim0 matches dim=1 cp_lse_ag_out_rs bit-for-bit.
    outs = torch.randn((world, t, world * h_local, lkv), dtype=torch.bfloat16)
    lses = torch.randn((world, t, world * h_local), dtype=torch.float32)

    class _SimGroup:
        def __init__(self, rank: int, expected_rs_dim: int):
            self.world_size = world
            self.rank_in_group = rank
            self._expected_rs_dim = expected_rs_dim

        def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            return lses.clone()

        def reduce_scatter(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
            assert dim == self._expected_rs_dim
            # Sum per-rank weighted terms across all ranks then take our slice.
            terms = []
            for r in range(world):
                merged_lse = torch.logsumexp(lses, dim=0)
                w = torch.exp(lses[r] - merged_lse).unsqueeze(-1)
                wt = torch.where(
                    w > 0, outs[r].float() * w, torch.zeros_like(outs[r].float())
                )
                terms.append(wt.transpose(0, 1) if dim == 0 else wt)
            total = sum(terms)
            assert isinstance(total, torch.Tensor)
            width = total.shape[dim] // world
            return total.narrow(dim, self.rank_in_group * width, width)

    for rank in range(world):
        ref = dcp_comm.cp_lse_ag_out_rs(
            outs[rank], lses[rank], _SimGroup(rank, expected_rs_dim=1)
        )
        got = dcp_comm._cp_lse_ag_out_rs_dim0(
            outs[rank], lses[rank], _SimGroup(rank, expected_rs_dim=0)
        )
        assert isinstance(ref, torch.Tensor) and isinstance(got, torch.Tensor)
        assert torch.equal(got, ref)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens", [48, 1024])
def test_pallas_fused_add_rmsnorm_and_shared_mlp_tpu_parity(num_tokens: int) -> None:
    """End-to-end TPU Pallas VMEM kernel parity for Prefill (T=1024) & Decode (T=48)."""
    rng = np.random.default_rng(2026 + num_tokens)
    k, inter = 6144, 2048
    x = jnp.asarray(rng.standard_normal((num_tokens, k)) * 0.5).astype(jnp.bfloat16)
    res = jnp.asarray(rng.standard_normal((num_tokens, k)) * 0.5).astype(jnp.bfloat16)
    gamma = jnp.asarray(rng.uniform(0.5, 1.5, size=(k,))).astype(jnp.bfloat16)
    w13_q, w13_s = _make_fp8_linear_weights(rng, k, 2 * inter)
    w2_q, w2_s = _make_fp8_linear_weights(rng, inter, k)
    eps = 1e-5

    normed_ref, res_ref = jax.jit(_unfused_add_rmsnorm_ref, static_argnums=(3,))(
        x, res, gamma, eps
    )
    mlp_ref = jax.jit(_unfused_gated_mlp_ref)(normed_ref, w13_q, w13_s, w2_q, w2_s)

    normed_got, x_q, x_s, res_got = jax.jit(
        lambda a, b, g: rmsnorm_fp8.fused_add_rmsnorm_bf16_and_fp8_quant(a, b, g, eps)
    )(x, res, gamma)
    shared_got = jax.jit(
        lambda a, q, s, w13, s13, w2, s2: rmsnorm_fp8.fused_prequantized_fp8_gated_mlp(
            a, q, s, w13, s13, w2, s2
        )
    )(normed_got, x_q, x_s, w13_q, w13_s, w2_q, w2_s)

    assert np.array_equal(np.asarray(res_got), np.asarray(res_ref))
    cos_norm, max_norm = _cosine_and_max_abs(
        np.asarray(normed_got), np.asarray(normed_ref)
    )
    assert cos_norm >= 0.99999 and max_norm <= 5e-2, (
        f"TPU norm cos={cos_norm}, max_abs={max_norm}"
    )
    cos, max_abs = _cosine_and_max_abs(np.asarray(shared_got), np.asarray(mlp_ref))
    assert cos >= 0.9995 and max_abs <= 0.25, f"TPU cos={cos}, max_abs={max_abs}"
