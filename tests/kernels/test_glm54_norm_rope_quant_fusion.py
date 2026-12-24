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
    w_f32 = rng.standard_normal((k, n)).astype(np.float32) * 0.05
    abs_max = np.maximum(np.max(np.abs(w_f32), axis=0), 1e-6)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    w_s = (abs_max / fp8_max).astype(np.float32)
    w_q = jnp.asarray(w_f32 / w_s[None, :]).astype(jnp.float8_e4m3fn)
    return w_q, jnp.asarray(w_s, dtype=jnp.float32)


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
    assert np.array_equal(np.asarray(normed_got), np.asarray(normed_ref))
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


def test_qb_proj_contiguous_split_repack_bit_exact() -> None:
    """Repacking q_b_proj columns `[H, nope+rope] -> [H*nope | H*rope]` is bit-exact."""
    torch.manual_seed(0)
    t, k, h, nope, rope = 48, 256, 8, 192, 64
    x = torch.randn((t, k), dtype=torch.bfloat16)
    w = torch.randn((k, h * (nope + rope)), dtype=torch.bfloat16)
    s = torch.rand((h * (nope + rope),), dtype=torch.float32) + 0.1

    # Unpacked reference
    q_orig = (x.float() @ w.float()) * s
    q_nope_ref, q_pe_ref = q_orig.view(t, h, nope + rope).split([nope, rope], dim=-1)

    # Repacked weights and scales
    w_3d = w.view(k, h, nope + rope)
    w_repacked = torch.cat(
        [w_3d[:, :, :nope].reshape(k, -1), w_3d[:, :, nope:].reshape(k, -1)], dim=1
    ).contiguous()
    s_2d = s.view(h, nope + rope)
    s_repacked = torch.cat(
        [s_2d[:, :nope].reshape(-1), s_2d[:, nope:].reshape(-1)], dim=0
    ).contiguous()

    q_rep = (x.float() @ w_repacked.float()) * s_repacked
    q_nope_got = q_rep[:, : h * nope].view(t, h, nope)
    q_pe_got = q_rep[:, h * nope :].view(t, h, rope)

    assert torch.equal(q_nope_got, q_nope_ref)
    assert torch.equal(q_pe_got, q_pe_ref)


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
    assert np.array_equal(np.asarray(normed_got), np.asarray(normed_ref))
    cos, max_abs = _cosine_and_max_abs(np.asarray(shared_got), np.asarray(mlp_ref))
    assert cos >= 0.9999 and max_abs <= 5e-2, f"TPU cos={cos}, max_abs={max_abs}"
