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
"""`absorb_q` and `fused_qb_absorb` correctness and lowering tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import absorb_q as absorb_q_mod
from vllm_torchtpu.kernels.mla.absorb_q import (
    MIN_TOKENS,
    absorb_q,
    absorb_q_head,
    absorb_q_head_or_einsum,
    can_use_fused_qb_absorb,
    fused_qb_absorb,
    run_fused_qb_or_fallback,
)
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
)


def _bits16(x) -> np.ndarray:
    return np.asarray(x).view(np.uint16)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [4, 200, 256, 300, 4096])
def test_matches_head_major_bmm(tokens):
    """Decode sizes take XLA's einsum and prefill sizes the kernel (with a
    partial last block at 300); both equal the bmm the call site ran."""
    heads, nope, rank = 64, 192, 512
    k1, k2 = jax.random.split(jax.random.key(tokens))
    q_nope = jax.random.normal(k1, (tokens, heads, nope)).astype(jnp.bfloat16)
    w = (jax.random.normal(k2, (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)
    bmm = jnp.matmul(jnp.swapaxes(q_nope, 0, 1), w, preferred_element_type=jnp.float32)
    want = jnp.swapaxes(bmm, 0, 1).astype(q_nope.dtype)
    np.testing.assert_array_equal(
        np.asarray(absorb_q(q_nope, w), np.float32), np.asarray(want, np.float32)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [256, 300, 4096])
def test_head_input_matches_slice(tokens):
    """`absorb_q_head` of the q projection's 2-D output equals `absorb_q` of
    its q_nope slice bit for bit, and returns each head's last 128 lanes."""
    heads, nope, rope, rank = 32, 192, 64, 512
    k1, k2 = jax.random.split(jax.random.key(tokens))
    q = jax.random.normal(k1, (tokens, heads, nope + rope)).astype(jnp.bfloat16)
    w = (jax.random.normal(k2, (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)
    out, tail = absorb_q_head(q.reshape(tokens, -1), w)
    np.testing.assert_array_equal(
        np.asarray(out, np.float32),
        np.asarray(absorb_q(q[..., :nope], w), np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(tail, np.float32), np.asarray(q[..., 128:], np.float32)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [64, 96, 256, 4096])
def test_fused_qb_absorb_matches_reference_tpu(tokens):
    """Device execution of `fused_qb_absorb` matches prequant matmul + absorb
    bit-for-bit across decode and prefill GLM shapes."""
    heads, k_dim, nope, rope, rank = 64, 1536, 192, 64, 512
    head_dim = nope + rope
    ks = jax.random.split(jax.random.key(900 + tokens), 3)
    q_c = jax.random.normal(ks[0], (tokens, k_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb, s_qb = quantize_tensor(
        jax.random.normal(ks[1], (k_dim, heads * head_dim)) * 0.05,
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)
    if not can_use_fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk, min_tokens=16):
        pytest.skip("target TPU does not support fp8 fused_qb_absorb")

    got_nope, got_pe = jax.jit(fused_qb_absorb)(q_q, q_s, w_qb, s_qb, w_uk)
    q_proj = xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16)
    if tokens < MIN_TOKENS:
        q_proj = jnp.pad(q_proj, ((0, MIN_TOKENS - tokens), (0, 0)))
    want_nope, want_pe = absorb_q_head(q_proj, w_uk)
    np.testing.assert_array_equal(_bits16(got_nope), _bits16(want_nope[:tokens]))
    np.testing.assert_array_equal(_bits16(got_pe), _bits16(want_pe[:tokens]))


@pytest.mark.parametrize("tokens", [64, 80, 96, 128, 160, 224, 256, 384, 4096])
def test_fused_qb_absorb_tpu7x_export_and_gates(monkeypatch, tokens):
    """min_tokens=16 admits 16-aligned decode buckets and lowers to TPU_7X,
    while the default min_tokens=MIN_TOKENS rejects < 256."""
    info_7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info_7x)

    f8 = jnp.float8_e4m3fn
    q_q = jax.ShapeDtypeStruct((tokens, 1536), f8)
    q_s = jax.ShapeDtypeStruct((tokens,), jnp.float32)
    w_qb = jax.ShapeDtypeStruct((1536, 64 * 256), f8)
    s_qb = jax.ShapeDtypeStruct((64 * 256,), jnp.float32)
    w_uk = jax.ShapeDtypeStruct((64, 192, 512), jnp.bfloat16)

    assert can_use_fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk) is (tokens >= MIN_TOKENS)
    assert can_use_fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk, min_tokens=16) is True

    exp = jax.export.export(jax.jit(fused_qb_absorb), platforms=("tpu",))(
        q_q, q_s, w_qb, s_qb, w_uk
    )
    assert f"fused_qb_absorb_t{tokens}_h64" in exp.mlir_module()
    assert tuple(exp.out_avals[0].shape) == (tokens, 64, 512)
    assert tuple(exp.out_avals[1].shape) == (tokens, 64, 128)


@pytest.mark.parametrize("tokens", [80, 96, 160, 256, 384, 512])
def test_fused_qb_absorb_bit_identical_interpret(monkeypatch, tokens):
    """Decode (16-aligned), block_t=128 (384), and block_t=256 (256/512) buckets
    match prequant matmul + absorb bit-for-bit in Pallas TPU interpret mode."""
    grids: list[tuple[int, ...]] = []
    orig_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **kw: (
            grids.append(kw["grid"]),
            orig_call(*a, **kw, interpret=pltpu.InterpretParams(detect_races=True)),
        )[1],
    )
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    heads, k_dim, head_dim, nope, rank = 16, 256, 256, 192, 256
    ks = jax.random.split(jax.random.key(700 + tokens), 3)
    q_c = jax.random.normal(ks[0], (tokens, k_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb, s_qb = quantize_tensor(
        jax.random.normal(ks[1], (k_dim, heads * head_dim)) * 0.05,
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)

    pltpu.reset_tpu_interpret_mode_state()
    got_nope, got_pe = fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk)
    assert not interpret_pallas_call.races.races_found
    if tokens >= 256 and tokens % 256 == 0:
        expected_t_blocks = tokens // 256
    elif tokens >= 128 and tokens % 128 == 0:
        expected_t_blocks = tokens // 128
    else:
        expected_t_blocks = 1
    assert grids == [(heads // 8, expected_t_blocks)]

    q_proj = xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16)
    if tokens < MIN_TOKENS:
        q_proj = jnp.pad(q_proj, ((0, MIN_TOKENS - tokens), (0, 0)))
    want_nope, want_pe = absorb_q_head(q_proj, w_uk)
    np.testing.assert_array_equal(_bits16(got_nope), _bits16(want_nope[:tokens]))
    np.testing.assert_array_equal(_bits16(got_pe), _bits16(want_pe[:tokens]))


def test_absorb_q_head_or_einsum_and_fallback_warning(monkeypatch):
    """`absorb_q_head_or_einsum` covers both einsum (< MIN_TOKENS) and kernel
    (>= MIN_TOKENS) paths; `run_fused_qb_or_fallback` logs warning_once on
    hardware rejection and stays quiet when below cutoff."""
    warnings: list[tuple] = []
    monkeypatch.setattr(
        absorb_q_mod.logger, "warning_once", lambda *a: warnings.append(a)
    )
    orig_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **kw: orig_call(*a, **kw, interpret=pltpu.InterpretParams()),
    )

    # < MIN_TOKENS einsum branch: numerical equivalence (f32 on CPU) + TPU7x export.
    heads, k_dim, head_dim, nope, rank = 8, 128, 256, 192, 128
    ks = jax.random.split(jax.random.key(42), 3)
    q2d_f32 = jax.random.normal(ks[0], (64, heads * head_dim), dtype=jnp.float32)
    w_uk_f32 = jax.random.normal(ks[1], (heads, nope, rank), dtype=jnp.float32) * 0.05
    got_e, got_pe_e = absorb_q_head_or_einsum(q2d_f32, w_uk_f32)
    q3d = q2d_f32.reshape(64, heads, head_dim)
    want_e = jnp.einsum("thd,hdr->thr", q3d[:, :, :nope], w_uk_f32)
    np.testing.assert_allclose(np.asarray(got_e), np.asarray(want_e), atol=1e-5)
    np.testing.assert_array_equal(np.asarray(got_pe_e), np.asarray(q3d[:, :, 128:]))
    exp_e = jax.export.export(jax.jit(absorb_q_head_or_einsum), platforms=("tpu",))(
        jax.ShapeDtypeStruct((64, heads * head_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((heads, nope, rank), jnp.bfloat16),
    )
    assert tuple(exp_e.out_avals[0].shape) == (64, heads, rank)
    assert tuple(exp_e.out_avals[1].shape) == (64, heads, 128)

    # Fallback paths via run_fused_qb_or_fallback at T=256 (hits absorb_q_head).
    info_7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info_7x)
    q_c = jax.random.normal(ks[0], (256, k_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb, s_qb = quantize_tensor(
        jax.random.normal(ks[1], (k_dim, heads * head_dim)) * 0.05,
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)

    # Below-cutoff fallback: quiet, matches absorb_q_head reference.
    got_nope, got_pe = run_fused_qb_or_fallback(
        q_q, q_s, w_qb, s_qb, w_uk, min_tokens=512
    )
    assert warnings == []
    ref_proj = xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16)
    want_nope, want_pe = absorb_q_head_or_einsum(ref_proj, w_uk)
    np.testing.assert_array_equal(_bits16(got_nope), _bits16(want_nope))
    np.testing.assert_array_equal(_bits16(got_pe), _bits16(want_pe))

    # Hardware/target rejection (get_tpu_info raises ValueError): warns once.
    def _no_tpu():
        raise ValueError("no tpu")

    monkeypatch.setattr(pltpu, "get_tpu_info", _no_tpu)
    monkeypatch.setattr(
        absorb_q_mod,
        "absorb_q_head_or_einsum",
        lambda q2d, w: (
            jnp.zeros((q2d.shape[0], heads, rank), jnp.bfloat16),
            jnp.zeros((q2d.shape[0], heads, 128), jnp.bfloat16),
        ),
    )
    run_fused_qb_or_fallback(q_q, q_s, w_qb, s_qb, w_uk, min_tokens=16)
    assert len(warnings) == 1
    assert "TPU target info unavailable" in warnings[0][-1]
    assert warnings[0][1:5] == (256, k_dim, heads, head_dim)
