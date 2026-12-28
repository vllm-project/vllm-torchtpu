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
"""JAX bodies of the MiniMax-M3 sequence-parallel ops, on CPU: the fused SP
shard add + norm + e4m3 quantize kernel (interpret mode) against the unfused
chain model.py runs without TPU_MINIMAX_M3_SP_FUSED_NORM, and the e4m3 matmuls
(TPU_MINIMAX_M3_SP_E4M3_QKV, TPU_MINIMAX_M3_SP_A2A_E4M3) against f64."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("torch_tpu")

from vllm_torchtpu.models.minimax_m3 import quant, sp_o_proj  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import sp_norm, sp_quant_rows  # noqa: E402

EPS = 1e-6


def _rel(a, ref):
    a = np.asarray(a, np.float64)
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


def _unfused(shard, update, weight):
    """model.py's chain: bf16 residual sum, f32 norm rounded to bf16, per-row
    e4m3 with scale amax / 448 (x / scale)."""
    r = (shard.astype(jnp.float32) + update.astype(jnp.float32)).astype(jnp.bfloat16)
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = (rf / jnp.sqrt(var + EPS) * weight).astype(jnp.bfloat16).astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(normed), -1, keepdims=True), 1e-12) / 448.0
    return r, (normed / scale).astype(jnp.float8_e4m3fn), scale


@pytest.mark.parametrize("rows", [8, 128, 256])
def test_add_norm_quant_matches_unfused_chain(rows):
    rng = np.random.default_rng(rows)
    hidden = 512
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    res, q, scale = sp_norm.add_norm_quant(shard, update, weight, eps=EPS, interpret=True)
    r_ref, q_ref, s_ref = _unfused(shard, update, weight)
    assert res.dtype == jnp.bfloat16 and q.dtype == jnp.float8_e4m3fn
    assert scale.shape == (rows, 1) and scale.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(res, np.float32), np.asarray(r_ref, np.float32))
    np.testing.assert_allclose(np.asarray(scale), np.asarray(s_ref), rtol=1e-5)
    qf, qr = np.asarray(q, np.float32), np.asarray(q_ref, np.float32)
    # x * (1 / scale) against x / scale: a rare element lands one e4m3 step off.
    assert np.mean(qf != qr) < 2e-3
    np.testing.assert_allclose(qf, qr, rtol=0.13, atol=2**-9)


@pytest.mark.parametrize("fp4", [False, True])
def test_add_norm_quant_output_subsets(fp4):
    """A call that leaves outputs out writes the full call's others, bit for
    bit (model.py splits the gathered rows from the residual)."""
    rng = np.random.default_rng(3)
    rows, hidden = 256, 2048
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    call = functools.partial(
        sp_norm.add_norm_quant, shard, update, weight, eps=EPS, interpret=True
    )
    full = call(fp4=fp4)
    flat = [*call(rows=False), *call(res=False)]
    if fp4:
        flat += call(res=False, rows=False, fp4=True)
    assert len(flat) == len(full)
    for a, b in zip(flat, full):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint8)),
            np.asarray(jax.lax.bitcast_convert_type(b, jnp.uint8)),
        )


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


@pytest.mark.parametrize("words", [False, True])
@pytest.mark.parametrize("widths", [(512, 512, 512, 512), (768, 1280)])
def test_add_norm_quant_col_blocks_match_joined(words, widths):
    """An update in column blocks (model.py's MoE output reduce-scattered per
    block) gives the joined update's bits; blocks out of order do not."""
    rng = np.random.default_rng(len(widths))
    rows, hidden = 256, 2048
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    blocks = tuple(jnp.split(update, np.cumsum(widths)[:-1], axis=1))
    call = functools.partial(sp_norm.add_norm_quant, eps=EPS, interpret=True)
    ref = call(shard, update, weight, words=words)
    got = call(shard, blocks, weight, words=words)
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(_bits(a), _bits(b))
    (swapped,) = call(shard, blocks[::-1], weight, rows=False)
    assert not np.array_equal(_bits(swapped), _bits(ref[0]))


@pytest.mark.parametrize("rows", [256, 384, 1024])
@pytest.mark.parametrize("call", ["words", "rows_blocks", "res"])
def test_add_norm_quant_pipelined_matches_grid(monkeypatch, rows, call):
    """The copy-ring call (`_pipelined`, 2-4 row blocks here) writes the
    one-block-per-step grid call's bits. Interpret mode builds the words by
    shifts; the device's pack_elementwise form is checked on a TPU only."""
    rng = np.random.default_rng(rows)
    hidden = 512
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    kw = {
        "words": dict(words=True),
        "rows_blocks": dict(res=False),
        "res": dict(rows=False),
    }[call]
    if call == "rows_blocks":
        update = tuple(jnp.split(update, 4, axis=1))
    assert sp_norm._pipeline_rows(rows)
    run = functools.partial(
        sp_norm.add_norm_quant, shard, update, weight, eps=EPS, interpret=True, **kw
    )
    got = run()
    monkeypatch.setattr(sp_norm, "_pipeline_rows", lambda rows: None)
    ref = run()
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(_bits(a), _bits(b))


@pytest.mark.parametrize("rows", [256, 384, 1024])
@pytest.mark.parametrize("blocks", [False, True])
def test_add_norm_quant_rows_vmem_same_bits(rows, blocks):
    """``rows_vmem`` (the copy ring's e4m3 rows left in VMEM) writes the
    bits of the HBM rows output, and the same scales."""
    rng = np.random.default_rng(rows + 2)
    hidden = 512
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    if blocks:
        update = tuple(jnp.split(update, 4, axis=1))
    assert sp_norm._pipeline_rows(rows)
    call = functools.partial(
        sp_norm.add_norm_quant, shard, update, weight, eps=EPS, interpret=True
    )
    ref = call(res=False)
    got = call(res=False, rows_vmem=True)
    assert len(got) == len(ref) == 2
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(_bits(a), _bits(b))


@pytest.mark.parametrize("rows", [128, 1024])
def test_add_norm_quant_ep_rows_are_the_rows(rows):
    """``ep_rows`` is the e4m3 rows output again, row for row, as [S, H/128,
    128], on the grid call (128 rows) and the copy ring (1024); the other
    outputs keep their bits."""
    rng = np.random.default_rng(rows + 1)
    hidden = 1024
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    call = functools.partial(
        sp_norm.add_norm_quant, shard, update, weight, eps=EPS, interpret=True
    )
    assert bool(sp_norm._pipeline_rows(rows)) == (rows == 1024)
    ref = call()
    res, q, scale, q3 = call(ep_rows=True)
    assert q3.shape == (rows, hidden // 128, 128) and q3.dtype == jnp.float8_e4m3fn
    for a, b in zip((res, q, scale), ref):
        np.testing.assert_array_equal(_bits(a), _bits(b))
    np.testing.assert_array_equal(_bits(q3), _bits(q.reshape(q3.shape)))


def test_add_norm_quant_rejects_bad_blocks():
    x = jnp.zeros((128, 512), jnp.bfloat16)
    w = jnp.ones(512)
    with pytest.raises(AssertionError):  # widths do not sum to H
        sp_norm.add_norm_quant(x, (x[:, :256],), w, eps=EPS, interpret=True)
    with pytest.raises(AssertionError):  # a block off the 128-lane grid
        sp_norm.add_norm_quant(x, (x[:, :192], x[:, 192:]), w, eps=EPS, interpret=True)


def test_add_norm_quant_rejects_ragged_rows():
    x = jnp.zeros((192, 128), jnp.bfloat16)
    with pytest.raises(AssertionError):
        sp_norm.add_norm_quant(x, x, jnp.ones(128), eps=EPS, interpret=True)


def test_quantize_rows_pow2():
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((32, 256)) * 10.0 ** rng.integers(-3, 3, (32, 1)), jnp.bfloat16)
    q, s = sp_o_proj._quantize_rows_pow2(x)
    s = np.asarray(s, np.float64)
    assert q.dtype == jnp.float8_e4m3fn and s.shape == (32, 1)
    # Powers of two up to exp2's rounding (XLA CPU's exp2 is ~1 ulp off).
    np.testing.assert_allclose(np.exp2(np.round(np.log2(s))), s, rtol=1e-6)
    assert np.abs(np.asarray(q, np.float32)).max() <= 448.0
    deq = np.asarray(q, np.float64) * s
    assert _rel(deq, np.asarray(x, np.float64)) < 0.04


def _pow2_rows_exact(x):
    """Exact f64 reference of _quantize_rows_pow2: k = ceil(log2(max(amax,
    1e-30) / 448)) with exact arithmetic (Fraction-free: 448 * 2**k >= a)."""
    xf = np.asarray(x, np.float32).astype(np.float64)
    a = np.maximum(np.abs(xf).max(-1, keepdims=True), np.float64(np.float32(1e-30)))
    k = np.ceil(np.log2(a / 448.0))
    # Fix float64 log2 rounding at exact steps.
    k = np.where(448.0 * np.exp2(k - 1) >= a, k - 1, k)
    k = np.where(448.0 * np.exp2(k) < a, k + 1, k)
    scale = np.exp2(k)
    q = jnp.asarray((xf / scale).astype(np.float32)).astype(jnp.float8_e4m3fn)
    return q, scale.astype(np.float32)


@pytest.mark.parametrize("rows", [4, 24, 96, 1024])
def test_quantize_rows_pallas_matches_exact(rows):
    """TPU_MINIMAX_M3_SP_QUANT_PALLAS kernel (interpret) against the exact
    chain, with row maxima on every bf16 step around 448 * 2**k."""
    rng = np.random.default_rng(rows)
    x = rng.standard_normal((rows, 256)) * 10.0 ** rng.integers(-3, 4, (rows, 1))
    # Row maxima exactly at, one bf16 step under and over 448 * 2**k.
    steps = 448.0 * np.exp2(rng.integers(-20, 20, rows)) * np.array([1.0, 1 - 2**-8, 1 + 2**-7])[
        np.arange(rows) % 3
    ]
    x[:, 7] = np.where(np.arange(rows) % 4 == 3, x[:, 7], steps * np.sign(x[:, 7]))
    x[:, 9] = np.where(np.abs(x[:, 7]) > np.abs(x).max(-1), 0.0, x[:, 9])
    if rows >= 4:
        x[1] = 0.0  # all-zero row: 1e-30 floor
    x = jnp.asarray(x, jnp.bfloat16)
    q_ref, s_ref = _pow2_rows_exact(x)
    # Rows [T, 256] and token-major heads [T, 2, 128] (same rows).
    for xin in (x, x.reshape(rows, 2, 128)):
        q, s = sp_quant_rows.quantize_rows_pow2(xin, mode="exact", interpret=True)
        assert q.dtype == jnp.float8_e4m3fn and q.shape == (rows, 256)
        assert s.shape == (rows, 1)
        np.testing.assert_array_equal(np.asarray(s), s_ref)
        np.testing.assert_array_equal(
            np.asarray(q).view(np.uint8), np.asarray(q_ref).view(np.uint8)
        )


def test_quantize_rows_pallas_all_bf16_maxima():
    """Every positive finite bf16 value as a row maximum."""
    bits = np.arange(0x0001, 0x7F80, dtype=np.uint32)
    vals = (bits << 16).view(np.float32)
    rows = 32 * (len(vals) // 32)
    x = np.zeros((rows, 128), np.float32)
    x[:, 0] = vals[:rows]
    x[:, 5] = -vals[:rows] * 0.5
    x = jnp.asarray(x, jnp.bfloat16)
    q, s = sp_quant_rows.quantize_rows_pow2(x, mode="exact", interpret=True)
    q_ref, s_ref = _pow2_rows_exact(x)
    np.testing.assert_array_equal(np.asarray(s), s_ref)
    np.testing.assert_array_equal(
        np.asarray(q).view(np.uint8), np.asarray(q_ref).view(np.uint8)
    )


def test_quantize_rows_block_rows():
    assert sp_quant_rows.block_rows(40) == 40
    assert sp_quant_rows.block_rows(8192) == 512
    assert sp_quant_rows.block_rows(1536) == 512
    assert sp_quant_rows.block_rows(2560) == 512
    assert sp_quant_rows.block_rows(600) is None


def test_o_proj_e4m3_matches_f64():
    """Every rank's heads of T rows (e4m3 rows, power-of-two row scales)
    contracted against every rank's weight block: the sum over ranks of each
    block's matmul."""
    rng = np.random.default_rng(1)
    tp, t, k, n = 4, 16, 64, 96
    heads = jnp.asarray(rng.standard_normal((tp, t, k)) * 2.0 ** rng.integers(-4, 4, (tp, t, 1)), jnp.bfloat16)
    q, r = sp_o_proj._quantize_rows_pow2(heads)
    w = jnp.asarray(rng.standard_normal((tp, k, n)), jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-8, -4, n), jnp.bfloat16)
    out = sp_o_proj._o_proj_e4m3(q, r, w, s)
    assert out.shape == (t, n) and out.dtype == jnp.bfloat16
    qf = np.asarray(q, np.float64) * np.asarray(r, np.float64)
    ref = np.einsum("eti,eio->to", qf, np.asarray(w, np.float64)) * np.asarray(s, np.float64)
    # Rows shift onto the largest scale of their T row (exact but for
    # underflow), then the output rounds to bf16.
    assert _rel(out, ref) < 2e-2
    ref_bf16 = np.einsum("eti,eio->to", np.asarray(heads, np.float64), np.asarray(w, np.float64)) * np.asarray(s, np.float64)
    assert _rel(out, ref_bf16) < 6e-2


def test_e4m3_rows_matmul_matches_f64():
    rng = np.random.default_rng(2)
    q = jnp.asarray(rng.standard_normal((32, 256)) * 50, jnp.float8_e4m3fn)
    rs = jnp.asarray(rng.uniform(0.001, 0.01, (32, 1)), jnp.float32)
    w = jnp.asarray(rng.standard_normal((256, 128)), jnp.float8_e4m3fn)
    ws = jnp.asarray(2.0 ** rng.integers(-8, -4, 128), jnp.bfloat16)
    out = quant._e4m3_rows_matmul(q, rs, w, ws)
    assert out.shape == (32, 128) and out.dtype == jnp.bfloat16
    ref = (np.asarray(q, np.float64) * np.asarray(rs, np.float64)) @ np.asarray(w, np.float64)
    ref *= np.asarray(ws, np.float64)
    assert _rel(out, ref) < 4e-3


@pytest.mark.parametrize("mode", ["2k", "2ki", "jnp"])
@pytest.mark.parametrize("rows", [24, 1024])
def test_quantize_rows_pallas_matches_xla_chain(mode, rows):
    """The modes that evaluate XLA's scale expression: the XLA chain's bits
    (interpret mode on CPU; on TPU "2k" keeps the expression in XLA)."""
    rng = np.random.default_rng(rows + 3)
    x = rng.standard_normal((rows, 256)) * 10.0 ** rng.integers(-3, 4, (rows, 1))
    x[:, 5] = 448.0 * np.exp2(rng.integers(-20, 20, rows))
    x[0] = 0.0
    x = jnp.asarray(x, jnp.bfloat16)
    q, s = sp_quant_rows.quantize_rows_pow2(x, mode=mode, interpret=True)
    q_ref, s_ref = sp_o_proj._quantize_rows_pow2_xla(x)
    np.testing.assert_array_equal(np.asarray(s), np.asarray(s_ref))
    if mode == "2ki":  # x * (1 / scale): equal where the scale is a power of two
        assert np.mean(np.asarray(q).view(np.uint8) == np.asarray(q_ref).view(np.uint8)) > 0.99
    else:
        np.testing.assert_array_equal(
            np.asarray(q).view(np.uint8), np.asarray(q_ref).view(np.uint8)
        )
