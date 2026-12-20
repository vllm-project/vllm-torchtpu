# SPDX-License-Identifier: Apache-2.0
"""MKB WS3 glue stages (rotate_stage, oproj_stage) run through stage.run in a gridless parent call vs the served
XLA ops: msa_fp4.rotate_queries (index_q [T, 1, 128] and head-major q [8, T, 128]) and
fp8_split.split_e4m3_matmul (x [T, 1024], w e4m3 [1024, 6144]). Pallas TPU interpret mode; bitwise, plus negative
controls. The MXU bits are checked on TPU separately (levers/megakernel/ws3/bw.py).
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import oproj_stage, rotate_stage  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import fp8_split  # noqa: E402

BF16, F32, E4M3 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
K, N = 1024, 6144


def _wide(rng, shape, spread=12):
    return jnp.asarray(rng.standard_normal(shape) * np.exp2(rng.integers(-spread, spread + 1, shape))).astype(BF16)


def _ndiff(a, b):
    return int(jnp.sum(a.astype(F32) != b.astype(F32)))


@pytest.mark.parametrize("t", [8, 16, 24])
@pytest.mark.parametrize("kind", ["iq", "q"])
def test_rotate_bitwise(t, kind):
    rng = np.random.default_rng(t)
    shape = (t, 128) if kind == "iq" else (8, t, 128)
    x = _wide(rng, shape)
    ref = rotate_stage.served_rotate(x.reshape(t, 1, 128) if kind == "iq" else x).reshape(shape)
    parts = rotate_stage.rotate_parts(shape)
    got = rotate_stage.rotate_standalone(parts, x, interpret=True)
    assert got.dtype == ref.dtype and _ndiff(got, ref) == 0
    # negative control: one perturbed input element changes its row
    bad = rotate_stage.rotate_standalone(parts, x.at[(0,) * (len(shape) - 1) + (5,)].add(1.0), interpret=True)
    assert _ndiff(bad, ref) > 0


def test_rotate_f32_rows():
    """f32 output = the bf16 rotation widened (the indexer's q rows)."""
    x = _wide(np.random.default_rng(1), (16, 128))
    ref = rotate_stage.served_rotate(x.reshape(16, 1, 128)).reshape(16, 128).astype(F32)
    got = rotate_stage.rotate_standalone(rotate_stage.rotate_parts((16, 128), out_dtype=F32), x, interpret=True)
    assert got.dtype == F32 and _ndiff(got, ref) == 0


def _oproj_inputs(t, seed=0):
    rng = np.random.default_rng(seed + t)
    x = (rng.standard_normal((t, K)) * np.exp2(rng.integers(-10, 10, (t, 1)))
         * np.where(rng.random((t, K)) < 0.01, 30.0, 1.0))
    x = jnp.asarray(x).astype(BF16).at[1].set(0)  # an all-zero row (s = 1 path)
    w = jnp.asarray(rng.standard_normal((K, N)) * 0.05).astype(E4M3)
    ws = jnp.asarray(np.exp2(rng.integers(-10, -2, N)), F32)
    return x, w, ws


@pytest.mark.parametrize("t", [8, 16, 24])
@pytest.mark.parametrize("scale", ["table", "xla"])
def test_oproj_bitwise(t, scale):
    x, w, ws = _oproj_inputs(t)
    ref = oproj_stage.served_oproj(x, w, ws)
    tbl = oproj_stage.scale_table() if scale == "table" else None
    parts = oproj_stage.oproj_parts(t, K, N, scale=scale)
    got = oproj_stage.oproj_standalone(parts, x, w, ws, tbl, interpret=True)
    assert got.dtype == ref.dtype and _ndiff(got, ref) == 0
    # negative controls: one weight element; one w_scale channel
    bad = oproj_stage.oproj_standalone(parts, x, w.at[3, 11].set(jnp.asarray(2.0, E4M3)), ws, tbl, interpret=True)
    assert _ndiff(bad, ref) > 0
    bad = oproj_stage.oproj_standalone(parts, x, w, ws.at[7].mul(2.0), tbl, interpret=True)
    assert _ndiff(bad, ref) > 0


@pytest.mark.parametrize("ntile", [2, 6])
def test_oproj_ntile_bitwise(ntile):
    """oproj_split(ntile=n): the dot as n column tiles == served (and == ntile 1)."""
    t = 16
    x, w, ws = _oproj_inputs(t, seed=5)
    ref = oproj_stage.served_oproj(x, w, ws)
    tbl = oproj_stage.scale_table()
    got = oproj_stage.oproj_standalone(oproj_stage.oproj_parts(t, K, N, ntile=ntile), x, w, ws, tbl,
                                       interpret=True)
    assert _ndiff(got, ref) == 0
    bad = oproj_stage.oproj_standalone(oproj_stage.oproj_parts(t, K, N, ntile=ntile), x,
                                       w.at[5, N - 3].set(jnp.asarray(2.0, E4M3)), ws, tbl, interpret=True)
    assert _ndiff(bad, ref) > 0


@pytest.mark.parametrize("chunks", [1, 4])
def test_oproj_split_cols_bitwise(chunks):
    """oproj_split_cols: the dot over `chunks` looped column chunks of the VMEM weight == served."""
    from jax.experimental import pallas as pl

    t = 16
    x, w, ws = _oproj_inputs(t, seed=7)
    ref = oproj_stage.served_oproj(x, w, ws)
    tbl = oproj_stage.scale_table()

    def run(w_):
        def kern(x_ref, w_ref, ws_ref, tbl_ref, o_ref):
            oproj_stage.oproj_split_cols(x_ref[...], w_ref, ws_ref, tbl_ref[...], o_ref, chunks=chunks)

        return pl.pallas_call(kern, out_shape=jax.ShapeDtypeStruct((t, N), BF16), interpret=True)(
            x, w_, ws.reshape(1, N).astype(F32), tbl)

    assert _ndiff(run(w), ref) == 0
    assert _ndiff(run(w.at[5, N - 3].set(jnp.asarray(2.0, E4M3))), ref) > 0


def test_row_scale_table_exhaustive():
    """row_scale_table(scale_table()) == fp8_split._row_scale for every bf16 abs-max >= 2^-100 and 0 (on this
    backend's XLA; the TPU job checks XLA:TPU)."""
    bits = np.arange(0x0D80, 0x7F80, dtype=np.uint16)
    amax = jax.lax.bitcast_convert_type(jnp.asarray(bits.view(np.int16)), BF16).astype(F32).reshape(-1, 1)
    amax = jnp.concatenate([jnp.zeros((1, 1), F32), amax])
    ref = fp8_split._row_scale(amax)  # per row: [R, 1] rows of one element each
    got = jax.jit(oproj_stage.row_scale_table)(amax, oproj_stage.scale_table())
    assert _ndiff(got, ref) == 0


def test_oproj_pow2_matches_exact_scale_split():
    """scale="pow2" = the split with the exact power-of-two scale (fp8_split._pow2_scale, as the BF16 split);
    on CPU XLA's exp2 is inexact, so the served default differs here and the TPU job decides the default."""
    t = 16
    x, w, ws = _oproj_inputs(t, seed=3)
    hi, lo, s = fp8_split.split_e4m3_terms(x, bf16=True)
    y = jnp.dot(jnp.concatenate([hi, lo], axis=0), w, preferred_element_type=F32)
    ref = fp8_split._combine(x, y, s, ws)
    got = oproj_stage.oproj_standalone(oproj_stage.oproj_parts(t, K, N, scale="pow2"), x, w, ws, interpret=True)
    assert _ndiff(got, ref) == 0


def test_row_scale_pow2_exact():
    """row_scale_pow2 = the smallest power of two >= amax / 448 over every bf16 amax >= 2^-100 (normal s)."""
    bits = np.arange(0x0D80, 0x7F80, dtype=np.uint16)  # amax >= 2^-100
    amax = jax.lax.bitcast_convert_type(jnp.asarray(bits.view(np.int16)), BF16).astype(F32).reshape(-1, 1)
    s = np.asarray(oproj_stage.row_scale_pow2(amax)).astype(np.float64)
    q = np.asarray(amax).astype(np.float64) / 448.0
    ok = (s >= q) & (s / 2 < q)
    assert ok.all() and np.all(np.frexp(s)[0] == 0.5)
    assert float(oproj_stage.row_scale_pow2(jnp.zeros((1, 1), F32))[0, 0]) == 2.0 ** -8
