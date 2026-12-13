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
"""TPU_FUSED_ADD_RMSNORM_QUANT: fused add + RMSNorm + per-row fp8 quant vs
today's two-pass path, bit for bit.

The incumbent is what production runs today: the Pallas
``fused_add_rms_norm`` followed by XLA ``quantize_tensor`` (an amax pass and a
convert pass) inside ``xla_quantized_matmul``. The fused kernel must give the
same residual, the same bf16 ``y`` (when it writes one), the same fp8 bytes and
the same f32 scale bits, and the prequantized matmul the same bf16 output.

Fault control (``test_tpu_fault_control``): deliberately broken bodies run
through the same wrapper; each fault class must be caught on the cell class
named for it, and the per-cell catch table is printed.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import fused_add_rmsnorm as K
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
    xla_quantized_matmul,
)

EPS = 1e-5
HIDDEN = 6144
FP8 = jnp.float8_e4m3fn


def _require_tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("compiled Mosaic kernel needs a TPU")


def _inputs(rows, hidden=HIDDEN, seed=0, res_scale=4.0, zero_rows=()):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    x = (jax.random.normal(k1, (rows, hidden), jnp.float32) * 0.7).astype(jnp.bfloat16)
    r = (jax.random.normal(k2, (rows, hidden), jnp.float32) * res_scale).astype(
        jnp.bfloat16
    )
    if zero_rows:
        idx = jnp.asarray(zero_rows)
        x = x.at[idx].set(-r[idx])  # s = x + r = 0 exactly: y = 0, amax = 0
    w = (1 + 0.2 * jax.random.normal(k3, (hidden,), jnp.float32)).astype(jnp.bfloat16)
    return x, r, w


@jax.jit
def _quant(y):
    return quantize_tensor(y, FP8)


def _incumbent(x, r, w):
    y, res = K.fused_add_rms_norm(x, r, w, eps=EPS)
    q, s = _quant(y)
    return y, q, s, res


def _bits(a):
    a = np.asarray(a)
    return a.view({1: np.uint8, 2: np.int16, 4: np.int32}[a.dtype.itemsize])


def _mismatch(got, ref):
    """Element mismatch counts per output; y compared only when emitted."""
    y, q, s, res = got
    y0, q0, s0, r0 = ref
    out = {
        "res": int((_bits(res) != _bits(r0)).sum()),
        "q": int((_bits(q) != _bits(q0)).sum()),
        "scale": int((_bits(s) != _bits(s0)).sum()),
    }
    if y is not None:
        out["y"] = int((_bits(y) != _bits(y0)).sum())
    return out


# Cell classes: the served mixed-step token counts, plus edge cells.
CELLS = {
    "T512": dict(rows=512),
    "T1024": dict(rows=1024),
    "T2048": dict(rows=2048),
    "T4096": dict(rows=4096),
    "zero_rows": dict(rows=1024, zero_rows=(0, 3, 257, 1023)),
    "large_res": dict(rows=1024, res_scale=1500.0),
}


@pytest.mark.parametrize("emit_y", [True, False])
@pytest.mark.parametrize("cell", list(CELLS))
def test_tpu_bitexact_vs_two_pass(cell, emit_y):
    _require_tpu()
    kw = dict(CELLS[cell])
    rows = kw.pop("rows")
    x, r, w = _inputs(rows, seed=rows + 7 * int(emit_y), **kw)
    got = jax.block_until_ready(
        K.fused_add_rms_norm_quant(x, r, w, eps=EPS, emit_y=emit_y)
    )
    assert got[1].shape == (rows, HIDDEN) and got[1].dtype == FP8
    assert got[2].shape == (rows, 1) and got[2].dtype == jnp.float32
    mm = _mismatch(got, _incumbent(x, r, w))
    print(f"BITEXACT {cell} emit_y={emit_y} mismatches={mm}")
    assert all(v == 0 for v in mm.values()), mm


@pytest.mark.parametrize("slice_rows", [K.SLICE_ROWS, 0])
@pytest.mark.parametrize("emit_y", [True, False])
@pytest.mark.parametrize("rows", [256, 768])
def test_on_host_vs_two_pass(monkeypatch, rows, emit_y, slice_rows):
    """Interpret mode on the host: the lane-dense row scale (and every other
    output) vs the Pallas norm then ``quantize_tensor``."""
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    x, r, w = _inputs(rows, seed=rows + 5, zero_rows=(3,))
    got = K.fused_add_rms_norm_quant(
        x, r, w, eps=EPS, emit_y=emit_y, slice_rows=slice_rows, interpret=True
    )
    assert got[2].shape == (rows, 1) and got[2].dtype == jnp.float32
    # Same slices: the host's f32 row sums follow the body's own order.
    y, res = K.fused_add_rms_norm(
        x, r, w, eps=EPS, slice_rows=slice_rows, interpret=True
    )
    mm = _mismatch(got if emit_y else (None, *got[1:]), (y, *_quant(y), res))
    assert all(v == 0 for v in mm.values()), mm


@pytest.mark.parametrize("n_out", [2624, 4096])
@pytest.mark.parametrize("rows", [512, 4096])
def test_tpu_prequantized_matmul_bitexact(rows, n_out):
    """The consumer: q_a (fused_qkv_a, n 2624) and a dense gate_up width."""
    _require_tpu()
    x, r, w = _inputs(rows, seed=11 + rows)
    kq, ks = jax.random.split(jax.random.PRNGKey(n_out))
    w_q = (jax.random.normal(kq, (HIDDEN, n_out), jnp.float32) * 64).astype(FP8)
    w_s = jax.random.uniform(ks, (n_out,), jnp.float32, 1e-4, 1e-3)
    y, _ = K.fused_add_rms_norm(x, r, w, eps=EPS)
    ref = jax.jit(xla_quantized_matmul)(y, w_q, w_s)
    _, q, s, _ = K.fused_add_rms_norm_quant(x, r, w, eps=EPS, emit_y=False)
    got = jax.jit(xla_prequantized_matmul)(q, s, w_q, w_s)
    n_bad = int((_bits(got) != _bits(ref)).sum())
    print(f"MATMUL rows={rows} n={n_out} mismatches={n_bad}")
    assert got.dtype == ref.dtype == jnp.bfloat16 and n_bad == 0


# ------------------------------------------- MoE + shared-expert outputs


@jax.jit
def _moe_rows(y):
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
        _quantize_rows,
    )

    return _quantize_rows(y, FP8)


@pytest.mark.parametrize("cell", list(CELLS))
def test_tpu_quant_moe_shared_bitexact(cell):
    """The one-core MoE layer's norm: y, the MoE kernel's rows and the shared
    expert's rows vs the Pallas norm then ``_quantize_rows`` and
    ``quantize_tensor`` on its y, each its own program."""
    _require_tpu()
    kw = dict(CELLS[cell])
    rows = kw.pop("rows")
    x, r, w = _inputs(rows, seed=rows + 3, **kw)
    got = jax.block_until_ready(K.fused_add_rms_norm_quant_moe_shared(x, r, w, eps=EPS))
    y0, res0 = K.fused_add_rms_norm(x, r, w, eps=EPS)
    ref = (y0, *_moe_rows(y0), *_quant(y0), res0)
    names = ("y", "x_q", "x_scale", "y_q", "y_scale", "res")
    for name, a, b in zip(names, got, ref):
        assert a.shape == b.shape and a.dtype == b.dtype, (name, a.shape, b.shape)
    mm = {n: int((_bits(a) != _bits(b)).sum()) for n, a, b in zip(names, got, ref)}
    print(f"BITEXACT moe+shared {cell} mismatches={mm}")
    assert all(v == 0 for v in mm.values()), mm


@pytest.mark.parametrize("rows", [256, 768])
def test_on_host_quant_moe_shared_vs_two_pass(monkeypatch, rows):
    """Interpret mode on the host: the routed (lane-dense) and shared scales
    and rows vs the sliced Pallas norm then ``_quantize_rows`` and
    ``quantize_tensor``."""
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    x, r, w = _inputs(rows, seed=rows + 9, zero_rows=(3,))
    got = K.fused_add_rms_norm_quant_moe_shared(x, r, w, eps=EPS, interpret=True)
    y0, res0 = K.fused_add_rms_norm(
        x, r, w, eps=EPS, slice_rows=K.SLICE_ROWS, interpret=True
    )
    ref = (y0, *_moe_rows(y0), *_quant(y0), res0)
    names = ("y", "x_q", "x_scale", "y_q", "y_scale", "res")
    for name, a, b in zip(names, got, ref):
        assert a.shape == b.shape and a.dtype == b.dtype, (name, a.shape, b.shape)
    mm = {n: int((_bits(a) != _bits(b)).sum()) for n, a, b in zip(names, got, ref)}
    assert all(v == 0 for v in mm.values()), mm


def _row_quant_body(y_ref, q_ref, s_ref):
    y = y_ref[...]
    q_max = float(jnp.finfo(FP8).max)
    scale = jnp.max(jnp.abs(y), axis=-1, keepdims=True).astype(jnp.float32) / q_max
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    s_ref[...] = scale
    q_ref[...] = K._shared_row_quant(y, scale, q_max, q_ref.dtype)


def _every_bf16_rows():
    """Per row an amax (all 128 mantissas at 32 exponents) and every bf16 value
    from it down 18 binades, both signs: every fp8 rounding case of the row,
    the midpoints included."""
    rows = np.empty((4096, HIDDEN), np.uint16)
    for i in range(4096):
        amax = ((100 + i // 128) << 7) | (i % 128)
        mags = np.arange(max(amax - 18 * 128, 1), amax + 1, dtype=np.uint16)
        row = np.full((HIDDEN,), amax, np.uint16)
        row[: 2 * len(mags)] = np.concatenate([mags, mags | 0x8000])
        rows[i] = row
    return jax.lax.bitcast_convert_type(jnp.asarray(rows), jnp.bfloat16)


def test_tpu_shared_row_quant_every_bf16():
    """The kernel's convert vs ``quantize_tensor`` on every bf16 value."""
    _require_tpu()
    from jax.experimental import pallas as pl

    y = _every_bf16_rows()
    spec = pl.BlockSpec((256, HIDDEN), lambda i: (i, 0))
    q, s = jax.jit(
        pl.pallas_call(
            _row_quant_body,
            grid=(y.shape[0] // 256,),
            in_specs=[spec],
            out_specs=[spec, pl.BlockSpec((256, 1), lambda i: (i, 0))],
            out_shape=[
                jax.ShapeDtypeStruct(y.shape, FP8),
                jax.ShapeDtypeStruct((y.shape[0], 1), jnp.float32),
            ],
        )
    )(y)
    q0, s0 = _quant(y)
    n_q = int((_bits(q) != _bits(q0)).sum())
    n_s = int((_bits(s) != _bits(s0)).sum())
    print(f"ROW-QUANT every bf16: q mismatches={n_q} scale mismatches={n_s}")
    assert n_q == 0 and n_s == 0


# ---------------------------------------------------------------- faults


def _fault_body(*refs, eps, emit_y, q_max, fault):
    if emit_y:
        x_ref, r_ref, w_ref, y_ref, q_ref, s_ref, ro_ref = refs
    else:
        x_ref, r_ref, w_ref, q_ref, s_ref, ro_ref = refs
    xf = x_ref[...].astype(jnp.float32)
    s = xf if fault == "residual_dropped" else xf + r_ref[...].astype(jnp.float32)
    ro_ref[...] = (xf + r_ref[...].astype(jnp.float32)).astype(ro_ref.dtype)
    var = jnp.mean(s * s, axis=-1, keepdims=True)
    normed = (s * jax.lax.rsqrt(var + eps)).astype(x_ref.dtype)
    yf32 = normed.astype(jnp.float32) * w_ref[...].astype(jnp.float32)
    y = yf32.astype(x_ref.dtype)
    if emit_y:
        y_ref[...] = y
    yf = y.astype(jnp.float32)
    src = yf32 if fault == "amax_unrounded" else yf
    if fault == "amax_half_row":  # a dropped tail: amax over the first half only
        src = src[:, : src.shape[-1] // 2]
    amax = jnp.max(jnp.abs(src), axis=-1, keepdims=True)
    scale = amax / jnp.float32(q_max)
    if fault != "no_zero_guard":
        scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    if fault == "scale_bf16":
        scale = scale.astype(jnp.bfloat16).astype(jnp.float32)
    K._store_row_scale(s_ref, jnp.broadcast_to(scale, (scale.shape[0], K.SCALE_LANES)))
    q = yf * (1.0 / scale) if fault == "recip_multiply" else yf / scale
    q_ref[...] = jnp.clip(q, -q_max, q_max).astype(q_ref.dtype)


FAULTS = {
    # fault -> the cell classes that must catch it
    "residual_dropped": ("T512", "T4096"),
    "amax_unrounded": ("T512", "T4096"),
    "amax_half_row": ("T512", "T4096"),
    "scale_bf16": ("T512", "T4096"),
    "no_zero_guard": ("zero_rows",),
    # Not a fault on v7x: y * (1 / scale) gave the same fp8 bytes and scales as
    # y / scale on every cell (j-b8a093f5). Kept, printed, never asserted.
    "recip_multiply": (),
}


def _run_fault(fault, x, r, w):
    fn = jax.jit(
        functools.partial(
            K._quant_call,
            eps=EPS,
            quant_dtype=FP8,
            emit_y=False,
            block_rows=K.DEFAULT_BLOCK_ROWS,
            interpret=False,
            body=functools.partial(_fault_body, fault=fault),
        )
    )
    return fn(x, r, w)


def test_tpu_fault_control():
    _require_tpu()
    caught = {}
    for cell, spec in CELLS.items():
        kw = dict(spec)
        rows = kw.pop("rows")
        x, r, w = _inputs(rows, seed=rows + 99, **kw)
        ref = _incumbent(x, r, w)
        for fault in FAULTS:
            mm = _mismatch(jax.block_until_ready(_run_fault(fault, x, r, w)), ref)
            caught[(fault, cell)] = (any(v > 0 for v in mm.values()), mm)
    print("FAULT-CONTROL fault x cell -> caught (q/scale/res mismatches)")
    for fault, must in FAULTS.items():
        row = [
            f"{c}:{'Y' if caught[(fault, c)][0] else 'n'}"
            f"({caught[(fault, c)][1]['q']}/{caught[(fault, c)][1]['scale']}"
            f"/{caught[(fault, c)][1]['res']})"
            for c in CELLS
        ]
        print(f"FAULT {fault:17s} must={','.join(must)} | " + " ".join(row))
    blind = [
        (f, c) for f, cells in FAULTS.items() for c in cells if not caught[(f, c)][0]
    ]
    assert not blind, f"fault control blind on {blind}"
