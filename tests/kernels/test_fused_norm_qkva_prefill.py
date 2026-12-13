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
"""TPU_PREFILL_NORM_QKVA: the fused input norm + fused_qkv_a_proj prefill
kernel vs today's pair (``fused_add_rms_norm_quant`` then XLA's
``xla_prequantized_matmul``), bit for bit: residual, ``y`` and the projection.
The TPU reference is compiled with excess precision off, as the served
program is."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import fused_add_rmsnorm as K
from vllm_torchtpu.kernels import fused_norm_qkva_prefill as NQ
from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul

EPS = 1e-5
HIDDEN = 6144
N_OUT = 2624
FP8 = jnp.float8_e4m3fn


def _inputs(rows, seed=0):
    ks = jax.random.split(jax.random.PRNGKey(seed), 5)
    x = (jax.random.normal(ks[0], (rows, HIDDEN), jnp.float32) * 0.7).astype(
        jnp.bfloat16
    )
    r = (jax.random.normal(ks[1], (rows, HIDDEN), jnp.float32) * 4.0).astype(
        jnp.bfloat16
    )
    x = x.at[3].set(-r[3])  # s = 0 exactly: y = 0, scale 1
    w = (1 + 0.2 * jax.random.normal(ks[2], (HIDDEN,), jnp.float32)).astype(
        jnp.bfloat16
    )
    w_q = jnp.clip(
        jax.random.normal(ks[3], (HIDDEN, N_OUT), jnp.float32) * 64, -440, 440
    ).astype(FP8)
    w_s = jax.random.uniform(ks[4], (N_OUT,), jnp.float32, 1e-4, 1e-3)
    return x, r, w, w_q, w_s


def _incumbent(x, r, w, w_q, w_s, emit_y, interpret=False):
    y, x_q, scale, res = K.fused_add_rms_norm_quant(
        x, r, w, eps=EPS, emit_y=emit_y, slice_rows=K.SLICE_ROWS, interpret=interpret
    )
    return y, xla_prequantized_matmul(x_q, scale, w_q, w_s, jnp.bfloat16), res


KV_COLS = 576  # GLM-5.2's kv latent + rope key, after the 2048 q columns


def _mismatch(got, want):
    """Differing elements per output; the kernel's separate kv columns (if
    any) are held to the reference projection's last columns."""
    out = {}
    if got[3] is not None:
        got, want = (*got[:3], got[3]), (*want, want[1][:, -got[3].shape[1] :])
    for name, a, b in zip(("y", "qkv", "residual", "kv"), got, want):
        if a is None or b is None:
            assert a is None and b is None, name
            continue
        a, b = np.asarray(a), np.asarray(b)
        it = {1: np.uint8, 2: np.uint16, 4: np.uint32}[a.dtype.itemsize]
        out[name] = int((a.view(it) != b.view(it)).sum())
    return out


@pytest.mark.parametrize("kv_cols", [0, KV_COLS])
@pytest.mark.parametrize("emit_y", [True, False])
@pytest.mark.parametrize("rows", [256, 768])
def test_on_host_vs_unfused(monkeypatch, rows, emit_y, kv_cols):
    """Interpret mode: the norm outputs bit for bit; the projection within the
    host dot's rounding (the host's f32 dot is not the MXU's)."""
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    args = _inputs(rows, seed=rows)
    got = NQ.fused_norm_qkva_prefill(
        *args, eps=EPS, emit_y=emit_y, kv_cols=kv_cols, interpret=True
    )
    want = _incumbent(*args, emit_y=emit_y, interpret=True)
    mm = _mismatch(got, want)
    assert mm.get("y", 0) == 0 and mm["residual"] == 0, mm
    np.testing.assert_allclose(
        np.asarray(got[1], np.float32), np.asarray(want[1], np.float32), rtol=1e-2
    )
    if kv_cols:
        np.testing.assert_array_equal(
            np.asarray(got[3], np.float32), np.asarray(got[1][:, -kv_cols:], np.float32)
        )


@pytest.mark.parametrize("kv_cols", [0, KV_COLS])
@pytest.mark.parametrize("emit_y", [True, False])
@pytest.mark.parametrize("rows", [512, 1024, 2048, 2560, 3072, 3584, 4096])
def test_tpu_bitexact_vs_unfused(rows, emit_y, kv_cols):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("compiled Mosaic kernel needs a TPU")
    args = _inputs(rows, seed=rows + 1)
    ref = (
        jax.jit(lambda *a: _incumbent(*a, emit_y=emit_y))
        .lower(*args)
        .compile(compiler_options={"xla_allow_excess_precision": False})(*args)
    )
    got = NQ.fused_norm_qkva_prefill(*args, eps=EPS, emit_y=emit_y, kv_cols=kv_cols)
    mm = _mismatch(got, ref)
    assert all(v == 0 for v in mm.values()), mm
    # Positive control: one norm weight element one bf16 ulp up must show.
    w2 = args[2].at[5].set(jnp.nextafter(args[2][5], jnp.array(jnp.inf, jnp.bfloat16)))
    bad = NQ.fused_norm_qkva_prefill(
        *args[:2], w2, *args[3:], eps=EPS, emit_y=emit_y, kv_cols=kv_cols
    )
    mm = _mismatch(bad, ref)
    assert mm["qkv"] > 0 and mm.get("kv", 1) > 0
