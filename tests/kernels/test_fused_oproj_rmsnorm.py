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
"""``oproj_add_rms_norm_quant_moe_shared`` vs the two kernels it fuses
(``prequantized_matmul_pallas`` then ``fused_add_rms_norm_quant_moe_shared``),
bit for bit on every output."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fused_add_rmsnorm as norm
from vllm_torchtpu.kernels.fused_oproj_rmsnorm import (
    can_use_oproj_add_rms_norm_quant_moe_shared,
    oproj_add_rms_norm_quant_moe_shared,
)
from vllm_torchtpu.kernels.quantized_matmul.fp8_prequant import (
    prequantized_matmul_pallas,
)

F8 = jnp.float8_e4m3fn
EPS = 1e-5


def _inputs(t, k=16384, n=6144, seed=0):
    """o_proj's fp8 activation with per-row scales spread over e^-9..e^-5,
    its fp8 weight and scale, a residual with per-row magnitudes spread over
    e^-2..e^2 and one all-zero row, and the norm weight."""
    ks = jax.random.split(jax.random.key(seed), 7)
    x_q = jnp.clip(jax.random.normal(ks[0], (t, k)) * 90, -448, 448).astype(F8)
    x_s = jnp.exp(jax.random.uniform(ks[1], (t, 1), minval=-9, maxval=-5))
    w_q = jnp.clip(jax.random.normal(ks[2], (k, n)) * 64, -440, 440).astype(F8)
    w_s = jax.random.uniform(ks[3], (n,), minval=1e-4, maxval=1e-3)
    rows = jnp.exp(jax.random.uniform(ks[4], (t, 1), minval=-2, maxval=2))
    res = (jax.random.normal(ks[5], (t, n)) * rows).at[3].set(0)
    weight = 1 + 0.2 * jax.random.normal(ks[6], (n,))
    return x_q, x_s, w_q, w_s, res.astype(jnp.bfloat16), weight.astype(jnp.bfloat16)


def _two_kernels(x_q, x_s, w_q, w_s, res, weight, interpret=False):
    h = prequantized_matmul_pallas(
        x_q, x_s, w_q, w_s, jnp.bfloat16, interpret=interpret
    )
    return norm.fused_add_rms_norm_quant_moe_shared(
        h, res, weight, eps=EPS, slice_rows=norm.SLICE_ROWS, interpret=interpret
    )


def _differing(got, want) -> list[str]:
    names = ("y", "x_q_moe", "x_scale_moe", "y_q", "y_scale", "new_residual")
    bad = []
    for name, a, b in zip(names, got, want, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype, name
        a8 = np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint8))
        b8 = np.asarray(jax.lax.bitcast_convert_type(b, jnp.uint8))
        if not np.array_equal(a8, b8):
            bad.append(name)
    return bad


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 2560, 3072, 3584, 4096])
def test_matches_the_two_kernels_bit_for_bit(tokens):
    args = _inputs(tokens)
    got = oproj_add_rms_norm_quant_moe_shared(*args, eps=EPS)
    assert _differing(got, _two_kernels(*args)) == []


@pytest.mark.tpu_test
def test_bit_for_bit_check_catches_a_one_ulp_residual():
    """Positive control: one residual element one ulp up shows. (One ulp of
    an activation scale need not: the o_proj output is rounded to bf16.)"""
    *head, res, weight = _inputs(1024)
    bumped = res.at[7, 5].set(jnp.nextafter(res[7, 5], jnp.inf))
    got = oproj_add_rms_norm_quant_moe_shared(*head, bumped, weight, eps=EPS)
    assert _differing(got, _two_kernels(*head, res, weight))


@pytest.mark.tpu_test
def test_bit_for_bit_check_catches_one_flipped_weight():
    """Positive control on the matmul half: one fp8 weight's sign flipped."""
    x_q, x_s, w_q, *rest = _inputs(1024)
    flipped = w_q.at[5, 9].set(-w_q[5, 9])
    got = oproj_add_rms_norm_quant_moe_shared(x_q, x_s, flipped, *rest, eps=EPS)
    assert _differing(got, _two_kernels(x_q, x_s, w_q, *rest))


@pytest.mark.parametrize(
    ("t", "k", "n"),
    [
        (768, 256, 2560),  # three 256-row blocks: slices run in later steps
        (256, 256, 2560),  # one row block: every slice after the last step
        (768, 256, 6144),  # 256-row blocks of 512-column steps: 32-row groups
    ],
)
def test_on_host(monkeypatch, t, k, n):
    """Interpret mode on the host, sized for tpu7x."""
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    args = _inputs(t, k, n, seed=1)
    got = oproj_add_rms_norm_quant_moe_shared(*args, eps=EPS, interpret=True)
    assert _differing(got, _two_kernels(*args, interpret=True)) == []


@pytest.mark.parametrize(
    ("shape", "ok"),
    [
        ((512, 16384, 6144), True),
        ((4096, 16384, 6144), True),
        ((4096, 16384, 6000), False),  # not whole norm column groups
        ((4096, 16300, 6144), False),  # K not lane-aligned
        ((4100, 16384, 6144), False),  # rows not whole row blocks
        ((512, 16384, 1024), False),  # too few column steps for the slices
    ],
)
def test_gate(shape, ok):
    assert can_use_oproj_add_rms_norm_quant_moe_shared(*shape) is ok
