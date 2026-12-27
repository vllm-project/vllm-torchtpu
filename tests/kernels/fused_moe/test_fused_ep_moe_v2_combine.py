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
"""The arrival combine kernel (`kernel._build_combine_kernel`) in interpret mode.

Checked against a float64 sum to bf16 output precision: a row started into
the wrong place, a step whose rows were not all waited for, or a
zero-coefficient slot whose unwritten (NaN) row leaks all miss by far more
than rounding. (XLA on the host fuses the reference's multiply-adds, so the
kernel's bf16 bits are not comparable to an XLA sum bit for bit here.) Four
steps are one rotation holding both the steps that start rows and the last
`COMBINE_LEAD`, which start none; eight add a whole rotation before them.

This gates the schedule of starts and waits without a chip; it does not gate
Mosaic lowering, which `test_fused_ep_moe_v2.py` exercises on a TPU.
"""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from vllm_torchtpu.kernels.fused_moe.v2 import host, kernel  # noqa: E402

TOPK = 4
LANE_BLOCKS = 2


def _case(t_local, zero_fraction, seed):
    rng = np.random.default_rng(seed)
    zero = rng.random((t_local, TOPK)) < zero_fraction
    live = ~zero
    nnz = int(live.sum())
    recv = t_local * TOPK + 64
    arrivals = rng.standard_normal((recv, LANE_BLOCKS, 128)).astype(np.float32)
    arrivals[nnz:] = np.nan  # rows nobody wrote
    pos = np.empty((t_local, TOPK), np.int32)
    pos[live] = rng.permutation(nnz)
    pos[zero] = rng.integers(nnz, recv, int(zero.sum()))
    coef = (rng.random((t_local, TOPK)) * 0.5 + 0.05).astype(np.float32)
    coef[zero] = 0.0
    return (
        jnp.asarray(arrivals).astype(jnp.bfloat16),
        jnp.asarray(coef),
        jnp.asarray(pos),
    )


def _reference(arrivals, coef, pos):
    rows = np.asarray(arrivals.astype(jnp.float32), np.float64)[np.asarray(pos)]
    c = np.asarray(coef, np.float64)[:, :, None, None]
    out = np.where(c != 0, rows * c, 0.0).sum(axis=1)
    return out.reshape(pos.shape[0], LANE_BLOCKS * 128)


@pytest.mark.parametrize("t_local", [256, 512])
@pytest.mark.parametrize("zero_fraction", [0.0, 0.25])
def test_combine_kernel_matches_float64_sum(monkeypatch, t_local, zero_fraction):
    steps = t_local // kernel.combine_step_tokens(t_local)
    assert steps in (4, 8)
    monkeypatch.setattr(
        kernel.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    monkeypatch.setattr(host, "vmem_limit", lambda info=None: 64 << 20)
    arrivals, coef, pos = _case(
        t_local, zero_fraction, seed=t_local + int(100 * zero_fraction)
    )
    combine = kernel._build_combine_kernel(
        t_local=t_local,
        topk=TOPK,
        hidden=LANE_BLOCKS * 128,
        lane_blocks=LANE_BLOCKS,
        wire_dtype=jnp.bfloat16,
        out_dtype=jnp.bfloat16,
    )
    got = np.asarray(jax.jit(combine)(arrivals, coef, pos).astype(jnp.float32))
    want = _reference(arrivals, coef, pos)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=2**-7, atol=2**-7)
