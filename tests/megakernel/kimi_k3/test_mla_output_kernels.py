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
"""The stage MLA layer's explicit-MXU output kernels (CPU, Pallas TPU interpret
mode, the MXU ops emulated: a latch holds its pushed weights, each product adds
to its accumulator, a pop reads and clears it) compute what their jnp forms do
on operands whose every sum is exact, so any K order gives the same bits. The
K order itself is checked on device against XLA's fusions."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import mla_sparse_prefill as sp

pytestmark = pytest.mark.cpu_test


class _Accumulator:
    def __init__(self, ref, mxu):
        self.ref, self.mxu = ref, mxu


@pytest.fixture
def emulated_mxu(monkeypatch):
    staged, latched = {}, {}
    run_scoped = pl.run_scoped

    def scoped(body, *types):
        if not types or not isinstance(types[0], tuple):
            return run_scoped(body, *types)
        mxus = [t[0] for t in types]
        return run_scoped(
            lambda *refs: body(*map(_Accumulator, refs, mxus)),
            *[pltpu.VMEM(shape, dtype) for _, shape, dtype in types],
        )

    def push(rhs, staging, mxu, *, transpose=False):
        staged[mxu, staging] = rhs.T if transpose else rhs

    def product(acc, lhs, load_staged_rhs=None):
        if load_staged_rhs is not None:
            latched[acc.mxu] = staged.pop((acc.mxu, load_staged_rhs))
        acc.ref[...] += jnp.dot(
            lhs.astype(jnp.float32),
            latched[acc.mxu].astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )

    def pop(acc):
        value = acc.ref[...]
        acc.ref[...] = jnp.zeros_like(value)
        return value

    monkeypatch.setattr(pl, "run_scoped", scoped)
    monkeypatch.setattr(
        pltpu, "ACC", lambda mxu: lambda shape, dtype: (mxu, shape, dtype)
    )
    monkeypatch.setattr(pltpu, "matmul_push_rhs", push)
    monkeypatch.setattr(pltpu, "matmul_acc_lhs", product)
    monkeypatch.setattr(pltpu, "matmul_pop", pop)


def test_value_up_kernel_matches_the_einsum(emulated_mxu):
    rng = np.random.default_rng(2)
    rows, heads = 2 * sp.UV_ROWS, 6
    # 17 significant bits (all three BF16 parts carry some), ~16 weights a column:
    # every sum exact.
    out = (rng.integers(-(2**17), 2**17, (rows, heads, 512)) / 256).astype(np.float32)
    sparse = rng.random((512, heads * 256)) < 1 / 32
    up = (rng.integers(-1, 2, sparse.shape) * sparse).astype(ml_dtypes.bfloat16)
    w_uv = up.astype(np.float32).reshape(512, heads, 256)[:, :, 128:]
    want = np.einsum("rhd,dhv->rhv", out, w_uv).astype(ml_dtypes.bfloat16)
    with pltpu.force_tpu_interpret_mode():
        got = sp.value_up_kernel(jnp.asarray(out), jnp.asarray(up).T)
    got = np.asarray(got).T.reshape(rows, heads, 128)
    np.testing.assert_array_equal(got.astype(np.float32), want.astype(np.float32))


def test_gated_output_kernel_matches_the_output_side(emulated_mxu):
    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_stage as ps

    rng = np.random.default_rng(3)
    rows, width = 1024, 2 * ps.MLA_OUTPUT_COLUMNS
    hidden = ps.MLA_GATE_WINDOW + 768  # a whole gate window and the remainder after it
    depth = ps.MLA_GATE_COLUMNS * 2 * ps.MLA_OUTPUT_WINDOW
    # Gate products of 0 or <= -256 (sigmoids exactly 1/2 or 0): a 0/1 row column
    # and a 0/-256 weight row in every gate window, the rest zero, so a window the
    # sum skips turns a closed gate open.
    x = np.zeros((rows, hidden), np.float32)
    w_gate = np.zeros((2, hidden, depth), np.float32)
    for start in np.cumsum([0] + ps._gate_windows(hidden)[:-1]):
        column = start + rng.integers(0, 256)
        x[:, column] = rng.random(rows) < 0.5
        w_gate[1, column] = np.where(rng.random(depth) < 0.5, -256.0, 0.0)
    x, w_gate = x.astype(ml_dtypes.bfloat16), w_gate.astype(ml_dtypes.bfloat16)
    attended = rng.integers(-3, 4, (rows, depth)).astype(ml_dtypes.bfloat16)
    w_o = rng.integers(-2, 3, (2, depth, width)).astype(ml_dtypes.bfloat16)
    prefix = rng.integers(-5, 6, (rows, width)).astype(ml_dtypes.bfloat16)
    mine = np.arange(rows) < rows - 100
    gate = jnp.asarray(x.astype(np.float32) @ w_gate[1].astype(np.float32))
    gate = gate.astype(jnp.bfloat16)
    sigmoid = jax.nn.sigmoid(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    assert 0 < np.mean(np.asarray(sigmoid, np.float32) == 0) < 1
    gated = np.asarray((jnp.asarray(attended) * sigmoid).astype(jnp.float32))
    projected = gated @ w_o[1].astype(np.float32)
    want = (prefix.astype(np.float32) + np.where(mine[:, None], projected, 0)).astype(
        ml_dtypes.bfloat16
    )
    with pltpu.force_tpu_interpret_mode():
        got = ps._mla_gated_output(
            jnp.asarray(x),
            jnp.asarray(w_gate),
            jnp.asarray(attended.T),
            jnp.asarray(w_o),
            jnp.asarray([1], jnp.int32),
            jnp.asarray(prefix),
            jnp.asarray(mine),
        )
    np.testing.assert_array_equal(
        np.asarray(got).astype(np.float32), want.astype(np.float32)
    )
