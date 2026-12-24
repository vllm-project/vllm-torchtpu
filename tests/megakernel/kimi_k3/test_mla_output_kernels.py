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
