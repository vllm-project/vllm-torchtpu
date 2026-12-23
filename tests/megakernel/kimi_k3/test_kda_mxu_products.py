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
"""`kda_mxu.Mxu.products`' latch packing (CPU, Pallas TPU interpret mode, the
MXU ops emulated: a latch holds its pushed weights, each product adds to its
accumulator, a pop reads and clears it): pairs sharing a latch, a lone small
product folded into its own latch's halves, and one left in a half-empty latch
each return ``x @ bf16(y)``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import kda_mxu

pytestmark = pytest.mark.cpu_test


def _emulate_mxu(monkeypatch):
    staged, latched = {}, {}
    run_scoped = pl.run_scoped

    class Accumulator:
        def __init__(self, ref, mxu):
            self.ref, self.mxu = ref, mxu

    def scoped(body, *types):
        mxus = [t[0] if isinstance(t, tuple) else None for t in types]
        shapes = [pltpu.VMEM(t[1], t[2]) if isinstance(t, tuple) else t for t in types]

        def zeroed(*refs):
            for ref, mxu in zip(refs, mxus, strict=True):
                if mxu is not None:
                    ref[...] = jnp.zeros(ref.shape, ref.dtype)
            return body(
                *(
                    r if m is None else Accumulator(r, m)
                    for r, m in zip(refs, mxus, strict=True)
                )
            )

        return run_scoped(zeroed, *shapes)

    def push(rhs, staging, mxu):
        staged[mxu, staging] = rhs

    def product(acc, lhs, load_staged_rhs):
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


@pytest.mark.parametrize(
    "shapes",
    [
        [(32, 128, 128)] * 3,  # a shared latch, then a lone product folded
        [
            (32, 128, 128),
            (32, 64, 96),
            (32, 128, 128),
        ],  # no neighbour of its shape: each folded
        [(24, 128, 128)],  # halves of partial sublane tiles: a half-empty latch
    ],
)
def test_products_match_bf16_right_operand(shapes, monkeypatch):
    _emulate_mxu(monkeypatch)
    rng = np.random.default_rng(len(shapes))
    operands = [
        (
            jnp.asarray(rng.standard_normal((m, k)), jnp.float32),
            jnp.asarray(rng.standard_normal((k, n)), jnp.float32),
        )
        for m, k, n in shapes
    ]

    def kernel(*refs):
        ins, outs = refs[: 2 * len(shapes)], refs[2 * len(shapes) :]
        pairs = [(ins[2 * i][...], ins[2 * i + 1][...]) for i in range(len(shapes))]
        for out, value in zip(outs, kda_mxu.Mxu().products(pairs), strict=True):
            out[...] = value

    with pltpu.force_tpu_interpret_mode():
        results = pl.pallas_call(
            kernel,
            out_shape=[jax.ShapeDtypeStruct((m, n), jnp.float32) for m, _, n in shapes],
        )(*[a for pair in operands for a in pair])
    for (x, y), result in zip(operands, results, strict=True):
        expected = jnp.dot(
            x,
            y.astype(jnp.bfloat16).astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        np.testing.assert_allclose(
            np.asarray(result), np.asarray(expected), rtol=1e-5, atol=1e-5
        )
