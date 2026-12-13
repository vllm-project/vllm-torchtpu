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
"""`rope_q_block` (the in-kernel MLA q rope) vs the XLA bf16 expression it
replaces, bit for bit.

``interpret=True`` runs the kernel body as plain XLA ops, so the lane
bookkeeping is gated without a TPU. It does not gate Mosaic lowering. Both
sides run on the CPU backend: on a TPU host the default device is the TPU,
where XLA's excess-precision simplification may drop the bf16 round trips the
comparison is about (measured: ~15 % of elements differ by an ulp or two).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.mla.sparse.kernel import rope_q_block


def _case(rows, seed=0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.normal(size=(rows, 128)) * 3, jnp.bfloat16)
    # One token's angles for every row (`rope_q_block` takes one table row
    # pair per block of heads).
    ang = np.broadcast_to(rng.uniform(0, 2 * np.pi, size=(1, 32)), (rows, 32))
    # The cos / sin cache is in q's dtype; the table widens it exactly.
    cos = jnp.asarray(np.cos(ang), jnp.bfloat16)
    sin = jnp.asarray(np.sin(ang), jnp.bfloat16)
    # `mla_q_rope_table`'s rows: C = [cos] * 4, S = [-sin, sin] * 2.
    c = jnp.concatenate([cos] * 4, -1).astype(jnp.float32)
    s = jnp.concatenate([-sin, sin, -sin, sin], -1).astype(jnp.float32)
    return x, c, s, cos, sin


def _kernel(x, c, s, fault=None):
    def body(x_ref, c_ref, s_ref, o_ref):
        tab = jnp.concatenate([c_ref[0:1, :], s_ref[0:1, :]], 0)
        o_ref[...] = rope_q_block(x_ref[...], tab, fault)

    return pl.pallas_call(
        body, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), interpret=True
    )(x, c, s)


def _reference(x, cos, sin):
    """pad(concat(o1, o2)) as XLA on TPU evaluates it in bf16: each product
    rounded to bf16, then the add (spelled out, so the host rounds the same)."""

    def prod(a, b):
        return (a.astype(jnp.float32) * b.astype(jnp.float32)).astype(jnp.bfloat16)

    def add(a, b):
        return (a.astype(jnp.float32) + b.astype(jnp.float32)).astype(jnp.bfloat16)

    x1, x2 = x[:, 64:96], x[:, 96:128]
    o1 = add(prod(x1, cos), prod(x2, -sin))
    o2 = add(prod(x2, cos), prod(x1, sin))
    return jnp.pad(jnp.concatenate([o1, o2], -1), ((0, 0), (0, 64)))


def _bits(a):
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))


@pytest.fixture(autouse=True)
def _on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.mark.parametrize("rows", [8, 64, 1024])
def test_rope_q_block_matches_xla_expression(rows):
    x, c, s, cos, sin = _case(rows)
    np.testing.assert_array_equal(
        _bits(_kernel(x, c, s)), _bits(_reference(x, cos, sin))
    )


@pytest.mark.parametrize("fault", ["skip_q_rope", "rope_swap", "rope_f32"])
def test_rope_q_block_faults_are_caught(fault):
    x, c, s, cos, sin = _case(64, seed=1)
    assert (_bits(_kernel(x, c, s, fault)) != _bits(_reference(x, cos, sin))).any()
