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
"""The DP2 verifies' LM head in the stack (``LM_HEAD_IN_STACK_SHAPES``): each column
block is zero plus every LM_HEAD_CONTRACTION_PIECE-row piece's dot, added in
contraction order, as the XLA dot sums them. This pins the kernel's piece order; that
it is the TPU XLA dot's rests on the dot's LLO (one MXU accumulation per piece)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test

ROWS, HIDDEN = 16, 7168


def _column_block(hidden, weight):
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

    def kernel(hidden_ref, weight_ref, out_ref):
        dm._add_lm_head_columns(
            hidden_ref, weight_ref, out_ref, jnp.float32(1), jnp.float32(0)
        )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((hidden.shape[0], weight.shape[1]), jnp.float32),
        in_specs=[vmem, vmem],
        out_specs=vmem,
        interpret=pltpu.InterpretParams(),
    )(hidden, weight)


def test_pieces_add_in_the_xla_order():
    rng = np.random.default_rng(0)
    hidden = jnp.asarray(rng.standard_normal((ROWS, HIDDEN)), jnp.bfloat16)
    weight = jnp.asarray(
        rng.standard_normal((HIDDEN, dm.LM_HEAD_COLUMNS)), jnp.bfloat16
    )
    want = jnp.zeros((ROWS, dm.LM_HEAD_COLUMNS), jnp.float32)
    for start in range(0, HIDDEN, dm.LM_HEAD_CONTRACTION_PIECE):
        stop = min(start + dm.LM_HEAD_CONTRACTION_PIECE, HIDDEN)
        want = want + jnp.dot(
            hidden[:, start:stop],
            weight[start:stop],
            preferred_element_type=jnp.float32,
        )
    got = _column_block(hidden, weight)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(want).view(np.uint32)
    )
