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
"""The B48x4 MoE entry's latent shard projected in two DP-group row groups
(decode_megakernel._MoeEntryRows.project_group, MOE_ENTRY_BY_GROUPS_SHAPES): the
first group's dot runs while the other group's rows are still unset (NaN), each
group's first-stage pieces read only its own rows, and the shard ends equal to the
whole batch's dot (Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test

# The B48x4 MoE input's 2 x 4 blocks of 24 rows ((pair, group) at
# (2 pair + group) * 24).
ROWS, HIDDEN = 24, 256


@pytest.mark.parametrize("first_group", [0, 1])
def test_group_dots_and_pieces_give_the_whole_batch_shard(first_group):
    hidden = jax.random.normal(
        jax.random.key(0), (8 * ROWS, HIDDEN), jnp.float32
    ).astype(jnp.bfloat16)
    weight = jax.random.normal(jax.random.key(1), (HIDDEN, 128), jnp.float32).astype(
        jnp.bfloat16
    )
    expected = np.asarray(dm._dot(hidden, weight).astype(jnp.bfloat16))

    def starts(group):
        return [(2 * pair + group) * ROWS for pair in range(4)]

    def kernel(hidden_in, weight_ref, latent, sent, rows_ref):
        rows_ref[...] = jnp.full(rows_ref.shape, jnp.nan, rows_ref.dtype)
        sent[...] = jnp.full(sent.shape, jnp.nan, sent.dtype)

        call = [0]

        def start_stage_one(
            pieces,
        ):  # each call's pieces into its own copy of the shard
            for first, count in pieces:
                sent[call[0], pl.ds(first, count)] = latent[pl.ds(first, count)]

        entry = dm._MoeEntryRows(
            rows_ref, latent, weight_ref, None, start_stage_one=start_stage_one
        )
        for n, group in enumerate((first_group, 1 - first_group)):
            call[0] = n
            for start in starts(group):  # this group's rows land
                rows_ref[pl.ds(start, ROWS)] = hidden_in[pl.ds(start, ROWS)]
            entry.project_group(
                [jnp.int32(start) for start in starts(group)], ROWS, last=n == 1
            )
        assert entry.stage_one_started

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((8 * ROWS, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((2, 8 * ROWS, 128), jnp.bfloat16),
        ),
        in_specs=[vmem, vmem],
        out_specs=(vmem, vmem),
        scratch_shapes=[pltpu.VMEM((8 * ROWS, HIDDEN), jnp.bfloat16)],
        interpret=True,
    )
    mesh = Mesh(np.array(jax.devices()[:1]), ("tp",))
    latent, sent = jax.shard_map(
        call, mesh=mesh, in_specs=(P(), P()), out_specs=(P(), P()), check_vma=False
    )(hidden, weight)
    np.testing.assert_array_equal(np.asarray(latent), expected)
    sent = np.asarray(sent).astype(np.float32)
    for n, group in enumerate((first_group, 1 - first_group)):
        own = np.zeros(8 * ROWS, bool)
        for start in starts(group):
            own[start : start + ROWS] = True
        np.testing.assert_array_equal(sent[n][own], expected[own].astype(np.float32))
        assert np.isnan(sent[n][~own]).all(), f"call {n} sent the other group's rows"
