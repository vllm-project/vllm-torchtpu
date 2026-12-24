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
"""The DP2 draft's row-paired reduction wires carry the BF16 partials of
dspark.pack's lane wires: a round trip returns the BF16 values and eight
partials sum to the same FP32 bits (Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark, dspark_dp2

pytestmark = pytest.mark.cpu_test

CHUNK = dspark.CHUNK


@pytest.mark.parametrize("rows", [8, 16, 48, 64, 96, 128])
def test_row_pair_wires_sum_the_lane_wires_bits(rows):
    pack_pairs, unpack_pairs = dspark_dp2._pack_row_pairs, dspark_dp2._unpack_row_pairs

    def kernel(partials_ref, pairs_ref, lanes_ref, round_ref, pair_wire, lane_wire):
        for k in range(8):
            pair_wire[k] = pack_pairs(partials_ref[k].astype(jnp.bfloat16))
            lane_wire[k] = dspark.pack(partials_ref[k].astype(jnp.bfloat16))
        round_ref[...] = unpack_pairs(pair_wire[0])
        pairs_ref[...] = sum(unpack_pairs(pair_wire[k]) for k in range(8))
        lanes_ref[...] = sum(dspark.unpack(lane_wire[k], rows, CHUNK) for k in range(8))

    key = jax.random.PRNGKey(rows)
    partials = jax.random.normal(key, (8, rows, CHUNK), jnp.float32) * 100
    pairs, lanes, round_trip = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((rows, CHUNK), jnp.float32),) * 3,
        scratch_shapes=(
            pltpu.VMEM((8, rows // 2, CHUNK), jnp.float32),
            pltpu.VMEM((8, rows * CHUNK // 256, 128), jnp.float32),
        ),
        interpret=pltpu.InterpretParams(),
    )(partials)
    expected = partials[0].astype(jnp.bfloat16).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(round_trip), np.asarray(expected))
    np.testing.assert_array_equal(np.asarray(pairs), np.asarray(lanes))


@pytest.mark.parametrize("rows", [48, 64, 96, 128])
def test_row_pair_wire_halves_are_slices_of_the_whole_wire(rows):
    """The split reductions (draft_split_reduction_shapes) pack and unpack each
    row part (dspark_dp2._reduction_parts: halves, 32 + 16 rows at 48) on its own."""
    half = rows // 2
    pack_pairs, unpack_pairs = dspark_dp2._pack_row_pairs, dspark_dp2._unpack_row_pairs

    def kernel(partial_ref, whole_ref, halves_ref, unpacked_ref):
        whole_ref[...] = pack_pairs(partial_ref[...].astype(jnp.bfloat16))
        for first, count in dspark_dp2._reduction_parts(rows):
            words = pl.ds(first // 2, count // 2)
            part = partial_ref[pl.ds(first, count)].astype(jnp.bfloat16)
            halves_ref[words] = pack_pairs(part)
            unpacked_ref[pl.ds(first, count)] = unpack_pairs(whole_ref[words])

    partial = jax.random.normal(jax.random.PRNGKey(rows), (rows, CHUNK)) * 100
    wire = jax.ShapeDtypeStruct((half, CHUNK), jnp.float32)
    whole, halves, unpacked = pl.pallas_call(
        kernel,
        out_shape=(wire, wire, jax.ShapeDtypeStruct((rows, CHUNK), jnp.float32)),
        interpret=pltpu.InterpretParams(),
    )(partial)
    whole_bits = np.asarray(whole).view(np.uint32)
    np.testing.assert_array_equal(np.asarray(halves).view(np.uint32), whole_bits)
    expected = partial.astype(jnp.bfloat16).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(unpacked), np.asarray(expected))


@pytest.mark.parametrize("rows", [64, 96, 128])
def test_argmax_field_rows_round_trip_the_packet_lanes(rows):
    fields = dspark_dp2.ARGMAX_FIELDS

    def kernel(packets_ref, rows_ref, back_ref):
        field_rows = dspark_dp2._lanes_to_rows(packets_ref[...], fields)
        rows_ref[...] = field_rows
        back_ref[...] = dspark_dp2._rows_to_lanes(field_rows, rows)

    packets = jax.random.randint(
        jax.random.PRNGKey(rows), (rows, 128), -(2**31), 2**31 - 1, jnp.int32
    )
    field_rows, back = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((fields, 128), jnp.int32),
            jax.ShapeDtypeStruct((rows, 128), jnp.int32),
        ),
        interpret=pltpu.InterpretParams(),
    )(packets)
    packets, field_rows = np.asarray(packets), np.asarray(field_rows)
    back = np.asarray(back)
    np.testing.assert_array_equal(field_rows[:, :rows], packets[:, :fields].T)
    np.testing.assert_array_equal(back[:, :fields], packets[:, :fields])
