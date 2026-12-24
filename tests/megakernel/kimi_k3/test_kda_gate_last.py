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
"""The KDA input projection's gate-last stream order (KDA_GATE_LAST_SHAPES)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as dm

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("shards", [1, 2])
def test_gate_last_order_puts_each_shard_gate_last(shards):
    """Each held shard's 13 chunks keep their order except the output gate's
    (9..11), which go last; a traced position maps as a static one does."""
    per_shard = 13
    order = dm._gate_last_order(per_shard, 128)
    assert list(dm._kda_gate_chunks(128)) == [9, 10, 11]
    expected = [
        s * per_shard + c for s in range(shards) for c in (*range(9), 12, 9, 10, 11)
    ]
    assert [order(p) for p in range(shards * per_shard)] == expected
    assert [int(order(jnp.int32(p))) for p in range(shards * per_shard)] == expected


def test_gate_chunks_need_whole_gate_columns():
    with pytest.raises(ValueError):
        dm._kda_gate_chunks(256)


class _FakeColumnStream:
    """The parts of ChunkedWeightStream that _shard_dot uses: 128-column
    chunks of ``source`` by position, through ``order``."""

    def __init__(self, source, shards, order):
        self.source, self.shards, self.order = source, shards, order
        self.chunks = source.shape[1] // 128
        self.depth, self.sizes = 18, (128,) * self.chunks
        self.waited, self.released = [], []

    def view(self, position):
        chunk = self.order(position)
        return self.source[:, chunk * 128 : (chunk + 1) * 128]

    def wait(self, position):
        self.waited.append(position)

    def release(self, position, guard):
        del guard
        self.released.append(position)

    def dot_position(self, x, position, guard):
        self.wait(position)
        result = dm._dot(x, self.view(position)[...])
        self.release(position, guard)
        return result


@pytest.mark.parametrize("shard,group", [(0, 5), (0, None), (1, None)])
def test_gate_last_shard_dot_splits_the_projection(shard, group):
    """An unstreamed held shard's gate-last projection (kda's gate_last): its
    leading positions give the queries, keys, values and the update rate's
    chunk, its last three the output gate, each column as the whole shard's
    projection in natural order gives it."""
    rows, per_shard = 8, 13
    key = np.random.default_rng(0)
    x = jnp.asarray(key.standard_normal((rows, 256)), jnp.bfloat16)
    source = jnp.asarray(key.standard_normal((256, 2 * per_shard * 128)), jnp.bfloat16)
    natural = dm._shard_dot(
        _FakeColumnStream(source, 2, lambda p: p), x, shard, True
    ).astype(jnp.bfloat16)
    stream = _FakeColumnStream(source, 2, dm._gate_last_order(per_shard, 128))
    leading = dm._shard_dot(stream, x, shard, True, group, range(10))
    gate = dm._shard_dot(stream, x, shard, True, positions=range(10, 13))
    leading, gate = leading.astype(jnp.bfloat16), gate.astype(jnp.bfloat16)
    positions = [shard * per_shard + p for p in range(13)]
    assert stream.waited == stream.released == positions
    np.testing.assert_array_equal(leading[:, :1152], natural[:, :1152])
    np.testing.assert_array_equal(leading[:, 1152:1280], natural[:, 1536:1664])
    np.testing.assert_array_equal(gate, natural[:, 1152:1536])


class _FakeRef:
    """An indexable list standing in for a VMEM scratch ref."""

    def __init__(self, count):
        self.items = [None] * count

    def __getitem__(self, index):
        return self.items[index]

    def __setitem__(self, index, value):
        self.items[index] = value


@pytest.mark.parametrize("ahead", [0, 5, 10])
def test_unstreamed_projection_ahead_matches_the_shard_dots(ahead):
    """The unstreamed held shards' projection ahead (kda_projection_ahead_shapes at
    B2x8/B4x4) gives both shards' output gates and the second shard's leading
    columns exactly as their gate-last _shard_dot calls do, waits for every chunk
    before its dot, and projects both output gates beside the second shard's
    recurrence."""
    rows, per_shard = 8, 13
    key = np.random.default_rng(1)
    x = jnp.asarray(key.standard_normal((rows, 256)), jnp.bfloat16)
    source = jnp.asarray(key.standard_normal((256, 2 * per_shard * 128)), jnp.bfloat16)
    order = dm._gate_last_order(per_shard, 128)
    reference = _FakeColumnStream(source, 2, order)
    gate = dm._shard_dot(reference, x, 0, True, positions=range(10, 13)).astype(
        jnp.bfloat16
    )
    leading = dm._shard_dot(reference, x, 1, True, positions=range(10)).astype(
        jnp.bfloat16
    )
    last_gate = dm._shard_dot(reference, x, 1, True, positions=range(10, 13)).astype(
        jnp.bfloat16
    )

    stream = _FakeColumnStream(source, 2, order)
    projection = dm._UnstreamedProjectionAhead(
        stream, x, _FakeRef(per_shard + 3), True, ahead
    )
    beside = projection.beside_recurrence(0)
    assert beside.count == ahead
    beside.wait()
    assert stream.waited == list(range(13, 13 + ahead)) and not stream.released
    beside.work()
    projection.project_rest()
    assert stream.waited == stream.released == list(range(13, 23))
    last = projection.beside_recurrence(1)
    assert last.count == 6
    last.wait()
    last.work()
    gates = [10, 11, 12, 23, 24, 25]
    assert stream.waited == stream.released == [*range(13, 23), *gates]
    np.testing.assert_array_equal(projection.output_gate_rows(0), gate)
    np.testing.assert_array_equal(projection.projected_rows(), leading)
    np.testing.assert_array_equal(projection.output_gate_rows(1), last_gate)

    normalized = jnp.asarray(key.standard_normal((rows, 384)), jnp.bfloat16)
    attended = {...: normalized}
    projection.gate_first_shard(attended)
    expected = normalized * jax.nn.sigmoid(gate.astype(jnp.float32)).astype(
        jnp.bfloat16
    )
    np.testing.assert_array_equal(attended[...], expected)


def unstreamed_held_shard_kda(
    projected, history, state, sequence_rows, beside=None, lane_queries=False
):
    """One unstreamed held shard's KDA (the DP2 B2x8/B4x4 verifies' form) on its
    projected rows; ``beside`` gives its recurrence ``count`` (empty) dots beside it,
    with lane-broadcast keys from four and ``lane_queries``."""
    from types import SimpleNamespace

    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    batch = projected.shape[0]
    rng = np.random.default_rng(5)
    gate = jnp.asarray(rng.normal(size=(batch, 128)), jnp.bfloat16)
    feature = jnp.asarray(rng.normal(size=(128, 384)) * 0.1, jnp.bfloat16)

    def body(
        phase_ref,
        projected_ref,
        gate_ref,
        feature_ref,
        history_ref,
        state_ref,
        next_history,
        next_state,
        output,
        history_vmem,
        state_vmem,
    ):
        no_copy = SimpleNamespace(wait=lambda: None)
        weights = SimpleNamespace(
            gate_projection=jnp.zeros((128, 128), jnp.bfloat16),
            input_projection=jnp.zeros((128, 1664), jnp.bfloat16),
            feature_gate_projection_vmem=feature_ref,
            exp_log_decay_rate=jnp.full((3, 1), 0.1, jnp.float32),
            time_step_bias=jnp.full((3, 128), -1.0, jnp.float32),
            convolution_filter=jnp.full((4, 3, 3, 128), 0.25, jnp.bfloat16),
            output_normalization=jnp.ones((128,), jnp.bfloat16),
            make_projection_copies=lambda: SimpleNamespace(
                gate=no_copy, feature_gate=no_copy
            ),
        )
        history_vmem[...] = history_ref[...]
        state_vmem[...] = state_ref[...]
        dm.kda(
            jnp.zeros((batch, 128), jnp.bfloat16),
            jnp.zeros((batch, 128), jnp.bfloat16),
            history_vmem,
            state_vmem,
            weights=weights,
            convolution_history_ref=history_vmem,
            recurrent_state_ref=state_vmem,
            communication_workspace=SimpleNamespace(reduction_phase=phase_ref),
            synchronize_devices=False,
            weights_are_prefetched=True,
            sequence_rows=sequence_rows,
            shard_index=0,
            first_call=False,
            attended_out=output,
            gate_features_vmem=gate_ref,
            projected_rows=projected_ref[...],
            chunk_by_head=sequence_rows < batch,
            **(
                {}
                if beside is None
                else dict(
                    beside_recurrence=SimpleNamespace(
                        wait=lambda: None, work=lambda: None, count=beside
                    ),
                    lane_key_dots=4,
                    lane_queries=lane_queries,
                )
            ),
        )
        next_history[...] = history_vmem[...]
        next_state[...] = state_vmem[...]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        body,
        in_specs=[smem, vmem, vmem, vmem, vmem, vmem],
        out_specs=(vmem, vmem, vmem),
        out_shape=(
            jax.ShapeDtypeStruct(history.shape, history.dtype),
            jax.ShapeDtypeStruct(state.shape, state.dtype),
            jax.ShapeDtypeStruct((batch, 384), jnp.bfloat16),
        ),
        scratch_shapes=[
            pltpu.VMEM(history.shape, history.dtype),
            pltpu.VMEM(state.shape, state.dtype),
        ],
        interpret=True,
    )(jnp.zeros((1,), jnp.int32), projected, gate, feature, history, state)


@pytest.mark.parametrize("sequence_rows", [4, 8])
@pytest.mark.parametrize("beside,lane_queries", [(4, False), (4, True), (3, True)])
def test_unstreamed_lane_broadcasts_match_the_mxu_broadcasts(
    sequence_rows, beside, lane_queries
):
    """An unstreamed held shard's recurrence with lane-broadcast keys (four dots
    beside it) and queries (lane_queries) equals its MXU-broadcast form: bit for bit
    in its post-states, and in its outputs up to XLA:CPU's summation order."""
    rng = np.random.default_rng(7)
    batch = 8
    projected = jnp.asarray(rng.normal(size=(batch, 1664)), jnp.bfloat16)
    history = jnp.asarray(rng.normal(size=(batch, 3, 3, 4, 128)), jnp.bfloat16)
    state = jnp.asarray(rng.normal(size=(batch, 3, 128, 128)) * 0.3, jnp.float32)
    mxu = unstreamed_held_shard_kda(projected, history, state, sequence_rows)
    lanes = unstreamed_held_shard_kda(
        projected, history, state, sequence_rows, beside, lane_queries
    )
    # Only the three real conv heads are written (the fourth is padding).
    np.testing.assert_array_equal(lanes[0][:, :, :, :3], mxu[0][:, :, :, :3])
    np.testing.assert_array_equal(lanes[1], mxu[1])
    if lane_queries and beside >= 4:
        # The broadcasts are equal (test_kda_state_dtype's
        # test_sublane_broadcasts_are_bit_exact), but interpret mode's XLA:CPU
        # fuses a broadcast product into its axis sum and sums it in another
        # order than a materialized one.
        np.testing.assert_allclose(
            np.asarray(lanes[2], np.float32),
            np.asarray(mxu[2], np.float32),
            rtol=2**-6,
            atol=0,
        )
    else:
        np.testing.assert_array_equal(lanes[2], mxu[2])
