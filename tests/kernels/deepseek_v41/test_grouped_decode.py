# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise grouped row mapping independently of the TPU scoring primitives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.index_selection import grouped_decode, selection
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import common
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import index_candidates


@pytest.mark.parametrize("publish", [0, 16])
@pytest.mark.parametrize("n,slots", [(16, 16), (32, 48), (48, 64), (64, 64)])
def test_ragged_empty_slots_reuse_executable(monkeypatch, publish, n, slots):
    chunk, groups = grouped_decode.slot_layout(n * 6)
    scored = []

    def record_end(start, count):
        scored.append((int(start), int(count)))
        return np.int32(int(start) + int(count))

    def score(
        q,
        banks,
        weights,
        visible,
        table,
        *,
        query_start_loc,
        query_start,
        query_count,
        live_rows,
        group_breaks,
        emit_next_start,
        **kwargs,
    ):
        assert query_count == q.shape[0]
        assert emit_next_start
        end = jax.experimental.io_callback(
            record_end, jax.ShapeDtypeStruct((), jnp.int32), query_start, live_rows
        )
        rows = jnp.minimum(query_start + jnp.arange(query_count), q.shape[0] - 1)
        owners = jnp.searchsorted(query_start_loc[1:-1], rows, side="right")
        values = q[rows, 0, 0] + table[owners, 0] + visible[rows] + group_breaks.sum()
        values += live_rows
        return values, values, end

    width = (1 << 20) if publish else (1 << 19)

    def select(scores, lengths, *, k, publish, block_size, live_rows, row_start, **kw):
        assert block_size == (16 if publish else 8)
        rows = row_start + jnp.arange(scores.size)
        values = scores + lengths[jnp.minimum(rows, lengths.size - 1)]
        ids = jnp.broadcast_to(values[:, None], (scores.size, k))
        if publish:
            return ids, jnp.broadcast_to(values[:, None], (scores.size, publish))
        return ids

    monkeypatch.setattr(selection, "paged_mqa_key_tile", lambda *args: 65536)
    monkeypatch.setattr(selection.fp8_paged_mqa_logits, "__wrapped__", score)
    monkeypatch.setattr(selection.block_topk, "block_topk", select)
    counts = np.pad(np.resize([1, 6, 3, 2], n), (0, slots - n))
    if n == 48:
        counts[:n] = 6
    original = np.r_[0, np.cumsum(counts)].astype(np.int32)
    rows = np.arange(n * 6, dtype=np.int32)
    requests = np.pad(
        np.repeat(np.arange(slots), counts),
        (0, len(rows) - counts.sum()),
        constant_values=-1,
    ).astype(np.int32)
    lengths = rows + 512

    def run(bounds):
        return index_candidates.select_indices_and_blocks(
            jnp.broadcast_to(jnp.asarray(rows)[:, None, None], (len(rows), 32, 128)),
            (jnp.empty((257, 128), jnp.int32),),
            jnp.arange(slots)[:, None],
            jnp.asarray(rows),
            jnp.asarray(lengths),
            jnp.empty((len(rows), publish), jnp.int32),
            jnp.asarray(requests),
            jnp.array([2048]),
            jnp.asarray(original),
            (1, 257, 0, 256),
            512,
            8,
            bool(publish),
            False,
            True,
            width,
            group_plan=bounds,
        )

    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("device",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(mesh), pltpu.force_tpu_interpret_mode():
        compiled = jax.jit(run).lower(jnp.zeros(groups + 1, jnp.int32)).compile()
    plans = []
    for active in (np.arange(groups), np.arange(0, groups, 2)):
        requests_per_group = np.zeros(groups, np.int32)
        requests_per_group[active] = np.diff(
            np.linspace(0, n, len(active) + 1, dtype=int)
        )
        plans.append(requests_per_group)
    if n == 48:
        plans.extend(([32, 8, 8, 0], [48, 0, 0, 0], [0, 24, 0, 24]))
    for plan in plans:
        cuts = original[np.r_[0, np.cumsum(plan)]]
        scored.clear()
        selected, blocks = compiled(cuts)
        jax.effects_barrier()
        breaks = np.minimum(np.arange(chunk, len(rows), chunk), original[-1]).sum()
        live = np.diff(cuts)
        assert scored == [(start, size) for start, size in zip(cuts, live) if size]
        group_sizes = np.repeat(live, live)
        group_sizes = np.pad(group_sizes, (0, len(rows) - len(group_sizes)))
        expected = np.where(
            requests >= 0, rows + requests + 2 * lengths + breaks + group_sizes, -1
        )
        np.testing.assert_array_equal(
            selected, np.broadcast_to(expected[:, None], selected.shape)
        )
        np.testing.assert_array_equal(
            blocks, np.broadcast_to(expected[:, None], blocks.shape)
        )


@pytest.mark.parametrize("block", [0, 8])
def test_empty_group_score_cursor(block):
    outputs = common.DenseOutput(0, 128, block, True).empty_result(17, 0)
    assert outputs[0].shape == (0, 128)
    assert len(outputs) == 2 + bool(block)
    assert int(outputs[-1]) == 17
