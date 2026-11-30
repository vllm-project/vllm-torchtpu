# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise grouped row mapping independently of the TPU scoring primitives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection import grouped_decode, selection
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import index_candidates


@pytest.mark.parametrize("publish", [0, 16])
@pytest.mark.parametrize("n,slots", [(16, 16), (32, 48), (48, 64), (64, 64)])
def test_ragged_empty_slots_reuse_executable(monkeypatch, publish, n, slots):
    chunk, groups = grouped_decode.slot_layout(n * 6)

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
        rows = jnp.minimum(query_start + jnp.arange(query_count), q.shape[0] - 1)
        owners = jnp.searchsorted(query_start_loc[1:-1], rows, side="right")
        values = q[rows, 0, 0] + table[owners, 0] + visible[rows] + group_breaks.sum()
        values += live_rows
        return (
            (values, values, query_start + live_rows)
            if emit_next_start
            else (values, values)
        )

    width = (1 << 20) if publish else (1 << 19)

    def select(scores, lengths, *, k, publish, block_size, **kwargs):
        assert block_size == (16 if publish else 8)
        token = jnp.broadcast_to((scores + lengths)[:, None], (scores.size, k))
        return (token, token[:, :publish]) if publish else token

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

    compiled = jax.jit(run).lower(jnp.zeros(groups + 1, jnp.int32)).compile()
    plans = []
    for active in (np.arange(groups), np.arange(0, groups, 2)):
        requests_per_group = np.zeros(groups, np.int32)
        requests_per_group[active] = np.diff(
            np.linspace(0, n, len(active) + 1, dtype=int)
        )
        plans.append(requests_per_group)
    if n == 48:
        plans.extend(([32, 8, 8, 0], [48, 0, 0, 0]))
    for plan in plans:
        cuts = original[np.r_[0, np.cumsum(plan)]]
        selected, blocks = compiled(cuts)
        breaks = np.minimum(np.arange(chunk, len(rows), chunk), original[-1]).sum()
        live = np.diff(cuts)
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
