# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The stage KDA layer's per-grid-step tile shares: every phase runs its
unit's tiles once, in order, at every stage window."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k
from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_stage

RANKS, GROUPS = 8, 4


def _layout(window):
    rows = window // RANKS
    stripe = k.window_stripe(rows)
    blocks = rows // stripe
    unit = prefill_stage._kda_unit(blocks)
    edge = prefill_stage._kda_edge_units(blocks, k.half_steps(RANKS))
    sizes = (unit,) * (blocks // unit) if edge is None else edge
    lengths = (
        (unit,) * (len(sizes) + 2)
        if edge is None
        else prefill_stage._kda_phase_lengths(edge)
    )
    return sizes, lengths, blocks, RANKS * stripe // 128


def _shares(window):
    sizes, lengths, blocks, block_tiles = _layout(window)
    return prefill_stage._kda_tile_shares(
        sizes,
        lengths,
        ring=k.half_steps(RANKS),
        blocks=blocks,
        block_tiles=block_tiles,
        groups=GROUPS,
    )


@pytest.mark.parametrize("window", range(512, 16384 + 1, 512))
def test_each_phase_runs_its_tiles_once_in_order(window):
    sizes, lengths, _, block_tiles = _layout(window)
    lo, hi = _shares(window)
    ring = k.half_steps(RANKS)
    assert len(lo) == len(hi) == sum(lengths) * ring
    first = 0
    for p, length in enumerate(lengths):
        steps = slice(first, first + length * ring)
        tiles = GROUPS * block_tiles * sizes[p - 1] if 1 <= p <= len(sizes) else 0
        assert lo[steps][0] == 0 and hi[steps][-1] == tiles
        assert lo[steps][1:] == hi[steps][:-1]
        assert all(a <= b for a, b in zip(lo[steps], hi[steps], strict=True))
        first += length * ring


@pytest.mark.parametrize("window", (4096, 8192, 16384))
def test_equal_weights_split_evenly(window, monkeypatch):
    monkeypatch.setattr(prefill_stage, "KDA_SHARE_RING", 0)
    monkeypatch.setattr(prefill_stage, "KDA_SHARE_NORM", 0)
    sizes, lengths, _, block_tiles = _layout(window)
    lo, hi = _shares(window)
    ring, first = k.half_steps(RANKS), 0
    for p, length in enumerate(lengths):
        tiles, steps = (
            GROUPS * block_tiles * sizes[p - 1] if 1 <= p <= len(sizes) else 0,
            length * ring,
        )
        assert lo[first : first + steps] == [i * tiles // steps for i in range(steps)]
        assert hi[first : first + steps] == [
            (i + 1) * tiles // steps for i in range(steps)
        ]
        first += steps


def _continued(window):
    sizes, lengths, _, block_tiles = _layout(window)
    return prefill_stage._kda_continued_units(
        sizes,
        lengths,
        _shares(window),
        ring=k.half_steps(RANKS),
        block_tiles=block_tiles,
        groups=GROUPS,
    )


def test_continued_units_at_the_frozen_window():
    assert _continued(8192) == (0, 1, 2, 3, 4)


@pytest.mark.parametrize("window", range(512, 16384 + 1, 512))
def test_continued_units_follow_the_ring_schedule(window):
    """Checked against the kernel's own step schedule: a continued unit's
    last pair prefetches the next unit's first block after its gather, and
    the next unit's second pair stores the deferred partials no later than
    the step that starts reading their block for the reduce-scatter."""
    sizes, _, blocks, block_tiles = _layout(window)
    ring = k.half_steps(RANKS)
    if prefill_stage._kda_edge_units(blocks, ring) is None:
        pytest.skip("no edge-unit schedule at this window")
    lo, hi = _shares(window)
    schedule = [
        tuple(
            int(x)
            for x in prefill_stage._kda_edge_schedule(
                jnp.int32(s), sizes, ring=ring, block_tiles=block_tiles
            )
        )
        for s in range(len(lo) + 1)
    ]
    firsts = [sum(sizes[:u]) for u in range(len(sizes))]

    def attending(unit, tile):  # the step running ``unit``'s phase tile ``tile``
        return next(
            s
            for s in range(len(lo))
            if schedule[s][0] == unit and lo[s] <= tile < hi[s] and schedule[s][1]
        )

    for u in _continued(window):
        gathered = max(
            s
            for s in range(len(lo))
            if schedule[s][3] and schedule[s][4] == firsts[u + 1]
        )
        loads = attending(u, GROUPS * sizes[u] * block_tiles - 2)
        assert loads > gathered
        last_block = firsts[u] + sizes[u] - 1
        reads = min(
            s - 1
            for s in range(1, len(lo))
            if schedule[s][5] and schedule[s][6] == last_block
        )
        assert attending(u + 1, 2) <= reads


@pytest.mark.parametrize("window", range(512, 16384 + 1, 512))
def test_each_block_is_reduced_once_after_its_unit(window):
    """The reduce-scatter runs each block's ring steps once, in block order,
    in the phase after its unit's tiles, and nothing at the step after the
    grid (the last step's prefetch reads that step's schedule)."""
    sizes, lengths, blocks, block_tiles = _layout(window)
    ring = k.half_steps(RANKS)
    if prefill_stage._kda_edge_units(blocks, ring) is None:
        pytest.skip("no edge-unit schedule at this window")
    steps = sum(lengths) * ring
    reduced = []
    for s in range(steps + 1):
        current, *_, reducing, block = (
            int(x)
            for x in prefill_stage._kda_edge_schedule(
                jnp.int32(s), sizes, ring=ring, block_tiles=block_tiles
            )
        )
        if reducing:
            assert s < steps
            reduced.append(block)
            unit = next(u for u in range(len(sizes)) if block < sum(sizes[: u + 1]))
            assert current == unit + 1
    assert reduced == [b for b in range(blocks) for _ in range(ring)]


@pytest.mark.parametrize("window", range(512, 16384 + 1, 512))
def test_group_orders_are_those_with_work(window):
    """A grid step's head-group loop runs exactly the orders with tiles in
    its share, and order 0 at step 0 (which starts the weight copies)."""
    sizes, lengths, blocks, block_tiles = _layout(window)
    ring = k.half_steps(RANKS)
    edge = prefill_stage._kda_edge_units(blocks, ring)
    lo, hi = _shares(window)
    for s in range(len(lo)):
        if edge is None:
            unit_tiles = block_tiles * sizes[0]
        else:
            unit_tiles = int(
                prefill_stage._kda_edge_schedule(
                    jnp.int32(s), sizes, ring=ring, block_tiles=block_tiles
                )[1]
            )
        worked = {
            o
            for o in range(GROUPS)
            if min(max(lo[s] - o * unit_tiles, 0), unit_tiles)
            < min(max(hi[s] - o * unit_tiles, 0), unit_tiles)
        } | ({0} if s == 0 else set())
        first, end = prefill_stage._kda_group_orders(s, lo[s], hi[s], unit_tiles)
        assert set(range(int(first), int(end))) == worked


@pytest.mark.parametrize("window", range(512, 16384 + 1, 512))
def test_edge_table_holds_each_steps_schedule(window):
    """The table the kernel reads holds each grid step's schedule and the
    next step's reduce-scatter block, as computed per step."""
    sizes, lengths, blocks, block_tiles = _layout(window)
    ring = k.half_steps(RANKS)
    if prefill_stage._kda_edge_units(blocks, ring) is None:
        pytest.skip("no edge-unit schedule at this window")
    steps = sum(lengths) * ring
    table = prefill_stage._kda_edge_table(
        sizes, steps, ring=ring, block_tiles=block_tiles
    )
    assert table.shape == (9, steps) and table.dtype == jnp.int32

    def schedule(s):
        return [
            int(x)
            for x in prefill_stage._kda_edge_schedule(
                jnp.int32(s), sizes, ring=ring, block_tiles=block_tiles
            )
        ]

    for s in range(steps):
        assert [int(x) for x in table[:, s]] == schedule(s) + schedule(s + 1)[-2:]
