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
"""Prefill MoE dispatch and rank-uniform metadata capacity regression checks."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as kernels
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.moe_down_valu import (
    down_valu_compact,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("window", [512, 1024, 2048, 4096, 8192])
def test_dispatch_by_window(monkeypatch, window):
    monkeypatch.setattr(
        fused,
        "make_indexed_moe_sp_ring",
        lambda mesh, *, seq_len: ("fused", seq_len),
    )
    result = kernels.make_indexed_moe_sp_ring(None, seq_len=window)
    assert result == ("fused", window)


@pytest.mark.parametrize("peak", [0, 32768, 32769, 131072])
def test_metadata_overflow_is_uniform_and_uncapped(monkeypatch, peak):
    from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import moe_down_valu

    # No TPU work: exercise the real branch wrapper with a stand-in consumer.
    # The stand-in reports capacity, activation rows and streaming mode.
    def consume(x, rhs, scales, counts, destinations, probabilities, tables, **kw):
        return jnp.array(
            [
                x.shape[0],
                destinations.shape[0],
                probabilities.shape[0],
                kw["stream_metadata"],
                kw.get("metadata_row_capacity", 0),
            ]
        )

    monkeypatch.setattr(moe_down_valu, "down_valu", consume)
    x = jnp.zeros((131072, 1), dtype=jnp.bfloat16)
    routes = jnp.arange(131072, dtype=jnp.int32)
    # Local counts differ across ranks, but the identical global peak determines
    # which collective-containing branch all ranks execute.
    results = []
    for local_count in [0, 17, peak]:
        results.append(
            down_valu_compact(
                x,
                None,
                None,
                jnp.array([local_count]),
                routes,
                routes,
                None,
                metadata_prefix_rows=32768,
                slice_input=False,
                global_route_max=jnp.int32(peak),
            )
        )
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])
    compact = peak <= 32768
    np.testing.assert_array_equal(
        results[0],
        [
            131072,
            32768 if compact else 131072,
            32768 if compact else 131072,
            not compact,
            32768 if compact else 0,
        ],
    )


@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096, 8192])
def test_fused_validity_matches_sequence_parallel_ownership(tokens):
    rows = tokens // 32
    stripe = min(rows, 64)
    for live in (0, 1, 17, tokens - 17, tokens):
        for rank in (0, 1, 15, 31):
            owned = np.arange(rank * stripe, tokens, 32 * stripe)[:, None]
            owned = (owned + np.arange(stripe)[None, :]).reshape(rows, 1)
            actual = fused._stripe_validity(rows, jnp.int32(live), jnp.int32(rank))
            np.testing.assert_array_equal(actual, owned < live)


def _wire(ids, probs, tokens):
    """The all-gathered route wire as _metadata_steps reads it."""
    if tokens < 4096:
        records = np.concatenate((ids, probs.view(np.int32)), axis=1)  # [T, 32]
        return records.reshape(tokens // 4, 128)
    per_rank = tokens // 32
    planes = []
    for r in range(32):
        rows = slice(r * per_rank, (r + 1) * per_rank)
        planes.append(ids[rows].reshape(-1, 128))
        planes.append(probs[rows].view(np.int32).reshape(-1, 128))
    return np.concatenate(planes, axis=0)


@pytest.mark.parametrize("ep, rank", [(16, 0), (16, 7), (8, 0), (8, 13), (8, 31)])
def test_metadata_matches_reference_at_ep16_and_ep8(ep, rank):
    """The fused MoE's routing metadata for a rank's local experts: EP16 (56
    experts a rank pair) and the aggregate engine's EP8 (112 a group of four)."""
    import jax
    from jax.experimental import pallas as pl

    tokens = 512
    experts = fused.experts_for(ep)
    rng = np.random.default_rng(31 * ep + rank)
    ids = np.stack([rng.choice(896, 16, replace=False) for _ in range(tokens)])
    ids = ids.astype(np.int32)
    probs = rng.random((tokens, 16)).astype(np.float32) + 0.01
    probs[rng.random((tokens, 16)) < 0.05] = 0.0  # padding rows' routes

    def kernel(wire_ref, keys, probabilities, token_ids, counts):
        for _ in fused._metadata_steps(
            wire_ref,
            keys,
            probabilities,
            token_ids,
            counts,
            None,
            tokens=tokens,
            rank=rank,
            counts_ready=lambda: None,
            experts=experts,
        ):
            pass

    shape = (tokens // 8, 128)
    out = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(shape, jnp.int32),
            jax.ShapeDtypeStruct(shape, jnp.float32),
            jax.ShapeDtypeStruct(shape, jnp.int32),
            jax.ShapeDtypeStruct((experts.local,), jnp.int32),
        ),
        interpret=True,
    )(jnp.asarray(_wire(ids, probs, tokens)))
    _, probabilities, token_ids, counts = (np.asarray(o) for o in out)
    local = ids - rank // experts.ranks * experts.local
    valid = (probs != 0) & (local >= 0) & (local < experts.local)
    np.testing.assert_array_equal(
        counts, np.bincount(local[valid], minlength=experts.local)
    )
    # Expert-major, then token-major order of the live routes.
    order = sorted(
        (int(local[t, j]), t * 16 + j)
        for t in range(tokens)
        for j in range(16)
        if valid[t, j]
    )
    live = len(order)
    np.testing.assert_array_equal(
        token_ids.reshape(-1)[:live], [position // 16 for _, position in order]
    )
    np.testing.assert_array_equal(
        probabilities.reshape(-1)[:live],
        [probs.reshape(-1)[position] for _, position in order],
    )


@pytest.mark.parametrize("tokens, skew", [(512, False), (1536, False), (2048, True)])
def test_stage_route_metadata_matches_argsort(tokens, skew):
    """The stage MoE's in-ring route sort (each rank's _stage_route_keys and
    sorted run, then every run through _stage_route_tasks: the rekey, each
    stage's crosses and window merges, the counts and the extract)
    against the XLA argsort it replaces: identical tokens, weights, counts
    and busiest count, padded runs (1536) and an overfull rank pair included."""
    import jax
    from jax.experimental import pallas as pl

    n, local, experts = 8, 224, 896
    routes = tokens // n * 16
    run = max(4096, 1 << (routes - 1).bit_length())
    bits = (tokens * 16 - 1).bit_length()
    capacity = min(65536, tokens * 16)
    rng = np.random.default_rng(tokens)
    pool = np.arange(local, 2 * local) if skew else np.arange(experts)
    ids = np.stack([rng.choice(pool, 16, replace=False) for _ in range(tokens)]).astype(
        np.int32
    )
    probs = rng.random((tokens, 16)).astype(np.float32) + 0.01
    probs[rng.random((tokens, 16)) < 0.05] = 0.0
    probs[-37:] = 0.0  # padding rows

    def sources(ids_ref, probs_ref, keys, probabilities):
        @pl.loop(0, n)
        def _(rank):
            mine = (
                keys.at[pl.ds(rank * (run // 128), run // 128)],
                probabilities.at[pl.ds(rank * (run // 128), run // 128)],
            )
            given = pl.ds(rank * (routes // 128), routes // 128)
            mine[0][: routes // 128] = ids_ref[given]
            mine[1][: routes // 128] = probs_ref[given]
            fused._stage_route_keys(
                *mine, routes=routes, base=rank * routes, bits=bits, experts=experts
            )
            for iterations, _, emit in fused._sort_route_loops(*mine, size=run):
                emit(0, iterations)

    window = jax.ShapeDtypeStruct((n * run // 128, 128), jnp.int32)
    keys, probabilities = pl.pallas_call(
        sources,
        out_shape=(window, window.update(dtype=jnp.float32)),
        interpret=True,
    )(jnp.asarray(ids.reshape(-1, 128)), jnp.asarray(probs.reshape(-1, 128)))

    local_ids = ids[:, :, None] - np.arange(0, experts, local)[None, None, :]
    live = (probs != 0)[:, :, None] & (local_ids >= 0) & (local_ids < local)
    busiest = live.sum(axis=(0, 1)).max()
    for rank in (0, 3):
        first = rank // 2 * local

        def receiver(
            keys, probabilities, tokens_out, weights_out, counts, most, first=first
        ):
            rekey, count_tasks, stages, extract = fused._stage_route_tasks(
                keys,
                probabilities,
                counts,
                most,
                bits=bits,
                first=first,
                local=local,
                experts=experts,
                run=run,
                capacity=capacity,
            )

            def run_task(task):
                iterations, _, emit = task
                emit(0, iterations)

            run_task(rekey)
            for crosses, group in stages:
                for task in crosses:
                    run_task(task)

                @pl.loop(0, n * run // 4096)
                def _(ordinal, group=group):
                    passes = fused._merge_passes(jnp.int32(group))
                    fused._sort_window(keys, probabilities, ordinal, passes)

            for task in count_tasks:
                run_task(task)
            run_task(extract)
            tokens_out[...] = keys[: capacity // 128]
            weights_out[...] = probabilities[: capacity // 128]

        shape = (capacity // 128, 128)
        out = pl.pallas_call(
            receiver,
            out_shape=(
                jax.ShapeDtypeStruct(shape, jnp.int32),
                jax.ShapeDtypeStruct(shape, jnp.float32),
                jax.ShapeDtypeStruct((local,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
            ),
            interpret=True,
        )(keys, probabilities)
        token_ids, weights, counts, most = (np.asarray(o) for o in out)
        # prefill_stage's former XLA metadata: argsort of (expert, route position).
        mine = np.where(
            live[:, :, rank // 2], local_ids[:, :, rank // 2], local
        ).reshape(-1)
        order = np.argsort(
            mine * (tokens * 16) + np.arange(tokens * 16), kind="stable"
        )[:capacity]
        kept = mine[order] < local
        np.testing.assert_array_equal(
            token_ids.reshape(-1), np.where(kept, order // 16, 0)
        )
        np.testing.assert_array_equal(
            weights.reshape(-1).view(np.int32),
            np.where(kept, probs.reshape(-1)[order], np.float32(0)).view(np.int32),
        )
        np.testing.assert_array_equal(
            counts, np.bincount(mine[mine < local], minlength=local)
        )
        assert most[0] == busiest


@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096, 8192])
def test_stage_route_merge_plan_covers_every_window(tokens):
    """latent_all_gather_shared's window merges at each stage window: every
    stage's windows fit its units' slots, or the stage merges in a loop."""
    n, gate_up_columns, tile_rows = 8, 5, 128
    run = max(4096, tokens // n * 16)
    stages = (n * run).bit_length() - run.bit_length() + 1
    row_tiles = 2 * tokens // n // tile_rows
    tiles_per_unit = fused.GATE_UP_TILES if row_tiles % fused.GATE_UP_TILES == 0 else 1
    units = gate_up_columns * row_tiles // tiles_per_unit
    windows = n * run // 4096
    most = tiles_per_unit * fused.MERGE_SLOTS
    per, slots, in_units = fused._merge_plan(stages, n - 2, units, windows, most)
    assert 1 + stages * per <= n - 2 and slots <= most
    for stage, fits in enumerate(in_units):
        first, end = fused._stage_units(stage, per, units, n - 2)
        assert not fits or (end - first) * slots >= windows
    assert all(in_units) == (tokens >= 1024)


@pytest.mark.parametrize(
    "sizes", [[340, 260, 700, 0, 5, 256, 513, 40, 241, 331], [0] * 10]
)
def test_join_tiles_joins_a_piece_and_its_next_tile(sizes):
    """_join_tiles over fill_metadata's 256-row tiles: a tile joins its
    expert's next tile, and a joined tile's second piece starts 256 rows past
    its aligned start (_tile_pieces)."""
    import types

    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tile, sub = 256, 16
    cfgs = types.SimpleNamespace(
        dims=types.SimpleNamespace(size_group=len(sizes), size_lhs_sublane=sub),
        tiles=types.SimpleNamespace(tile_m=tile),
    )
    capacity = len(sizes) + sum(sizes) // tile

    def kernel(counts, offset, groups, offsets, joined, tile_groups, tile_offsets):
        tiles = kernels.MetadataRef(tile_groups, tile_offsets)
        count = kernels.fill_metadata(counts, offset, tiles, cfgs=cfgs)
        joined[0] = fused._join_tiles(
            tiles, kernels.MetadataRef(groups, offsets), count
        )

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    groups, offsets, joined = (
        np.asarray(o)
        for o in pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((capacity,), jnp.int32),
                jax.ShapeDtypeStruct((capacity + 1,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
            ),
            in_specs=[smem, smem],
            out_specs=(smem, smem, smem),
            scratch_shapes=(
                pltpu.SMEM((capacity,), jnp.int32),
                pltpu.SMEM((capacity + 1,), jnp.int32),
            ),
            interpret=True,
        )(jnp.asarray(sizes, jnp.int32), jnp.zeros((1,), jnp.int32))
    )
    expected, start = [], 0
    for group, size in enumerate(sizes):
        pieces, row = [], start
        while row < start + size:
            pieces.append((row, min(row - row % sub + tile, start + size)))
            row = pieces[-1][1]
        while pieces:
            if len(pieces) > 1:
                expected.append((group, pieces[0][0], pieces[1][1]))
                pieces = pieces[2:]
            else:
                expected.append((group, *pieces.pop(0)))
        start += size
    count = len(expected)
    assert joined[0] == count
    if not count:
        np.testing.assert_array_equal(offsets[:2], 0)
        return
    assert count < sum(-(-size // tile) for size in sizes)  # some tile joined
    np.testing.assert_array_equal(groups[:count], [g for g, _, _ in expected])
    ends = [end for _, _, end in expected]
    np.testing.assert_array_equal(offsets[: count + 1], [0, *ends])
    assert all(e - (s - s % sub) <= 2 * tile for _, s, e in expected)
