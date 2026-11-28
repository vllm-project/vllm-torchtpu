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
"""The attention DP2 verify's commit forms write the bytes of the forms they
replace (Pallas TPU interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import paged

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def interpret(monkeypatch):
    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_tile_rows_commit_writes_the_row_loops_bytes(interpret, seed):
    rng = np.random.default_rng(seed)
    blocks_n, layers, batch, pool_map = 7, 3, 16, (2, 0, 3)
    pools = [
        jnp.asarray(rng.integers(0, 255, (blocks_n, 128, 4, 640), dtype=np.uint8)).view(
            jnp.float8_e4m3fn
        )
        for _ in range(4)
    ]
    index_cache = jnp.asarray(
        rng.integers(0, 255, (blocks_n, layers, 512 + 32, 128), dtype=np.uint8)
    )
    rows = jnp.asarray(rng.standard_normal((batch, layers, 640)), jnp.float8_e4m3fn)
    # Four requests of four tokens: one tile, a tile edge, a negative block, then
    # padding rows on one token; one row's block is past the pools.
    starts = (30, 69, 990, 0)
    positions = np.concatenate([np.arange(s, s + 4) for s in starts]).astype(np.int32)
    positions[12:] = 0
    blocks = np.repeat(np.array([3, 5, -2, 0], np.int32), 4)
    blocks[7] = 9
    owned = rng.integers(0, 2, batch).astype(bool)
    owned[:4] = owned[12:] = True
    keys = jnp.asarray(rng.integers(0, 255, (batch, layers, 128)), jnp.int32)
    exponents = jnp.asarray(rng.integers(0, 255, (batch, layers)), jnp.int32)
    outputs = []
    for tile_rows in (False, True):
        pool_out, cache_out = paged._commit_latent_rows_fused(
            list(pools),
            rows,
            jnp.asarray(positions),
            jnp.asarray(blocks),
            jnp.asarray(owned),
            pool_map,
            (index_cache, keys, exponents),
            tile_rows=tile_rows,
        )
        outputs.append(
            [np.asarray(p.view(jnp.uint8)) for p in pool_out] + [np.asarray(cache_out)]
        )
    for row_loop, tiles in zip(*outputs, strict=True):
        np.testing.assert_array_equal(tiles, row_loop)
    assert any(
        (a != np.asarray(b.view(jnp.uint8))).any() for a, b in zip(outputs[0], pools)
    )


@pytest.mark.parametrize("block", [4, 8])
def test_dp2_slab_commit_writes_the_kernels_slab_rows(interpret, block):
    """dspark_dp2_slab_commit puts request j's two slabs where the draft kernel wrote
    them into the ring: the 128-row slabs of its first and last new rows."""
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_dp2

    rng = np.random.default_rng(block)
    requests, layers, window = 4, 5, 2048
    group = requests // 2  # rank 0's group: requests 0 and 1
    cache = rng.standard_normal((1, requests, layers, window, 128)).astype(np.float32)
    cache = jnp.asarray(cache, jnp.bfloat16)
    slabs = rng.standard_normal((1, group, layers, 2, 128, 128)).astype(np.float32)
    slabs = np.asarray(jnp.asarray(slabs, jnp.bfloat16))
    position = np.array([126, 2045, 5, 300], np.int32)  # a slab edge, the window's
    scalars = np.concatenate([position, np.zeros(2 * requests, np.int32)])
    expected = np.array(cache)
    for j in range(group):
        starts = [(position[j] + k) % window // 128 * 128 for k in (0, block - 1)]
        if starts[0] == starts[1]:  # the kernel's two slabs are then the same
            slabs[0, j, :, 1] = slabs[0, j, :, 0]
        for i, start in enumerate(starts):
            expected[0, j, :, start : start + 128] = slabs[0, j, :, i]

    def local(scalars, slabs, cache):
        return dspark_dp2._commit_slabs(scalars, slabs[0], cache[0], block)[None]

    mesh = Mesh(np.array(jax.devices()[:1]), ("tp",))
    commit = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P(), P("tp"), P("tp")),
        out_specs=P("tp"),
        check_vma=False,
    )
    out = jax.jit(commit)(jnp.asarray(scalars), jnp.asarray(slabs), cache)
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), expected.view(np.uint16)
    )


def test_commit_skips_padding_rows(interpret):
    """With ``live``, padding sequences (null block 0, positions 0..3, sharing its
    tile) write nothing, and the live sequences' bytes are the row loop's with the
    padding rows out of the table's reach. (The tile form: interpret mode cannot
    run the sequence pass's retiling DMAs.)"""
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    rng = np.random.default_rng(2)
    blocks_n, layers, batch, pool_map = 7, 3, 16, (2, 0, 3)
    pools = [
        jnp.asarray(rng.integers(0, 255, (blocks_n, 128, 4, 640), dtype=np.uint8)).view(
            jnp.float8_e4m3fn
        )
        for _ in range(4)
    ]
    index_cache = jnp.asarray(
        rng.integers(0, 255, (blocks_n, layers, 512 + 32, 128), dtype=np.uint8)
    )
    rows = jnp.asarray(rng.standard_normal((batch, layers, 640)), jnp.float8_e4m3fn)
    keys = jnp.asarray(rng.integers(0, 255, (batch, layers, 128)), jnp.int32)
    exponents = jnp.asarray(rng.integers(0, 255, (batch, layers)), jnp.int32)
    # Two live sequences (blocks 3 and 5), then two padding sequences on the null block.
    positions = np.concatenate([np.arange(s, s + 4) for s in (30, 69, 0, 0)]).astype(
        np.int32
    )
    tables = np.zeros((batch, 2), np.int32)
    tables[:4, 0], tables[4:8, 0] = 3, 5
    live = np.arange(batch) < 8

    def commit(tables, live, tile_rows):
        def local(pools, index_cache, tables):
            return paged.commit_latent_rows(
                pools,
                rows,
                tables,
                jnp.asarray(positions),
                pool_map,
                group=1,
                owner_table=(0,),
                global_pages=True,
                index_keys=(index_cache, keys, exponents),
                tile_rows=tile_rows,
                live=None if live is None else jnp.asarray(live),
            )

        mesh = Mesh(np.array(jax.devices()[:1]), ("tp",))
        run = jax.shard_map(
            local, mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False
        )
        pool_out, cache_out = jax.jit(run)(
            list(pools), index_cache, jnp.asarray(tables)
        )
        return [np.asarray(p.view(jnp.uint8)) for p in pool_out] + [
            np.asarray(cache_out)
        ]

    out_of_reach = tables.copy()
    out_of_reach[8:, 0] = blocks_n  # past every pool: the row loop drops the row
    skipped = commit(tables, live, True)
    for got, want in zip(skipped, commit(out_of_reach, None, False), strict=True):
        np.testing.assert_array_equal(got, want)
    written = [skipped[i] for i in pool_map] + [skipped[-1]]
    before = [np.asarray(pools[i].view(jnp.uint8)) for i in pool_map] + [
        np.asarray(index_cache)
    ]
    for got, held in zip(written, before, strict=True):
        np.testing.assert_array_equal(got[0], held[0])  # the null block untouched
        assert (got[3] != held[3]).any()  # a live block written


@pytest.mark.parametrize("null_period", [None, 4])
def test_pipelined_kda_commit_writes_the_row_loops_bytes(interpret, null_period):
    """paged._commit_selected_rows_pipelined writes the bytes of the selected row loop,
    a padding row's repeated null-slot target included (last write wins)."""
    rng = np.random.default_rng(0)
    slots_n, layers, posts = 8, paged.KDA_COMMIT_PIECES, 16
    conv_slots = jnp.asarray(
        rng.standard_normal((slots_n, layers, 3, 8, 128)), jnp.bfloat16
    )
    recurrent_slots = jnp.asarray(
        rng.standard_normal((slots_n, layers, 2, 8, 128)), jnp.float32
    )
    conv = jnp.asarray(rng.standard_normal((posts, layers, 3, 8, 128)), jnp.bfloat16)
    recurrent = jnp.asarray(
        rng.standard_normal((posts, layers, 2, 8, 128)), jnp.float32
    )
    targets = jnp.asarray([3, 0, 6, 0, 1, 5], jnp.int32)  # 0 and 4: null slots
    sources = jnp.asarray([2, 7, 9, 3, 15, 12], jnp.int32)
    row_loop = paged._commit_kda_states(
        conv_slots,
        recurrent_slots,
        conv,
        recurrent,
        targets,
        source_rows=sources,
        null_period=null_period,
    )
    pipelined = paged._commit_selected_rows_pipelined(
        conv_slots, recurrent_slots, conv, recurrent, targets, sources, null_period
    )
    for expected, actual in zip(row_loop, pipelined, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_conv_commit_writes_the_row_loops_conv_bytes(interpret):
    """paged.commit_selected_conv_rows writes the convolution states the selected
    row loop writes, skipping null-slot targets."""
    rng = np.random.default_rng(2)
    slots_n, layers, posts = 8, 5, 16
    conv_slots = jnp.asarray(
        rng.standard_normal((slots_n, layers, 3, 8, 128)), jnp.bfloat16
    )
    recurrent_slots = jnp.zeros((slots_n, layers, 2, 8, 128), jnp.float32)
    conv = jnp.asarray(rng.standard_normal((posts, layers, 3, 8, 128)), jnp.bfloat16)
    recurrent = jnp.zeros((posts, layers, 2, 8, 128), jnp.float32)
    targets = jnp.asarray([3, 0, 6, 4, 1, 5], jnp.int32)  # 0 and 4: null slots
    sources = jnp.asarray([2, 7, 9, 3, 15, 12], jnp.int32)
    expected, _ = paged._commit_kda_states(
        conv_slots,
        recurrent_slots,
        conv,
        recurrent,
        targets,
        source_rows=sources,
        null_period=4,
    )
    actual = paged.commit_selected_conv_rows(conv_slots, conv, targets, sources, 4)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize(("pumps", "landed"), [(0, False), (3, False), (40, True)])
def test_draft_state_commit_writes_the_row_loops_bytes(
    interpret, monkeypatch, pumps, landed
):
    """dspark_dp2's in-kernel state commit (pumped ``pumps`` times, then finished)
    writes the recurrent states the selected row loop writes and hands its pool
    back once. Interpret mode has
    no semaphore reads: the pumps see every copy as ``landed`` or none."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_dp2

    monkeypatch.setattr(
        dspark_dp2.pl, "semaphore_read", lambda _: jnp.int32(2**30 if landed else 0)
    )

    rng = np.random.default_rng(3)
    slots_n, posts, layers = 8, 16, 2 * dspark_dp2.STATE_COMMIT_SPAN
    recurrent_slots = jnp.asarray(
        rng.standard_normal((slots_n, layers, 2, 8, 128)), jnp.float32
    )
    recurrent = jnp.asarray(
        rng.standard_normal((posts, layers, 2, 8, 128)), jnp.float32
    )
    targets = np.asarray([3, 0, 6, 4, 1, 5, 7], np.int32)  # 0 and 4: null slots
    sources = np.asarray([2, 7, 9, 3, 15, 12, 0], np.int32)
    _, expected = paged._commit_kda_states(
        jnp.zeros((slots_n, layers, 3, 8, 128), jnp.bfloat16),
        recurrent_slots,
        jnp.zeros((posts, layers, 3, 8, 128), jnp.bfloat16),
        recurrent,
        jnp.asarray(targets),
        source_rows=jnp.asarray(sources),
        null_period=4,
    )
    rows, span = targets.shape[0], dspark_dp2.STATE_COMMIT_SPAN

    def body(scalars, bank_in, states, bank, reuses, views, semaphores, counters):
        del bank_in  # aliased to ``bank``
        commit = dspark_dp2._StateCommit(
            scalars, 1, rows, bank, states, views, semaphores, counters, 4
        )
        commit.start()
        reuses[0] = 0

        def reuse():
            reuses[0] += 1

        for _ in range(pumps):
            commit.pump()
            commit.release(reuse)
        commit.finish(reuse)

    scalars = jnp.asarray(np.concatenate(([0], targets, sources)), jnp.int32)
    actual, reuses = pl.pallas_call(
        body,
        out_shape=(
            jax.ShapeDtypeStruct(recurrent_slots.shape, recurrent_slots.dtype),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ),
            scratch_shapes=(
                pltpu.VMEM((3, 1, span, 2, 8, 128), jnp.float32),  # three slots
                pltpu.SemaphoreType.DMA((2, 3)),
                pltpu.SMEM((dspark_dp2._StateCommit.counter_words(rows),), jnp.int32),
            ),
        ),
        input_output_aliases={1: 0},
    )(scalars, recurrent_slots, recurrent)
    assert int(reuses[0]) == 1  # the pool is handed back once, by release or by finish
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
