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


@pytest.mark.parametrize("tile_rows", [False, True])
def test_commit_stores_the_select_seeds(interpret, tile_rows):
    """The fused commit with ``seeds`` writes the bytes of the commit followed by
    dsa_cache.store_select_seeds, also where a row commits into the null block."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_cache

    rng = np.random.default_rng(3)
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
    positions = np.concatenate([np.arange(s, s + 4) for s in (30, 69, 990, 0)])
    blocks = np.repeat(np.array([3, 5, -2, 0], np.int32), 4)
    owned = np.ones(batch, bool)
    keys = jnp.asarray(rng.integers(0, 255, (batch, layers, 128)), jnp.int32)
    exponents = jnp.asarray(rng.integers(0, 255, (batch, layers)), jnp.int32)
    seeds = jnp.asarray(rng.integers(-(2**31), 2**31, (layers, 128)), jnp.int32)

    def commit(seeds):
        pool_out, cache_out = paged._commit_latent_rows_fused(
            list(pools),
            rows,
            jnp.asarray(positions.astype(np.int32)),
            jnp.asarray(blocks),
            jnp.asarray(owned),
            pool_map,
            (index_cache, keys, exponents),
            tile_rows=tile_rows,
            seeds=seeds,
        )
        return pool_out, cache_out

    pool_out, cache_out = commit(seeds)
    want_pools, want_cache = commit(None)
    want_cache = dsa_cache.store_select_seeds(want_cache, seeds)
    got_all, want_all = (*pool_out, cache_out), (*want_pools, want_cache)
    for got, want in zip(got_all, want_all, strict=True):
        np.testing.assert_array_equal(
            np.asarray(got.view(jnp.uint8)), np.asarray(want.view(jnp.uint8))
        )
    np.testing.assert_array_equal(dsa_cache.select_seeds(cache_out), seeds)


@pytest.fixture
def array_interpret(monkeypatch):
    """Array interpret mode: TPU interpret mode cannot read the sequence passes'
    reshaped HBM tiles."""
    monkeypatch.setattr(
        pl, "pallas_call", functools.partial(pl.pallas_call, interpret=True)
    )


@pytest.mark.parametrize("consecutive", [True, False])
@pytest.mark.parametrize("partly_owned", [False, True])
def test_word_merges_write_the_sequence_passes_bytes(
    array_interpret, consecutive, partly_owned
):
    """The sequence passes' 32-bit word merges (and, when a sequence's positions are not
    consecutive, the row loop's word puts) write the select merges' bytes."""
    rng = np.random.default_rng(3)
    blocks_n, layers, batch, pool_map = 7, 3, 24, (2, 0, 3)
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
    # Six requests of four tokens: across a tile edge, each start modulo four, across a
    # page (the last two rows in another block), and one request this rank does not own.
    starts = (30, 69, 130, 128, 510, 263)
    positions = np.concatenate([np.arange(s, s + 4) for s in starts]).astype(np.int32)
    blocks = np.repeat(np.array([3, 5, 1, 6, 2, 4], np.int32), 4)
    blocks[18:20] = 0
    owned = np.ones(batch, bool)
    owned[20:] = False
    if partly_owned:  # the page-crossing request's first page on another rank
        owned[16:18] = False
    if not consecutive:
        positions[9] += 1
    keys = jnp.asarray(rng.integers(0, 255, (batch, layers, 128)), jnp.uint8)
    exponents = jnp.asarray(rng.integers(0, 255, (batch, layers)), jnp.int32)
    outputs = []
    for word_merges in (False, True):
        pool_out, cache_out = paged._commit_latent_rows_fused(
            list(pools),
            rows,
            jnp.asarray(positions),
            jnp.asarray(blocks),
            jnp.asarray(owned),
            pool_map,
            (index_cache, keys, exponents),
            sequence_rows=4,
            layer_runs=True,
            word_merges=word_merges,
        )
        outputs.append(
            [np.asarray(p.view(jnp.uint8)) for p in pool_out] + [np.asarray(cache_out)]
        )
    for selects, words in zip(*outputs, strict=True):
        np.testing.assert_array_equal(words, selects)
    assert (outputs[0][-1] != np.asarray(index_cache)).any()


@pytest.mark.parametrize("word_merges", [True, False])
def test_layer_major_handoff_commits_the_batch_major_bytes(
    array_interpret, word_merges
):
    """decode_paged's commit from a layer-major handoff of the group's rows
    (decode_megakernel.layer_major_handoff) writes the bytes of its commit from the
    batch-major handoff of the whole batch, the group's rows first."""
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_cache

    rng = np.random.default_rng(4)
    blocks_n, layers, group_rows, pool_map = 7, 3, 24, (2, 0, 3)
    pools = [
        jnp.asarray(rng.integers(0, 255, (blocks_n, 128, 4, 640), dtype=np.uint8)).view(
            jnp.float8_e4m3fn
        )
        for _ in range(4)
    ]
    index_cache = jnp.asarray(
        rng.integers(0, 255, (blocks_n, layers, 512 + 32, 128), dtype=np.uint8)
    )
    # The stack's new rows: the group's rows, then the other group's.
    new_latents = jnp.asarray(
        rng.standard_normal((2 * group_rows, layers, 640)), jnp.bfloat16
    )
    # Batch-major, they leave in new-key rows 0..2 (decode_megakernel.mla_dcp_shards).
    new_keys = jnp.stack(
        (
            new_latents[..., :256],
            new_latents[..., 256:512],
            jnp.pad(new_latents[..., 512:], ((0, 0), (0, 0), (0, 128))),
        ),
        axis=2,
    )
    codes = rng.standard_normal((2 * group_rows, layers, 1, 128))
    exponents = np.broadcast_to(
        rng.integers(0, 255, (2 * group_rows, layers, 1, 1)), codes.shape
    )
    new_values = jnp.asarray(
        np.concatenate((codes, exponents, np.zeros_like(codes)), axis=2), jnp.bfloat16
    )
    # Six requests of four tokens, one across a page; the last one padding.
    starts = (30, 69, 130, 128, 510, 263)
    positions = np.concatenate([np.arange(s, s + 4) for s in starts]).astype(np.int32)
    tables = np.zeros((group_rows, 2), np.int32)
    tables[:, 0] = np.repeat(np.array([3, 5, 1, 6, 2, 4], np.int32), 4)
    live = np.arange(group_rows) < 20

    def commit(layer_major):
        if layer_major:
            latents = new_latents[:group_rows].transpose(1, 0, 2)
            values = new_values[:group_rows].transpose(1, 0, 2, 3)
        else:
            latents = paged.latent_rows_from_handoff(new_keys)
            values = new_values
        key_bytes, key_exponents = dsa_cache.index_key_bytes(
            values[:, :, 0], values[:, :, 1]
        )
        if not layer_major:
            latents, key_bytes, key_exponents = (
                x[:group_rows] for x in (latents, key_bytes, key_exponents)
            )

        def local(pools, index_cache):
            return paged.commit_latent_rows(
                pools,
                latents,
                jnp.asarray(tables),
                jnp.asarray(positions),
                pool_map,
                group=1,
                owner_table=(0,),
                global_pages=True,
                index_keys=(index_cache, key_bytes, key_exponents),
                sequence_rows=4,
                live=jnp.asarray(live),
                layer_runs=True,
                word_merges=word_merges,
                layer_major=layer_major,
            )

        mesh = Mesh(np.array(jax.devices()[:1]), ("tp",))
        run = jax.shard_map(
            local, mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False
        )
        pool_out, cache_out = jax.jit(run)(list(pools), index_cache)
        return [np.asarray(p.view(jnp.uint8)) for p in pool_out] + [
            np.asarray(cache_out)
        ]

    batch_major = commit(False)
    for got, want in zip(commit(True), batch_major, strict=True):
        np.testing.assert_array_equal(got, want)
    assert (batch_major[-1] != np.asarray(index_cache)).any()


@pytest.mark.parametrize("rows", [128, 16])
@pytest.mark.parametrize("block", [4, 8])
def test_dp2_slab_commit_writes_the_kernels_slab_rows(interpret, block, rows):
    """dspark_dp2_slab_commit leaves the ring as the draft kernel's slab writes would:
    the ``rows``-row slabs of request j's first and last new rows, holding the ring's
    rows with the new rows written in, in place."""
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_dp2

    rng = np.random.default_rng(block)
    requests, layers, window = 8, 5, 2048
    group = requests // 2  # rank 0's group: requests 0 .. 3
    cache = rng.standard_normal((1, requests, layers, window, 128)).astype(np.float32)
    cache = jnp.asarray(cache, jnp.bfloat16)
    new_rows = rng.standard_normal((group, layers, block, 128)).astype(np.float32)
    new_rows = np.asarray(jnp.asarray(new_rows, jnp.bfloat16))
    # A slab edge, the window's edge, a tile edge at block 8, inside one tile.
    position = np.array([126, 2045, 300, 33, 5, 7, 9, 11], np.int32)
    scalars = np.concatenate([position, np.zeros(2 * requests, np.int32)])
    expected = np.array(cache)
    for j in range(group):
        expected[0, j][:, (position[j] + np.arange(block)) % window] = new_rows[j]
    slabs = np.zeros((1, group, layers, 2, rows, 128), expected.dtype)
    for j in range(group):
        for i, k in enumerate((0, block - 1)):
            start = (position[j] + k) % window // rows * rows
            slabs[0, j, :, i] = expected[0, j, :, start : start + rows]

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


def test_recurrent_commit_writes_the_row_loops_recurrent_bytes(interpret):
    """paged.commit_selected_recurrent_rows writes the recurrent states the selected
    row loop writes, skipping null-slot targets."""
    rng = np.random.default_rng(3)
    slots_n, layers, posts = 8, paged.KDA_COMMIT_PIECES, 16
    conv_slots = jnp.zeros((slots_n, layers, 3, 8, 128), jnp.bfloat16)
    recurrent_slots = jnp.asarray(
        rng.standard_normal((slots_n, layers, 2, 8, 128)), jnp.float32
    )
    conv = jnp.zeros((posts, layers, 3, 8, 128), jnp.bfloat16)
    recurrent = jnp.asarray(
        rng.standard_normal((posts, layers, 2, 8, 128)), jnp.float32
    )
    targets = jnp.asarray([3, 0, 6, 4, 1, 5], jnp.int32)  # 0 and 4: null slots
    sources = jnp.asarray([2, 7, 9, 3, 15, 12], jnp.int32)
    _, expected = paged._commit_kda_states(
        conv_slots,
        recurrent_slots,
        conv,
        recurrent,
        targets,
        source_rows=sources,
        null_period=4,
    )
    actual = paged.commit_selected_recurrent_rows(
        recurrent_slots, recurrent, targets, sources, 4
    )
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


@pytest.mark.parametrize(
    "requests,rows_per", [(2, 8), (4, 4), (8, 4), (16, 4), (24, 4), (32, 4)]
)
def test_post_state_sources_continue_each_live_sequence_in_its_own_rows(
    requests, rows_per
):
    """paged._post_state_sources: under attention DP2 a live sequence whose rows
    hold the same request as the last verify's reads the post-state row that
    DecodeOps._finish_verify committed from, one of its own rows; padding
    sequences and requests that moved read their slots (-1)."""
    from vllm_torchtpu.megakernel.kimi_k3.decode_ops import (
        dp_group_rows,
        dp_row_owners,
    )

    dp, bank = 2, 33
    rows, share = requests * rows_per, requests // dp
    group_rows = rows // dp
    rng = np.random.default_rng(requests)
    slots = np.zeros(requests, np.int64)
    for g in range(dp):  # group g's slots g (n - 1) + 1 .., some padding
        live = rng.permutation(np.arange(1, bank))[:share] + g * (bank - 1)
        slots[g * share : (g + 1) * share] = np.where(rng.random(share) < 0.2, 0, live)
    moved = slots.copy()
    if share > 1:
        moved[[0, share]] = moved[[1, share + 1]]  # a swap in each group
    else:  # each group's one request is another slot's
        local = np.where(slots == 0, 0, slots - np.arange(dp) * (bank - 1))
        moved = np.where(local == 1, 2, 1) + np.arange(dp) * (bank - 1)
    accepted = rng.integers(0, rows_per, requests)
    order = np.argsort(dp_group_rows(rows, dp))
    owners = dp_row_owners(rows)
    per_pair = group_rows // owners
    for g in range(dp):
        # The last verify's [targets | sources], as DecodeOps._finish_verify builds.
        own = slots[g * share : (g + 1) * share]
        local = np.where(own == 0, 0, own - g * (bank - 1))
        first = np.arange(share) * rows_per
        source = first + np.where(own == 0, rows_per - 1, accepted[g * share :][:share])
        last = np.concatenate(
            [local + k * bank for k in range(dp)]
            + [source + k * group_rows for k in range(dp)]
        )
        for now in (slots, moved):
            # This verify's state rows, as decode_paged indexes them.
            q = np.arange(group_rows)
            batch_rows = q // per_pair * (rows // owners) + g * per_pair + q % per_pair
            held = np.repeat(now, rows_per)[order][batch_rows]
            held = np.where(held == 0, 0, held - g * (bank - 1))
            index = np.concatenate([held + k * bank for k in range(dp)])
            got = np.asarray(
                paged._post_state_sources(
                    jnp.asarray(index, jnp.int32),
                    jnp.asarray(last, jnp.int32),
                    bank,
                    rows_per,
                )
            )
            for row in range(rows):
                request = g * share + (row % group_rows) // rows_per
                same = now[request] != 0 and now[request] == slots[request]
                if row % rows_per or not same:
                    assert got[row] == -1, (g, row)
                else:
                    assert got[row] == last[dp * share + row // rows_per]
                    assert row <= got[row] < row + rows_per


@pytest.mark.parametrize("carried", [False, True], ids=["post_sources", "carried"])
@pytest.mark.parametrize("post_history", [False, True])
def test_post_sources_read_the_post_rows_of_both_kda_states(
    interpret, post_history, carried
):
    """decode_megakernel.KdaStateStream with post_sources (``carried``: carried
    sources, one entry a row): a sequence whose first row's entry r >= 0 reads
    its input recurrent state (with post_history, its convolution history too)
    from post row r, which the stream then overwrites with the rows' new
    post-states; the others read their slots."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as kernel

    rng = np.random.default_rng(5)
    banks, chunk, chunks, rows_per = 6, 4, 2, 4
    rows = chunk * chunks
    history = jnp.asarray(rng.standard_normal((banks, 3, 8, 128)), jnp.bfloat16)
    state = jnp.asarray(rng.standard_normal((banks, 2, 8, 128)), jnp.float32)
    history_posts = jnp.asarray(rng.standard_normal((rows, 3, 8, 128)), jnp.bfloat16)
    state_posts = jnp.asarray(rng.standard_normal((rows, 2, 8, 128)), jnp.float32)
    slots = jnp.asarray([3] * rows_per + [5] * rows_per, jnp.int32)
    post_sources = jnp.asarray([2, -1, -1, -1, -1, -1, -1, -1], jnp.int32)
    if carried:
        post_sources = jnp.asarray([2] * rows_per + [-1] * rows_per, jnp.int32)

    def body(
        slots_ref,
        sources_ref,
        history_hbm,
        state_hbm,
        _,
        __,
        firsts_history,
        firsts_state,
        history_out,
        state_out,
        history_buffers,
        state_buffers,
        read_semaphores,
        write_semaphores,
    ):
        stream = kernel.KdaStateStream(
            history_hbm,
            state_hbm,
            history_out,
            state_out,
            history_buffers,
            state_buffers,
            read_semaphores,
            write_semaphores,
            chunk=chunk,
            chunks=chunks,
            slots=slots_ref,
            sequence_rows=rows_per,
            null_period=banks if carried else None,
            carried=(sources_ref, state_out) if carried else None,
            post_sources=None if carried else sources_ref,
            post_history=post_history,
        )
        stream.prime()
        for index in range(chunks):
            history_vmem, state_vmem = stream.acquire(index)
            firsts_history[index] = history_vmem[0]
            firsts_state[index] = state_vmem[0]
            # The rows' new post-states: here the input's first row + 1.
            history_vmem[...] = jnp.broadcast_to(
                history_vmem[0:1] + 1, history_vmem.shape
            )
            state_vmem[...] = jnp.broadcast_to(state_vmem[0:1] + 1, state_vmem.shape)
            stream.release(index)
        stream.finish()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    firsts_history, firsts_state, history_out, state_out = pl.pallas_call(
        body,
        out_shape=(
            jax.ShapeDtypeStruct((chunks, *history.shape[1:]), history.dtype),
            jax.ShapeDtypeStruct((chunks, *state.shape[1:]), state.dtype),
            jax.ShapeDtypeStruct(history_posts.shape, history_posts.dtype),
            jax.ShapeDtypeStruct(state_posts.shape, state_posts.dtype),
        ),
        input_output_aliases={4: 2, 5: 3},
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm] * 4,
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 2 + [hbm] * 2,
            scratch_shapes=(
                pltpu.VMEM((3, chunk, *history.shape[1:]), history.dtype),
                pltpu.VMEM((3, chunk, *state.shape[1:]), state.dtype),
                pltpu.SemaphoreType.DMA((3, 2)),
                pltpu.SemaphoreType.DMA((3, 2)),
            ),
        ),
    )(slots, post_sources, history, state, history_posts, state_posts)
    expected_history = (history_posts[2] if post_history else history[3], history[5])
    np.testing.assert_array_equal(
        np.asarray(firsts_history[0]), np.asarray(expected_history[0])
    )
    np.testing.assert_array_equal(
        np.asarray(firsts_history[1]), np.asarray(expected_history[1])
    )
    np.testing.assert_array_equal(
        np.asarray(firsts_state[0]), np.asarray(state_posts[2])
    )
    np.testing.assert_array_equal(np.asarray(firsts_state[1]), np.asarray(state[5]))
    for index in range(chunks):
        written = slice(index * chunk, (index + 1) * chunk)
        np.testing.assert_array_equal(
            np.asarray(history_out[written]),
            np.broadcast_to(np.asarray(firsts_history[index] + 1), (chunk, 3, 8, 128)),
        )
        np.testing.assert_array_equal(
            np.asarray(state_out[written]),
            np.broadcast_to(np.asarray(firsts_state[index] + 1), (chunk, 2, 8, 128)),
        )


def test_settle_commits_the_conv_rows_the_verify_committed(interpret):
    """DecodeOps.settle_states' commit of a chained verify's convolution rows
    (paged._commit_selected_rows_pipelined with both banks) writes the bytes the
    unchained verify's paged.commit_selected_conv_rows writes, null slots skipped,
    and the recurrent rows paged.commit_selected_recurrent_rows writes."""
    rng = np.random.default_rng(7)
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
    targets = jnp.asarray([3, 0, 6, 4, 1, 5], jnp.int32)  # 0 and 4: null slots
    sources = jnp.asarray([2, 7, 9, 3, 15, 12], jnp.int32)
    settled = paged._commit_selected_rows_pipelined(
        conv_slots, recurrent_slots, conv, recurrent, targets, sources, 4
    )
    committed = (
        paged.commit_selected_conv_rows(conv_slots, conv, targets, sources, 4),
        paged.commit_selected_recurrent_rows(
            recurrent_slots, recurrent, targets, sources, 4
        ),
    )
    for expected, actual in zip(committed, settled, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
