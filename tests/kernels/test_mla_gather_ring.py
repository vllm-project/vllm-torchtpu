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
"""`dsa_gather_native_sc(in_buffers=...)`: the native-SC gather with several
atoms' row gathers in flight returns the same rows, byte for byte, as the
double-buffered pipeline and the host gather: live-bounded (the served decode
bucket's 30 of 32 batches), padded and packed rope, the packed rope output,
linear indices, the DCP pad skip, and the in-gather KV write with early DMA
(both caches compared too)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout, native_sc_gather

pytestmark = pytest.mark.tpu_test

PAGES, PAGE_SIZE = 64, 1024
TOKENS, TOPK = 16, 2048
COUNT = TOKENS * TOPK
LIVE = 30 * 1024


def _require_tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("native-SC gather requires a TPU SparseCore")


def _caches(packed_rope, seed):
    rng = np.random.default_rng(seed)
    nope_u8 = rng.integers(0, 256, (PAGES, PAGE_SIZE, 4, 128), np.uint8)
    rope_u8 = rng.integers(0, 0x7E, (PAGES, PAGE_SIZE // 4, 4, 128), np.uint8)
    rope_u8[..., 64:] = 0
    nope = native_sc_cache_layout.pack_nope(nope_u8)
    flat_rope_u8 = rope_u8.reshape(-1, 128)
    if packed_rope:
        rope = native_sc_cache_layout.pack_rope_packed(
            flat_rope_u8[:, :64].reshape(PAGES, PAGE_SIZE, 64)
        )
    else:
        rope = native_sc_cache_layout.pack_rope_banded(rope_u8)
    return nope, rope, flat_rope_u8, rng


def _gather(nope, rope, indices, buffers, **kw):
    return jax.block_until_ready(
        native_sc_gather.dsa_gather_native_sc(
            jnp.asarray(nope),
            jnp.asarray(rope),
            jnp.asarray(indices),
            out_size=COUNT,
            atoms_per_batch=16,
            in_buffers=buffers,
            **kw,
        )
    )


@pytest.mark.parametrize("buffers", [4, 8])
@pytest.mark.parametrize(
    "case",
    ["live", "live_linear", "packed_rope", "packed_out", "dcp_pad", "full"],
)
def test_ring_matches_pipeline_and_host(case, buffers):
    _require_tpu()
    packed = case in ("packed_rope", "packed_out")
    nope, rope, flat_rope_u8, rng = _caches(packed, seed=sum(map(ord, case)))
    flat = rng.integers(0, PAGES * PAGE_SIZE, COUNT, dtype=np.int32)
    kw = dict(packed_rope=packed, packed_out=case == "packed_out")
    live = COUNT
    if case in ("live", "live_linear", "packed_rope", "packed_out"):
        live = LIVE
        kw.update(num_live_indices=jnp.int32(LIVE), live_multiple=1024, early_dma=True)
    if case == "live_linear":
        kw["linear_indices"] = True
    if case == "dcp_pad":
        flat[5 * 1024 : 7 * 1024] = -1  # two whole pad batches, skipped
        kw["is_dcp_mode"] = True
    indices = flat.reshape(TOKENS, TOPK)
    ref = _gather(nope, rope, indices, 2, **kw)
    got = _gather(nope, rope, indices, buffers, **kw)
    rows = np.arange(live)
    if case == "dcp_pad":
        rows = rows[flat[:live] >= 0]
    per_group = native_sc_gather.ROPE_PACKING * (2 if kw["packed_out"] else 1)
    groups = np.arange(live // per_group)
    if case == "dcp_pad":
        groups = groups[flat[groups * per_group] >= 0]
    np.testing.assert_array_equal(np.asarray(got[0])[rows], np.asarray(ref[0])[rows])
    got_rope, ref_rope = np.asarray(got[1]), np.asarray(ref[1])
    np.testing.assert_array_equal(got_rope[groups], ref_rope[groups])
    flat_nope = native_sc_cache_layout.flatten_nope_rows(nope)
    np.testing.assert_array_equal(np.asarray(got[0])[rows], flat_nope[flat[rows]])
    if not kw["packed_out"] and case != "dcp_pad":
        expected = native_sc_cache_layout.pack_selected_rope_for_tc(
            flat_rope_u8[flat[:live]]
        )
        np.testing.assert_array_equal(got_rope[groups], expected[groups])


def test_ring_with_kv_write_matches_pipeline():
    """The served decode gather: KV write phase, early DMA, live bound, packed
    rope. Written rows sit among the gathered ones."""
    _require_tpu()
    nope, rope, _, rng = _caches(True, seed=7)
    flat = rng.integers(0, PAGES * PAGE_SIZE, COUNT, dtype=np.int32)
    t = 96
    dst = np.unique(flat[:LIVE:300])[:t].astype(np.int32)
    write = native_sc_gather.pack_write_rows(
        jnp.asarray(np.pad(dst, (0, t - dst.size), constant_values=-1)),
        jnp.asarray(rng.integers(0, 2**32, (t, 128), dtype=np.uint32)),
        jnp.asarray(rng.integers(0, 2**32, (t, 16), dtype=np.uint32)),
    )
    kw = dict(
        num_live_indices=jnp.int32(LIVE),
        live_multiple=1024,
        early_dma=True,
        packed_rope=True,
        kv_write=write,
    )
    indices = flat.reshape(TOKENS, TOPK)
    ref = _gather(nope, rope, indices, 2, **kw)
    got = _gather(nope, rope, indices, 4, **kw)
    np.testing.assert_array_equal(np.asarray(got[0])[:LIVE], np.asarray(ref[0])[:LIVE])
    groups = LIVE // native_sc_gather.ROPE_PACKING
    np.testing.assert_array_equal(
        np.asarray(got[1])[:groups], np.asarray(ref[1])[:groups]
    )
    np.testing.assert_array_equal(np.asarray(got[2]), np.asarray(ref[2]))
    np.testing.assert_array_equal(np.asarray(got[3]), np.asarray(ref[3]))
    assert not np.array_equal(np.asarray(ref[2]), nope)  # the write landed


def test_ring_rejects_ragged_atom_groups():
    with pytest.raises(ValueError, match="in_buffers=3"):
        native_sc_gather.dsa_gather_native_sc(
            jnp.zeros((1024, 128), jnp.uint32),
            jnp.zeros((256, 128), jnp.uint32),
            jnp.zeros((TOKENS, TOPK), jnp.int32),
            out_size=COUNT,
            atoms_per_batch=16,
            in_buffers=3,
        )


def _mark_dead(flat, rng, fraction):
    """`flat` with a random `fraction` of its 16-slot streams marked dead."""
    streams = flat.reshape(-1, native_sc_gather.NUM_LANES).copy()
    dead = rng.random(streams.shape[0]) < fraction
    streams[dead] = native_sc_gather.DEAD_STREAM
    return streams.reshape(-1), np.repeat(dead, native_sc_gather.NUM_LANES)


@pytest.mark.parametrize(
    "case",
    ["live", "live_ragged", "two_rounds", "full", "packed_out", "kv_write"],
)
def test_skip_dead_matches_ring_on_live_streams(case):
    """`skip_dead`: every row of a stream not marked dead (within the live bound)
    is the ring's row, byte for byte, whatever the owner each atom lands on."""
    _require_tpu()
    nope, rope, _, rng = _caches(True, seed=11 + len(case))
    flat = rng.integers(0, PAGES * PAGE_SIZE, COUNT, dtype=np.int32)
    marked, dead = _mark_dead(flat, rng, 0.4)
    live = {"live_ragged": 37 * 1024, "two_rounds": COUNT, "full": COUNT}.get(
        case, LIVE
    )
    kw = dict(
        linear_indices=True,
        packed_rope=True,
        packed_out=case == "packed_out",
        early_dma=case != "full",
    )
    if case != "full":
        kw.update(num_live_indices=jnp.int32(live), live_multiple=1024)
    if case == "kv_write":
        t = 96
        dst = np.unique(flat[:LIVE:300])[:t].astype(np.int32)
        kw["kv_write"] = native_sc_gather.pack_write_rows(
            jnp.asarray(np.pad(dst, (0, t - dst.size), constant_values=-1)),
            jnp.asarray(rng.integers(0, 2**32, (t, 128), dtype=np.uint32)),
            jnp.asarray(rng.integers(0, 2**32, (t, 16), dtype=np.uint32)),
        )
    ref = _gather(nope, rope, flat.reshape(TOKENS, TOPK), 4, **kw)
    got = _gather(nope, rope, marked.reshape(TOKENS, TOPK), 4, skip_dead=True, **kw)
    rows = np.flatnonzero(~dead[:live])
    np.testing.assert_array_equal(np.asarray(got[0])[rows], np.asarray(ref[0])[rows])
    # A stream's 16 tokens fill 4 rope quads; under packed_out row p of an
    # atom holds quads p and p + 8 (streams p // 4 and p // 4 + 2).
    stream_dead = dead[:live:16].reshape(-1, 4)
    if kw["packed_out"]:
        p = np.arange(native_sc_gather.PACKED_OUT_ROWS)
        group_dead = stream_dead[:, p // 4] | stream_dead[:, p // 4 + 2]
    else:
        group_dead = np.repeat(stream_dead, 4, axis=1)
    groups = np.flatnonzero(~group_dead.reshape(-1))
    np.testing.assert_array_equal(
        np.asarray(got[1])[groups], np.asarray(ref[1])[groups]
    )
    if case == "kv_write":
        np.testing.assert_array_equal(np.asarray(got[2]), np.asarray(ref[2]))
        np.testing.assert_array_equal(np.asarray(got[3]), np.asarray(ref[3]))


def test_skip_dead_does_not_gather_a_dead_stream():
    """Positive control: a stream marked dead whose index row is live elsewhere
    is not gathered (its output rows are not the cache rows)."""
    _require_tpu()
    nope, rope, _, rng = _caches(True, seed=29)
    flat = rng.integers(0, PAGES * PAGE_SIZE, COUNT, dtype=np.int32)
    marked = flat.copy()
    victim = 3 * 1024 + 5 * 64  # stream 0 of atom 5 of batch 3: a whole dead atom
    marked[victim : victim + 64] = native_sc_gather.DEAD_STREAM
    kw = dict(linear_indices=True, packed_rope=True, early_dma=True)
    ref = _gather(nope, rope, flat.reshape(TOKENS, TOPK), 4, **kw)
    got = _gather(nope, rope, marked.reshape(TOKENS, TOPK), 4, skip_dead=True, **kw)
    flat_nope = native_sc_cache_layout.flatten_nope_rows(nope)
    rows = np.arange(victim, victim + 64)
    np.testing.assert_array_equal(np.asarray(ref[0])[rows], flat_nope[flat[rows]])
    assert not np.array_equal(np.asarray(got[0])[rows], flat_nope[flat[rows]])
    keep = np.setdiff1d(np.arange(COUNT), rows)
    np.testing.assert_array_equal(np.asarray(got[0])[keep], np.asarray(ref[0])[keep])
    del ref, got


def test_skip_dead_rejects_the_pipeline():
    with pytest.raises(ValueError, match="skip_dead needs"):
        native_sc_gather.dsa_gather_native_sc(
            jnp.zeros((1024, 128), jnp.uint32),
            jnp.zeros((256, 128), jnp.uint32),
            jnp.zeros((TOKENS, TOPK), jnp.int32),
            out_size=COUNT,
            atoms_per_batch=16,
            linear_indices=True,
            skip_dead=True,
        )


def _atom_list(entries, owners=32, width=64):
    """i32[(owners + tail) * width]: entry q of `entries` in row q % owners."""
    lst = np.full((owners + native_sc_gather.ATOM_LIST_TAIL_ROWS, width), -1, np.int32)
    for q, e in enumerate(entries):
        lst[q % owners, q // owners] = e
    lst[owners:] = len(entries)
    return jnp.asarray(lst.reshape(-1))


@pytest.mark.parametrize("buffers", [4, 8])
@pytest.mark.parametrize("count", [0, 1, 37, 300, 512])
def test_atom_list_gathers_the_listed_streams(count, buffers):
    """`atom_list`: each listed atom's first `streams` streams are the ring's
    rows, byte for byte, in any order and count dealt over the owners, with
    the KV write (both caches); an unlisted atom and a stream past an entry's
    count are not gathered (positive controls)."""
    _require_tpu()
    nope, rope, _, rng = _caches(True, seed=41 + count + buffers)
    flat = rng.integers(0, PAGES * PAGE_SIZE, COUNT, dtype=np.int32)
    atoms = rng.permutation(COUNT // 64)[:count]
    streams = rng.integers(1, native_sc_gather.ROPE_PACKING + 1, count)
    t = 96
    dst = np.unique(flat[::300])[:t].astype(np.int32)
    kw = dict(
        linear_indices=True,
        packed_rope=True,
        early_dma=True,
        kv_write=native_sc_gather.pack_write_rows(
            jnp.asarray(np.pad(dst, (0, t - dst.size), constant_values=-1)),
            jnp.asarray(rng.integers(0, 2**32, (t, 128), dtype=np.uint32)),
            jnp.asarray(rng.integers(0, 2**32, (t, 16), dtype=np.uint32)),
        ),
    )
    ref = _gather(nope, rope, flat.reshape(TOKENS, TOPK), buffers, **kw)
    entries = atoms * native_sc_gather.ATOM_LIST_STREAM_SPAN + streams
    got = _gather(
        nope,
        rope,
        flat.reshape(TOKENS, TOPK),
        buffers,
        skip_dead=True,
        atom_list=_atom_list(entries),
        **kw,
    )
    lanes = native_sc_gather.NUM_LANES
    rows = np.concatenate(
        [a * 64 + np.arange(s * lanes) for a, s in zip(atoms, streams)]
    ).astype(np.int64)
    np.testing.assert_array_equal(np.asarray(got[0])[rows], np.asarray(ref[0])[rows])
    groups = np.unique(rows // native_sc_gather.ROPE_PACKING)
    np.testing.assert_array_equal(
        np.asarray(got[1])[groups], np.asarray(ref[1])[groups]
    )
    np.testing.assert_array_equal(np.asarray(got[2]), np.asarray(ref[2]))
    np.testing.assert_array_equal(np.asarray(got[3]), np.asarray(ref[3]))
    if count < COUNT // 64:
        unlisted = np.setdiff1d(np.arange(COUNT // 64), atoms)[0] * 64 + np.arange(64)
        assert not np.array_equal(
            np.asarray(got[0])[unlisted], np.asarray(ref[0])[unlisted]
        )
    short = np.flatnonzero(streams < native_sc_gather.ROPE_PACKING)
    if short.size:
        a, s = atoms[short[0]], streams[short[0]]
        past = a * 64 + s * lanes + np.arange(lanes)
        assert not np.array_equal(np.asarray(got[0])[past], np.asarray(ref[0])[past])


def test_atom_list_rejects_a_short_row():
    """Each owner reads its row up to its largest count plus the lookahead."""
    with pytest.raises(ValueError, match="atom_list must be"):
        native_sc_gather.dsa_gather_native_sc(
            jnp.zeros((1024, 128), jnp.uint32),
            jnp.zeros((256, 128), jnp.uint32),
            jnp.zeros((TOKENS, TOPK), jnp.int32),
            out_size=COUNT,
            atoms_per_batch=16,
            linear_indices=True,
            in_buffers=4,
            skip_dead=True,
            atom_list=_atom_list([], width=32),
        )
