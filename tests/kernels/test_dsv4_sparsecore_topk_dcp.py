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
"""Tests for `sparsecore_topk_dcp`, the top-k over rows split across DCP ranks.

The contract is exact and deterministic, so the reference is too: the union of
the ranks' outputs is the top-k of the whole row, with ties at the k-th score
taken in (rank, column) order. Rows are drawn so that each path of the kernel
runs: several rows per subcore, one, padding rows no rank sees, and parts
longer than tile memory, which are streamed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk_dcp import (
    COMPACT_CAP,
    LANES,
    MIN_COMPACT_CAP,
    ROW_WORDS,
    TILE_RESERVE_WORDS,
    _compact_cap,
    _scratch_words,
    score_keys,
    sparsecore_topk_dcp,
)

pytestmark = pytest.mark.tpu_test

P = jax.sharding.PartitionSpec
AXIS = "dcp"


def _need_devices(dcp_size):
    if len(jax.devices()) < dcp_size:
        pytest.skip(f"needs {dcp_size} devices, have {len(jax.devices())}")


def _run(
    scores, lengths, k, lanes=False, spread_pick=False, keys_in=False, compact=None
):
    """scores f32[dcp, b, n], lengths i32[dcp, b] -> i32[dcp, b, k].

    `lanes` puts a leading size-1 axis on the mesh, as the served DCP mesh
    carries for the TP lanes DCP does not shard over. `spread_pick` has every
    subcore of the owner rank pick its share of the owned rows. `keys_in`
    hands the kernel `score_keys` of the scores instead. `compact` is passed
    through (None: the env default).
    """
    dcp_size = scores.shape[0]
    devices = np.array(jax.devices()[:dcp_size])
    if lanes:
        mesh = jax.sharding.Mesh(devices.reshape(1, dcp_size), ("lane", AXIS))
    else:
        mesh = jax.sharding.Mesh(devices, (AXIS,))

    def local(s, ln, bounds):
        s = s[0]
        if keys_in:
            s = score_keys(jax.lax.bitcast_convert_type(s, jnp.int32))
        return sparsecore_topk_dcp(
            s,
            k,
            ln[0],
            bounds,
            dcp_size=dcp_size,
            axis_name=AXIS,
            spread_pick=spread_pick,
            keys_in=keys_in,
            compact=compact,
        )[None]

    fn = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(AXIS), P(AXIS), P()),
            out_specs=P(AXIS),
            check_vma=False,
        )
    )
    bounds = lengths.max(axis=0)
    return np.asarray(
        fn(jnp.asarray(scores), jnp.asarray(lengths), jnp.asarray(bounds))
    )


def _expected(scores, lengths, k):
    """The ranks' expected column sets: top-k, ties in (rank, column) order."""
    dcp_size, b, _ = scores.shape
    want = []
    for row in range(b):
        ranks = np.concatenate(
            [np.full(lengths[r, row], r) for r in range(dcp_size)]
        ).astype(np.int64)
        cols = np.concatenate([np.arange(lengths[r, row]) for r in range(dcp_size)])
        vals = np.concatenate(
            [scores[r, row, : lengths[r, row]] for r in range(dcp_size)]
        )
        keep = vals > -np.inf
        ranks, cols, vals = ranks[keep], cols[keep], vals[keep]
        top = np.lexsort((cols, ranks, -vals))[:k]
        want.append([set(cols[top][ranks[top] == r].tolist()) for r in range(dcp_size)])
    return want


def _check(out, scores, lengths, k):
    dcp_size, b, _ = scores.shape
    for row, sets in enumerate(_expected(scores, lengths, k)):
        for r in range(dcp_size):
            got = out[r, row]
            cols = got[got >= 0]
            assert (got[cols.size :] == -1).all(), f"row {row} rank {r}: not packed"
            assert set(cols.tolist()) == sets[r], (
                f"row {row} rank {r}: {len(sets[r] - set(cols.tolist()))} missing,"
                f" {len(set(cols.tolist()) - sets[r])} spurious"
            )


def _case(dcp_size, b, n, lo, hi, seed, levels=0, live=None):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(lo, hi + 1, size=(dcp_size, b)).astype(np.int32)
    if live is not None:
        lengths[:, live:] = 0
    if levels:
        # Few distinct values: the k-th score is shared by many entries.
        scores = rng.integers(0, levels, size=(dcp_size, b, n)) / levels
    else:
        scores = rng.standard_normal((dcp_size, b, n))
    scores = scores.astype(np.float32)
    scores[rng.random(scores.shape) < 0.01] = -np.inf
    return scores, np.minimum(lengths, n)


@pytest.mark.multichip
@pytest.mark.parametrize("keys_in", [False, True])
@pytest.mark.parametrize("spread_pick", [False, True])
@pytest.mark.parametrize("dcp_size", [2, 4, 8])
@pytest.mark.parametrize(
    "b,n,lo,hi,levels,live",
    [
        (64, 4096, 0, 4096, 0, None),  # many rows per subcore, some empty
        (64, 4096, 1000, 4096, 16, None),  # ties at the k-th score
        (96, 2048, 0, 300, 0, 40),  # under k entries; padding rows
        (16, 16384, 8000, 16384, 0, None),  # fewer rows than subcores
    ],
)
def test_matches_the_global_topk(
    dcp_size, b, n, lo, hi, levels, live, spread_pick, keys_in
):
    _need_devices(dcp_size)
    k = 512
    scores, lengths = _case(dcp_size, b, n, lo, hi, dcp_size, levels, live)
    out = _run(scores, lengths, k, spread_pick=spread_pick, keys_in=keys_in)
    _check(out, scores, lengths, k)


@pytest.mark.multichip
@pytest.mark.parametrize("b", [16, 64])
def test_mesh_with_a_lane_axis(b):
    """The served DCP mesh is (lane, dcp): peers are addressed on `AXIS` only."""
    dcp_size = 4
    _need_devices(dcp_size)
    scores, lengths = _case(dcp_size, b, 4096, 0, 4096, 9)
    _check(_run(scores, lengths, 512, lanes=True), scores, lengths, 512)


@pytest.mark.multichip
@pytest.mark.parametrize("keys_in", [False, True])
def test_parts_longer_than_tile_memory_are_streamed(keys_in):
    dcp_size = 2
    _need_devices(dcp_size)
    n = 2 * ROW_WORDS + 4096
    scores, lengths = _case(dcp_size, 4, n, ROW_WORDS + 1, n, 3)
    _check(_run(scores, lengths, 2048, keys_in=keys_in), scores, lengths, 2048)


def _streamed_case(dcp_size, b, seed, kind):
    """Parts longer than tile memory, drawn so that a part's survivors (its
    keys in the window or above it) fit COMPACT_CAP at level 1 ("normal"),
    only at a later level ("flat": most keys share two level-0 buckets), at
    level 1 on rank 0 and later on the others ("skew"), or never ("ties": four
    distinct scores).
    """
    rng = np.random.default_rng(seed)
    n = 2 * ROW_WORDS + 4096
    lengths = rng.integers(ROW_WORDS + 1, n + 1, size=(dcp_size, b)).astype(np.int32)
    lengths[1, 0] = 0  # a rank with nothing of a row
    lengths[0, 1] = 17  # a part shorter than one survivor vector
    normal = rng.standard_normal((dcp_size, b, n))
    flat = rng.uniform(1.0, 4.0, size=(dcp_size, b, n))
    scores = {
        "normal": normal,
        "flat": flat,
        "skew": np.concatenate([normal[:1], flat[1:]]),
        "ties": rng.integers(0, 4, size=(dcp_size, b, n)) / 4,
    }[kind].astype(np.float32)
    scores[rng.random(scores.shape) < 0.01] = -np.inf
    return scores, lengths


@pytest.mark.multichip
@pytest.mark.parametrize("kind", ["normal", "flat", "skew", "ties"])
@pytest.mark.parametrize(
    "dcp_size,spread_pick,keys_in",
    [(2, True, True), (2, False, False), (4, True, False)],
)
def test_compaction_is_bit_exact(dcp_size, spread_pick, keys_in, kind):
    """Compacted parts give the streamed parts' output, column order included."""
    _need_devices(dcp_size)
    k = 2048
    scores, lengths = _streamed_case(dcp_size, 40, 11 + dcp_size, kind)
    kw = dict(spread_pick=spread_pick, keys_in=keys_in)
    want = _run(scores, lengths, k, compact=False, **kw)
    got = _run(scores, lengths, k, compact=True, **kw)
    _check(got, scores, lengths, k)
    np.testing.assert_array_equal(got, want)


@pytest.mark.multichip
@pytest.mark.parametrize("kind", ["normal", "flat"])
def test_compaction_with_one_row_per_subcore(kind):
    """With at most 32 rows a pass holds one row per subcore, which is then
    also the last row: compacting it must not race the next level's
    prefetch of it."""
    _need_devices(2)
    k = 2048
    scores, lengths = _streamed_case(2, 16, 23, kind)
    want = _run(scores, lengths, k, compact=False, spread_pick=True, keys_in=True)
    got = _run(scores, lengths, k, compact=True, spread_pick=True, keys_in=True)
    _check(got, scores, lengths, k)
    np.testing.assert_array_equal(got, want)


def test_streamed_case_kinds_cover_both_sides_of_the_cap():
    """The "normal" parts' level-1 survivors fit COMPACT_CAP and the "flat"
    ones do not, so the test above compacts at level 1 and at later levels."""
    k = 2048
    for kind, fits in (("normal", True), ("flat", False)):
        scores, lengths = _streamed_case(2, 4, 3, kind)
        for row in range(2, 4):
            vals = np.concatenate([scores[r, row, : lengths[r, row]] for r in range(2)])
            kth = np.sort(vals[vals > -np.inf])[-k]
            # The level-0 bucket of a positive key: its top 8 bits.
            bucket = np.float32(kth).view(np.int32) >> 24
            part = scores[0, row, : lengths[0, row]].view(np.int32) >> 24
            kept = int((part >= bucket).sum())
            assert (kept <= COMPACT_CAP) == fits, (kind, row, kept)


@pytest.mark.parametrize("dcp_size", [2, 4, 8, 16])
@pytest.mark.parametrize("k", [512, 2048, 4096])
@pytest.mark.parametrize("b", [256, 4096])
def test_compaction_fits_tile_memory(b, k, dcp_size):
    """The survivor buffers are sized to what the other scratch leaves of a
    subcore's 512 KiB; compaction is off where too little is left, and where
    no part can be streamed."""
    tile_words = 512 * 1024 // 4
    cap = _compact_cap(b, 1 << 19, k, dcp_size, tile_words)
    assert cap == 0 or MIN_COMPACT_CAP <= cap <= COMPACT_CAP
    assert cap % LANES == 0
    used = _scratch_words(b, k, dcp_size) + (2 * (cap + LANES) if cap else 0)
    assert used + TILE_RESERVE_WORDS <= tile_words
    if (b, k, dcp_size) == (256, 2048, 2):
        assert cap == COMPACT_CAP  # the served prefill chunk
    assert _compact_cap(b, ROW_WORDS // 8, k, dcp_size, tile_words) == 0


@pytest.mark.multichip
def test_comparison_detects_a_wrong_index():
    """The check above must be able to fail."""
    dcp_size = 2
    _need_devices(dcp_size)
    k = 512
    scores, lengths = _case(dcp_size, 32, 2048, 1000, 2048, 5)
    out = _run(scores, lengths, k)
    _check(out, scores, lengths, k)
    bad = out.copy()
    row = bad[0, 0]
    unused = sorted(set(range(lengths[0, 0])) - set(row[row >= 0].tolist()))
    row[0] = unused[0]
    with pytest.raises(AssertionError):
        _check(bad, scores, lengths, k)
