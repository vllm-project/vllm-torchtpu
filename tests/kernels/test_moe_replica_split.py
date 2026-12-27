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
"""kernels/moe_replica_assign.py replica_split: large batches split each
replicated expert's routes between its copies (TPU_MOE_REPLICA_SPLIT_MIN_TOKENS)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels import moe_replica_assign as ra  # noqa: E402

E, EP, LOCAL, SLOTS, TOPK = 128, 8, 16, 18, 4


def _moves(rng):
    """Two replica slots per rank, each holding another rank's expert (at
    most one copy per expert), as moe_redundant placements do."""
    pairs, used = [], set()
    for j in range(SLOTS - LOCAL):
        for r in range(EP):
            e = int(rng.integers(E))
            while e in used or e // LOCAL == r:
                e = int(rng.integers(E))
            used.add(e)
            pairs += [e, r * SLOTS + LOCAL + j]
    return np.asarray(pairs, np.int32)


def _ids(rng, tokens, hot):
    """Skewed routing: `hot` experts take a large share of the picks."""
    p = np.ones(E)
    p[hot] = 40.0
    p /= p.sum()
    ids = np.stack([rng.choice(E, TOPK, replace=False, p=p) for _ in range(tokens)])
    ids[-37:] = -1  # skipped (padded) rows
    return ids.astype(np.int32)


def _rows(phys, slots):
    rank = phys[phys >= 0] // slots
    return np.bincount(rank, minlength=EP)


@pytest.mark.parametrize("tokens,seed", [(4096, 0), (8192, 1), (3000, 2)])
def test_split_keeps_experts_and_evens_rows(tokens, seed):
    rng = np.random.default_rng(seed)
    moves = _moves(rng)
    # Hot experts: some replicated, some not.
    hot = [int(moves[0]), int(moves[6]), 3, 70]
    ids = _ids(rng, tokens, hot)
    kw = dict(num_experts=E, ep=EP, local=LOCAL, slots=SLOTS)
    got = np.asarray(ra.replica_split(jnp.asarray(ids), jnp.asarray(moves), **kw))
    native = np.where(ids >= 0, ids // LOCAL * SLOTS + ids % LOCAL, -1)
    rep = dict(zip(moves[0::2].tolist(), moves[1::2].tolist()))
    # Each route is on its own expert's native copy or replica; -1 stays -1.
    on_rep = got != native
    assert (got[ids < 0] == -1).all()
    for e in np.unique(ids[on_rep]):
        assert e in rep and (got[on_rep & (ids == e)] == rep[e]).all()
        # The replica takes a tail of the expert's tokens, cut on a block.
        tok = np.nonzero((ids == e).any(1))[0]
        moved = np.nonzero((on_rep & (ids == e)).any(1))[0]
        first = moved.min()
        assert set(tok[tok >= first]) == set(moved)
        assert not (tok[tok < first] >= first // ra.SPLIT_BLOCK * ra.SPLIT_BLOCK).any()
    before, after = _rows(native, SLOTS), _rows(got, SLOTS)
    assert after.sum() == before.sum()
    assert after.max() < before.max()
    got_i = ra.replica_split(jnp.asarray(ids), jnp.asarray(moves), interpret=True, **kw)
    np.testing.assert_array_equal(np.asarray(got_i), got)


def test_split_without_lighter_copy_keeps_native():
    """Uniform routing over every expert gives no rank more rows: nothing
    moves."""
    rng = np.random.default_rng(3)
    moves = _moves(rng)
    ids = np.tile(np.arange(E, dtype=np.int32).reshape(-1, TOPK), (64, 1))
    kw = dict(num_experts=E, ep=EP, local=LOCAL, slots=SLOTS)
    got = np.asarray(ra.replica_split(jnp.asarray(ids), jnp.asarray(moves), **kw))
    np.testing.assert_array_equal(got, ids // LOCAL * SLOTS + ids % LOCAL)


@pytest.mark.parametrize("shift,moves_any", [(64, False), (250, False), (260, True)])
def test_split_take_rounds_to_nearest_round(shift, moves_any):
    """Half the home-vs-copy gap rounds to the nearest SPLIT_ROUND routes:
    under half a round moves nothing, just over it moves a whole round."""
    rng = np.random.default_rng(4)
    moves = _moves(rng)
    e0, r0 = int(moves[0]), int(moves[1]) // SLOTS
    third = next(r for r in range(EP) if r not in (e0 // LOCAL, r0))
    tokens = 4 * 1024
    ids = np.tile(np.arange(E, dtype=np.int32).reshape(-1, TOPK), (tokens // 32, 1))
    # Move `shift` routes from experts of a third rank to e0: home - copy =
    # shift (the copy's rank keeps its load), so half the gap is shift / 2.
    pool = [
        e for e in range(third * LOCAL, (third + 1) * LOCAL) if e // TOPK != e0 // TOPK
    ]
    left = shift
    for x in pool:
        rows = np.nonzero((ids == x).any(1))[0][:left]
        ids[rows] = np.where(ids[rows] == x, e0, ids[rows])
        left -= len(rows)
        if not left:
            break
    native = ids // LOCAL * SLOTS + ids % LOCAL
    kw = dict(num_experts=E, ep=EP, local=LOCAL, slots=SLOTS)
    got = np.asarray(ra.replica_split(jnp.asarray(ids), jnp.asarray(moves), **kw))
    moved = int((got[ids == e0] != native[ids == e0]).sum())
    if moves_any:  # e0's copy takes a round (in whole blocks); others may follow
        assert 0 < moved <= ra.SPLIT_ROUND
    else:
        assert (got == native).all()


@pytest.mark.parametrize("interpret", [False, True], ids=["reference", "kernel"])
@pytest.mark.parametrize("tokens,seed", [(8192, 5), (6144, 6), (4096, 7)])
def test_split_rows_is_the_split_of_one_ranks_rows(tokens, seed, interpret):
    """replica_split_rows, from every rank's routes in their gathered [ep,
    t * K] form and one rank's own [t, K], gives that rank's rows of
    replica_split: same cuts, same remap."""
    rng = np.random.default_rng(seed)
    moves = _moves(rng)
    ids = _ids(rng, tokens, [int(moves[0]), int(moves[6]), 3, 70])
    kw = dict(num_experts=E, ep=EP, local=LOCAL, slots=SLOTS, interpret=interpret)
    want = np.asarray(ra.replica_split(jnp.asarray(ids), jnp.asarray(moves), **kw))
    assert (want != np.where(ids >= 0, ids // LOCAL * SLOTS + ids % LOCAL, -1)).any()
    t = tokens // EP
    gathered = jnp.asarray(ids.reshape(EP, t * TOPK))
    for rank in range(EP):
        got = ra.replica_split_rows(
            gathered,
            jnp.asarray(ids[rank * t : (rank + 1) * t]),
            jnp.asarray([[rank]], jnp.int32),
            jnp.asarray(moves),
            **kw,
        )
        np.testing.assert_array_equal(
            np.asarray(got), want[rank * t : (rank + 1) * t], err_msg=f"rank {rank}"
        )


def _ring_hops():
    """Chip links between the ranks of 4 chips on a 2x2 grid in ring order,
    two cores a chip (ranks 2c, 2c + 1): 0 on a chip, 1 to a neighbour, 2
    to the diagonal chip."""
    chip = np.arange(EP) // 2
    d = np.abs(chip[:, None] - chip[None, :])
    return np.where(d == 0, 0, np.where(d == 2, 2, 1)).astype(np.int32)


def _walk_split_oracle(ids, moves, hops):
    """replica_split_rows with ``hops`` by loops: each copy, most routes
    first, takes SPLIT_WALK_TAKE_PERCENT of its rank's deficit
    (`_split_take`) or fewer routes from the end of its walk,
    which puts last the blocks whose owner it is fewer links from than the
    home rank, then orders by place inside the owner's range and by block."""
    T = ids.shape[0]
    nb = -(-T // ra.SPLIT_BLOCK)
    t, per = T // EP, max(nb // EP, 1)
    owner = [min(b * ra.SPLIT_BLOCK // t, EP - 1) for b in range(nb)]
    pairs = moves.reshape(-1, 2)
    blk = np.arange(T) // ra.SPLIT_BLOCK
    hist = np.array(
        [[(ids[blk == b] == e).sum() for e in pairs[:, 0]] for b in range(nb)]
    )
    load = np.bincount(ids[ids >= 0] // LOCAL, minlength=EP)
    phys = np.where(ids >= 0, ids // LOCAL * SLOTS + ids % LOCAL, -1)
    for i in sorted(range(len(pairs)), key=lambda i: (-hist[:, i].sum(), i)):
        e, p = pairs[i]
        h, r = e // LOCAL, p // SLOTS
        walk = sorted(
            range(nb), key=lambda b: (hops[h, owner[b]] - hops[r, owner[b]], b % per, b)
        )
        take = int(
            ra._split_take(
                jnp.int32(load[h]), jnp.int32(load[r]), ra.SPLIT_WALK_TAKE_PERCENT
            )
        )
        c = next(c for c in range(nb + 1) if hist[walk[c:], i].sum() <= take)
        moved = hist[walk[c:], i].sum()
        load[h] -= moved
        load[r] += moved
        taken = np.isin(blk, walk[c:])[:, None] & (ids == e)
        phys[taken] = p
    return phys


@pytest.mark.parametrize("interpret", [False, True], ids=["reference", "kernel"])
@pytest.mark.parametrize("tokens,seed", [(8192, 8), (6144, 9), (4096, 10), (3000, 11)])
def test_split_rows_walks_blocks_by_links(tokens, seed, interpret):
    """With chip links between the ranks, replica_split_rows cuts each
    copy's own walk of the blocks (the loop oracle), and the walk moves
    routes off the links: fewer link crossings than block order."""
    rng = np.random.default_rng(seed)
    moves = _moves(rng)
    ids = _ids(rng, tokens, [int(moves[0]), int(moves[6]), int(moves[12]), 3, 70])
    hops = _ring_hops()
    want = _walk_split_oracle(ids, moves, hops)
    kw = dict(num_experts=E, ep=EP, local=LOCAL, slots=SLOTS, interpret=interpret)
    t = tokens // EP
    gathered = jnp.asarray(ids.reshape(EP, t * TOPK))
    got = np.concatenate(
        [
            np.asarray(
                ra.replica_split_rows(
                    gathered,
                    jnp.asarray(ids[rank * t : (rank + 1) * t]),
                    jnp.asarray([[rank]], jnp.int32),
                    jnp.asarray(moves),
                    walk=(tuple(moves.tolist()), tuple(map(tuple, hops.tolist()))),
                    **kw,
                )
            )
            for rank in range(EP)
        ]
    )
    np.testing.assert_array_equal(got, want)
    plain = np.asarray(ra.replica_split(jnp.asarray(ids), jnp.asarray(moves), **kw))
    assert (got != plain).any()

    def crossings(phys):
        owner = (np.arange(tokens) // t)[:, None]
        rank = np.where(phys >= 0, phys // SLOTS, owner)
        return hops[rank, np.broadcast_to(owner, rank.shape)].sum()

    assert crossings(got) < crossings(plain)
