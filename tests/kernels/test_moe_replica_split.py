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
