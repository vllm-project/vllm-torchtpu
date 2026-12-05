# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the in-kernel all-reduce and all-gather (8 ranks)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import collectives

from .helpers import interpret_params, rank_mesh
from .references import collectives as collectives_ref

pytestmark = pytest.mark.cpu_test

RANKS = 8


@pytest.mark.parametrize("algorithm", collectives.ALGORITHMS)
@pytest.mark.parametrize("rows", [1, 8, 16])
def test_all_reduce_matches_reference(algorithm, rows):
    hidden = 1024
    spec = collectives.AllReduceSpec(rows=rows, hidden=hidden, algorithm=algorithm)
    call = collectives.all_reduce_call(
        rank_mesh(), spec, interpret=interpret_params(detect_races=True)
    )
    x = np.random.default_rng(rows).standard_normal((RANKS * rows, hidden), np.float32)
    # The wrapper scales the BF16 input by 1 / ranks before every all-reduce.
    wire = np.asarray(jnp.asarray(x).astype(jnp.bfloat16).astype(jnp.float32)) / RANKS
    expected = np.asarray(
        collectives_ref.reference_all_reduce(
            wire.reshape(RANKS, rows, hidden), algorithm
        ).astype(jnp.float32)
    )
    # Three calls alternate the slots; from the second call every rank sums
    # eight equal values scaled by 1 / 8, which reproduces the first result.
    for iterations in (1, 3):
        got = call(jnp.array([iterations], jnp.int32), jnp.asarray(x))
        got = np.asarray(got.astype(jnp.float32)).reshape(RANKS, rows, hidden)
        for rank in range(RANKS):
            np.testing.assert_array_equal(got[rank], expected)


def test_all_gather():
    rows, lanes = 8, 128
    spec = collectives.AllGatherSpec(rows=rows, lanes=lanes)
    call = collectives.all_gather_call(
        rank_mesh(), spec, interpret=interpret_params(detect_races=True)
    )
    x = jnp.arange(RANKS * rows * lanes, dtype=jnp.float32).reshape(-1, lanes)
    got = np.asarray(call(jnp.array([1], jnp.int32), x))
    got = got.reshape(RANKS, RANKS, rows, lanes)
    for rank in range(RANKS):
        np.testing.assert_array_equal(
            got[rank], np.asarray(x).reshape(RANKS, rows, lanes)
        )


@pytest.mark.parametrize("rows,pieces", [(32, 2), (64, 4)])
def test_mesh2d_row_pieces_match_reference(rows, pieces):
    """mesh2d with staggered row pieces gives the one-piece sums bit for bit."""
    hidden = 1024
    spec = collectives.AllReduceSpec(
        rows=rows, hidden=hidden, algorithm="mesh2d", pieces=pieces
    )
    call = collectives.all_reduce_call(
        rank_mesh(), spec, interpret=interpret_params(detect_races=True)
    )
    x = np.random.default_rng(rows).standard_normal((RANKS * rows, hidden), np.float32)
    wire = np.asarray(jnp.asarray(x).astype(jnp.bfloat16).astype(jnp.float32)) / RANKS
    expected = np.asarray(
        collectives_ref.reference_all_reduce(
            wire.reshape(RANKS, rows, hidden), "mesh2d"
        ).astype(jnp.float32)
    )
    for iterations in (1, 3):
        got = call(jnp.array([iterations], jnp.int32), jnp.asarray(x))
        got = np.asarray(got.astype(jnp.float32)).reshape(RANKS, rows, hidden)
        for rank in range(RANKS):
            np.testing.assert_array_equal(got[rank], expected)


@pytest.mark.parametrize(
    "algorithm,rows,pieces", [("mesh2d", 32, 2), ("hier", 16, 1), ("rsag", 8, 1)]
)
def test_handshake_scoped_buffers_match(algorithm, rows, pieces):
    """Buffers scoped to each call behind a handshake, one slot: the persistent
    two-slot results bit for bit, over repeated calls."""
    hidden = 1024
    spec = collectives.AllReduceSpec(
        rows=rows,
        hidden=hidden,
        algorithm=algorithm,
        pieces=pieces,
        slots=1,
        handshake=True,
    )
    call = collectives.all_reduce_call(
        rank_mesh(), spec, interpret=interpret_params(detect_races=True)
    )
    x = np.random.default_rng(rows).standard_normal((RANKS * rows, hidden), np.float32)
    wire = np.asarray(jnp.asarray(x).astype(jnp.bfloat16).astype(jnp.float32)) / RANKS
    expected = np.asarray(
        collectives_ref.reference_all_reduce(
            wire.reshape(RANKS, rows, hidden), algorithm
        ).astype(jnp.float32)
    )
    for iterations in (1, 3):
        got = call(jnp.array([iterations], jnp.int32), jnp.asarray(x))
        got = np.asarray(got.astype(jnp.float32)).reshape(RANKS, rows, hidden)
        for rank in range(RANKS):
            np.testing.assert_array_equal(got[rank], expected)


@pytest.mark.parametrize("algorithm", collectives.ALGORITHMS)
def test_meanwhile_runs_once_per_call(algorithm, monkeypatch):
    calls, made = [], []
    init = collectives.AllReduce.__init__

    def patched(self, *args):
        init(self, *args)
        made.append(self)
        self.meanwhile = lambda: calls.append(self)

    monkeypatch.setattr(collectives.AllReduce, "__init__", patched)
    spec = collectives.AllReduceSpec(rows=8, hidden=1024, algorithm=algorithm)
    call = collectives.all_reduce_call(
        rank_mesh(), spec, interpret=interpret_params(detect_races=True)
    )
    call.lower(jnp.array([1], jnp.int32), jnp.zeros((RANKS * 8, 1024), jnp.float32))
    assert made and calls == made


def test_shared_selection():
    assert collectives.default_algorithm(64) == "hier"
    assert collectives.default_algorithm(96) == "mesh2d"
    spec = collectives.AllReduceSpec.for_rows(384, 5120)
    assert (spec.algorithm, spec.pieces) == ("mesh2d", 4)


@pytest.mark.parametrize(
    "tree,owned,pieces",
    [
        ("mesh2d", 24, 0),  # 2 row pieces
        ("mesh2d", 24, 1),
        ("mesh2d", 48, 0),  # 3 row pieces
        ("mesh2d", 16, 0),
        ("hier", 8, 0),
        ("hier", 32, 0),  # 2 row pieces
    ],
)
def test_owner_reduce_scatter_all_gather_is_the_all_reduce(tree, owned, pieces):
    """Reduce-scatter to the owners, then all-gather: every rank holds the
    all-reduce's bits (the same sum tree), over repeated calls, with or
    without staggered row pieces; the reduce-scatter alone leaves each owner
    its rows of it."""
    hidden = 1024
    spec = collectives.OwnerRowsSpec(
        owned=owned, hidden=hidden, tree=tree, pieces=pieces
    )
    rows = spec.rows
    mesh = rank_mesh()
    x = np.random.default_rng(owned).standard_normal((RANKS * rows, hidden), np.float32)
    ar = collectives.AllReduceSpec(
        rows=rows, hidden=hidden, algorithm=tree, pieces=1, slots=1, handshake=True
    )
    rp = spec.owned_p
    live = np.concatenate([np.arange(o * rp, o * rp + owned) for o in range(RANKS)])
    for iterations in (1, 2):
        want = collectives.all_reduce_call(
            mesh, ar, interpret=interpret_params(detect_races=True)
        )(jnp.array([iterations], jnp.int32), jnp.asarray(x))
        got = collectives.owner_rows_call(
            mesh, spec, "rs+ag", interpret=interpret_params(detect_races=True)
        )(jnp.array([iterations], jnp.int32), jnp.asarray(x))
        # Owner blocks' padding rows are not reduced (rows of no owner).
        got = np.asarray(got.astype(jnp.float32)).reshape(RANKS, rows, hidden)
        want = np.asarray(want.astype(jnp.float32)).reshape(RANKS, rows, hidden)
        np.testing.assert_array_equal(got[:, live], want[:, live])
    rs = collectives.owner_rows_call(
        mesh, spec, "rs", interpret=interpret_params(detect_races=True)
    )(jnp.array([1], jnp.int32), jnp.asarray(x))
    want = collectives.all_reduce_call(
        mesh, ar, interpret=interpret_params(detect_races=True)
    )(jnp.array([1], jnp.int32), jnp.asarray(x))
    rs = np.asarray(rs.astype(jnp.float32)).reshape(RANKS, rows, hidden)
    want = np.asarray(want.astype(jnp.float32)).reshape(RANKS, rows, hidden)
    for rank in range(RANKS):
        block = slice(rank * rp, rank * rp + owned)
        np.testing.assert_array_equal(rs[rank, block], want[rank, block])
