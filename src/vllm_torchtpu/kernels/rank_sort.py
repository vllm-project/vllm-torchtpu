# SPDX-License-Identifier: Apache-2.0
"""Stable sorts of a few dozen integers as compares, for decode-sized metadata.

TPU lowers an XLA sort of a short vector to a sort op, and every operand read
in sorted order to a gather, each a separate op on the step's serial chain.
``stable_rank`` computes each element's sorted position from one [N, N]
compare-and-count and ``take_ranked`` reads an operand in that order with a
compare-select-sum, both small fusions.
"""

import jax
import jax.numpy as jnp

# Above this many elements the [N, N] compares outgrow a sort; callers keep
# their sort beyond it.
RANK_SORT_MAX = 64


def stable_rank(keys: jax.Array) -> jax.Array:
    """Each element's position in a stable ascending sort of 1-D ``keys``."""
    i = jnp.arange(keys.size, dtype=jnp.int32)
    before = (keys[None, :] < keys[:, None]) | (
        (keys[None, :] == keys[:, None]) & (i[None, :] < i[:, None])
    )
    return jnp.sum(before, axis=1, dtype=jnp.int32)


def rank_hits(rank: jax.Array, rows: int | None = None) -> jax.Array:
    """``[rows, N]`` mask, ``hit[r, i]`` iff element ``i`` sorts to row ``r``;
    rows past N (``rows`` > N) hold no element, so `take_ranked` gives 0."""
    rows = rank.size if rows is None else rows
    return rank[None, :] == jnp.arange(rows, dtype=rank.dtype)[:, None]


def take_ranked(hit: jax.Array, x: jax.Array) -> jax.Array:
    """Integer ``x`` (sorted along axis 0) in sorted order: row ``r`` is the
    element ``hit`` places there. Each rank holds exactly one element, so the
    select-sum returns it bit for bit (and 0 on a row holding none)."""
    if not jnp.issubdtype(x.dtype, jnp.integer):
        raise TypeError(f"take_ranked reads integers only, not {x.dtype}")
    hit = hit.reshape(hit.shape + (1,) * (x.ndim - 1))
    return jnp.sum(jnp.where(hit, x[None], 0), axis=1, dtype=x.dtype)
