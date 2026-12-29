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
"""dense_expert_moe_w8 against a per-expert JAX reference, on the CPU
interpreter at small shapes or on a TPU at Hy4-Flash's."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels.moe_dense_expert_w8 import (
    GATHER_TILE,
    dense_expert_moe_w8,
)


def _interpret() -> bool:
    return jax.default_backend() != "tpu"


def _shapes() -> tuple[int, int, int, int]:
    """(hidden, inter, local experts, top-k)."""
    if _interpret():
        return 256, 256, 8, 4
    return 1536, 1536, 64, 16


def _reference(x, ids, weights, live, start, w1, w2, s1, s2, limit):
    experts, inter, _ = w2.shape
    local = ids - start
    routed = (local >= 0) & (local < experts) & (live[:, None] != 0)
    out = jnp.zeros(x.shape, jnp.float32)
    for e in range(experts):
        c = jnp.sum(jnp.where(routed & (local == e), weights, 0), axis=1)[:, None]
        h = jnp.dot(
            x.astype(jnp.float32),
            w1[e].astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        h = h * s1[e, 0]
        gate, up = h[:, :inter], h[:, inter:]
        if limit is not None:
            gate = jnp.minimum(gate, limit)
            up = jnp.clip(up, -limit, limit)
        a = (jax.nn.silu(gate) * up).astype(jnp.bfloat16).astype(jnp.float32)
        y = jnp.dot(a, w2[e].astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
        y = (y * s2[e, 0]).astype(jnp.bfloat16).astype(jnp.float32)
        out += jnp.where(c != 0, y * c, 0)
    return out


def _inputs(tokens, rank, ranks, seed=0):
    hidden, inter, experts, topk = _shapes()
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((tokens, hidden)), jnp.bfloat16)
    ids = np.stack(
        [rng.choice(experts * ranks, topk, replace=False) for _ in range(tokens)]
    ).astype(np.int32)
    weights = rng.random((tokens, topk)).astype(np.float32)
    w1 = jnp.asarray(rng.standard_normal((experts, hidden, 2 * inter)) * 8).astype(
        jnp.float8_e4m3fn
    )
    w2 = jnp.asarray(rng.standard_normal((experts, inter, hidden)) * 8).astype(
        jnp.float8_e4m3fn
    )
    s1 = jnp.asarray(rng.random((experts, 1, 1, 2 * inter)) / (8 * hidden**0.5))
    s2 = jnp.asarray(rng.random((experts, 1, 1, hidden)) / (8 * inter**0.5))
    start = jnp.asarray([rank * experts], jnp.int32)
    return x, jnp.asarray(ids), jnp.asarray(weights), start, w1, w2, s1, s2


# 136 and 600 rows are more than one gather tile, and with the CPU shapes'
# 8 experts 600 rows are more than one tile of one expert's routes and more
# than one block of the rank prefix counts.
@pytest.mark.parametrize(
    "tokens,live_tokens,gather",
    [
        (16, 1, False),
        (16, 16, False),
        (64, 40, False),
        (16, 1, True),
        (136, 136, True),
        (600, 580, True),
    ],
)
# 0.5 clamps a good share of the gates and ups at these scales.
@pytest.mark.parametrize("limit", [None, 0.5])
def test_matches_reference(tokens, live_tokens, gather, limit):
    ranks = 1 if _interpret() else 8
    x, ids, weights, start, w1, w2, s1, s2 = _inputs(
        tokens, rank=3 % ranks, ranks=ranks
    )
    # Padding rows hold anything, NaN included: they must route nowhere.
    x = x.at[live_tokens:].set(jnp.nan)
    live = (jnp.arange(tokens) < live_tokens).astype(jnp.int32)
    got = dense_expert_moe_w8(
        x,
        ids,
        weights,
        live,
        start,
        w1,
        w2,
        s1,
        s2,
        swiglu_limit=limit,
        gather=gather,
        interpret=_interpret(),
    )
    want = _reference(x, ids, weights, live, start, w1, w2, s1, s2, limit)
    assert got.dtype == jnp.bfloat16
    got = np.asarray(got.astype(jnp.float32))
    assert not np.isnan(got).any()
    np.testing.assert_array_equal(got[live_tokens:], 0)
    np.testing.assert_allclose(got, np.asarray(want), rtol=2e-2, atol=2e-2)


def test_gathered_matches_dense_exactly():
    # The one-hot matmuls move rows exactly, and each row's expert output
    # does not depend on the other rows.
    ranks = 1 if _interpret() else 8
    x, ids, weights, start, w1, w2, s1, s2 = _inputs(136, rank=1, ranks=ranks)
    live = jnp.ones((136,), jnp.int32)
    args = (x, ids, weights, live, start, w1, w2, s1, s2)
    dense = dense_expert_moe_w8(*args, gather=False, interpret=_interpret())
    gathered = dense_expert_moe_w8(*args, gather=True, interpret=_interpret())
    np.testing.assert_array_equal(np.asarray(gathered), np.asarray(dense))


@pytest.mark.parametrize("tiles", [1, 3])
def test_gathered_fills_whole_tiles(tiles):
    # Every local expert gets exactly `tiles` tiles of routes, so a route
    # counted one row late would fall off the last tile.
    from vllm_torchtpu.kernels.moe_dense_expert_w8 import GATHER_TILE

    ranks = 1 if _interpret() else 8
    hidden, inter, experts, topk = _shapes()
    groups = experts // topk
    tokens = GATHER_TILE * groups * tiles
    x, _, weights, start, w1, w2, s1, s2 = _inputs(tokens, rank=1 % ranks, ranks=ranks)
    t = jnp.arange(tokens)[:, None]
    ids = (start + (t % groups) * topk + jnp.arange(topk)[None, :]).astype(jnp.int32)
    live = jnp.ones((tokens,), jnp.int32)
    args = (x, ids, weights, live, start, w1, w2, s1, s2)
    dense = dense_expert_moe_w8(*args, gather=False, interpret=_interpret())
    gathered = dense_expert_moe_w8(*args, gather=True, interpret=_interpret())
    np.testing.assert_array_equal(np.asarray(gathered), np.asarray(dense))


@pytest.mark.parametrize("gather", [False, True])
def test_no_local_routes_gives_zeros(gather):
    ranks = 1 if _interpret() else 8
    x, ids, weights, _, w1, w2, s1, s2 = _inputs(16, rank=0, ranks=ranks, seed=2)
    experts = w2.shape[0]
    start = jnp.asarray([experts * ranks], jnp.int32)  # no id falls here
    live = jnp.ones((16,), jnp.int32)
    got = dense_expert_moe_w8(
        x,
        ids,
        weights,
        live,
        start,
        w1,
        w2,
        s1,
        s2,
        gather=gather,
        interpret=_interpret(),
    )
    np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), 0)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "tokens, global_experts, gather",
    [
        (8, 512, False),  # decode: 8 * 16 / 512 routes, about 0.25 per expert
        (64, 64, False),  # one rank: every expert routed to
        (1024, 512, True),  # prefill: 32 routes per expert, one tile each
        (2048, 64, True),  # one rank: 512 routes per expert, four tiles
    ],
)
def test_estimates_the_experts_even_routing_reaches(tokens, global_experts, gather):
    hidden, inter, experts, topk = 1536, 1536, 64, 16
    *_, start, w1, w2, s1, s2 = _inputs(8, rank=0, ranks=8)
    x = jnp.zeros((tokens, hidden), jnp.bfloat16)
    ids = jnp.zeros((tokens, topk), jnp.int32)
    weights = jnp.zeros((tokens, topk), jnp.float32)
    live = jnp.ones((tokens,), jnp.int32)
    got = kernel_cost_estimates(
        lambda *a: dense_expert_moe_w8(
            *a, gather=gather, global_experts=None if global_experts == 64 else 512
        ),
        x,
        ids,
        weights,
        live,
        start,
        w1,
        w2,
        s1,
        s2,
    )[f"dense_expert_moe_w8_t{tokens}_e{experts}"]
    active = experts * (1 - (1 - topk / global_experts) ** tokens)
    if gather:
        tiles = max(active, tokens * topk * experts / global_experts / GATHER_TILE)
        rows = tiles * GATHER_TILE
        moves = 4 * tokens * hidden * rows  # one-hot matmuls in and out
    else:
        rows, moves = active * tokens, 0
    assert got["flops"] == round(6 * rows * hidden * inter + moves)
    assert got["transcendentals"] == round(rows * inter)
    expert = 3 * hidden * inter + 4 * (2 * inter + hidden)  # FP8 weights, scales
    small = 4 + tokens * (2 * hidden + 8 * topk + 4)  # start, x, ids, weights, live
    want = active * expert + small + 2 * tokens * hidden
    assert got["bytes_accessed"] == round(want)
