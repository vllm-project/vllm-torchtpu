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
from jax.experimental.pallas import tpu as pltpu

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels.moe_dense_expert_w8 import (
    GATHER_ROWS,
    GATHER_TILE,
    MAX_TOKENS,
    dense_expert_moe_w8,
    fits_vmem,
)

# Each value test runs on the CPU lane (the interpreter, small shapes, 2
# ranks) and, marked, on the TPU lane (compiled, Hy4-Flash's shapes, 8 ranks).
LANES = pytest.mark.parametrize(
    "lane", ["any", pytest.param("tpu", marks=pytest.mark.tpu_test)]
)


def _interpret() -> bool:
    return jax.default_backend() != "tpu"


def _ranks(lane: str) -> int:
    if lane == "tpu" and _interpret():
        pytest.skip("needs a TPU")
    return 2 if _interpret() else 8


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
@LANES
def test_matches_reference(tokens, live_tokens, gather, limit, lane):
    ranks = _ranks(lane)
    # Rank 1 of 2, or 3 of 8: its experts start past 0, and the other
    # ranks' routes are filtered out.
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
    assert np.any(got[:live_tokens] != 0)
    np.testing.assert_array_equal(got[live_tokens:], 0)
    np.testing.assert_allclose(got, np.asarray(want), rtol=2e-2, atol=2e-2)


@LANES
def test_gathered_matches_dense_exactly(lane):
    # The one-hot matmuls move rows exactly, and each row's expert output
    # does not depend on the other rows.
    ranks = _ranks(lane)
    x, ids, weights, start, w1, w2, s1, s2 = _inputs(136, rank=1 % ranks, ranks=ranks)
    live = jnp.ones((136,), jnp.int32)
    args = (x, ids, weights, live, start, w1, w2, s1, s2)
    dense = dense_expert_moe_w8(*args, gather=False, interpret=_interpret())
    gathered = dense_expert_moe_w8(*args, gather=True, interpret=_interpret())
    assert np.any(np.asarray(dense.astype(jnp.float32)) != 0)
    np.testing.assert_array_equal(np.asarray(gathered), np.asarray(dense))


@LANES
def test_a_nan_in_a_live_row_stays_with_its_token(lane):
    """A live token with a NaN hidden value: the gathered way zeros it
    before its one-hot matmuls, so every other token's output stays finite
    and equals the dense way's."""
    ranks = _ranks(lane)
    x, ids, weights, start, w1, w2, s1, s2 = _inputs(136, rank=1 % ranks, ranks=ranks)
    x = x.at[5, 3].set(jnp.nan)
    live = jnp.ones((136,), jnp.int32)
    args = (x, ids, weights, live, start, w1, w2, s1, s2)
    dense = np.asarray(
        dense_expert_moe_w8(*args, gather=False, interpret=_interpret()), np.float32
    )
    gathered = np.asarray(
        dense_expert_moe_w8(*args, gather=True, interpret=_interpret()), np.float32
    )
    others = np.arange(136) != 5
    assert np.isfinite(gathered).all()
    np.testing.assert_array_equal(gathered[others], dense[others])


@pytest.mark.parametrize("tiles", [1, 3])
@LANES
def test_gathered_fills_whole_tiles(tiles, lane):
    # Every local expert gets exactly `tiles` tiles of routes, so a route
    # counted one row late would fall off the last tile.
    ranks = _ranks(lane)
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
@LANES
def test_no_local_routes_gives_zeros(gather, lane):
    ranks = _ranks(lane)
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


@pytest.mark.parametrize("tokens", [GATHER_ROWS, GATHER_ROWS + 8])
@LANES
def test_default_way_switches_above_gather_rows(tokens, lane):
    """`gather=None`, as production calls it: the dense way up to
    `GATHER_ROWS` tokens, the gathered way above."""
    ranks = _ranks(lane)
    x, ids, weights, start, w1, w2, s1, s2 = _inputs(tokens, rank=1, ranks=ranks)
    live = jnp.ones((tokens,), jnp.int32)
    args = (x, ids, weights, live, start, w1, w2, s1, s2)
    default = dense_expert_moe_w8(*args, interpret=_interpret())
    way = dense_expert_moe_w8(
        *args, gather=tokens > GATHER_ROWS, interpret=_interpret()
    )
    np.testing.assert_array_equal(np.asarray(default), np.asarray(way))


@pytest.mark.tpu_test
@pytest.mark.parametrize("gather", [False, True])
def test_matches_reference_at_the_largest_token_count(gather):
    """`MAX_TOKENS` at Hy4-Flash's shapes, compiled: on a chip whose VMEM
    can't hold its buffers (a v7x) the kernel refuses it instead."""
    hidden, inter, experts, _ = _shapes()
    tokens = MAX_TOKENS if gather else GATHER_ROWS
    x, ids, weights, start, w1, w2, s1, s2 = _inputs(tokens, rank=3, ranks=8)
    live = jnp.ones((tokens,), jnp.int32)
    args = (x, ids, weights, live, start, w1, w2, s1, s2)
    vmem = pltpu.get_tpu_info().vmem_capacity_bytes
    if not fits_vmem(tokens, hidden, inter, experts, gather, vmem):
        with pytest.raises(NotImplementedError, match="buffers for"):
            dense_expert_moe_w8(*args, gather=gather)
        return
    got = dense_expert_moe_w8(*args, swiglu_limit=0.5, gather=gather)
    want = _reference(x, ids, weights, live, start, w1, w2, s1, s2, 0.5)
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want), rtol=2e-2, atol=2e-2
    )


def test_hy4_flash_fits_a_v6e_up_to_the_largest_token_count():
    v6e, v7x = 128 * 2**20, 64 * 2**20
    assert fits_vmem(MAX_TOKENS, 1536, 1536, 64, True, v6e)
    assert fits_vmem(GATHER_ROWS, 1536, 1536, 64, False, v7x)
    assert not fits_vmem(MAX_TOKENS, 1536, 1536, 64, True, v7x)


@pytest.mark.parametrize(
    "tokens, hidden, inter, scales, match",
    [
        (12, 256, 256, True, "not a multiple of 8"),
        (MAX_TOKENS + 8, 256, 256, True, "not a multiple of 8"),
        (16, 256, 128, True, "do not match"),
        (16, 256, 256, False, "per output channel"),
    ],
)
def test_rejects_shapes_it_does_not_take(tokens, hidden, inter, scales, match):
    experts, topk = 8, 4
    x = jax.ShapeDtypeStruct((tokens, 256), jnp.bfloat16)
    ids = jax.ShapeDtypeStruct((tokens, topk), jnp.int32)
    weights = jax.ShapeDtypeStruct((tokens, topk), jnp.float32)
    live = jax.ShapeDtypeStruct((tokens,), jnp.int32)
    start = jax.ShapeDtypeStruct((1,), jnp.int32)
    w1 = jax.ShapeDtypeStruct((experts, hidden, 2 * inter), jnp.float8_e4m3fn)
    w2 = jax.ShapeDtypeStruct((experts, 256, hidden), jnp.float8_e4m3fn)
    s1 = jax.ShapeDtypeStruct((experts, 1, 1, 2 * inter if scales else 1), jnp.float32)
    s2 = jax.ShapeDtypeStruct((experts, 1, 1, hidden), jnp.float32)
    with pytest.raises(NotImplementedError, match=match):
        jax.eval_shape(
            lambda *a: dense_expert_moe_w8(*a, interpret=True),
            x,
            ids,
            weights,
            live,
            start,
            w1,
            w2,
            s1,
            s2,
        )
