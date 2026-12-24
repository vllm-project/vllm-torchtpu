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
"""The held-row router's local routes (_local_routes_of_gathered and
_local_route_rows) against the replicated router's ownership and slot
placement, in interpret mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

pytestmark = pytest.mark.cpu_test

TOP_K = 16
LOCAL_EXPERTS = 28  # 896 experts over 32 ranks


def _reference(winners, probabilities, first_local_expert, live):
    """_route_hidden_states' loop over the selections, row by row."""
    rows = len(winners)
    experts = np.zeros((rows, TOP_K), np.int32)
    picked = np.zeros((rows, TOP_K), np.float32)
    counts = np.zeros(rows, np.int32)
    for row in range(rows):
        for selection in range(TOP_K):
            local = winners[row, selection] - first_local_expert
            if live[row] and 0 <= local < LOCAL_EXPERTS:
                experts[row, counts[row]] = local
                picked[row, counts[row]] = probabilities[row, selection]
                counts[row] += 1
    return experts, picked, counts


@pytest.mark.parametrize("rows", [32, 64])
@pytest.mark.parametrize("first_local_expert", [0, 364, 868])
def test_local_routes_match_the_replicated_router(rows, first_local_expert):
    rng = np.random.default_rng(rows + first_local_expert)
    # Each row's 16 distinct winners, biased toward this rank's experts so that
    # every slot count occurs.
    local = np.arange(first_local_expert, first_local_expert + LOCAL_EXPERTS)
    pool = np.concatenate([local, local, local, np.arange(896)])
    winners = np.stack(
        [rng.permutation(np.unique(rng.choice(pool, 64)))[:TOP_K] for _ in range(rows)]
    ).astype(np.int32)
    probabilities = rng.random((rows, TOP_K), np.float32)
    totals = probabilities.sum(axis=1, dtype=np.float32)
    live = rng.random(rows) < 0.9
    gathered = np.zeros((rows, 128), np.float32)
    gathered[:, :TOP_K] = winners
    gathered[:, TOP_K : 2 * TOP_K] = probabilities
    gathered[:, 2 * TOP_K] = totals

    def kernel(gathered_ref, live_ref, experts_ref, picked_ref, counts_ref, totals_ref):
        routes = decode_megakernel._local_routes_of_gathered(
            gathered_ref[...],
            TOP_K,
            first_local_expert,
            LOCAL_EXPERTS,
            lambda *unused: None,
            live_ref[:, 0] != 0,
        )
        experts, picked, counts, row_totals = routes
        experts_ref[...] = experts
        picked_ref[...] = picked
        counts_ref[...] = jnp.broadcast_to(counts[:, None], counts_ref.shape)
        totals_ref[...] = jnp.broadcast_to(row_totals[:, None], totals_ref.shape)

    outputs = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((rows, TOP_K), jnp.int32),
            jax.ShapeDtypeStruct((rows, TOP_K), jnp.float32),
            jax.ShapeDtypeStruct((rows, 128), jnp.int32),
            jax.ShapeDtypeStruct((rows, 128), jnp.float32),
        ),
        interpret=True,
    )(gathered, np.broadcast_to(live[:, None], (rows, 128)).astype(np.int32))
    experts, picked, counts, row_totals = map(np.asarray, outputs)

    want_experts, want_picked, want_counts = _reference(
        winners, probabilities, first_local_expert, live
    )
    assert want_counts.max() > 1 and (want_counts == 0).any()
    np.testing.assert_array_equal(experts, want_experts)
    assert np.array_equal(picked.view(np.uint32), want_picked.view(np.uint32))
    np.testing.assert_array_equal(counts[:, 0], want_counts)
    want_totals = np.where(live, totals, np.float32(1.0))
    assert np.array_equal(row_totals[:, 0].view(np.uint32), want_totals.view(np.uint32))


@pytest.mark.parametrize("rows", [32, 64, 96, 128])
@pytest.mark.parametrize("first_local_expert", [0, 364, 868])
def test_local_route_rows_match_the_replicated_router(rows, first_local_expert):
    """_local_route_rows (TOKENS_ON_LANES_ROUTE_SHAPES): moe's stored rows, the
    same bits as the replicated router's routes padded and broadcast."""
    rng = np.random.default_rng(rows + first_local_expert)
    local = np.arange(first_local_expert, first_local_expert + LOCAL_EXPERTS)
    pool = np.concatenate([local, local, local, np.arange(896)])
    winners = np.stack(
        [rng.permutation(np.unique(rng.choice(pool, 64)))[:TOP_K] for _ in range(rows)]
    ).astype(np.int32)
    probabilities = rng.random((rows, TOP_K), np.float32)
    totals = probabilities.sum(axis=1, dtype=np.float32)
    live = rng.random(rows) < 0.9
    gathered = np.zeros((rows, 128), np.float32)
    gathered[:, :TOP_K] = winners
    gathered[:, TOP_K : 2 * TOP_K] = probabilities
    gathered[:, 2 * TOP_K] = totals

    def kernel(gathered_ref, live_ref, experts_ref, picked_ref, counts_ref, totals_ref):
        route_rows = decode_megakernel._local_route_rows(
            gathered_ref[...],
            TOP_K,
            first_local_expert,
            LOCAL_EXPERTS,
            live_ref[:, 0] != 0,
        )
        refs = (experts_ref, picked_ref, counts_ref, totals_ref)
        for ref, value in zip(refs, route_rows):
            ref[...] = value

    outputs = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((rows, 128), jnp.int32),
            jax.ShapeDtypeStruct((rows, 128), jnp.float32),
            jax.ShapeDtypeStruct((rows, 128), jnp.int32),
            jax.ShapeDtypeStruct((rows, 128), jnp.float32),
        ),
        interpret=True,
    )(gathered, np.broadcast_to(live[:, None], (rows, 128)).astype(np.int32))
    experts, picked, counts, row_totals = map(np.asarray, outputs)

    want_experts, want_picked, want_counts = _reference(
        winners, probabilities, first_local_expert, live
    )
    assert want_counts.max() > 1 and (want_counts == 0).any()
    pad = ((0, 0), (0, 128 - TOP_K))
    np.testing.assert_array_equal(experts, np.pad(want_experts, pad))
    want_picked = np.pad(want_picked, pad)
    assert np.array_equal(picked.view(np.uint32), want_picked.view(np.uint32))
    want_counts = np.broadcast_to(want_counts[:, None], counts.shape)
    np.testing.assert_array_equal(counts, want_counts)
    want_totals = np.where(live, totals, np.float32(1.0))
    want_totals = np.broadcast_to(want_totals[:, None], row_totals.shape)
    assert np.array_equal(row_totals.view(np.uint32), want_totals.view(np.uint32))


@pytest.mark.parametrize("rows", [128, 192, 256])
@pytest.mark.parametrize("first_local_expert", [0, 364, 868])
def test_local_route_picks_hold_the_replicated_routes(rows, first_local_expert):
    """_local_route_picks (STREAM_ROUTE_PICK_SHAPES): each row's owned picks in pick
    order are the replicated router's slots, and its totals are the bits of
    _local_routes_from_pick_rows'."""
    rng = np.random.default_rng(rows + first_local_expert)
    local = np.arange(first_local_expert, first_local_expert + LOCAL_EXPERTS)
    pool = np.concatenate([local, local, local, np.arange(896)])
    winners = np.stack(
        [rng.permutation(np.unique(rng.choice(pool, 64)))[:TOP_K] for _ in range(rows)]
    ).astype(np.int32)
    probabilities = rng.random((rows, TOP_K), np.float32)
    live = rng.random(rows) < 0.9

    def kernel(winners_ref, picked_ref, live_ref, *out_refs):
        live_rows = live_ref[0, :] != 0
        local_experts = winners_ref[...] - first_local_expert
        picks = decode_megakernel._local_route_picks(
            local_experts, picked_ref[...], LOCAL_EXPERTS, live_rows
        )
        slot_totals = decode_megakernel._local_routes_from_pick_rows(
            local_experts, picked_ref[...], LOCAL_EXPERTS, live_rows
        )[3]
        for ref, value in zip(out_refs, (*picks, slot_totals[None, :])):
            ref[...] = value

    k_rows = (TOP_K, rows)
    outputs = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(k_rows, jnp.int32),
            jax.ShapeDtypeStruct(k_rows, jnp.float32),
            jax.ShapeDtypeStruct(k_rows, jnp.int32),
            jax.ShapeDtypeStruct((1, rows), jnp.float32),
            jax.ShapeDtypeStruct((1, rows), jnp.float32),
        ),
        interpret=True,
    )(
        winners.T.copy(),
        probabilities.T.copy(),
        np.broadcast_to(live, (8, rows)).astype(np.int32),
    )
    experts, picked, owned, totals, slot_totals = map(np.asarray, outputs)

    want_experts, want_picked, want_counts = _reference(
        winners, probabilities, first_local_expert, live
    )
    assert want_counts.max() > 1 and (want_counts == 0).any()
    np.testing.assert_array_equal(experts, winners.T - first_local_expert)
    for row in range(rows):
        mine = owned[:, row] != 0
        assert mine.sum() == want_counts[row]
        count = want_counts[row]
        np.testing.assert_array_equal(experts[mine, row], want_experts[row, :count])
        assert np.array_equal(
            picked[mine, row].view(np.uint32), want_picked[row, :count].view(np.uint32)
        )
    assert np.array_equal(totals.view(np.uint32), slot_totals.view(np.uint32))


def test_held_route_peers_hold_every_block_once():
    """Each rank's peers and its own pair hold the eight row blocks once, block
    ``pair * 2 + group`` being the MoE input's: _dp_moe_row_pieces' finish stores
    out block ``p * 2 + d`` from wire slot (o, k) = (group ^ d, pair ^ p), which
    holds the rows of rank ``rank ^ 2k ^ MOE_ROWS_CROSS_PEER * o`` (a local peer's,
    the cross peer's, or one forwarded by a local peer from its cross peer)."""

    def block(rank):
        return (rank % 8) // 2 * 2 + rank // 16

    cross = decode_megakernel.MOE_ROWS_CROSS_PEER
    for rank in range(32):
        peers = [rank ^ offset for offset in decode_megakernel.HELD_ROUTE_PEERS]
        assert all(peer % 2 == rank % 2 for peer in peers)
        assert sorted(block(r) for r in [rank, *peers]) == list(range(8))
        group, pair = rank // 16, (rank % 8) // 2
        for d in range(2):
            for p in range(4):
                source = rank ^ (2 * (pair ^ p)) ^ (cross * (group ^ d))
                assert block(source) == p * 2 + d
