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
"""The routing-table identities the fused EP MoE kernel derives rather than ships.

`shard_transport_tables_in_blocks` returns three tables that are the same array
as another it already returns, and the kernel used to have all of them
prefetched into SMEM. Each one is a blocking HBM->SMEM DMA at the head of every
call, on every layer, and the whole scalar prefetch has to fit in 1 MB -- which
it did not under tensor parallelism. So the kernel now takes one copy and
derives the rest.

That is only safe while the identities hold, and they hold for reasons that
live in `build_routing_tables`, not in the shard builders: `region_rows` is
`run_rows_aligned` reshaped, and `recv_base` is a cumsum of ALIGNED run
lengths. Either could reasonably be changed -- tracking true lengths instead of
aligned ones is an obvious future edit -- and the kernel would then address
remote arrivals at the wrong rows, silently, on a shard other than rank 0.
These tests are what would catch that.

The arrays run on CPU. They are `jnp` calls like any other, so on a TPU host
they would otherwise compile and execute on a chip to compute tables that are
pure index arithmetic; `_cpu_backend` below keeps them off it, which is worth
about 3x the wall clock of this file. It does NOT keep the process off the
accelerator -- `jax.devices("cpu")` goes through `backends()`, which builds a
client for every registered platform including TPU. Nothing here needs one, but
do not read the fixture as a claim that the chips stay free.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from vllm_torchtpu.kernels.fused_moe.v2 import host  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_backend():
    """Keep every array in this file off the accelerator."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


# One decode-sized and one prefill-sized geometry, both at the 397B expert
# layout the serving path uses (512 experts over 8 shards, top-10).
GEOMETRIES = [
    pytest.param(8, 64, 64, 10, id="decode_t64_ep8_g64"),
    pytest.param(8, 512, 64, 10, id="prefill_t512_ep8_g64"),
    pytest.param(4, 128, 32, 8, id="ep4_g32_topk8"),
]


def _routing_inputs(ep, t_local, g_local, topk, *, skew, seed):
    """Routing indices and builder arguments for one step.

    `skew` reproduces low concurrency, where only a few experts are selected at
    all and most runs are empty -- the case where the alignment padding and the
    empty-region predicates actually differ from the uniform case.
    """
    e_total = g_local * ep
    T = t_local * ep
    rng = np.random.default_rng(seed)
    if skew:
        hot = rng.choice(e_total, size=max(4, e_total // 12), replace=False)
        idx = rng.choice(hot, size=(T, topk))
    else:
        idx = rng.integers(0, e_total, (T, topk))
    capacity = 128
    stride = host.ragged_stride_bound(T, topk, e_total, capacity)
    block = host.routing_block(t_local, topk)
    return jnp.asarray(idx.astype(np.int32)), dict(
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        block=block,
        tile_m=capacity,
        shard_stride=stride,
    )


def _routing(ep, t_local, g_local, topk, *, skew, seed):
    idx, kwargs = _routing_inputs(ep, t_local, g_local, topk, skew=skew, seed=seed)
    return host.build_routing_tables(idx, **kwargs), kwargs["e_total"]


def _assert_arrays_equal(left, right, *, shard):
    assert len(left) == len(right)
    for i, (actual, expected) in enumerate(zip(left, right)):
        np.testing.assert_array_equal(
            np.asarray(actual),
            np.asarray(expected),
            err_msg=f"shard {shard}, table {i}",
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("seed", [0, 1])
def test_sharded_plan_produces_the_same_kernel_operands(
    ep, t_local, g_local, topk, skew, seed
):
    """The decomposed plan changes plan arithmetic, not kernel inputs."""
    idx, kwargs = _routing_inputs(ep, t_local, g_local, topk, skew=skew, seed=seed)
    whole = host.build_routing_tables(idx, **kwargs)
    e_total = kwargs["e_total"]
    stride = kwargs["shard_stride"]
    flat = np.asarray(idx)
    counts = np.stack(
        [
            np.bincount(
                flat[d * t_local : (d + 1) * t_local].reshape(-1), minlength=e_total
            )
            for d in range(ep)
        ]
    ).astype(np.int32)

    for me in range(ep):
        seen = []

        def all_gather_rows(row, seen=seen):
            seen.append(np.asarray(row))
            return jnp.asarray(counts)

        shard = host.build_routing_tables_sharded(
            idx, jnp.int32(me), all_gather_rows=all_gather_rows, **kwargs
        )
        assert len(seen) == 1
        np.testing.assert_array_equal(seen[0].reshape(-1), counts[me])
        np.testing.assert_array_equal(
            np.asarray(shard.pos),
            np.asarray(whole.arrival_row[me * t_local : (me + 1) * t_local]),
        )

        whole_rows = np.asarray(host.local_slab_rows(whole, me, shard_stride=stride))
        shard_rows = np.asarray(host.local_slab_rows(shard, me, shard_stride=stride))
        whole_live = whole_rows < stride
        shard_live = shard_rows < stride
        np.testing.assert_array_equal(whole_live, shard_live)
        np.testing.assert_array_equal(whole_rows[whole_live], shard_rows[shard_live])

        for builder in (
            host.shard_transport_tables_in_blocks,
            host.shard_push_tables_in_rows,
        ):
            _assert_arrays_equal(
                builder(whole, me, e_total=e_total, ep=ep),
                builder(shard, me, e_total=e_total, ep=ep),
                shard=me,
            )
        whole_experts = host.shard_expert_slabs(whole, me, e_total=e_total, ep=ep)
        shard_experts = host.shard_expert_slabs(shard, me, e_total=e_total, ep=ep)
        _assert_arrays_equal(whole_experts, shard_experts, shard=me)
        np.testing.assert_array_equal(
            np.asarray(host.shard_token_gather(whole, me, shard_stride=stride)),
            np.asarray(host.shard_token_gather(shard, me, shard_stride=stride)),
        )

        whole_visit = host.expert_visit_list(whole_experts[0], g_local)
        shard_visit = host.expert_visit_list(shard_experts[0], g_local)
        _assert_arrays_equal(whole_visit, shard_visit, shard=me)
        np.testing.assert_array_equal(
            np.asarray(
                host.shard_count_vector(
                    whole, whole_experts[0], me, e_total=e_total, ep=ep
                )
            ),
            np.asarray(
                host.shard_count_vector(
                    shard, shard_experts[0], me, e_total=e_total, ep=ep
                )
            ),
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_transport_tables_the_kernel_derives(ep, t_local, g_local, topk, skew, seed):
    """The three tables the kernel no longer prefetches equal the ones it does.

    Checked on every shard, not just rank 0: the builders slice by `me`, so an
    identity can hold at one shard and fail at another.
    """
    routing, e_total = _routing(ep, t_local, g_local, topk, skew=skew, seed=seed)
    for me in range(ep):
        (
            commit_start,
            commit_len,
            contrib_off,
            push_src,
            push_len,
            push_dst,
            _totals,
        ) = host.shard_transport_tables_in_blocks(
            routing, jnp.int32(me), e_total=e_total, ep=ep
        )
        true_rows, recv_row_off, _t = host.shard_push_tables_in_rows(
            routing, jnp.int32(me), e_total=e_total, ep=ep
        )
        del commit_start, true_rows

        np.testing.assert_array_equal(
            np.asarray(push_src),
            np.asarray(contrib_off),
            err_msg=f"push_src != contrib_off on shard {me}",
        )
        np.testing.assert_array_equal(
            np.asarray(push_len),
            np.asarray(commit_len),
            err_msg=f"push_len != commit_len on shard {me}; region_rows is no "
            "longer run_rows_aligned reshaped",
        )
        np.testing.assert_array_equal(
            np.asarray(push_dst) * host.ROWBLK,
            np.asarray(recv_row_off),
            err_msg=f"recv_row_off != push_dst * ROWBLK on shard {me}; "
            "recv_base no longer accumulates ALIGNED run lengths, so the "
            "kernel would push remote rows to the wrong offset",
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_expert_slab_runs_start_after_their_own_shard(ep, t_local, g_local, topk, skew):
    """An expert's runs tile its slab from the dest after its home shard round
    to the home shard itself, every plan alike, and each row sits inside its
    own (expert, dest) run."""
    idx, kwargs = _routing_inputs(ep, t_local, g_local, topk, skew=skew, seed=3)
    e_total = kwargs["e_total"]
    whole = host.build_routing_tables(idx, **kwargs)
    rows = np.asarray(whole.run_rows_aligned)
    start = np.asarray(whole.run_start_aligned)
    for e in range(e_total):
        order = [(e // g_local + 1 + k) % ep for k in range(ep)]
        np.testing.assert_array_equal(
            start[e, order], np.concatenate([[0], np.cumsum(rows[e, order])[:-1]])
        )
    flat = np.asarray(idx).reshape(-1)
    owner = np.arange(flat.size) // (t_local * topk)
    base = np.asarray(whole.expert_base)
    slab = np.asarray(whole.slab_row)
    for i in np.nonzero(flat < e_total)[0]:
        e, d = flat[i], owner[i]
        lo = base[e] + start[e, d]
        assert lo <= slab[i] < lo + rows[e, d], (i, e, d)
    for me in range(ep):
        shard = host.build_routing_tables_sharded(
            idx,
            jnp.int32(me),
            all_gather_rows=lambda row: jnp.asarray(
                np.stack(
                    [
                        np.bincount(
                            flat[d * t_local * topk : (d + 1) * t_local * topk],
                            minlength=e_total,
                        )
                        for d in range(ep)
                    ]
                ).astype(np.int32)
            ),
            **kwargs,
        )
        np.testing.assert_array_equal(np.asarray(shard.run_start_aligned), start)


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_receive_offsets_are_block_aligned(ep, t_local, g_local, topk, skew):
    """The premise of the derivation, stated on its own.

    `push_dst * ROWBLK` can only reconstruct a row offset while every receive
    offset is a whole number of blocks. If that stops being true the identity
    above fails too, but this says why in one line.
    """
    routing, e_total = _routing(ep, t_local, g_local, topk, skew=skew, seed=7)
    for me in range(ep):
        _tr, recv_row_off, _t = host.shard_push_tables_in_rows(
            routing, jnp.int32(me), e_total=e_total, ep=ep
        )
        rem = np.asarray(recv_row_off) % host.ROWBLK
        assert not rem.any(), (
            f"receive row offsets are not {host.ROWBLK}-row aligned on shard "
            f"{me}: {np.unique(rem)}"
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("all_padded", [False, True], ids=["partial", "all_padded"])
def test_padded_tokens_are_dropped_from_routing_tables(
    ep, t_local, g_local, topk, all_padded
):
    """Tokens with sentinel expert `e_total` add zero work and match across plans."""
    idx_jnp, kwargs = _routing_inputs(ep, t_local, g_local, topk, skew=False, seed=11)
    e_total = kwargs["e_total"]
    stride = kwargs["shard_stride"]
    idx = np.asarray(idx_jnp).copy()

    if all_padded:
        # Warmup (`_dummy_run`) marks every token on every shard as padded.
        idx[:, :] = e_total
    else:
        # Mark the second half of each shard's tokens as padded (`topk_idx = e_total`),
        # and mark shard 1 as completely padded (`0` active tokens).
        for d in range(ep):
            start = d * t_local if d == 1 else d * t_local + t_local // 2
            idx[start : (d + 1) * t_local, :] = e_total
    idx_padded = jnp.asarray(idx)

    whole = host.build_routing_tables(idx_padded, **kwargs)
    off_shard = host.off_shard_slab_row(stride, ep)

    # Every padded pair's slab_row must be the off-shard sentinel.
    padded_pair_mask = idx.reshape(-1) == e_total
    np.testing.assert_array_equal(
        np.asarray(whole.slab_row)[padded_pair_mask],
        np.full(padded_pair_mask.sum(), off_shard, dtype=np.int32),
    )
    if all_padded:
        np.testing.assert_array_equal(
            np.asarray(whole.run_rows), np.zeros((e_total, ep), dtype=np.int32)
        )
        np.testing.assert_array_equal(
            np.asarray(whole.expert_rows_aligned), np.zeros(e_total, dtype=np.int32)
        )
        np.testing.assert_array_equal(
            np.asarray(whole.recv_rows), np.zeros(ep, dtype=np.int32)
        )
    else:
        # Shard 1 has 0 valid tokens, so it sends 0 rows to every expert.
        np.testing.assert_array_equal(
            np.asarray(whole.run_rows)[:, 1], np.zeros(e_total, dtype=np.int32)
        )

    counts = np.stack(
        [
            np.bincount(
                idx[d * t_local : (d + 1) * t_local][
                    idx[d * t_local : (d + 1) * t_local] < e_total
                ],
                minlength=e_total,
            )
            for d in range(ep)
        ]
    ).astype(np.int32)

    for me in range(ep):
        shard = host.build_routing_tables_sharded(
            idx_padded,
            jnp.int32(me),
            all_gather_rows=lambda _row: jnp.asarray(counts),
            **kwargs,
        )
        np.testing.assert_array_equal(
            np.asarray(shard.pos),
            np.asarray(whole.arrival_row[me * t_local : (me + 1) * t_local]),
        )
        np.testing.assert_array_equal(
            np.asarray(shard.mirror_pos),
            np.asarray(whole.mirror_row[me * t_local : (me + 1) * t_local]),
        )
        whole_rows = np.asarray(host.local_slab_rows(whole, me, shard_stride=stride))
        shard_rows = np.asarray(host.local_slab_rows(shard, me, shard_stride=stride))
        whole_live = whole_rows < stride
        shard_live = shard_rows < stride
        np.testing.assert_array_equal(whole_live, shard_live)
        np.testing.assert_array_equal(whole_rows[whole_live], shard_rows[shard_live])
        for builder in (
            host.shard_transport_tables_in_blocks,
            host.shard_push_tables_in_rows,
            host.shard_expert_slabs,
        ):
            _assert_arrays_equal(
                builder(whole, me, e_total=e_total, ep=ep),
                builder(shard, me, e_total=e_total, ep=ep),
                shard=me,
            )
        np.testing.assert_array_equal(
            np.asarray(host.shard_token_gather(whole, me, shard_stride=stride)),
            np.asarray(host.shard_token_gather(shard, me, shard_stride=stride)),
        )
        whole_experts = host.shard_expert_slabs(whole, me, e_total=e_total, ep=ep)
        shard_experts = host.shard_expert_slabs(shard, me, e_total=e_total, ep=ep)
        whole_visit = host.expert_visit_list(whole_experts[0], g_local)
        shard_visit = host.expert_visit_list(shard_experts[0], g_local)
        _assert_arrays_equal(whole_visit, shard_visit, shard=me)
        if all_padded:
            assert int(np.asarray(whole_visit[1]).item()) == 0


@pytest.mark.parametrize("wire", [np.float32, jnp.bfloat16], ids=["mirror", "bf16"])
def test_combine_arrivals_isolates_nan_on_unrouted_padded_tokens(wire):
    """NaN arrival rows (and NaN mirror lanes) read by rows that route
    nowhere combine to exact zeros; routed rows are untouched."""
    from vllm_torchtpu.kernels.fused_moe.v2.layer import _combine_arrivals

    # Use t_local=8 so combine_step_tokens(t_local) is 0 and the XLA epilogue runs
    # on CPU without invoking the Pallas TPU combine kernel.
    t_local, topk, lane_blocks, lanes, tile_m = 8, 4, 2, 128, 128
    recv_rows = 32
    arrivals = np.ones((recv_rows, lane_blocks, lanes), dtype=np.float32)
    arrival_scales = np.ones((4, tile_m), dtype=np.float32)

    # Sentinel pairs receive `pos = mirror_pos =` their rank among sentinel pairs
    # within the routing block (`[0, block)`). Poison the entire range `[0, 16)`
    # that the 4 padded tokens (`4 * topk = 16` pairs) index into.
    sentinel_ranks = np.arange(4 * topk, dtype=np.int32).reshape(4, topk)
    arrivals[: 4 * topk] = np.nan
    arrival_scales[0, : 4 * topk] = np.nan

    pos = np.full((t_local, topk), 16, dtype=np.int32)
    mirror_pos = np.full((t_local, topk), 16, dtype=np.int32)
    topk_weights = np.full((t_local, topk), 0.25, dtype=np.float32)

    # Mark rows 4..7 as padded: pos and mirror_pos span [0, 16), topk_weights=0.0.
    pos[4:] = sentinel_ranks
    mirror_pos[4:] = sentinel_ranks
    topk_weights[4:] = 0.0

    out = np.asarray(
        _combine_arrivals(
            jnp.asarray(arrivals, dtype=wire),
            jnp.asarray(arrival_scales),
            jnp.asarray(pos),
            jnp.asarray(mirror_pos),
            jnp.asarray(topk_weights),
            jnp.bfloat16,
        )
    )
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:4].astype(np.float32), 1.0)
    np.testing.assert_array_equal(
        out[4:].astype(np.float32), np.zeros((4, lane_blocks * lanes), np.float32)
    )


@pytest.mark.parametrize("scoring_fn", ["softmax", "sigmoid", "sqrtsoftplus"])
def test_row_routes_rejects_nan_and_neg_inf_across_all_scoring_fns(scoring_fn):
    """Both NaN-masked rows and -inf replica-padded rows must return False."""
    from vllm_torchtpu.kernels.fused_moe.v2.layer import _apply_scoring_fn, _row_routes

    gate_l = jnp.asarray(
        [
            [0.5, -0.2, 1.1, 0.0],
            [np.nan, np.nan, np.nan, np.nan],
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [-np.inf, 0.0, -np.inf, -np.inf],
        ],
        dtype=jnp.float32,
    )
    scores = _apply_scoring_fn(gate_l, scoring_fn)
    routes = np.asarray(_row_routes(scores, gate_l))
    np.testing.assert_array_equal(routes, np.array([[True], [False], [False], [True]]))


def _presum_oracle(ids, w, ep, g_local, t_local):
    """`host.presum_absorbed` by loops: the pick a remote shard visits last
    (`expert_visit_list`'s key) absorbs the token's other picks there."""
    T, K = ids.shape
    e_total = ep * g_local
    owner = np.arange(T) // t_local
    live = (ids >= 0) & (ids < e_total)
    rows_by_dest = np.stack(
        [
            np.bincount(ids[owner == d][live[owner == d]], minlength=e_total)
            for d in range(ep)
        ]
    )
    rows = ((rows_by_dest + 1) // 2 * 2).sum(axis=0)
    key = np.arange(e_total) % g_local - rows * g_local
    absorbed = np.zeros((T, K), bool)
    absorber = np.tile(np.arange(K), (T, 1))
    for t in range(T):
        group = [
            k
            for k in range(K)
            if live[t, k] and w[t, k] != 0 and ids[t, k] // g_local != owner[t]
        ]
        for k in group:
            same = [
                j
                for j in group
                if j != k and ids[t, j] // g_local == ids[t, k] // g_local
            ]
            if same and max(key[ids[t, j]] for j in same) > key[ids[t, k]]:
                absorbed[t, k] = True
                absorber[t, k] = max(same, key=lambda j: key[ids[t, j]])
    return rows_by_dest.astype(np.int32), absorbed, absorber


def test_presum_refuses_a_topk_that_splits_routing_rows():
    """Pre-summing reads a token's picks along one routing-block row, so a
    topk that does not divide the (power-of-two) block is refused."""
    args = dict(num_tokens=8192, e_total=128 + 32, capacity=128, hidden=6144)
    assert host.presum_supported(topk=4, **args)
    assert host.presum_supported(topk=2, **args)
    assert not host.presum_supported(topk=3, **args)


# Chip-link hops between the shards of the served 2x2x1 EP mesh: shards 2c and
# 2c + 1 are one chip's cores, the four chips a ring (`host.mesh_wire_hops`).
_RING = ((0, 0), (0, 1), (1, 1), (1, 0))
SERVED_WIRE_HOPS = tuple(
    tuple(
        abs(_RING[i // 2][0] - _RING[j // 2][0])
        + abs(_RING[i // 2][1] - _RING[j // 2][1])
        for j in range(8)
    )
    for i in range(8)
)


def test_wire_hops_order_runs_farthest_chip_first_own_shard_last():
    """With link distances, a source's slab runs go farthest chip first and
    its own chip last, the sibling core ahead of itself; ties keep the dest
    after the source first."""
    for me in range(8):
        before = np.asarray(host.run_slot_order(jnp.int32(me), 8, SERVED_WIRE_HOPS))
        order = sorted(range(8), key=lambda d: before[:, d].sum())
        hops = [SERVED_WIRE_HOPS[me][d] for d in order]
        assert hops == sorted(hops, reverse=True), (me, order)
        assert order[-2:] == [me ^ 1, me], (me, order)
        assert np.asarray(host.run_slot_order(jnp.int32(me), 8)).sum(0).argmax() == me


def _assert_tile_entries(a_rows, slab_base, rows, tile_m, topk):
    """The kernel finds a tile's pre-sum entries by bisection from its cursor:
    those whose absorber row is in the tile are one contiguous run of the list
    and at most tile_m * (topk - 1) long."""
    for base, n in zip(slab_base, rows):
        for lo in range(int(base), int(base + n), tile_m):
            hi = min(lo + tile_m, int(base + n))
            (idx,) = np.nonzero((a_rows >= lo) & (a_rows < hi))
            if idx.size:
                assert idx[-1] - idx[0] + 1 == idx.size <= tile_m * (topk - 1)


@pytest.mark.parametrize("wire_hops", [None, SERVED_WIRE_HOPS], ids=["rot", "hops"])
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_presum_plan_moves_absorbed_rows_behind_the_pushed_ones(skew, wire_hops):
    """Pre-summed returns: each (expert, dest) run holds its pushed rows in
    token order, then its absorbed rows; the arrival positions, counts and
    push lengths cover only pushed rows; the run layout is unchanged; and the
    list names each absorbed row's slab row and its absorber's tile row, in
    the order the shard computes its tiles."""
    ep, g_local, t_local, K, tile_m = 8, 4, 64, 4, 128
    e_total, T = ep * g_local, ep * t_local
    rng = np.random.default_rng(7 + skew)
    p = rng.permutation(1.0 / np.arange(1, e_total + 1) ** (1.5 if skew else 0.0))
    ids = np.stack(
        [rng.choice(e_total, K, replace=False, p=p / p.sum()) for _ in range(T)]
    ).astype(np.int32)
    w = rng.uniform(0.1, 1.0, (T, K)).astype(np.float32)
    ids[3], w[3] = e_total, 0.0  # a row that routes nowhere
    w[9, 2] = 0.0  # a pick with no weight joins no group
    rows_by_dest, want_abs, want_absorber = _presum_oracle(ids, w, ep, g_local, t_local)
    block = host.routing_block(t_local, K)
    absorbed, offset, ratio, _ = host.presum_absorbed(
        jnp.asarray(ids.reshape(-1, block)),
        jnp.asarray(w.reshape(-1, block)),
        jnp.asarray(rows_by_dest),
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        topk=K,
    )
    absorbed = np.asarray(absorbed).reshape(T, K)
    absorber = np.arange(K)[None, :] + np.asarray(offset).reshape(T, K)
    with np.errstate(divide="ignore", invalid="ignore"):
        want_ratio = np.where(absorbed, w / np.take_along_axis(w, absorber, 1), 0)
    np.testing.assert_array_equal(
        np.asarray(ratio).reshape(T, K), want_ratio.astype(np.float32)
    )
    np.testing.assert_array_equal(absorbed, want_abs)
    np.testing.assert_array_equal(absorber[absorbed], want_absorber[absorbed])
    assert absorbed.sum() > 0

    stride = host.ragged_stride_bound(T, K, e_total, tile_m)
    kw = dict(
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        block=block,
        tile_m=tile_m,
        shard_stride=stride,
        wire_hops=wire_hops,
    )
    blocks = jnp.asarray(ids.reshape(-1, block))
    owner = np.arange(T) // t_local
    for me in range(ep):
        local = blocks[me * t_local * K // block : (me + 1) * t_local * K // block]
        gathered = host.GatheredPairs(
            expert_blocks=blocks,
            local_blocks=local,
            block_hist=host.pair_block_hist(local, e_total),
            rows_by_dest=jnp.asarray(rows_by_dest),
            n_tokens=T,
            topk=K,
        )
        plain = host.build_routing_tables_sharded(None, me, gathered=gathered, **kw)
        r = host.build_routing_tables_sharded(
            None,
            me,
            gathered=gathered,
            absorbed=jnp.asarray(absorbed.reshape(-1, block)),
            **kw,
        )
        for f in ("run_rows_aligned", "run_start_aligned", "recv_base", "expert_base"):
            np.testing.assert_array_equal(
                np.asarray(getattr(r, f)), np.asarray(getattr(plain, f))
            )
        slab = np.asarray(host.local_slab_rows(r, me, shard_stride=stride)).reshape(
            T, K
        )
        base = np.asarray(r.expert_base) - me * stride
        start = np.asarray(r.run_start_aligned)
        pushed = np.zeros((g_local, ep), int)
        for e in range(me * g_local, (me + 1) * g_local):
            for d in range(ep):
                tt, kk = np.nonzero((ids == e) & (owner[:, None] == d))
                a = absorbed[tt, kk]
                order = np.r_[np.nonzero(~a)[0], np.nonzero(a)[0]]
                np.testing.assert_array_equal(
                    slab[tt[order], kk[order]],
                    base[e] + start[e, d] + np.arange(len(tt)),
                )
                pushed[e - me * g_local, d] = (~a).sum()
        np.testing.assert_array_equal(np.asarray(r.run_rows_pushed), pushed)
        np.testing.assert_array_equal(
            np.asarray(
                host.shard_push_tables_in_rows(r, me, e_total=e_total, ep=ep)[0]
            ),
            pushed,
        )
        mine = slice(me * t_local, (me + 1) * t_local)
        pos, recv_base = np.asarray(r.pos), np.asarray(r.recv_base)
        for e in range(e_total):
            tt, kk = np.nonzero((ids[mine] == e) & ~absorbed[mine])
            np.testing.assert_array_equal(
                pos[tt, kk],
                recv_base[me, e // g_local, e % g_local] + np.arange(len(tt)),
            )
        counts = np.asarray(
            host.shard_count_vector(
                r,
                r.expert_rows_aligned[me * g_local : (me + 1) * g_local],
                me,
                e_total=e_total,
                ep=ep,
            )
        ).sum(axis=1)
        assert counts[host.COUNT_SEND_ROWS] == np.delete(pushed, me, axis=1).sum()
        remote_mine = (ids[mine] // g_local != me) & (ids[mine] < e_total)
        assert counts[host.COUNT_RECV_ROWS] == (remote_mine & ~absorbed[mine]).sum()

        transport = host.shard_transport_tables_in_blocks(r, me, e_total=e_total, ep=ep)
        rows, slab_base = host.shard_expert_slabs(r, me, e_total=e_total, ep=ep)
        n, slots, values = host.shard_absorb_list(
            r,
            me,
            blocks,
            offset,
            ratio,
            host.local_slab_rows(r, me, shard_stride=stride),
            rows,
            slab_base,
            transport[2],
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            topk=K,
            shard_stride=stride,
            wire_hops=wire_hops,
        )
        words, ratios = map(np.asarray, host.absorb_list_entries(slots, values, stride))
        n = np.asarray(n)
        rows, slab_base, contrib_off = map(np.asarray, (rows, slab_base, transport[2]))
        # The tile order: experts in visit order, slab rows ascending in each.
        visit_rank = np.argsort(np.argsort(np.arange(g_local) - rows * g_local))
        entries = []
        for t, k in zip(*np.nonzero(absorbed & (ids // g_local == me))):
            kb = absorber[t, k]
            ga, gp = ids[t, kb] - me * g_local, ids[t, k] - me * g_local
            contrib_row = contrib_off[gp, owner[t]] * host.ROWBLK + (
                slab[t, k] - slab_base[gp] - start[me * g_local + gp, owner[t]]
            )
            entries.append(
                (
                    visit_rank[ga],
                    slab[t, kb],
                    k,
                    slab[t, kb] | (contrib_row << 16),
                    np.float32(w[t, k] / w[t, kb]),
                )
            )
        entries.sort()
        assert n[0] == len(entries)
        for i, (_, _, _, word, ratio_i) in enumerate(entries):
            assert words.view(np.uint32)[i] == word and ratios[i] == ratio_i, (me, i)
        a_rows = words.view(np.uint32)[: n[0]] & 0xFFFF
        _assert_tile_entries(a_rows, slab_base, rows, tile_m, K)


@pytest.mark.parametrize("presum", [False, True], ids=["plain", "presum"])
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_one_slab_scatter_matches_the_separate_scatters(presum, skew):
    """`shard_slab_scatter` gives every shard the token gather, the scale slab
    and the pre-sum list its three scatters give, bit for bit; and drops what
    lands past a table (an off-shard pair) rather than writing the next."""
    ep, g_local, t_local, K, tile_m = 8, 4, 64, 4, 128
    e_total, T = ep * g_local, ep * t_local
    rng = np.random.default_rng(11 + skew)
    p = rng.permutation(1.0 / np.arange(1, e_total + 1) ** (1.5 if skew else 0.0))
    ids = np.stack(
        [rng.choice(e_total, K, replace=False, p=p / p.sum()) for _ in range(T)]
    ).astype(np.int32)
    w = rng.uniform(0.1, 1.0, (T, K)).astype(np.float32)
    ids[3], w[3] = e_total, 0.0  # a row that routes nowhere
    block = host.routing_block(t_local, K)
    blocks = jnp.asarray(ids.reshape(-1, block))
    rows_by_dest = _presum_oracle(ids, w, ep, g_local, t_local)[0]
    absorbed, offset, ratio, _ = host.presum_absorbed(
        blocks,
        jnp.asarray(w.reshape(-1, block)),
        jnp.asarray(rows_by_dest),
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        topk=K,
    )
    stride = host.ragged_stride_bound(T, K, e_total, tile_m)
    scale_bits = jnp.asarray(rng.integers(1, 1 << 30, T * K).astype(np.int32))
    scale_len = host.act_scale_slab_rows(stride) * host.HIDDEN_LANE_BLOCK
    for me in range(ep):
        local = blocks[me * t_local * K // block : (me + 1) * t_local * K // block]
        gathered = host.GatheredPairs(
            expert_blocks=blocks,
            local_blocks=local,
            block_hist=host.pair_block_hist(local, e_total),
            rows_by_dest=jnp.asarray(rows_by_dest),
            n_tokens=T,
            topk=K,
        )
        r = host.build_routing_tables_sharded(
            None,
            me,
            gathered=gathered,
            absorbed=absorbed if presum else None,
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            block=block,
            tile_m=tile_m,
            shard_stride=stride,
        )
        rows = host.local_slab_rows(r, me, shard_stride=stride)
        absorb = None
        if presum:
            transport = host.shard_transport_tables_in_blocks(
                r, me, e_total=e_total, ep=ep
            )
            expert_rows, slab_base = host.shard_expert_slabs(
                r, me, e_total=e_total, ep=ep
            )
            _, slots, values = host.shard_absorb_list(
                r,
                me,
                blocks,
                offset,
                ratio,
                rows,
                expert_rows,
                slab_base,
                transport[2],
                e_total=e_total,
                ep=ep,
                t_local=t_local,
                topk=K,
                shard_stride=stride,
            )
            absorb = (slots, values)
        token, scale, entries = host.shard_slab_scatter(
            r, me, shard_stride=stride, rows=rows, scale_bits=scale_bits, absorb=absorb
        )
        assert int(np.asarray(rows).max()) >= scale_len  # off-shard pairs to drop
        np.testing.assert_array_equal(
            np.asarray(token),
            np.asarray(host.shard_token_gather(r, me, shard_stride=stride, rows=rows)),
            err_msg=f"shard {me}, token gather",
        )
        np.testing.assert_array_equal(
            np.asarray(scale),
            np.asarray(
                jnp.zeros((scale_len,), jnp.int32).at[rows].add(scale_bits, mode="drop")
            ),
            err_msg=f"shard {me}, scale slab",
        )
        if presum:
            for got, want in zip(entries, host.absorb_list_entries(*absorb, stride)):
                np.testing.assert_array_equal(
                    np.asarray(got), np.asarray(want), err_msg=f"shard {me}, list"
                )
        else:
            assert entries is None
        token_only = host.shard_slab_scatter(
            r, me, shard_stride=stride, rows=rows, scale_bits=None, absorb=None
        )
        np.testing.assert_array_equal(np.asarray(token_only[0]), np.asarray(token))
        assert token_only[1] is None and token_only[2] is None


def _relay_lead_oracle(rows, ep, g_local, tile_m):
    """`host.relay_leads` by loops: [ep] the lead a relay into each shard
    needs, one more into the core that runs more tiles than its sibling."""
    tiles = [
        sum(-(-int(r) // tile_m) for r in rows[s * g_local : (s + 1) * g_local])
        for s in range(ep)
    ]
    return [
        host.RELAY_LEAD_TILES
        + (host.RELAY_LEAD_BUSIER_TILES if tiles[s] > tiles[s ^ 1] else 0)
        for s in range(ep)
    ]


def _run_tiles_oracle(rows_by_dest, ep, g_local, tile_m, wire_hops=None):
    """(lo, hi) [E, ep]: each (expert, dest) run's tile range on its shard
    by loops -- visits most rows first, each source's runs from the dest
    after itself round to itself, with ``wire_hops`` the farthest first."""
    e_total = ep * g_local
    run_rows = (rows_by_dest + 1) // 2 * 2  # [dest, E]
    rows = run_rows.sum(axis=0)
    key = np.arange(e_total) % g_local - rows * g_local
    lo = np.zeros((e_total, ep), int)
    hi = np.zeros((e_total, ep), int)
    for s in range(ep):
        tile = 0
        for e in sorted(range(s * g_local, (s + 1) * g_local), key=lambda e: key[e]):
            row = 0

            def slot(d, s=s):
                far = 0 if wire_hops is None else -wire_hops[s][d]
                return (d == s, far, (d - s - 1) % ep)

            for d in sorted(range(ep), key=slot):
                lo[e, d] = tile + row // tile_m
                row += run_rows[d, e]
                hi[e, d] = tile + -(-row // tile_m)
            tile += -(-rows[e] // tile_m)
    return lo, hi


def _chip_presum_oracle(ids, w, ep, g_local, t_local, tile_m, wire_hops=None):
    """`host.presum_absorbed(chip_tile_m=...)`'s chip step by loops: of a
    token's two per-shard representatives on a chip it is owned off, the one
    whose run ends its adder's lead or more tiles before the other's run
    starts is relayed to it."""
    T, K = ids.shape
    e_total = ep * g_local
    owner = np.arange(T) // t_local
    rows_by_dest, absorbed, absorber = _presum_oracle(ids, w, ep, g_local, t_local)
    rows = ((rows_by_dest + 1) // 2 * 2).sum(axis=0)
    lo, hi = _run_tiles_oracle(rows_by_dest, ep, g_local, tile_m, wire_hops)
    leads = _relay_lead_oracle(rows, ep, g_local, tile_m)
    relayed = np.zeros((T, K), bool)
    for t in range(T):
        reps = {}
        for k in range(K):
            e = ids[t, k]
            live = 0 <= e < e_total and w[t, k] != 0
            if live and e // g_local != owner[t] and not absorbed[t, k]:
                reps[e // g_local] = k
        for s, k in reps.items():
            q = reps.get(s ^ 1)
            off_chip = s // 2 != owner[t] // 2
            lead = leads[s ^ 1]
            o = owner[t]
            if (
                off_chip
                and q is not None
                and lo[ids[t, q], o] >= hi[ids[t, k], o] + lead
            ):
                relayed[t, k], absorber[t, k] = True, q
    return rows_by_dest, absorbed | relayed, absorber, relayed, lo, hi


# Shards 2c, 2c + 1 share chip c; chips sit on a 2x2 ring.
_RING = ((0, 0), (1, 0), (1, 1), (0, 1))
_RING_HOPS = tuple(
    tuple(
        sum(abs(a - b) for a, b in zip(_RING[i // 2], _RING[j // 2])) for j in range(8)
    )
    for i in range(8)
)


@pytest.mark.parametrize("wire_hops", [None, _RING_HOPS], ids=["rotation", "hops"])
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_chip_presum_returns_every_pick_once(skew, wire_hops):
    """Pre-summed across a chip's two cores: the flags match the loop oracle;
    replaying the lists (local adds, relays to the sibling, sibling adds,
    pushes, the owner's combine) returns every token's weighted sum of its
    picks' rows; every relayed row is waited for at a tile index past the
    one it is sent from; and the per-run relay counts are what is sent."""
    ep, g_local, t_local, K, tile_m = 8, 4, 64, 4, 32
    e_total, T = ep * g_local, ep * t_local
    rng = np.random.default_rng(23 + skew)
    p = rng.permutation(1.0 / np.arange(1, e_total + 1) ** (1.5 if skew else 0.0))
    ids = np.stack(
        [rng.choice(e_total, K, replace=False, p=p / p.sum()) for _ in range(T)]
    ).astype(np.int32)
    w = rng.uniform(0.1, 1.0, (T, K)).astype(np.float64)
    ids[3], w[3] = e_total, 0.0
    w[9, 2] = 0.0
    rows_by_dest, want_abs, want_absorber, want_rel, lo, hi = _chip_presum_oracle(
        ids, w, ep, g_local, t_local, tile_m, wire_hops
    )
    aligned = ((rows_by_dest + 1) // 2 * 2).sum(axis=0)
    leads = _relay_lead_oracle(aligned, ep, g_local, tile_m)
    np.testing.assert_array_equal(
        np.asarray(host.relay_leads(jnp.asarray(aligned), ep, tile_m)), leads
    )
    block = host.routing_block(t_local, K)
    blocks = jnp.asarray(ids.reshape(-1, block))
    absorbed, offset, ratio, relayed = host.presum_absorbed(
        blocks,
        jnp.asarray(w.reshape(-1, block), jnp.float32),
        jnp.asarray(rows_by_dest),
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        topk=K,
        chip_tile_m=tile_m,
        wire_hops=wire_hops,
    )
    absorbed = np.asarray(absorbed).reshape(T, K)
    rel = np.asarray(relayed).reshape(T, K)
    absorber = np.arange(K)[None, :] + np.asarray(offset).reshape(T, K)
    np.testing.assert_array_equal(absorbed, want_abs)
    np.testing.assert_array_equal(rel, want_rel)
    np.testing.assert_array_equal(absorber[absorbed], want_absorber[absorbed])
    assert rel.sum() > 0 and (absorbed & ~rel).sum() > 0

    stride = host.ragged_stride_bound(T, K, e_total, tile_m)
    relay_base = host.relay_row_base(stride)
    owner = np.arange(T) // t_local
    H = 8
    out = rng.standard_normal((T, K, H))  # each pick's FFN row
    contrib = {}  # (shard, contrib row) -> the pick committed there
    lists, slabs, sent_by_tile, waits, relay_sends, tile_of = {}, {}, {}, {}, {}, {}
    for me in range(ep):
        local = blocks[me * t_local * K // block : (me + 1) * t_local * K // block]
        gathered = host.GatheredPairs(
            expert_blocks=blocks,
            local_blocks=local,
            block_hist=host.pair_block_hist(local, e_total),
            rows_by_dest=jnp.asarray(rows_by_dest),
            n_tokens=T,
            topk=K,
        )
        r = host.build_routing_tables_sharded(
            None,
            me,
            gathered=gathered,
            absorbed=jnp.asarray(absorbed.reshape(-1, block)),
            relayed=relayed,
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            block=block,
            tile_m=tile_m,
            shard_stride=stride,
            wire_hops=wire_hops,
        )
        transport = host.shard_transport_tables_in_blocks(r, me, e_total=e_total, ep=ep)
        rows, slab_base = host.shard_expert_slabs(r, me, e_total=e_total, ep=ep)
        slab_rows = host.local_slab_rows(r, me, shard_stride=stride)
        counts, slots, values = host.shard_absorb_list(
            r,
            me,
            blocks,
            offset,
            ratio,
            slab_rows,
            rows,
            slab_base,
            transport[2],
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            topk=K,
            shard_stride=stride,
            relayed=relayed,
            tile_m=tile_m,
            wire_hops=wire_hops,
        )
        tables = host.absorb_list_entries(slots, values, stride, relay_rows=T)
        _, _, scattered = host.shard_slab_scatter(
            r,
            me,
            shard_stride=stride,
            rows=slab_rows,
            scale_bits=None,
            absorb=(slots, values),
            relay_rows=T,
        )
        for got, want in zip(scattered, tables):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        words, ratios, rwords, rlen = map(np.asarray, tables)
        counts = np.asarray(counts)
        slab = slabs[me] = np.asarray(slab_rows).reshape(T, K)
        rows_np, slab_base, contrib_off = map(
            np.asarray, (rows, slab_base, transport[2])
        )
        run_start = np.asarray(r.run_start_aligned)
        mine = (ids // g_local == me) & (ids < e_total)

        # Each pick's row in this shard's contribution slab (its own picks).
        g_of = np.clip(ids - me * g_local, 0, g_local - 1)
        e_of = np.clip(ids, 0, e_total - 1)
        crow = contrib_off[g_of, owner[:, None]] * host.ROWBLK + (
            slab - slab_base[g_of] - run_start[e_of, owner[:, None]]
        )

        # Tile order: experts in visit order, slab rows ascending in each.
        visit_rank = np.argsort(np.argsort(np.arange(g_local) - rows_np * g_local))
        sends = sorted(
            (visit_rank[ids[t, k] - me * g_local], slab[t, k], t, k)
            for t, k in zip(*np.nonzero(mine & rel))
        )
        assert counts[1] == len(sends)
        # Each relay goes out on the semaphore of the tile whose slab rows
        # hold it: what the sibling waits for per tile (checked below).
        r_rows = rwords.view(np.uint32)[: counts[1]] & 0xFFFF
        r_expert = np.searchsorted(slab_base, r_rows, side="right") - 1
        assert (r_rows < slab_base[r_expert] + rows_np[r_expert]).all()
        n_tiles = host.relay_wait_tiles(stride, tile_m, g_local)
        visit_start = np.cumsum(-(-rows_np // tile_m)[np.argsort(visit_rank)])
        visit_start = np.concatenate([[0], visit_start])[visit_rank]

        def tile_of_row(row, expert, start=visit_start, base=slab_base):
            return start[expert] + (row - base[expert]) // tile_m

        r_tile = tile_of_row(r_rows, r_expert)
        sent_by_tile[me] = np.bincount(r_tile, minlength=n_tiles)
        assert len(counts) == 4 + n_tiles
        sib = me ^ 1
        sib_rows = aligned[sib * g_local : (sib + 1) * g_local]
        assert counts[2] == leads[me]
        assert counts[3] == (-(-sib_rows // tile_m)).sum()
        waits[me] = counts[4:]
        tile_of[me] = {
            (t, k): tile_of_row(slab[t, k], ids[t, k] - me * g_local)
            for t, k in zip(*np.nonzero(mine))
        }
        for i, (_, row, t, k) in enumerate(sends):
            assert rwords.view(np.uint32)[i] == row | (crow[t, k] << 16)
        relay_sends[me] = [(t, k) for _, _, t, k in sends]
        # A run's relays sit together at its end, so each entry's stretch
        # length is how many of them follow it there: adjacent entries,
        # adjacent slab and contrib rows, one DMA.
        for i, (_, _, t, k) in enumerate(sends):
            pick = mine & (ids == ids[t, k]) & (owner[:, None] == owner[t])
            assert slab[pick & rel].min() > slab[pick & ~rel].max(initial=-1)
            later = (slab[pick] >= slab[t, k]).sum()
            assert rlen[i] == later == (slab[pick & rel] >= slab[t, k]).sum()
            for j in range(i, i + later):
                tj, kj = sends[j][2:]
                assert crow[tj, kj] - crow[t, k] == slab[tj, kj] - slab[t, k] == j - i
        lists[me] = (words.view(np.uint32)[: counts[0]], ratios[: counts[0]])
        # The list runs in tile order: absorbers by visit, then slab row.
        a_rows = lists[me][0] & 0xFFFF
        a_expert = np.searchsorted(slab_base, a_rows, side="right") - 1
        order = visit_rank[a_expert] * (1 << 16) + a_rows
        assert (np.diff(order) >= 0).all()
        _assert_tile_entries(a_rows, slab_base, rows_np, tile_m, K)
        # The kernel reads no entry in the call's first tile (its list copy
        # may still be landing there).
        assert (tile_of_row(a_rows, a_expert) >= 1).all()
        # Every entry's absorber is on this shard, a relayed one's pick is
        # waited for at its absorber's run, past the tile it is sent from.
        for t, k in zip(*np.nonzero(absorbed)):
            kb = absorber[t, k]
            if ids[t, kb] // g_local != me:
                continue
            if rel[t, k]:
                o = owner[t]
                assert lo[ids[t, kb], o] >= hi[ids[t, k], o] + leads[me]
        for t, k in zip(*np.nonzero(mine)):
            contrib[me, int(crow[t, k])] = (t, k)

    for me in range(ep):
        np.testing.assert_array_equal(sent_by_tile[me], waits[me ^ 1])
        # A relayed row's tile is waited for (`lead` tiles behind its send,
        # one more for the send that waits on the next tile's commits) by the
        # tile its adder adds it in.
        for (t, k), ts in tile_of[me].items():
            if rel[t, k]:
                ta = tile_of[me ^ 1][t, absorber[t, k]]
                assert ts + 1 + leads[me ^ 1] <= ta, (me, t, k, ts, ta)
    # Replay: local adds, then relays, then the sibling's adds; push the rest.
    final = out.copy()
    for stage in ("local", "relay"):
        for me in range(ep):
            words, ratios = lists[me]
            for word, rt in zip(words, ratios):
                a_row, src = word & 0xFFFF, word >> 16
                if (src >= relay_base) != (stage == "relay"):
                    continue
                if src >= relay_base:
                    t, k = relay_sends[me ^ 1][src - relay_base]
                else:
                    t, k = contrib[me, int(src)]
                kb = absorber[t, k]
                assert slabs[me][t, kb] == a_row
                np.testing.assert_allclose(rt, w[t, k] / w[t, kb], rtol=1e-6)
                final[t, kb] += rt * final[t, k]
    got = np.zeros((T, H))
    for t in range(T):
        for k in range(K):
            if 0 <= ids[t, k] < e_total and not absorbed[t, k]:
                got[t] += w[t, k] * final[t, k]
    want = np.einsum("tk,tkh->th", np.where(ids < e_total, w, 0), out)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n,repeats", [(8192, 4), (1024, 4), (80, 6), (24, 10)])
def test_repeat_bits_matches_numpy_repeat(n, repeats):
    """The routing scale bits' byte-matmul repeat equals np.repeat for any bit
    pattern: sign bit, every byte, zero and all-ones words included."""
    from vllm_torchtpu.kernels.fused_moe.v2.layer import _repeat_bits

    rng = np.random.default_rng(n + repeats)
    bits = rng.integers(-(1 << 31), 1 << 31, n, dtype=np.int64).astype(np.int32)
    bits[:3] = (0, -1, np.int32(-(1 << 31)))
    np.testing.assert_array_equal(
        np.asarray(_repeat_bits(jnp.asarray(bits), repeats)), np.repeat(bits, repeats)
    )
