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
"""Ring-replica rebalancing: the swap plan; the row move on 16 CPU devices,
whose replicas must come out copies of the previous group's replicated
slots; and a refresh of simulated EP ranks whose experts must keep their
router rows and weights together."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.inkling2_mini import expert_rebalance as rb

G, PG, R, H = 8, 6, 3, 4
_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"


def test_plan_swaps_puts_hottest_in_replicated_slots():
    scores = np.zeros(G * PG, np.int64)
    # Group 0: slots 0, 1 hot outside the replicated slots 3..5.
    scores[:PG] = [9000, 5000, 10, 100, 4000, 20]
    swaps = rb.plan_swaps(scores, G, PG, R)
    assert swaps == [(0, 0, 5), (0, 1, 3)]
    perm = rb.swap_permutation(swaps, G, PG)
    new = scores[perm]
    assert sorted(new[R:PG]) == [4000, 5000, 9000]


def test_plan_swaps_keeps_close_experts():
    scores = np.zeros(G * PG, np.int64)
    scores[:PG] = [2200, 0, 0, 1000, 2000, 3000]
    assert rb.plan_swaps(scores, G, PG, R) == []  # 2200 < 2 * 1000 + margin


def test_plan_swaps_caps_swaps_per_group(monkeypatch):
    monkeypatch.setattr(rb, "MAX_SWAPS", 1)
    scores = np.zeros(G * PG, np.int64)
    scores[:PG] = [9000, 5000, 10, 100, 4000, 20]
    assert rb.plan_swaps(scores, G, PG, R) == [(0, 0, 5)]


def test_plan_swaps_puts_the_hottest_replicated_expert_last_for_a_partner():
    scores = np.zeros(G * PG, np.int64)
    # Slot 0 enters the replicated slots in place of slot 3 (the coldest),
    # and as the hottest then takes the last slot, 5.
    scores[:PG] = [9000, 0, 0, 20, 4000, 3000]
    swaps = rb.plan_swaps(scores, G, PG, R, partner=1)
    assert swaps == [(0, 0, 3), (0, 3, 5)]
    new = scores[rb.swap_permutation(swaps, G, PG)]
    assert new[PG - 1] == 9000 and sorted(new[R:PG]) == [3000, 4000, 9000]
    # A close second keeps the last slot.
    scores[:PG] = [0, 0, 0, 3000, 4000, 3600]
    assert rb.plan_swaps(scores, G, PG, R, partner=1) == []


def test_plan_swaps_leaves_a_replicated_slot():
    scores = np.zeros(G * PG, np.int64)
    scores[:PG] = [9000, 8000, 7000, 0, 0, 0]
    swaps = rb.plan_swaps(scores, G, PG, R)
    assert len(swaps) == R - 1
    rb.move_indices(swaps, rb.GroupLayout(G, PG, R, 1))  # pads exist


def _expected(ids: np.ndarray, layout: rb.GroupLayout) -> np.ndarray:
    """Expert ids of a rank's rows for global slot order ``ids``."""
    g, pg, r = layout.group, layout.per_group, layout.replicas
    prev = (g - 1) % layout.groups
    partner = (g + layout.groups // 2) % layout.groups
    return np.concatenate(
        [
            ids[g * pg : (g + 1) * pg],
            ids[(prev + 1) * pg - r : (prev + 1) * pg],
            ids[(partner + 1) * pg - 1 : (partner + 1) * pg][: layout.partner],
        ]
    )


def _move_numpy(rows: list[np.ndarray], indices, layout_of) -> list[np.ndarray]:
    """``move_rows`` over ranks 0..n-1 (rank = group * 2 + expert-TP rank)."""
    swapped = []
    for rank, p in enumerate(rows):
        dst, src = indices[rank][:2]
        p = p.copy()
        p[dst] = p[src]
        swapped.append(p)
    out = []
    for rank, p in enumerate(swapped):
        g, t = divmod(rank, 2)
        lay = layout_of(rank)
        prev = ((g - 1) % lay.groups) * 2 + t
        recv, partner_recv = indices[rank][3], indices[rank][5]
        p = p.copy()
        p[recv] = swapped[prev][indices[prev][2]]
        if lay.partner:
            partner = ((g + lay.groups // 2) % lay.groups) * 2 + t
            p[partner_recv] = swapped[partner][indices[partner][4]]
        out.append(p)
    return out


@pytest.mark.parametrize("partner", [0, 1])
def test_move_indices_give_the_new_layout(partner):
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 20000, G * PG)
    swaps = rb.plan_swaps(scores, G, PG, R, partner)
    assert swaps
    layouts = [rb.GroupLayout(G, PG, R, rank // 2, partner) for rank in range(2 * G)]
    ids = np.arange(G * PG)
    rows = [_expected(ids, lay) for lay in layouts]
    indices = [rb.move_indices(swaps, lay) for lay in layouts]
    out = _move_numpy(rows, indices, layouts.__getitem__)
    new_ids = ids[rb.swap_permutation(swaps, G, PG)]
    for rank, lay in enumerate(layouts):
        np.testing.assert_array_equal(out[rank], _expected(new_ids, lay))


def test_ring_pairs_follow_the_mesh_order():
    order = [0, 1, 4, 5, 6, 7, 2, 3]  # EP rank at each mesh index
    pairs = rb.ring_pairs(order, groups=4, tp_size=2)
    by_rank = {order[s]: order[d] for s, d in pairs}
    assert by_rank == {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 0, 7: 1}
    pairs = rb.partner_pairs(order, groups=4, tp_size=2)
    by_rank = {order[s]: order[d] for s, d in pairs}
    assert by_rank == {0: 4, 1: 5, 2: 6, 3: 7, 4: 0, 5: 1, 6: 2, 7: 3}


def _check_mesh_move() -> None:
    for partner in (0, 1):
        _check_mesh_move_of(partner)


def _check_mesh_move_of(partner: int) -> None:
    """``move_rows`` under shard_map on 16 CPU devices in a shuffled mesh
    order, for an fp8 and an fp32 tensor, against the numpy model."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    groups, per_group, replicas = 8, 48, 24
    order = [0, 1, 4, 5, 6, 7, 2, 3, 8, 9, 12, 13, 14, 15, 10, 11]
    mesh = Mesh(np.asarray(jax.devices("cpu")[:16]), ("x",))
    layouts = [
        rb.GroupLayout(groups, per_group, replicas, r // 2, partner) for r in range(16)
    ]
    rng = np.random.default_rng(2)
    scores = rng.integers(0, 50000, groups * per_group)
    swaps = rb.plan_swaps(scores, groups, per_group, replicas, partner)
    assert len({g for g, _, _ in swaps}) == groups
    ids = np.arange(groups * per_group)
    rows = [_expected(ids, lay) for lay in layouts]
    indices = [rb.move_indices(swaps, lay) for lay in layouts]
    want = _move_numpy(rows, indices, layouts.__getitem__)

    # Mesh index i holds EP rank order[i].
    def stack(per_rank):
        return np.concatenate([per_rank[order[i]] for i in range(16)])

    fp8 = stack([(r[:, None] % 200).astype(jnp.float8_e4m3fn) for r in rows])
    f32 = stack([r[:, None, None].astype(np.float32) + 0.5 for r in rows])
    idx = [stack([ind[k] for ind in indices]) for k in range(6)]

    def move(pairs, partner_pairs=None):
        def body(a, b, *rows_):
            return rb.move_rows(
                (a, b), *rows_, axis="x", pairs=pairs, partner_pairs=partner_pairs
            )

        fn = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * 8,
            out_specs=(P("x"),) * 2,
            check_vma=False,
        )
        got8, got32 = jax.jit(fn)(*map(put, (fp8, f32, *idx)))
        return np.asarray(got8).reshape(16, -1), np.asarray(got32).reshape(16, -1)

    def put(x):
        return jax.device_put(x, NamedSharding(mesh, P("x")))

    partner_pairs = rb.partner_pairs(order, groups, 2) if partner else None
    got8, got32 = move(rb.ring_pairs(order, groups, 2), partner_pairs)
    for i in range(16):
        w = want[order[i]]
        np.testing.assert_array_equal(got32[i], w.astype(np.float32) + 0.5)
        np.testing.assert_array_equal(
            got8[i].view(np.uint8), (w % 200).astype(jnp.float8_e4m3fn).view(np.uint8)
        )
    # Fault: pairs that take mesh index i for EP rank i.
    faults = [(rb.ring_pairs(range(16), groups, 2), partner_pairs)]
    if partner:
        faults.append(
            (rb.ring_pairs(order, groups, 2), rb.ring_pairs(order, groups, 2))
        )
    for pairs in faults:
        _, got32 = move(*pairs)
        assert any(
            not np.array_equal(got32[i], want[order[i]].astype(np.float32) + 0.5)
            for i in range(16)
        )


def test_mesh_move_matches_the_numpy_model():
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=16"]),
    )
    # The CPU device count is fixed when JAX starts: a fresh process.
    proc = subprocess.run(
        [sys.executable, __file__, "mesh"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]


class _Gate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        e = torch.arange(G * PG, dtype=torch.float32)
        self.weight = torch.nn.Parameter(e[:, None].repeat(1, H), requires_grad=False)
        self.e_score_correction_bias = torch.nn.Parameter(
            e.clone(), requires_grad=False
        )
        self._bf16x3_weight = e[None, :, None].repeat(3, 1, H).bfloat16()
        self._bf16_weight = None


class _Experts(torch.nn.Module):
    def __init__(self, g, partner=0):
        super().__init__()
        ids = torch.tensor(
            _expected(np.arange(G * PG), rb.GroupLayout(G, PG, R, g, partner)),
            dtype=torch.float32,
        )
        shapes = {
            "w13_weight": (5, 7),
            "w2_weight": (3, 2),
            "w13_weight_scale_inv": (2, 1, 7),
            "w2_weight_scale_inv": (1, 1, 2),
        }
        for name, shape in shapes.items():
            x = ids.view(-1, *([1] * len(shape))).expand(-1, *shape).clone()
            if name == "w2_weight":  # an fp8 parameter, as served
                x = x.to(torch.float8_e4m3fn)
            self.register_parameter(name, torch.nn.Parameter(x, requires_grad=False))


def _ring_movers(partner=0, partner_offset=G // 2):
    """A ``Mover`` per group (one rank each) that meets the others at a
    barrier, as the collective does; with ``partner``, it also sends its
    last slot to the group ``partner_offset`` along."""
    barrier = threading.Barrier(G)
    sent: dict[int, list[torch.Tensor]] = {}
    sent_last: dict[int, list[torch.Tensor]] = {}

    def mover_for(g):
        def mover(params, router, index):
            perm, dst, src, send, recv, psend, precv = (
                x.long() for x in rb.split_index(index, G * PG)
            )
            rb.permute_router(router, perm)
            # Integer views of the same bits: CPU indexing has no fp8 kernels.
            bits = [p.view(rb._BITS[p.element_size()]) for p in params]
            for p in bits:
                p[dst] = p[src].clone()
            sent[g] = [p[send].clone() for p in bits]
            sent_last[g] = [p[psend].clone() for p in bits]
            barrier.wait()
            for p, got in zip(bits, sent[(g - 1) % G]):
                p[recv] = got
            if partner:
                for p, got in zip(bits, sent_last[(g - partner_offset) % G]):
                    p[precv] = got
            barrier.wait()

        return mover

    return mover_for


@pytest.mark.parametrize("partner", [0, 1])
def test_refresh_moves_experts_with_their_router_rows(partner):
    gates = [_Gate() for _ in range(G)]  # every rank holds the whole router
    experts = [_Experts(g, partner) for g in range(G)]
    for g in range(G):  # the model passes its gate's bias to the experts
        experts[g].e_score_correction_bias = gates[g].e_score_correction_bias
    mover_for = _ring_movers(partner)
    digests = []
    rebs = [
        rb.ReplicaRebalancer(
            [(None, gates[g], experts[g])],
            rb.GroupLayout(G, PG, R, g, partner),
            mover_for(g),
            digests.append,
        )
        for g in range(G)
    ]
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 20000, G * PG)
    for r in rebs:
        r.scores[0] = scores
    errors = []

    def run(r):
        try:
            r.refresh()
        except Exception as e:  # reported below; a thread swallows it otherwise
            errors.append(e)

    threads = [threading.Thread(target=run, args=(r,)) for r in rebs]
    [t.start() for t in threads]
    [t.join(timeout=30) for t in threads]
    assert not any(t.is_alive() for t in threads) and not errors, errors
    assert len(digests) == G and len(set(digests)) == 1  # every rank, one plan
    made = rb.plan_swaps(scores, G, PG, R, partner)
    assert made, "the random scores must ask for swaps"
    if partner:
        assert any(a >= PG - R for _, a, _ in made), "and a swap into the last slot"
    for g in range(G):
        gate, ex = gates[g], experts[g]
        assert torch.equal(gate.weight, gates[0].weight)
        row = gate.e_score_correction_bias  # expert identity by slot
        assert torch.equal(gate.weight[:, 0], row)
        assert torch.equal(gate._bf16x3_weight[1, :, 0].float(), row)
        want = torch.as_tensor(
            _expected(row.numpy(), rb.GroupLayout(G, PG, R, g, partner))
        )
        for name in rb.EXPERT_PARAMS:
            p = getattr(ex, name)
            # fp8 rounds some ids; the values must travel exactly.
            w = want.to(p.dtype).float()
            p = p.float().reshape(p.shape[0], -1)
            assert torch.equal(p[:, 0], w) and torch.equal(p.amin(1), p.amax(1)), name
    # Every rank's scores follow the experts to their new slots.
    new = scores[rb.swap_permutation(made, G, PG)]
    for g in range(G):
        np.testing.assert_array_equal(rebs[g].scores[0], new)


def _run_ranks(fn, rebs):
    """``fn(rebalancer)`` on every simulated rank at once; their results."""
    results, errors = [None] * len(rebs), []

    def run(i):
        try:
            results[i] = fn(rebs[i])
        except Exception as e:  # reported below; a thread swallows it otherwise
            errors.append(e)

    threads = [
        threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(rebs))
    ]
    [t.start() for t in threads]
    [t.join(timeout=30) for t in threads]
    assert not any(t.is_alive() for t in threads) and not errors, errors
    return results


@pytest.mark.parametrize(
    "fault, partner",
    [(None, 0), ("router", 0), (None, 1), ("router", 1), ("partner", 1)],
)
def test_check_ring_passes_a_correct_mover_only(fault, partner):
    gates = [_Gate() for _ in range(G)]
    experts = [_Experts(g, partner) for g in range(G)]
    for g in range(G):
        experts[g].e_score_correction_bias = gates[g].e_score_correction_bias
    # Fault "partner": the last slot goes to the next group instead.
    mover_for = _ring_movers(partner, 1 if fault == "partner" else G // 2)

    def faulty(g):
        mover = mover_for(g)

        def skip_router(params, router, index):
            mover(params, [], index)

        return skip_router if fault == "router" else mover

    rebs = [
        rb.ReplicaRebalancer(
            [(None, gates[g], experts[g])],
            rb.GroupLayout(G, PG, R, g, partner),
            faulty(g),
        )
        for g in range(G)
    ]
    assert _run_ranks(rb.check_ring, rebs) == [fault is None] * G
    if fault is None:  # the check leaves the layout as it found it
        for g in range(G):
            assert torch.equal(gates[g].weight, _Gate().weight)
            for name in rb.EXPERT_PARAMS:
                want = getattr(_Experts(g, partner), name).float()
                assert torch.equal(getattr(experts[g], name).float(), want), name


@pytest.mark.parametrize("fault", ["send", "recv"])
def test_wrong_rows_break_the_layout(fault):
    """The layout check above catches a group that sends or writes the wrong
    rows."""
    rng = np.random.default_rng(1)
    swaps = rb.plan_swaps(rng.integers(0, 20000, G * PG), G, PG, R)
    layouts = [rb.GroupLayout(G, PG, R, rank // 2) for rank in range(2 * G)]
    ids = np.arange(G * PG)
    indices = [list(rb.move_indices(swaps, lay)) for lay in layouts]
    rank = 2 * swaps[0][0]  # a rank whose group swaps
    if fault == "send":  # the next replicated slot over
        indices[rank][2] = (indices[rank][2] - (PG - R) + 1) % R + (PG - R)
    else:  # the next replica row over
        indices[rank][3] = (indices[rank][3] - PG + 1) % R + PG
    out = _move_numpy(
        [_expected(ids, lay) for lay in layouts], indices, layouts.__getitem__
    )
    new_ids = ids[rb.swap_permutation(swaps, G, PG)]
    assert any(
        not np.array_equal(out[r], _expected(new_ids, lay))
        for r, lay in enumerate(layouts)
    )


@torch.library.custom_op("inkling2_rebalance_test::move", mutates_args=())
def _one_group_move(
    w13: torch.Tensor,
    w2: torch.Tensor,
    s13: torch.Tensor,
    s2: torch.Tensor,
    dst: torch.Tensor,
    src: torch.Tensor,
    send: torch.Tensor,
    recv: torch.Tensor,
    partner_send: torch.Tensor,
    partner_recv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``move_rows`` of a ring of one group (it receives what it sends), as an
    opaque op like the mesh op."""
    out = []
    for p in (w13, w2, s13, s2):
        p = p.clone()
        p[dst.long()] = p[src.long()].clone()
        p[recv.long()] = p[send.long()].clone()
        out.append(p)
    return tuple(out)


@_one_group_move.register_fake
def _(w13, w2, s13, s2, *_):
    return tuple(torch.empty_like(p) for p in (w13, w2, s13, s2))


def test_compiled_mover_traces_whole_and_moves_in_place():
    """The mover compiles as one graph (``fullgraph``: no graph break, as the
    TPU backend needs for the donation) and updates the tensors in place."""
    groups, per_group, replicas = 1, PG, R
    lay = rb.GroupLayout(groups, per_group, replicas, 0)
    scores = np.zeros(per_group, np.int64)
    scores[:per_group] = [9000, 5000, 10, 100, 4000, 20]
    swaps = rb.plan_swaps(scores, groups, per_group, replicas)
    assert swaps
    perm = rb.swap_permutation(swaps, groups, per_group)
    ids = torch.as_tensor(_expected(np.arange(per_group), lay), dtype=torch.float32)
    params = [ids.view(-1, 1).repeat(1, k).clone() for k in (3, 2, 1, 1)]
    router = [torch.arange(per_group, dtype=torch.float32)]
    mover = rb.compiled_mover(_one_group_move, per_group, backend="aot_eager")
    index = torch.as_tensor(rb.pack_index(perm, *rb.move_indices(swaps, lay)))
    mover(params, router, index)
    np.testing.assert_array_equal(router[0].numpy(), perm)
    want = _expected(perm, lay)  # a ring of one group: replicas of itself
    for p in params:
        np.testing.assert_array_equal(p[:, 0].numpy(), want)


def test_split_index_inverts_pack_index():
    swaps = rb.plan_swaps(np.random.default_rng(3).integers(0, 20000, G * PG), G, PG, R)
    perm = rb.swap_permutation(swaps, G, PG)
    parts = rb.move_indices(swaps, rb.GroupLayout(G, PG, R, 2))
    index = torch.as_tensor(rb.pack_index(perm, *parts))
    got = rb.split_index(index, G * PG)
    for want, x in zip((perm, *parts), got):
        np.testing.assert_array_equal(x.numpy(), want)


def test_read_counts_sums_ranks_across_the_wrap():
    """Each rank counts its shard; the plan reads the sum of the ranks'
    counts, and a difference of reads stays exact when a counter wraps."""
    block = torch.nn.Module()
    rb.declare(block, 4, "cpu")
    reb = rb.ReplicaRebalancer(
        [(block, None, None)],
        rb.GroupLayout(2, 2, 1, 0),
        mover=None,
        total=lambda mine: mine + np.array([[1, 2, 3, 4]]),  # another rank
    )
    block._route_counts.copy_(torch.tensor([2**31 - 1, 0, 5, -1], dtype=torch.int32))
    first = reb.read_counts()
    block._route_counts.add_(torch.tensor([3, 1, 0, 2], dtype=torch.int32))
    second = reb.read_counts()
    np.testing.assert_array_equal((second - first) % (1 << 32), [[3, 1, 0, 2]])
    np.testing.assert_array_equal(first[0, :3], [2**31, 2, 8])


def test_count_adds_routes_per_expert():
    block = torch.nn.Module()
    rb.declare(block, 6, "cpu")
    rb.count(block, torch.tensor([[0, 5], [5, 2]]))
    rb.count(block, torch.tensor([[1, 5]]))
    assert block._route_counts.tolist() == [1, 1, 1, 0, 0, 3]
    rb.count(torch.nn.Module(), torch.tensor([[0]]))  # no counts: a no-op


def test_hooks_neither_check_nor_move_dummy_weights():
    """Dummy weights hold no replica copies: after warm-up the hooks build no
    rebalancer (its ring check would fail on them) and never refresh."""
    hooks = rb.RebalanceHooks()
    hooks.layers = [object()]
    hooks.dummy_weights = True
    hooks.after_warmup(runner=None)
    assert hooks.rebalancer is None and not hooks.serving
    assert hooks.try_forward(None, None) is None


if __name__ == "__main__" and sys.argv[1:] == ["mesh"]:
    _check_mesh_move()
