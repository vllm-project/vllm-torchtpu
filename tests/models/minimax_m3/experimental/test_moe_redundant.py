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
"""Static redundant MoE experts (VLLM_TPU_MOE_REDUNDANT_EXPERTS), host-only.

The kernel side needs no change (``fused_moe_func`` only sees physical ids, a
physical ``experts_start`` and ``S`` local experts), so these tests model the
EP grouped-matmul contract on CPU: each rank keeps the routed pairs whose
``id - experts_start`` falls in ``[0, S)``, evaluates them with its local
weights, and the ranks' partial outputs are summed (the EP all-reduce).
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.minimax_m3.experimental import moe_redundant as rx


def _remap(plan, ids):
    return rx.remap_ids(ids, rx.copies_table(plan), ep=plan.ep, slots=plan.slots_total)


# --------------------------------------------------------------------------
# Placement
# --------------------------------------------------------------------------


@pytest.mark.parametrize("num_logical,ep,slots", [(512, 8, 1), (512, 8, 2), (8, 2, 2)])
def test_placement_invariants(num_logical, ep, slots):
    hot = [463, 19, 15, 370, 253, 0, 1, 2, 3, 4, 5, 6, 7]
    hot = [h % num_logical for h in hot]
    plan = rx.compute_placement(num_logical, ep, slots, hot)
    assert len(plan.rep_logical) == ep * slots
    assert len(set(plan.rep_logical)) == ep * slots
    for i, logical in enumerate(plan.rep_logical):
        assert plan.alt_rank(i) != plan.home_rank(logical)
    p2l = plan.physical_to_logical()
    assert -1 not in p2l
    assert sorted(set(p2l)) == list(range(num_logical))
    # Deterministic: every rank computes the same placement.
    assert rx.compute_placement(num_logical, ep, slots, hot) == plan


def test_placement_takes_hot_first_and_respects_home_cap():
    plan = rx.compute_placement(512, 8, 1, [463, 19, 15])
    assert {463, 19, 15} <= set(plan.rep_logical)
    # All hot experts on rank 0 (experts 0..63): at most 7 can be replicated.
    plan = rx.compute_placement(512, 8, 1, list(range(20)))
    assert sum(1 for e in plan.rep_logical if e < 64) == 7
    # Tiny case that needs the swap: E=8, ep=2, 2 slots each, rank-0 hot.
    plan = rx.compute_placement(8, 2, 2, [0, 1, 2, 3])
    for i, logical in enumerate(plan.rep_logical):
        assert plan.alt_rank(i) != plan.home_rank(logical)


def test_placement_weighted_shares_prefer_light_ranks():
    # Rank 0 carries the load; its hot expert's copy must go elsewhere and the
    # light ranks receive copies first.
    shares = {5: 9.0, 70: 1.0, 140: 1.0}
    plan = rx.compute_placement(512, 8, 1, shares)
    i = plan.rep_logical.index(5)
    assert plan.alt_rank(i) != 0


def test_layer_key_and_sources(tmp_path):
    assert rx.layer_key("language_model.model.layers.37.mlp.experts") == "L37"
    assert rx.layer_key("mtp.layers.0.mlp.experts") == "mtp0"
    assert rx._load_source('{"L0": [1, 2]}') == {"L0": [1, 2]}
    f = tmp_path / "p.json"
    f.write_text('{"mtp0": [15]}')
    assert rx._load_source(str(f)) == {"mtp0": [15]}
    assert rx.hot_for_layer({"L3": [9]}, "model.layers.3.mlp.experts") == [9]
    assert rx.hot_for_layer({"moe0": [7]}, "model.layers.3.mlp.experts", 0) == [7]
    with pytest.raises(ValueError):
        rx._load_source("builtin:nope")
    served = rx._load_source("builtin:minimax_m31_agentx")
    assert len(served) == 57 and not any(k.startswith("_") for k in served)
    plan = rx.compute_placement(128, 8, 8, served["moe0"])
    top = sorted(served["moe0"], key=lambda e: -served["moe0"][e])[:8]
    assert {int(e) for e in top} <= set(plan.rep_logical)


def test_explicit_placement_and_fitted_builtin():
    rep = [((r + 1) % 4) * 4 + j for r in range(4) for j in range(2)]
    plan = rx.explicit_placement(16, 4, 2, rep)
    assert plan.rep_logical == tuple(rep)
    assert all(plan.home_rank(e) != plan.alt_rank(i) for i, e in enumerate(rep))
    with pytest.raises(ValueError):  # copy on its home rank
        rx.explicit_placement(16, 4, 2, [0, 1] + rep[2:])
    with pytest.raises(ValueError):  # two copies of one expert
        rx.explicit_placement(16, 4, 2, rep[:7] + [rep[0]])
    with pytest.raises(ValueError):  # wrong length
        rx.explicit_placement(16, 4, 2, rep[:7])
    fitted = rx._load_source("builtin:minimax_m31_agentx_fit")
    assert len(fitted) == 57
    for key, value in fitted.items():
        plan = rx.explicit_placement(128, 8, 8, value["rep"])
        assert len(set(plan.rep_logical)) == 64, key


# --------------------------------------------------------------------------
# Router remap
# --------------------------------------------------------------------------


def _random_routing(num_tokens, num_logical, topk, seed, hot=()):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_tokens, num_logical, generator=g)
    for h in hot:
        logits[:, h] += 4.0
    w, ids = torch.topk(logits.softmax(-1), topk, dim=-1)
    return ids.to(torch.int32), w


@pytest.mark.parametrize("num_tokens", [8, 64, 600])
def test_remap_preserves_logical_experts(num_tokens):
    plan = rx.compute_placement(512, 8, 2, [463, 19, 15, 370])
    ids, _ = _random_routing(num_tokens, 512, 10, seed=num_tokens, hot=(463, 19))
    phys = _remap(plan, ids)
    p2l = torch.tensor(plan.physical_to_logical())
    assert torch.equal(p2l[phys.long()], ids.long())
    assert phys.dtype == torch.int32
    assert int(phys.max()) < plan.num_physical


def _max_rank_hits(pids, slots, ep):
    ranks = {int(p) // slots for p in set(pids.flatten().tolist())}
    hits = [0] * ep
    for p in set(pids.flatten().tolist()):
        hits[int(p) // slots] += 1
    return max(hits), sum(hits), ranks


def test_remap_moves_whole_experts_and_balances():
    num_logical, ep = 64, 8  # 8 experts per rank
    hot = [0, 1, 2, 3]  # all on rank 0
    plan = rx.compute_placement(num_logical, ep, 1, hot)
    g = torch.Generator().manual_seed(0)
    ids = torch.stack(
        [
            torch.cat(
                [torch.tensor([0, 1, 2, 3]), torch.randperm(56, generator=g)[:2] + 8]
            )
            for _ in range(2)
        ]
    ).to(torch.int32)
    phys = _remap(plan, ids)
    for logical in hot:
        targets = set(phys[ids == logical].tolist())
        assert len(targets) == 1  # whole expert on one copy per step
    before, total_b, _ = _max_rank_hits(ids, num_logical // ep, ep)
    after, total_a, _ = _max_rank_hits(phys, plan.slots_total, ep)
    assert after < before
    assert total_a == total_b  # same distinct experts, no weight read twice


def test_remap_large_batches_use_native_copies():
    plan = rx.compute_placement(64, 8, 1, [5])
    tokens = rx.MAX_ROUTES // 2 + 1
    ids = torch.full((tokens, 2), 5, dtype=torch.int32)
    phys = _remap(plan, ids)
    assert set(phys.flatten().tolist()) == {plan.native_physical(5)}


def _greedy(ids, table, ep, slots):
    """Independent restatement of the assignment rule."""
    hit = list(dict.fromkeys(e for e in ids.reshape(-1).tolist() if e >= 0))
    load = [0] * ep
    pick = {}
    for e in hit:
        if table[e][1] < 0:
            pick[e] = table[e][0]
            load[pick[e] // slots] += 1
    for e in hit:
        if e in pick:
            continue
        opts = [p for p in table[e] if p >= 0]
        best = opts[0]
        for p in opts[1:]:
            if load[p // slots] < load[best // slots]:
                best = p
        pick[e] = best
        load[best // slots] += 1
    pick[-1] = -1
    return np.vectorize(pick.get)(ids)


@pytest.mark.parametrize("refine", [0, 16])
@pytest.mark.parametrize(
    "tokens,slots,padded", [(1, 1, 0), (8, 8, 0), (24, 8, 8), (64, 8, 0), (96, 4, 16)]
)
def test_fast_kernel_matches_kernel(tokens, slots, padded, refine):
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.models.minimax_m3.experimental.kernels.moe_replica_assign import (
        flat_table,
        replica_assign,
        replica_assign_fast,
    )

    plan = rx.compute_placement(128, 8, slots, list(range(0, 128, 5)))
    table = rx.copies_table(plan)
    flat = rx.flat_copies_table(plan)
    np.testing.assert_array_equal(
        flat.numpy(),
        np.asarray(flat_table(jnp.asarray(table.numpy()), plan.slots_total)),
    )
    rng = np.random.default_rng(tokens + refine)
    ids = np.stack([rng.choice(128, 4, replace=False) for _ in range(tokens)])
    if padded:
        ids[-padded:] = -1
    want = rx.remap_ids_reference(
        torch.from_numpy(ids), table, ep=8, slots=plan.slots_total, refine=refine
    ).numpy()
    host = np.asarray(
        replica_assign_fast(
            jnp.asarray(ids), jnp.asarray(flat.numpy()), num_experts=128, ep=8
        )
    )
    if not refine:
        np.testing.assert_array_equal(host, want)
    try:
        old = replica_assign(
            jnp.asarray(ids),
            jnp.asarray(table.numpy()),
            ep=8,
            slots=plan.slots_total,
            refine=refine,
            interpret=True,
        )
        got = replica_assign_fast(
            jnp.asarray(ids),
            jnp.asarray(flat.numpy()),
            num_experts=128,
            ep=8,
            refine=refine,
            interpret=True,
        )
    except Exception as exc:  # pragma: no cover - no Pallas interpreter here
        pytest.skip(f"pallas interpret unavailable: {exc}")
    np.testing.assert_array_equal(np.asarray(got), np.asarray(old))
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize(
    "tokens,slots,padded", [(1, 1, 0), (8, 2, 0), (24, 4, 8), (96, 8, 16)]
)
def test_kernel_matches_rule(tokens, slots, padded):
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.models.minimax_m3.experimental.kernels.moe_replica_assign import (
        _reference,
        replica_assign,
    )

    plan = rx.compute_placement(128, 8, slots, list(range(0, 128, 3)))
    table = rx.copies_table(plan).numpy()
    rng = np.random.default_rng(tokens)
    ids = np.stack([rng.choice(128, 4, replace=False) for _ in range(tokens)])
    if padded:
        ids[-padded:] = -1  # skipped rows
    want = _greedy(ids, table.tolist(), 8, plan.slots_total)
    ref = np.asarray(
        _reference(
            jnp.asarray(ids.reshape(-1)),
            jnp.asarray(table),
            ep=8,
            slots=plan.slots_total,
        )
    ).reshape(ids.shape)
    np.testing.assert_array_equal(ref, want)
    torch_ref = rx.remap_ids_reference(
        torch.from_numpy(ids), torch.from_numpy(table), ep=8, slots=plan.slots_total
    )
    np.testing.assert_array_equal(torch_ref.numpy(), want)
    try:
        got = replica_assign(
            jnp.asarray(ids),
            jnp.asarray(table),
            ep=8,
            slots=plan.slots_total,
            interpret=True,
        )
    except Exception as exc:  # pragma: no cover - no Pallas interpreter here
        pytest.skip(f"pallas interpret unavailable: {exc}")
    np.testing.assert_array_equal(np.asarray(got), want)


def _max_load(phys, slots):
    ranks = {}
    for p in set(int(x) for x in phys.reshape(-1) if x >= 0):
        ranks[p // slots] = ranks.get(p // slots, 0) + 1
    return max(ranks.values())


@pytest.mark.parametrize(
    "tokens,slots,padded,seed",
    [
        (2, 8, 0, 0),
        (8, 8, 0, 1),
        (8, 8, 0, 2),
        (16, 8, 0, 3),
        (24, 4, 8, 4),
        (32, 8, 0, 5),
        (32, 8, 0, 6),
        (96, 8, 16, 7),
    ],
)
def test_refine_lowers_max_load_and_matches_kernel(tokens, slots, padded, seed):
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.models.minimax_m3.experimental.kernels.moe_replica_assign import (
        replica_assign,
    )

    # Skewed routing (hot experts concentrated on a few home ranks).
    plan = rx.compute_placement(128, 8, slots, list(range(0, 40)))
    table = rx.copies_table(plan).numpy()
    rng = np.random.default_rng(seed)
    p = np.ones(128)
    p[:40] = 6.0
    p /= p.sum()
    ids = np.stack([rng.choice(128, 4, replace=False, p=p) for _ in range(tokens)])
    if padded:
        ids[-padded:] = -1
    tid = torch.from_numpy(ids)
    tab = torch.from_numpy(table)
    greedy = rx.remap_ids_reference(tid, tab, ep=8, slots=plan.slots_total).numpy()
    refined = rx.remap_ids_reference(
        tid, tab, ep=8, slots=plan.slots_total, refine=16
    ).numpy()
    phys_to_logical = rx.LayerPlacement.physical_to_logical(plan)
    for out in (greedy, refined):
        # Every route keeps its logical expert; one copy per expert.
        assert all(
            (i < 0 and o < 0) or phys_to_logical[o] == i
            for i, o in zip(ids.reshape(-1), out.reshape(-1))
        )
        per_e = {}
        for i, o in zip(ids.reshape(-1), out.reshape(-1)):
            if i >= 0:
                per_e.setdefault(int(i), set()).add(int(o))
        assert all(len(v) == 1 for v in per_e.values())
    assert _max_load(refined, plan.slots_total) <= _max_load(greedy, plan.slots_total)
    try:
        got = replica_assign(
            jnp.asarray(ids),
            jnp.asarray(table),
            ep=8,
            slots=plan.slots_total,
            refine=16,
            interpret=True,
        )
    except Exception as exc:  # pragma: no cover - no Pallas interpreter here
        pytest.skip(f"pallas interpret unavailable: {exc}")
    np.testing.assert_array_equal(np.asarray(got), refined)


def test_refine_finds_a_move():
    """Across seeds the refinement strictly lowers the max load somewhere."""
    plan = rx.compute_placement(128, 8, 8, list(range(0, 40)))
    tab = rx.copies_table(plan)
    p = np.ones(128)
    p[:40] = 6.0
    p /= p.sum()
    better = 0
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        ids = torch.from_numpy(
            np.stack([rng.choice(128, 4, replace=False, p=p) for _ in range(16)])
        )
        g = rx.remap_ids_reference(ids, tab, ep=8, slots=plan.slots_total).numpy()
        r = rx.remap_ids_reference(
            ids, tab, ep=8, slots=plan.slots_total, refine=16
        ).numpy()
        better += _max_load(r, plan.slots_total) < _max_load(g, plan.slots_total)
    assert better > 0


# --------------------------------------------------------------------------
# End-to-end numerics on the EP contract
# --------------------------------------------------------------------------


def _expert(x, w1, w2):
    gate, up = (x @ w1).chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up) @ w2


def _ep_moe(x, ids, weights, w1_local, w2_local, starts):
    """Sum over ranks of each rank's local contribution (fused_moe_func EP)."""
    out = torch.zeros_like(x)
    for w1, w2, start in zip(w1_local, w2_local, starts):
        local = ids.long() - start
        valid = (local >= 0) & (local < w1.shape[0])
        for t, k in itertools.product(range(ids.shape[0]), range(ids.shape[1])):
            if valid[t, k] and weights[t, k] != 0:
                e = int(local[t, k])
                out[t] += weights[t, k] * _expert(x[t], w1[e], w2[e])
    return out


@pytest.mark.parametrize("slots", [1, 2, 4])
def test_moe_output_identical_with_and_without_replicas(slots):
    torch.manual_seed(0)
    num_logical, ep, topk, hidden, inter, tokens = 32, 4, 4, 16, 8, 12
    local = num_logical // ep
    x = torch.randn(tokens, hidden, dtype=torch.float64)
    w1 = torch.randn(num_logical, hidden, 2 * inter, dtype=torch.float64) * 0.2
    w2 = torch.randn(num_logical, inter, hidden, dtype=torch.float64) * 0.2
    ids, w = _random_routing(tokens, num_logical, topk, seed=3, hot=(0, 1, 9))
    w = w.to(torch.float64)
    w[-1] = 0  # a padded token (TPU_MOE_SKIP_PADDED_TOKENS)

    base = _ep_moe(
        x,
        ids,
        w,
        [w1[r * local : (r + 1) * local] for r in range(ep)],
        [w2[r * local : (r + 1) * local] for r in range(ep)],
        [r * local for r in range(ep)],
    )

    plan = rx.compute_placement(num_logical, ep, slots, [0, 1, 9, 2])
    p2l = plan.physical_to_logical()
    s = plan.slots_total
    # What the weight loader builds: every physical slot holds its logical
    # expert's checkpoint weights.
    w1_local = [w1[p2l[r * s : (r + 1) * s]] for r in range(ep)]
    w2_local = [w2[p2l[r * s : (r + 1) * s]] for r in range(ep)]
    phys = _remap(plan, ids)
    assert not torch.equal(phys, ids)  # some work actually moved
    got = _ep_moe(x, phys, w, w1_local, w2_local, [r * s for r in range(ep)])
    # Same experts, same weights: only the cross-rank summation grouping
    # differs, so float64 agrees to rounding.
    torch.testing.assert_close(got, base, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------
# Weight loading into replica slots
# --------------------------------------------------------------------------


class _FakeExperts(torch.nn.Module):
    """vLLM RoutedExperts' loader contract, reduced to what the wrapper uses."""

    def __init__(self, num_logical, ep, rank, name):
        super().__init__()
        self.layer_name = name
        self.global_num_experts = num_logical
        self.expert_placement_strategy = "linear"
        self.moe_config = SimpleNamespace(
            moe_parallel_config=SimpleNamespace(use_ep=True), ep_size=ep, ep_rank=rank
        )
        self._local = num_logical // ep
        self._rank = rank

    def _map_global_expert_id_to_local_expert_id(self, gid):
        lo = self._rank * self._local
        return gid - lo if lo <= gid < lo + self._local else -1

    def weight_loader(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        e = self._map_global_expert_id_to_local_expert_id(expert_id)
        if e == -1:
            return False if return_success else None
        param.data[e].copy_(loaded_weight)
        return True if return_success else None


def test_weight_loader_fills_replica_slots(monkeypatch):
    monkeypatch.setattr(rx, "ENABLED", True)
    monkeypatch.setattr(rx, "SLOTS_PER_RANK", 2)
    monkeypatch.setattr(rx, "_placement_cache", {"L3": [1, 2, 9]})
    num_logical, ep = 16, 4
    ckpt = torch.arange(num_logical, dtype=torch.float32).view(-1, 1, 1) * torch.ones(
        num_logical, 2, 3
    )
    for rank in range(ep):
        layer = _FakeExperts(num_logical, ep, rank, "model.layers.3.mlp.experts")
        extra = rx.prepare(layer)
        assert extra == 2
        s = num_logical // ep + extra
        layer.w13_weight = torch.nn.Parameter(
            torch.full((s, 2, 3), -1.0), requires_grad=False
        )
        layer.w13_weight.weight_loader = layer.weight_loader
        rx.wrap_weight_loaders(layer)
        for gid in range(num_logical):
            layer.w13_weight.weight_loader(
                layer.w13_weight,
                ckpt[gid],
                "w13_weight",
                "w1",
                gid,
                return_success=True,
            )
        # The override is gone after loading.
        assert "_map_global_expert_id_to_local_expert_id" not in layer.__dict__
        plan = layer._rx_plan
        p2l = plan.physical_to_logical()[rank * s : (rank + 1) * s]
        got = layer.w13_weight.data[:, 0, 0].tolist()
        assert got == [float(v) for v in p2l]
        assert {1, 2, 9} <= set(plan.rep_logical)


def _vllm_routed_experts(num_logical, ep, rank, name):
    """A bare vLLM RoutedExperts running its own ``weight_loader``.

    vLLM 0.34's loader asserts ``expert_id < num_experts``, so replica writes
    must carry a real expert id (an out-of-range id failed the load).
    """
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.fused_moe import RoutedExperts

    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    local = num_logical // ep
    layer.layer_name = name
    layer.global_num_experts = num_logical
    layer.expert_placement_strategy = "linear"
    layer.quant_config = None
    layer.quant_method = object()
    layer.shared_expert_online_loader = None
    layer.moe_config = MagicMock()
    layer.moe_config.num_experts = num_logical
    layer.moe_config.tp_rank = 0
    layer.moe_config.tp_size = 1
    layer.moe_config.is_act_and_mul = True
    layer.moe_config.tp_shard_with_padding = False
    layer.moe_config.ep_size = ep
    layer.moe_config.ep_rank = rank
    layer.moe_config.moe_parallel_config.use_ep = True
    layer.moe_config.moe_parallel_config.tp_size = 1
    layer.expert_map_manager = SimpleNamespace(
        num_fused_shared_experts=0,
        map_global_to_local=lambda g: (
            g - rank * local if rank * local <= g < (rank + 1) * local else -1
        ),
    )
    return layer


@pytest.mark.parametrize("slots", [2, 8])
def test_vllm_loader_fills_every_replica_with_its_native_expert(monkeypatch, slots):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_torchtpu.model_loader_patches import ExpertWriteTracker

    monkeypatch.setattr(rx, "ENABLED", True)
    monkeypatch.setattr(rx, "SLOTS_PER_RANK", slots)
    monkeypatch.setattr(rx, "_placement_cache", {"L5": [1, 2, 9]})
    # slots=8 uses every expert id: a replica of each, 8 per rank.
    num_logical, ep, hidden, inter = 32, 4, 6, 4
    gen = torch.Generator().manual_seed(0)
    w1 = torch.randn(num_logical, inter, hidden, generator=gen, dtype=torch.bfloat16)
    w3 = torch.randn(num_logical, inter, hidden, generator=gen, dtype=torch.bfloat16)
    w2 = torch.randn(num_logical, hidden, inter, generator=gen, dtype=torch.bfloat16)

    # Expert ids reaching vLLM's loader with a successful write, per param.
    writes: dict[str, list[tuple[int, str]]] = {}
    orig = RoutedExperts.weight_loader

    def recording(
        self,
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success=False,
    ):
        ok = orig(
            self,
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=True,
        )
        if ok:
            writes.setdefault(weight_name, []).append((int(expert_id), shard_id))
        return ok if return_success else None

    for rank in range(ep):
        writes.clear()
        layer = _vllm_routed_experts(
            num_logical, ep, rank, "model.layers.5.mlp.experts"
        )
        assert rx.prepare(layer) == slots
        s = num_logical // ep + slots
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros(s, 2 * inter, hidden, dtype=torch.bfloat16), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros(s, hidden, inter, dtype=torch.bfloat16), requires_grad=False
        )
        loader = recording.__get__(layer)
        layer.w13_weight.weight_loader = loader
        layer.w2_weight.weight_loader = loader
        rx.wrap_weight_loaders(layer)
        for gid in range(num_logical):
            for pname, shard, w in (
                ("w13_weight", "w1", w1),
                ("w13_weight", "w3", w3),
                ("w2_weight", "w2", w2),
            ):
                p = getattr(layer, pname)
                p.weight_loader(p, w[gid], f"experts.{gid}.{pname}", shard, gid)
        assert "_map_global_expert_id_to_local_expert_id" not in layer.__dict__

        plan = layer._rx_plan
        p2l = plan.physical_to_logical()[rank * s : (rank + 1) * s]
        for slot, logical in enumerate(p2l):
            want13 = torch.cat([w1[logical], w3[logical]], dim=0)
            assert torch.equal(layer.w13_weight.data[slot], want13), (rank, slot)
            assert torch.equal(layer.w2_weight.data[slot], w2[logical]), (rank, slot)
        # Every replica slot equals its native expert's rows (bit-identical).
        for logical, rslots in plan.local_replicas(rank).items():
            native = torch.cat([w1[logical], w3[logical]], dim=0)
            for slot in rslots:
                assert torch.equal(layer.w13_weight.data[slot], native)
                assert torch.equal(layer.w2_weight.data[slot], w2[logical])
        # Each local slot is written under its own in-range id, so the
        # staging tracker completes each parameter exactly at its last write.
        for pname, param in (
            ("w13_weight", layer.w13_weight),
            ("w2_weight", layer.w2_weight),
        ):
            seen = [w for k, v in writes.items() if k.endswith(pname) for w in v]
            assert all(0 <= e < num_logical for e, _ in seen)
            assert len(set(seen)) == len(seen)
            tracker = ExpertWriteTracker()
            done = [tracker.record(param, e, sh) for e, sh in seen]
            assert done[-1] and not any(done[:-1])
        rx.install(layer)


def test_prepare_off_or_unsupported(monkeypatch):
    layer = _FakeExperts(16, 4, 0, "model.layers.0.mlp.experts")
    monkeypatch.setattr(rx, "ENABLED", False)
    assert rx.prepare(layer) == 0
    monkeypatch.setattr(rx, "ENABLED", True)
    monkeypatch.setattr(rx, "SLOTS_PER_RANK", 1)
    monkeypatch.setattr(rx, "_placement_cache", {})
    widened = []
    monkeypatch.setattr(rx, "_widen_ep_weight_filter", lambda: widened.append(1))
    layer.moe_config.moe_parallel_config.use_ep = False
    assert rx.prepare(layer) == 0
    assert not hasattr(layer, "_rx_plan")
    # The filter is off whenever the flag is set: a static permutation relies
    # on it to fetch its slots' experts (expert_load).
    assert widened == [1]


def test_install_registers_physical_buffers(monkeypatch):
    monkeypatch.setattr(rx, "ENABLED", True)
    monkeypatch.setattr(rx, "SLOTS_PER_RANK", 1)
    monkeypatch.setattr(rx, "_placement_cache", {})
    layer = _FakeExperts(16, 4, 2, "model.layers.0.mlp.experts")
    assert rx.prepare(layer) == 1
    layer.w13_weight = torch.nn.Parameter(torch.zeros(5, 2, 2), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(torch.zeros(5, 2, 2), requires_grad=False)
    for p in (layer.w13_weight, layer.w2_weight):
        p.weight_loader = layer.weight_loader
    rx.wrap_weight_loaders(layer)
    with pytest.raises(RuntimeError, match="never loaded"):
        rx.install(layer)
    for gid in range(16):
        for p in (layer.w13_weight, layer.w2_weight):
            p.weight_loader(p, torch.ones(2, 2), "w", "w1", gid)
    layer.register_buffer("_experts_start", torch.tensor(8, dtype=torch.int32))
    rx.install(layer)
    assert int(layer._experts_start) == 2 * 5
    assert layer._rx_copies.shape == (16, 2)
    assert rx.num_physical(layer) == 20
    ids = torch.tensor([[0, 15]], dtype=torch.int32)
    phys = rx.to_physical(layer, ids, torch.ones(1, 2))
    p2l = layer._rx_plan.physical_to_logical()
    assert [p2l[i] for i in phys[0].tolist()] == [0, 15]


def test_prepare_skips_graphs_traced_once_for_every_bucket(monkeypatch):
    """The MTP draft ("eagle_head") is not re-traced per bucket group; keep it
    on plain experts."""
    monkeypatch.setattr(rx, "ENABLED", True)
    monkeypatch.setattr(rx, "SLOTS_PER_RANK", 2)
    monkeypatch.setattr(rx, "_placement_cache", {})
    layer = _FakeExperts(16, 4, 0, "mtp.layers.0.mlp.experts")
    monkeypatch.setattr(rx, "_model_tag", lambda: "eagle_head")
    assert rx.prepare(layer) == 0
    assert not hasattr(layer, "_rx_plan")
    monkeypatch.setattr(rx, "_model_tag", lambda: "backbone")
    assert rx.prepare(layer) == 2


def test_assign_op_signature_resolves():
    """jax_op reads the body's type hints (module-level names only)."""
    import typing

    hints = typing.get_type_hints(rx._assign_jax)
    assert hints["ep"] is int and hints["slots"] is int


# --------------------------------------------------------------------------
# Moves from the native assignment (TPU_MOE_REPLICA_ASSIGN_MOVES)
# --------------------------------------------------------------------------


def _moves_rule(ids, plan):
    """Independent restatement: all-native loads, then one in-order pass over
    the copies (slot j of every rank before slot j + 1)."""
    local, ep = plan.local_native, plan.ep
    hit = {e for e in ids.reshape(-1).tolist() if e >= 0}
    load = [0] * ep
    for e in hit:
        load[e // local] += 1
    pick = {e: plan.native_physical(e) for e in range(plan.num_logical)}
    for j in range(plan.slots):
        for r in range(ep):
            i = r * plan.slots + j
            e = plan.rep_logical[i]
            h = e // local
            if e in hit and load[h] > load[r] + 1:
                load[h] -= 1
                load[r] += 1
                pick[e] = plan.alt_physical(i)
    pick[-1] = -1
    return np.vectorize(pick.get)(ids)


@pytest.mark.parametrize(
    "tokens,slots,padded", [(1, 1, 0), (8, 2, 0), (24, 4, 8), (96, 2, 16), (512, 4, 0)]
)
def test_moves_match_rule_and_keep_experts_whole(tokens, slots, padded):
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.models.minimax_m3.experimental.kernels.moe_replica_assign import (
        replica_moves,
    )

    plan = rx.compute_placement(128, 8, slots, list(range(0, 48, 2)))
    moves = jnp.asarray(rx.moves_tensor(plan).numpy())
    rng = np.random.default_rng(tokens)
    # Skewed: half the routes go to experts 0..47 (ranks 0..2).
    hot = [rng.choice(48, 2, replace=False) for _ in range(tokens)]
    cold = [rng.choice(80, 2, replace=False) + 48 for _ in range(tokens)]
    ids = np.concatenate([np.stack(hot), np.stack(cold)], axis=1)
    if padded:
        ids[-padded:] = -1
    want = _moves_rule(ids, plan)
    kw = dict(num_experts=128, ep=8, local=plan.local_native, slots=plan.slots_total)
    host = np.asarray(replica_moves(jnp.asarray(ids), moves, **kw))
    np.testing.assert_array_equal(host, want)
    p2l = np.array(plan.physical_to_logical() + [-1])
    np.testing.assert_array_equal(p2l[host], ids)
    for e in set(ids.reshape(-1).tolist()) - {-1}:
        assert len(set(host[ids == e].tolist())) == 1
    before = _max_load(ids, plan.local_native)
    assert _max_load(host, plan.slots_total) <= before
    try:
        got = replica_moves(jnp.asarray(ids), moves, interpret=True, **kw)
    except Exception as exc:  # pragma: no cover - no Pallas interpreter here
        pytest.skip(f"pallas interpret unavailable: {exc}")
    np.testing.assert_array_equal(np.asarray(got), want)


def test_moves_table_order():
    from vllm_torchtpu.models.minimax_m3.experimental.kernels.moe_replica_assign import (
        moves_table,
    )

    # rep[r * slots + j]: slot j of every rank comes before slot j + 1.
    got = moves_table([10, 11, 20, 21], [100, 101, 200, 201], ep=2, slots=2)
    assert got == [10, 100, 20, 200, 11, 101, 21, 201]


def test_moves_op_signature_resolves():
    import typing

    hints = typing.get_type_hints(rx._moves_jax)
    assert hints["local"] is int and hints["slots"] is int


def test_kernels_map_large_batches_to_native_copies():
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.models.minimax_m3.experimental.kernels.moe_replica_assign import (
        replica_assign,
        replica_moves,
    )

    plan = rx.compute_placement(128, 8, 2, list(range(0, 48, 2)))
    tokens = rx.MAX_ROUTES // 4 + 1
    rng = np.random.default_rng(1)
    ids = rng.integers(-1, 128, size=(tokens, 4)).astype(np.int32)
    want = [plan.native_physical(e) if e >= 0 else -1 for e in ids.reshape(-1)]
    moves = jnp.asarray(rx.moves_tensor(plan).numpy())
    kw = dict(num_experts=128, ep=8, local=plan.local_native, slots=plan.slots_total)
    got = replica_moves(jnp.asarray(ids), moves, **kw)
    assert np.asarray(got).reshape(-1).tolist() == want
    table = jnp.asarray(rx.copies_table(plan).numpy())
    old = replica_assign(jnp.asarray(ids), table, ep=8, slots=plan.slots_total)
    assert np.asarray(old).reshape(-1).tolist() == want


@pytest.mark.parametrize("moves", [False, True])
def test_native_experts_only_under_moves(monkeypatch, moves):
    """The combine plans for the native groups only under
    TPU_MOE_REPLICA_ASSIGN_MOVES; otherwise for every local group."""
    plan = rx.compute_placement(128, 8, 2, list(range(0, 48, 2)))
    layer = SimpleNamespace(_rx_plan=plan)
    monkeypatch.setattr(rx, "MOVES", moves)
    assert rx.native_experts(layer) == (plan.local_native if moves else None)
    assert rx.native_experts(SimpleNamespace()) is None
