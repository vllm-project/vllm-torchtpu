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
"""Whole-step MoE redundant expert copies (VLLM_TPU_MK_EXPERT_COPIES).

- `place_copies_rows` against a pure-Python reference of the R - 1 balancing rounds on
  the served geometry (E=512, TOPK=10, R=8, 21 copies): the picks' expert ids are
  untouched, every hit expert is streamed by exactly one rank, from the right slot.
- Parameter resolution, the env knob and its exclusion of the vectorized dedup.
- `expert_copy_operands`: each copy slot holds the expert `default_eplb_cores` places.
- One EP MoE layer (R=2, PIPE_EP) in interpret mode: copies off is bitwise the
  no-copies kernel; copies on is close to it (another reduction grouping) and zeroed
  copies are caught.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.megakernel.megakernel_helpers import TINY_TILES, FakeGeometry
from vllm_torchtpu.megakernel import planner, vmem
from vllm_torchtpu.megakernel.blocks import MoEBlock
from vllm_torchtpu.megakernel.blocks.moe.topk import (
    FIRST_BIT,
    SLOT_BIT,
    place_copies_rows,
)
from vllm_torchtpu.megakernel.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.models.qwen35 import Qwen35Geometry, default_eplb_cores
from vllm_torchtpu.megakernel.spec import LayerType, ModelSpec

E, TOPK, R, COPIES = 512, 10, 8, 21
ER = E // R


def _codes(layer: int, r: int, er: int, copies: int, e: int) -> np.ndarray:
    g = Qwen35Geometry(L=layer + 1, E=e, moe_tp=False, e_slots=er + copies)
    cores = default_eplb_cores(g, r)
    return np.asarray(
        planner.encode_ecopy(e, er, er + copies, False, cores[layer]), np.int32
    )


def _reference(rows: np.ndarray, B: int, cpi: np.ndarray, r: int, er: int, extra: int):
    """Owner rank and slot of each hit expert after the balancing rounds."""
    hit = sorted({int(x) for x in rows[:B].reshape(-1)})
    owner = {e: e // er for e in hit}
    load = [0] * r
    for e in hit:
        load[owner[e]] += 1
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for e in hit:
        c = int(cpi[e])
        if c > 0:
            r1, k = divmod(c - 1, extra)
            s = (r1 - owner[e]) % r
            groups.setdefault((owner[e], s), []).append((k // (r - 1), e))
    dest = dict(owner)
    for s in range(1, r):
        mv = []
        for o in range(r):
            cand = sorted(groups.get((o, s), []))
            n = max(0, (load[o] - load[(o + s) % r]) // 2)
            mv.append(min(n, len(cand)))
            for _, e in cand[: mv[o]]:
                dest[e] = (o + s) % r
        load = [load[o] - mv[o] + mv[(o - s) % r] for o in range(r)]
    slot = {}
    for e in hit:
        if dest[e] != owner[e]:
            slot[e] = er + (int(cpi[e]) - 1) % extra
        else:
            slot[e] = e - owner[e] * er
    return dest, slot, load


def _ids_sel(rows: np.ndarray, mr: int, e: int):
    b, k = rows.shape
    rng = np.random.default_rng(b * 7 + 1)
    ids = np.zeros((mr, 128), np.int32)
    ids[:b, :k] = rows
    ids[b:, :k] = rng.integers(0, e, size=(mr - b, k))  # padding rows: junk picks
    ids[:, k:] = rng.integers(0, e, size=(mr, 128 - k))  # lanes >= TOPK ignored
    sel = np.zeros((mr, e), bool)
    for i in range(mr):
        sel[i, ids[i, :k]] = True
    return ids, sel


def _place(ids, sel, cpi, me, B, r=R, er=ER, extra=COPIES, topk=TOPK):
    f = jax.jit(
        lambda a, s, c, m: place_copies_rows(
            a, s, c, m, B=B, R=r, ER=er, EXTRA=extra, TOPK=topk, roll=jnp.roll
        )
    )
    return np.asarray(f(jnp.asarray(ids), jnp.asarray(sel), jnp.asarray(cpi[None]), me))


def _routing(kind: str, B: int, rng) -> np.ndarray:
    if kind == "random":
        return np.stack([rng.choice(E, TOPK, replace=False) for _ in range(B)])
    if kind == "rank_hot":  # rank 3's experts dominate
        pool = np.unique(np.concatenate([np.arange(3 * ER, 4 * ER), rng.choice(E, 32)]))
        return np.stack([rng.choice(pool, TOPK, replace=False) for _ in range(B)])
    if kind == "zipf":
        p = 1.0 / np.arange(1, E + 1) ** 1.1
        p = rng.permutation(p / p.sum())
        return np.stack([rng.choice(E, TOPK, replace=False, p=p) for _ in range(B)])
    raise ValueError(kind)


@pytest.mark.parametrize("B", [4, 8, 16, 24, 32])
@pytest.mark.parametrize("kind", ["random", "rank_hot", "zipf"])
def test_place_copies_matches_reference(B: int, kind: str):
    rng = np.random.default_rng(B * 3 + len(kind))
    for layer in (0, 17):
        cpi = _codes(layer, R, ER, COPIES, E)
        rows = _routing(kind, B, rng)
        ids, sel = _ids_sel(rows, -(-B // 8) * 8, E)
        dest, slot, load = _reference(rows, B, cpi, R, ER, COPIES)
        streamed: dict[int, int] = {}
        for me in range(R):
            out = _place(ids, sel, cpi, me, B)
            # routing untouched: every pick keeps its expert id
            np.testing.assert_array_equal(out[:, :TOPK] & ((1 << SLOT_BIT) - 1), ids[:, :TOPK])
            np.testing.assert_array_equal(out[:, TOPK:], ids[:, TOPK:])
            assert (out[B:, :TOPK] >> FIRST_BIT == 0).all()  # padding rows never stream
            first_seen = set()
            for b in range(B):
                for k in range(TOPK):
                    v = int(out[b, k])
                    e = v & ((1 << SLOT_BIT) - 1)
                    flag = v >> FIRST_BIT
                    want = dest[e] == me and e not in first_seen
                    first_seen.add(e)
                    assert flag == int(want), (b, k, e, me)
                    if flag:
                        assert (v >> SLOT_BIT) & 127 == slot[e]
                        assert e not in streamed
                        streamed[e] = me
        assert sorted(streamed) == sorted(dest)  # every hit expert exactly once
        assert max(load) <= max(np.bincount([e // ER for e in dest], minlength=R))


def test_place_copies_without_codes_is_static_ownership():
    """All-zero codes: each rank streams exactly its own hit experts."""
    rng = np.random.default_rng(5)
    B = 16
    rows = _routing("random", B, rng)
    ids, sel = _ids_sel(rows, B, E)
    for me in (0, 5):
        out = _place(ids, sel, np.zeros(E, np.int32), me, B)
        got = {int(v) & 511 for v in out[:B, :TOPK].reshape(-1) if v >> FIRST_BIT}
        assert got == {int(e) for e in rows.reshape(-1) if e // ER == me}


def test_place_copies_balances():
    """Busiest rank, uniform routing: the copies cut its excess over the mean."""
    rng = np.random.default_rng(9)
    cpi = _codes(0, R, ER, COPIES, E)
    ex0 = ex1 = 0.0
    for _ in range(40):
        rows = _routing("random", 16, rng)
        dest, _, load = _reference(rows, 16, cpi, R, ER, COPIES)
        n = len(dest)
        ex0 += max(np.bincount([e // ER for e in dest], minlength=R)) - n / R
        ex1 += max(load) - n / R
    assert ex1 < 0.5 * ex0, (ex0, ex1)


def _geom(e_slots: int):
    return FakeGeometry(
        L=1, att_every=1, H=256, NH=2, NKV=1, HD=128, E=128, TOPK=8, I=128,
        IS=256, moe_tp=False, e_slots=e_slots,
    )


def test_copy_rounds_resolution():
    for e_slots, split, want in ((0, False, False), (72, False, True), (72, True, True)):
        moe = MoEBlock(split_copies=split)
        ms = ModelSpec("moe_cp", config=_geom(e_slots), layer_type=LayerType("lt", slots=(moe,)))
        tiles = dataclasses.replace(
            TINY_TILES, bank=512 << 10, nbd=8, nbe=6, ebank=32 << 10
        ).with_blocks({"moe": {"copy_rounds": True, "dedup_vec": True}})
        ex = ExecSpec(B=16, T=1, R=2, ctx=128, stack_e=True, tiles=tiles)
        cp, _ = vmem.build_scratch(ms, ex)
        mp = cp.block("moe")
        assert mp.copy_rounds is want and mp.ECOPY is want
        assert mp.dedup_vec is (not want)  # dedup_vec needs the no-copies path
        assert mp.SPLIT is (want and split)
        names = set(cp.plan.weight_decls)
        assert ({"e13x", "e2x", "esx"} <= names) is (want and split)
        if want and split:
            assert cp.plan.weight_decls["e13"].lead_dims == (64,)
            assert cp.plan.weight_decls["e13x"].lead_dims == (8,)


def test_expert_copies_env(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.megakernel.models.qwen38 import Qwen38Geometry
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc

    g = Qwen38Geometry()
    monkeypatch.delenv("VLLM_TPU_MK_EXPERT_COPIES", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC", raising=False)
    assert "VLLM_TPU_MK_EXPERT_COPIES" in envs.environment_variables
    assert wsc.expert_slots(g, 8) == 0
    assert wsc.wholestep_tiles(16).block("moe").copy_rounds is False
    monkeypatch.setenv("VLLM_TPU_MK_EXPERT_COPIES", "21")
    assert wsc.expert_slots(g, 8) == 64 + 21
    assert wsc.wholestep_tiles(16).block("moe").copy_rounds is True
    monkeypatch.setenv("VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC", "1")
    with pytest.raises(ValueError, match="ROUTE_DEDUP_VEC"):
        wsc.expert_slots(g, 8)
    monkeypatch.delenv("VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC")
    monkeypatch.setenv("VLLM_TPU_MK_EXPERT_COPIES", "64")
    with pytest.raises(AssertionError):
        wsc.expert_slots(g, 8)


def test_expert_copy_operands_hold_placed_experts():
    """Simulated R ranks: every copy slot holds its placed expert (weights, scales),
    and the `ecopy` codes point at that slot."""
    import torch

    from vllm_torchtpu.megakernel.models.qwen38 import Qwen38Geometry
    from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_weights import (
        expert_copy_operands,
    )

    r, e, copies, L, h, i = 4, 32, 3, 3, 8, 4
    er = e // r
    gi = dataclasses.replace(Qwen38Geometry().inner(r, 4), E=e)

    class Experts:
        def __init__(self, rank, j):
            base = (j * 1000 + rank * er + torch.arange(er)).float()
            self.w13_weight = base[:, None, None] + torch.zeros(er, h, 2 * i)
            self.w2_weight = base[:, None, None] + torch.zeros(er, i, h)

    class Mlp:
        def __init__(self, rank, j):
            self.experts = Experts(rank, j)

    mlps = {q: [Mlp(q, j) for j in range(L)] for q in range(r)}
    es = {
        q: torch.stack([
            (j * 1000 + q * er + torch.arange(er)).float()[:, None, None]
            + torch.zeros(er, 1, 2 * i + h) for j in range(L)
        ]) for q in range(r)
    }
    for me in range(r):
        calls = []

        def gather(t, me=me):  # rank-order concat of what every rank would send
            n = len(calls)
            calls.append(n)
            j, kind = divmod(n, 3)
            parts = []
            for q in range(r):
                send = torch.tensor([(j + k) % er for k in range(copies)])
                src = (mlps[q][j].experts.w13_weight, mlps[q][j].experts.w2_weight,
                       es[q][j])[kind]
                parts.append(src[send])
            return torch.cat(parts)

        e13x, e2x, esx, ecopy = expert_copy_operands(
            [mlps[me][j] for j in range(L)], gi, r, copies, es[me], me=me, gather=gather
        )
        assert len(e13x) == L and esx.shape == (L * copies, 1, 2 * i + h)
        for j in range(L):
            for k in range(copies):
                owner = (me + 1 + k % (r - 1)) % r
                want = j * 1000 + owner * er + (j + k) % er
                assert float(e13x[j][k, 0, 0]) == want
                assert float(e2x[j][k, 0, 0]) == want
                assert float(esx[j * copies + k, 0, 0]) == want
                code = int(ecopy[j, owner * er + (j + k) % er])
                assert code == 1 + me * copies + k


LR, LE, LTOPK, LH, LIR, LISR = 2, 128, 8, 256, 128, 128  # layer test geometry
LHOT = 5


def _layer(B: int, copies: int, zero_copies: bool = False, hot: bool = False):
    """Hidden rows after one EP MoE layer (+ residual) on every rank, and its params.

    The same random experts with `copies` redundant copies (split operands holding
    the placed experts, `copy_rounds`) or without (`copies=0`). `zero_copies`: the copy
    operands hold zeros (negative control)."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from tests.megakernel.megakernel_helpers import MiniCtx
    from vllm_torchtpu.megakernel import comm, stream
    from vllm_torchtpu.megakernel.ops import BF16, F32, FP8, I32

    devs = jax.devices("cpu")
    assert len(devs) >= LR
    er = LE // LR
    tiles = dataclasses.replace(
        TINY_TILES, bank=512 << 10, nbd=8, nbe=6, ebank=32 << 10, war=1
    ).with_blocks(
        {"moe": {"pipe_ep": True, "moe_unroll": True, "topk_lanes": True,
                 "copy_rounds": bool(copies)}}
    )
    g = FakeGeometry(
        L=1, att_every=1, H=LH, NH=2, NKV=1, HD=128, E=LE, TOPK=LTOPK, I=LIR,
        IS=LISR * LR, moe_tp=False, e_slots=er + copies if copies else 0,
    )
    moe = MoEBlock(split_copies=bool(copies))
    ms = ModelSpec("moe_cp", config=g, layer_type=LayerType("lt", slots=(moe,)))
    ex = ExecSpec(
        B=B, T=1, R=LR, ctx=128, stack_e=True, tiles=tiles,
        interpret=pltpu.InterpretParams(),
    )
    cp, scratch = vmem.build_scratch(ms, ex)
    mp = cp.block("moe")
    assert mp.PIPE_EP
    p = cp.plan
    wsh = planner.weight_shapes(ms, ex, p)
    osh = planner.kernel_out_shapes(ms, ex, p)
    s_names = list(scratch.keys())

    keys = jax.random.split(jax.random.PRNGKey(7 + B), 14)
    hid = jax.random.normal(keys[0], (ex.M, LH), dtype=F32) * 0.5
    router = jax.random.normal(keys[2], (LH, LE), dtype=F32) * 0.1
    if hot:  # every row leans along v, expert LHOT's router column is v
        v = jnp.sign(jax.random.normal(keys[12], (LH,), dtype=F32))
        hid = hid * 0.2 + v[None, :]
        router = router.at[:, LHOT].set(v * 0.5)
    hid = hid.astype(BF16)
    router = router.astype(BF16)
    post_norm = jax.random.uniform(keys[1], (LH,), dtype=F32, minval=-0.2, maxval=0.2)
    sh_gate = jax.random.normal(keys[3], (LH,), dtype=F32) * 0.2
    sh13 = (jax.random.normal(keys[4], (LR, LH, 2 * LISR), dtype=F32) * 0.4).astype(FP8)
    sh13_s = jax.random.uniform(keys[5], (LR, 2 * LISR), dtype=F32, minval=0.05, maxval=0.15)
    sh2 = (jax.random.normal(keys[6], (LR, LISR, LH), dtype=F32) * 0.4).astype(FP8)
    sh2_s = jax.random.uniform(keys[7], (LR, LH), dtype=F32, minval=0.05, maxval=0.15)
    e13 = (jax.random.normal(keys[8], (LR, er, LH, 2 * LIR), dtype=F32) * 0.4).astype(FP8)
    e13_s = jax.random.uniform(keys[9], (LR, er, 2 * LIR), dtype=F32, minval=0.05, maxval=0.15)
    e2 = (jax.random.normal(keys[10], (LR, er, LIR, LH), dtype=F32) * 0.4).astype(FP8)
    e2_s = jax.random.uniform(keys[11], (LR, er, LH), dtype=F32, minval=0.05, maxval=0.15)
    es = jnp.concatenate([e13_s, e2_s], axis=-1)  # [R, ER, X]

    lay = p.smalls_layout
    sm = jnp.zeros((LR, 1, 1, p.smalls_width), dtype=F32)
    smalls = [
        ("post_norm", jnp.broadcast_to(post_norm[None, :], (LR, LH))),
        ("sh13_s", sh13_s),
        ("sh2_s", sh2_s),
        ("sh_gate", jnp.broadcast_to(sh_gate[None, :], (LR, LH))),
    ]
    w_by_name = {
        "router": jnp.broadcast_to(router[None, ...], (LR, 1, LH, LE)).reshape(
            LR, *wsh["router"][0]
        ),
        "sh13": sh13.reshape(LR, *wsh["sh13"][0]),
        "sh2": sh2.reshape(LR, *wsh["sh2"][0]),
        "e13": e13.reshape(LR, *wsh["e13"][0]),
        "e2": e2.reshape(LR, *wsh["e2"][0]),
        "es": es.reshape(LR, *wsh["es"][0]),
        "final_norm": jnp.zeros((LR, *wsh["final_norm"][0]), dtype=F32),
    }
    if copies:
        gq = Qwen35Geometry(L=1, E=LE, moe_tp=False, e_slots=er + copies)
        cores = default_eplb_cores(gq, LR)[0]
        codes = jnp.asarray(planner.encode_ecopy(LE, er, er + copies, False, cores), F32)
        smalls.append(("ecopy", jnp.broadcast_to(codes[None, :], (LR, LE))))
        idx = jnp.asarray([[c for c in cores[r][er:]] for r in range(LR)])  # [R, x]
        own_r, loc = idx // er, idx % er
        e13x = e13[own_r, loc]  # [R, x, H, 2 IR]
        e2x = e2[own_r, loc]
        esx = es[own_r, loc][:, :, None, :]
        if zero_copies:
            e13x, e2x = jnp.zeros_like(e13x), jnp.zeros_like(e2x)
        w_by_name["e13x"] = e13x.reshape(LR, *wsh["e13x"][0])
        w_by_name["e2x"] = e2x.reshape(LR, *wsh["e2x"][0])
        w_by_name["esx"] = esx.reshape(LR, *wsh["esx"][0])
    for name, val in smalls:
        o, w = lay[name]
        sm = sm.at[:, 0, 0, o : o + w].set(val)
    w_by_name["smalls"] = sm

    def pallas_body(pos_ref, hid_ref, *rest):
        n_w, n_o = len(p.w_names), len(p.o_names)
        W = dict(zip(p.w_names, rest[:n_w]))
        O = dict(zip(p.o_names, rest[n_w : n_w + n_o]))  # noqa: E741
        scr = dict(zip(s_names, rest[n_w + n_o :]))
        me = lax.axis_index("tp").astype(I32)
        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, LR):
            pl.semaphore_signal(
                barrier, 1, device_id=(me ^ off,), device_id_type=pl.DeviceIdType.MESH
            )
        pl.semaphore_wait(barrier, LR - 1)
        ring = stream.TwoRing(cp.stream, W, scr, me, interpret=True)
        ar = comm.AllReduceRing(cp.comm, scr, me)
        ctx = MiniCtx(
            g=g, ex=ex, core_plan=cp, pos_ref=pos_ref, W=W, ST={}, O=O, scr=scr,
            me=me, stream=ring, comm=ar,
        )
        for i in range(cp.stream.NBD):
            ring.fetch(jnp.int32(i))
        pltpu.make_async_copy(W["smalls"].at[0], scr["sm"].at[0], scr["sm_sem"].at[0]).start()
        moe.prologue(ctx)
        scr["res"][...] = hid_ref[: ex.MB].astype(F32)
        scr["mix"][...] = jnp.zeros(scr["mix"].shape, F32)
        moe.init_buffers(ctx)
        pltpu.make_async_copy(W["smalls"].at[0], scr["sm"].at[0], scr["sm_sem"].at[0]).wait()
        moe.on_layer_start(ctx, jnp.int32(0), jnp.int32(0))
        ring.begin_layer(jnp.int32(0))
        ctx.apply_input_norm(moe.input_norm, jnp.int32(0))
        part_moe = moe.emit(ctx, jnp.int32(0), jnp.int32(0))
        ar.add_residual(ar.allreduce(0, part_moe, jnp.bool_(True)))
        ar.drain_sends()
        O["hidden"][: ex.MB] = scr["res"][...].astype(BF16)
        if ex.MB < ex.M:
            O["hidden"][ex.MB :] = jnp.zeros((ex.M - ex.MB, LH), BF16)

    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
    ] + [pl.BlockSpec(memory_space=pltpu.HBM) for _ in p.w_names]
    call = pl.pallas_call(
        pallas_body,
        out_shape=[jax.ShapeDtypeStruct(*osh[k]) for k in p.o_names],
        in_specs=in_specs,
        out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM) for _ in p.o_names],
        scratch_shapes=[scratch[k] for k in s_names],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=ex.interpret,
    )
    mesh = Mesh(devs[:LR], ("tp",))
    step = jax.jit(
        jax.shard_map(
            lambda pos_in, hid_in, *ws: call(pos_in, hid_in[0], *[w[0] for w in ws])[0][
                None
            ],
            mesh=mesh,
            in_specs=(P(), P("tp"), *(P("tp") for _ in p.w_names)),
            out_specs=P("tp"),
            check_vma=False,
        )
    )
    pos = jnp.arange(1, B + 1, dtype=I32)
    hid_rep = jnp.broadcast_to(hid[None, ...], (LR, ex.M, LH))
    out = jax.block_until_ready(step(pos, hid_rep, *[w_by_name[k] for k in p.w_names]))
    return np.asarray(out[:, :B]).astype(np.float32), mp


def _compare(B: int, hot: bool) -> None:
    base, mp0 = _layer(B, 0, hot=hot)
    on, mp1 = _layer(B, 8, hot=hot)
    neg, _ = _layer(B, 8, zero_copies=True, hot=hot)
    assert not mp0.ECOPY and mp1.copy_rounds and mp1.SPLIT
    a, b, c = (x.astype(np.float32) for x in (base, on, neg))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    scale = float(np.abs(a).max())
    err = float(np.abs(b - a).max())
    err_neg = float(np.abs(c - a).max())
    print(f"B={B} hot={hot} max|on-off|={err:.4g} max|zeroed-off|={err_neg:.4g} scale={scale:.4g}")
    assert err <= 2e-2 * scale, (err, scale)
    if not hot:  # (the hot case may balance without moving any copy)
        assert err_neg > 10 * max(err, 1e-3 * scale), (err_neg, err)


@pytest.mark.slow
@pytest.mark.parametrize("B,hot", [(8, False), (16, False), (16, True)])
def test_expert_copies_layer_close(B: int, hot: bool):
    """One EP MoE layer (R=2, ER=64, 8 copies, PIPE_EP) in interpret mode."""
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=(f"{flags} --xla_allow_excess_precision=false --xla_cpu_max_isa=AVX").strip(),
    )
    code = (
        "from tests.megakernel.test_moe_expert_copies import _compare; "
        f"_compare({B}, {hot}); print('OK')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=3600,
    )
    print(r.stdout[-2000:])
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-3000:] + r.stderr[-6000:]
