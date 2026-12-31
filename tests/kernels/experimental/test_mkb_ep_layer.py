# SPDX-License-Identifier: Apache-2.0
"""MKB WS5: one EP layer's MoE block in one call (mkb.ep_layer.ep_moe: Kernel A body with the EP routed hook) ==
a composition of Kernel A's own steps (mega_moe debug outputs: normed rows, routing table, shared part) + the
served EP routed composition (ep_routed.served_reference) + the rank-order f32 all-reduce, bitwise. Pallas TPU
interpret over 8 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels import moe_replica_assign as rxa  # noqa: E402
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ep_layer as epl  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr  # noqa: E402
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import pack  # noqa: E402

N, H, F, IS = 8, 1024, 512, 128
LOCAL, RED = 2, 1
E, G = N * LOCAL, LOCAL + RED
L = 3
F32, BF16 = jnp.float32, jnp.bfloat16
FP4 = jnp.float4_e2m1fn


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _weights(rng):
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    common = dict(norm_w=jnp.asarray(1 + 0.1 * g(H), F32), gate_w=jnp.asarray(g(E, H) * 0.05),
                  bias=jnp.asarray(g(E) * 0.01),
                  sh_w1=jnp.asarray(g(N, H, 2 * IS) * 64).astype(jnp.float8_e4m3fn),
                  sh_s1=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, 2 * IS)), BF16),
                  sh_w2=jnp.asarray(g(N, IS, H) * 64).astype(jnp.float8_e4m3fn),
                  sh_s2=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, H)), BF16))
    ep = dict(w13=jnp.asarray(g(N, L, G, H, 2 * F) * 2).astype(FP4),
              s13=jnp.asarray(rng.uniform(0.002, 0.01, (N, L, G, H // 128, 1, 2 * F)), F32),
              w2=jnp.asarray(g(N, L, G, F, H) * 2).astype(FP4),
              s2=jnp.asarray(rng.uniform(0.002, 0.01, (N, L, G, F // 128, 1, H)), F32))
    # a TP-dense record set for the reference's Kernel A debug run (its routed output is not used)
    fs = 256
    w1 = jnp.zeros((E, H, 2 * fs), FP4)
    s1 = jnp.full((E, H // 128, 2 * fs), 0.01, F32)
    w2 = jnp.zeros((E, fs, H), FP4)
    s2 = jnp.full((E, fs // 128, H), 0.01, F32)
    tw, ts = pack(w1, s1, w2, s2)
    return common, ep, jnp.broadcast_to(tw, (N,) + tw.shape), jnp.broadcast_to(ts, (N,) + ts.shape)


def _moves():
    rep_l = [((r + 3) % N) * LOCAL + (r % LOCAL) for r in range(N)]
    rep_p = [r * G + LOCAL for r in range(N)]
    return jnp.asarray(rxa.moves_table(rep_l, rep_p, N, RED), jnp.int32)


def _rh_tab():
    import dataclasses

    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh

    @dataclasses.dataclass(frozen=True)
    class _Dev:
        id: int
        coords: tuple
        core_on_chip: int

    return rh.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)])


def _run(t, layer, seed=0, ref_layer=None, rh_mode=None, overlap="", ep_kw=None):
    """rh_mode (bf16 | i8): both all-reduces in the RH form (ep_moe ar="rh_<mode>"); the reference's Kernel A debug
    run uses the same form (mega_moe rh=) and its final sum is the served tp_all_reduce_rh kernel (interpret)."""
    ref_layer = layer if ref_layer is None else ref_layer
    tab = _rh_tab() if rh_mode else None
    ar_kw = dict(ar=f"rh_{rh_mode}", ar_tab=tab) if rh_mode else {}
    ka_kw = dict(rh=(tab, rh_mode, 2, 8)) if rh_mode else {}
    rng = np.random.default_rng(seed)
    common, ep, tw, ts = _weights(rng)
    moves = _moves()
    xa = jnp.asarray(rng.standard_normal((N, t, H)) * 0.3, BF16)
    res = jnp.broadcast_to(jnp.asarray(rng.standard_normal((1, t, H)), BF16), (N, t, H))
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    REP = ("norm_w", "gate_w", "bias")
    cn = list(common)

    def mkb_body(xa, res, w13, s13, w2, s2, *cw):
        c = {k: (v if k in REP else v[0]) for k, v in zip(cn, cw)}
        o, r = epl.ep_moe(xa[0], res[0], c["norm_w"], c["gate_w"], c["bias"], c["sh_w1"], c["sh_s1"], c["sh_w2"],
                          c["sh_s2"], w13[0], s13[0], w2[0], s2[0], moves, jnp.int32(layer), n=N, rank_axis="x",
                          num_experts=E, local=LOCAL, groups=G, chunk=256, interpret=True, overlap=overlap, **ar_kw,
                          **(ep_kw or {}))
        return o[None], r[None]

    def ka_body(xa, res, tw, ts, *cw):
        c = {k: (v if k in REP else v[0]) for k, v in zip(cn, cw)}
        outs = mk.mega_moe(xa[0], res[0], c["norm_w"], c["gate_w"], c["bias"], c["sh_w1"], c["sh_s1"], c["sh_w2"],
                           c["sh_s2"], tw[0], ts[0], None, None, n=N, rank_axis="x", router_prec="bf16", wdma=True,
                           debug=True, interpret=True, **ka_kw)
        return tuple(o[None] for o in jax.tree.leaves(outs))

    cspecs = [P() if k in REP else P("x") for k in cn]
    got = jax.jit(jax.shard_map(mkb_body, mesh=mesh, in_specs=(P("x"),) * 6 + tuple(cspecs),
                                out_specs=(P("x"), P("x")), check_vma=False))(
        xa, res, ep["w13"], ep["s13"], ep["w2"], ep["s2"], *common.values())
    ka = jax.jit(jax.shard_map(ka_body, mesh=mesh, in_specs=(P("x"),) * 4 + tuple(cspecs),
                               out_specs=(P("x"),) * 6, check_vma=False))(xa, res, tw, ts, *common.values())
    _, ka_res, xn, gtab, sh, _ = [np.asarray(a) for a in ka]
    # reference: per rank the served routed composition on Kernel A's normed rows / routing, then the all-reduce
    parts = []
    for r in range(N):
        gr = gtab[r]
        ids = np.stack([np.nonzero(row)[0] for row in gr]).astype(np.int32)  # ascending (sort order does not depend on it)
        w = np.take_along_axis(gr, ids, axis=1)
        g = epr.EpGeom(t=t, topk=4, h=H, f=F, num_experts=E, ep=N, local=LOCAL, groups=G, num_moves=N * RED,
                       chunk=256, slots=3)
        routed = epr.served_reference(jnp.asarray(ids), jnp.asarray(w, BF16), jnp.asarray(xn[r]), moves,
                                      jnp.int32(r * G), ep["w13"][r, ref_layer], ep["s13"][r, ref_layer],
                                      ep["w2"][r, ref_layer], ep["s2"][r, ref_layer], g=g, interpret=True)
        parts.append((jnp.asarray(sh[r]).astype(F32) + routed.astype(F32)).astype(BF16))
    if rh_mode:
        from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh

        def ar_body(x, r):
            return rh.all_reduce(x[0], r[0], tab, rh_mode, 2)[None]

        want = jax.jit(jax.shard_map(ar_body, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x"),
                                     check_vma=False))(jnp.stack(parts), jnp.arange(N, dtype=jnp.int32).reshape(N, 1))
        want = np.asarray(want)
        assert all(np.array_equal(want[r].view(np.uint16), want[0].view(np.uint16)) for r in range(N))
        return [np.asarray(a) for a in got], want[0], ka_res
    acc = parts[0].astype(F32)
    for p in parts[1:]:
        acc = acc + p.astype(F32)
    want = np.asarray(acc.astype(BF16))
    return [np.asarray(a) for a in got], want, ka_res


@pytest.mark.parametrize("t,layer", [(8, 1), (16, 2)])
def test_ep_moe_bitwise(t, layer):
    (out, resout), want, ka_res = _run(t, layer, seed=t)
    for r in range(N):
        assert np.array_equal(out[r].view(np.uint16), want.view(np.uint16)), r
        assert np.array_equal(resout[r].view(np.uint16), ka_res[r].view(np.uint16)), r


@pytest.mark.parametrize("overlap", ["a", "b", "b2,d", "a,b,d", "a,b2,d", "h", "a,d,h", "a,d,e,h"])
def test_ep_moe_overlap_bitwise(overlap):
    """MKB_EP_OVERLAP schedules (shared expert under the routed weight stream, early weight DMAs, no mask pass):
    the same bits."""
    (out, resout), want, ka_res = _run(8, 1, seed=8, overlap=overlap)
    for r in range(N):
        assert np.array_equal(out[r].view(np.uint16), want.view(np.uint16)), r
        assert np.array_equal(resout[r].view(np.uint16), ka_res[r].view(np.uint16)), r


@pytest.mark.parametrize("t,overlap", [(8, ""), (16, "a,d,e,h")])
def test_ep_moe_router_t_bitwise(t, overlap):
    """Kernel A's router_t in the EP block (picks handed to the routed stream as rows): the same bits."""
    (out, resout), want, ka_res = _run(t, 1, seed=t + 1, overlap=overlap, ep_kw=dict(router_t="t"))
    for r in range(N):
        assert np.array_equal(out[r].view(np.uint16), want.view(np.uint16)), r
        assert np.array_equal(resout[r].view(np.uint16), ka_res[r].view(np.uint16)), r


def test_ep_moe_wrong_layer_is_caught():
    (out, _), want, _ = _run(8, 1, seed=8, ref_layer=2)
    assert not np.array_equal(out[0].view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("t,mode", [(16, "bf16"), (64, "i8")])
def test_ep_moe_rh_bitwise(monkeypatch, t, mode):
    """ar="rh_<mode>": AR1 bitwise with Kernel A's RH form (residual vs the mega_moe rh debug run, itself checked
    against the served RH kernel in test_mega_moe_rh) and AR2 == the served tp_all_reduce_rh kernel on the
    composition's bf16(shared + routed) per rank."""
    import functools

    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
    monkeypatch.setattr(rh.pl, "pallas_call", functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()))
    rh._call.cache_clear()
    rh._call_q.cache_clear()
    try:
        (out, resout), want, ka_res = _run(t, 1, seed=t + 1, rh_mode=mode)
    finally:
        rh._call.cache_clear()
        rh._call_q.cache_clear()
    for r in range(N):
        assert np.array_equal(out[r].view(np.uint16), want.view(np.uint16)), r
        assert np.array_equal(resout[r].view(np.uint16), ka_res[r].view(np.uint16)), r


def _hier_tab():
    import dataclasses

    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    @dataclasses.dataclass(frozen=True)
    class _Dev:
        id: int
        coords: tuple
        core_on_chip: int

    return hier.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(N)])


@pytest.mark.parametrize("t,ar", [(16, "flat"), (16, "hier_full"), (32, "rh_bf16@4"), (64, "rh_i8@4")])
def test_ep_moe_qkvn_ar_forms(t, ar):
    """qkv_next (Kernel A's qkvn epilogue) with every AR form: the next residual is bf16(out + residual) of the same
    call without qkvn, bitwise, and qkv is the served chain (bf16 add, f32 Gemma RMSNorm, split-e4m3 qkv) on it."""
    from vllm_torchtpu.models.minimax_m3.fp8_split import split_e4m3_matmul

    nq, eps2 = 384, 1e-6
    tab = None if ar == "flat" else (_hier_tab() if ar.startswith("hier_") else _rh_tab())
    ar_kw = dict(ar=ar, ar_tab=tab)
    rng = np.random.default_rng(t)
    common, ep, _, _ = _weights(rng)
    nw2 = jnp.asarray(1 + 0.1 * rng.standard_normal(H), F32)
    wq = jnp.asarray(rng.standard_normal((N, H, nq)) * 64).astype(jnp.float8_e4m3fn)
    sq = jnp.asarray(2.0 ** rng.integers(-12, -9, (N, nq)), BF16)
    moves = _moves()
    xa = jnp.asarray(rng.standard_normal((N, t, H)) * 0.3, BF16)
    res = jnp.broadcast_to(jnp.asarray(rng.standard_normal((1, t, H)), BF16), (N, t, H))
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    REP = ("norm_w", "gate_w", "bias")
    cn = list(common)

    def body(xa, res, w13, s13, w2, s2, wq, sq, nw2, *cw):
        c = {k: (v if k in REP else v[0]) for k, v in zip(cn, cw)}
        args = (xa[0], res[0], c["norm_w"], c["gate_w"], c["bias"], c["sh_w1"], c["sh_s1"], c["sh_w2"], c["sh_s2"],
                w13[0], s13[0], w2[0], s2[0], moves, jnp.int32(1))
        kw = dict(n=N, rank_axis="x", num_experts=E, local=LOCAL, groups=G, chunk=256, interpret=True, **ar_kw)
        o, r = epl.ep_moe(*args, **kw)
        q, rn = epl.ep_moe(*args, qkv_next=(nw2, wq[0], sq[0]), **kw)
        return o[None], r[None], q[None], rn[None]

    cspecs = [P() if k in REP else P("x") for k in cn]
    o, r, q, rn = [np.asarray(a.astype(F32)) for a in jax.jit(jax.shard_map(
        body, mesh=mesh, in_specs=(P("x"),) * 8 + (P(),) + tuple(cspecs), out_specs=(P("x"),) * 4,
        check_vma=False))(xa, res, ep["w13"], ep["s13"], ep["w2"], ep["s2"], wq, sq, nw2, *common.values())]
    for k in range(N):
        x = jnp.asarray(o[k], BF16) + jnp.asarray(r[k], BF16)
        assert np.array_equal(rn[k], np.asarray(x.astype(F32))), k
        xf = x.astype(F32)
        xn = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps2) * nw2).astype(BF16)
        want = np.asarray(split_e4m3_matmul(xn, wq[k], sq[k]).astype(F32))
        rel = float(np.linalg.norm(q[k] - want) / np.linalg.norm(want))
        assert rel < 1e-2, (k, rel)


def test_router_t_refusals_follow_gate_borrow():
    """router_t is refused exactly where scope k's gate_borrow takes the router weight: k set, bf16 gate, E <= 2 T."""
    bf16, f32 = jnp.bfloat16, jnp.float32
    assert epl.router_t_refusals([16, 32, 64, 96], 128, bf16, scope="x+a") == []
    assert [r.split(":")[0] for r in epl.router_t_refusals([16, 32, 64, 96], 128, bf16, scope="x+k")] == ["T64", "T96"]
    assert epl.router_t_refusals([64, 96], 128, f32, scope="k") == []
