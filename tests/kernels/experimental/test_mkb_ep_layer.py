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


def _run(t, layer, seed=0, ref_layer=None, overlap=""):
    ref_layer = layer if ref_layer is None else ref_layer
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
                          num_experts=E, local=LOCAL, groups=G, chunk=256, interpret=True, overlap=overlap)
        return o[None], r[None]

    def ka_body(xa, res, tw, ts, *cw):
        c = {k: (v if k in REP else v[0]) for k, v in zip(cn, cw)}
        outs = mk.mega_moe(xa[0], res[0], c["norm_w"], c["gate_w"], c["bias"], c["sh_w1"], c["sh_s1"], c["sh_w2"],
                           c["sh_s2"], tw[0], ts[0], None, None, n=N, rank_axis="x", router_prec="bf16", wdma=True,
                           debug=True, interpret=True)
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


@pytest.mark.parametrize("overlap", ["a", "b", "b2,d", "a,b,d", "a,b2,d"])
def test_ep_moe_overlap_bitwise(overlap):
    """MKB_EP_OVERLAP schedules (shared expert under the routed weight stream, early weight DMAs, no mask pass):
    the same bits."""
    (out, resout), want, ka_res = _run(8, 1, seed=8, overlap=overlap)
    for r in range(N):
        assert np.array_equal(out[r].view(np.uint16), want.view(np.uint16)), r
        assert np.array_equal(resout[r].view(np.uint16), ka_res[r].view(np.uint16)), r


def test_ep_moe_wrong_layer_is_caught():
    (out, _), want, _ = _run(8, 1, seed=8, ref_layer=2)
    assert not np.array_equal(out[0].view(np.uint16), want.view(np.uint16))
