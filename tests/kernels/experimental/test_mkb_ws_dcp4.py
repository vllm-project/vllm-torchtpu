# SPDX-License-Identifier: Apache-2.0
"""MKB c48 / c56 whole-step period program (mkb.ws_dcp4, W1) vs the chain of per-layer layers_dcp4 calls (DCP 4
attention + EP tail + next qkv, one layer per call) on the same arrays, bit for bit: the qkv carry after the last
layer, the residual, and every layer's KV / index cache rows plus the shared scale pages.

8 CPU devices = the TP8 mesh (2 DCP lanes), discharge interpreter (the DCP 4 stage's ref bitcasts need it) with
test_mkb_dcp4_layer_ep's legacy remote shim for Kernel A, served c48 env + S0 flags, reduced MoE sizes (H 1024,
F 512, 128 experts = 8 x 16, shared slice 128, flat in-kernel all-reduces). As in test_mkb_dcp4_layer_ep, the routed
experts' stream is skipped in both arms (MKB_EP_PROBE=routed_off); AR1, add + norm, router, shared expert, AR2 and
the served-form next qkv run. Negative control: ws_dcp4_call(negctl=True) makes layer 1 read layer 0's cache rows;
the comparison must then fail."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

from tests.kernels.experimental import test_mkb_dcp4_layer_ep as T  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer, ws_dcp4  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import prologue as pro  # noqa: E402

F32, BF16, I32, U8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8
FP4, E4M3 = jnp.float4_e2m1fn, jnp.float8_e4m3fn
N, D, HL, G, DCP, NQ = T.N, T.D, T.HL, T.G, T.DCP, T.NQ
H, F, IS, E, LOCAL = T.H, T.F, T.IS, T.E, T.LOCAL


from tests.kernels.experimental.test_mkb_dcp4_layer_ep import _env  # noqa: E402,F401  (autouse: served c48 env,
#                                                                         routed_off, interpreter patches)


def _layer_w(t, pages, seed):
    """One layer's own arrays (test_mkb_dcp4_layer_ep._inputs' distributions, without the EP experts)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    return dict(
        kv=jnp.asarray(rng.integers(0, 256, (N * pages, 16, 4, 2 * G * D)), U8),
        idx=C.index_cache_init()(jax.random.key(seed), (N * pages, 17, 4, D), U8),
        qkt=jnp.asarray(1.0 + 0.1 * g(HL + 3, D), F32),
        o_w=jnp.asarray(g(HL * D, H) * 0.5).astype(E4M3), o_s=jnp.asarray(2.0 ** rng.integers(-9, -5, (H,)), F32),
        norm_w=jnp.asarray(1 + 0.1 * g(H), F32), gate_w=jnp.asarray(g(E, H) * 0.05, BF16),
        bias=jnp.asarray(g(E) * 0.01, F32), sh_w1=jnp.asarray(g(N * H, 2 * IS) * 64).astype(E4M3),
        sh_s1=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, 2 * IS)), BF16),
        sh_w2=jnp.asarray(g(N * IS, H) * 64).astype(E4M3),
        sh_s2=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, H)), BF16),
        nw2=jnp.asarray(1 + 0.1 * g(H), F32), wq=jnp.asarray(g(N * H, NQ) * 64).astype(E4M3),
        sq=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, NQ)), F32),
        sc=jnp.asarray(rng.uniform(0.02, 0.1, (N * pages, 8, 128)), F32))


def _layers(t, nl_total, seed=0):
    """Per layer: own caches (kv, idx), attention weights (qkt, o_w, o_s), MoE small / router / shared weights and
    next-qkv weights; scale pages one array per 2 layers; one EP expert set shared by the layers (routed_off)."""
    base, meta = T._inputs(t, seed)
    pages = base["kv"].shape[0] // N
    per = [_layer_w(t, pages, seed + 100 + l) for l in range(nl_total)]
    scs = [_layer_w(t, pages, seed + 300 + k)["sc"] for k in range(-(-nl_total // 2))]
    return base, per, scs, meta


PER = ("kv", "idx", "qkt", "o_w", "o_s", "norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "nw2", "wq",
       "sq")
SHARD = {"kv", "idx", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "wq", "sq"}


@functools.lru_cache(maxsize=None)
def _run(t, nl_total, nl, negctl=False, seed=0, pre="", listed=False, aux=(), valid=None, kw=(), mb=None,
         ovl="a,b2,d"):
    """pre: MKB_WSD_STAGE_PRE for the ws program (the caller sets the env; part of the cache key). listed: the served
    per-layer form (kv / idx / scale page lists, refswitch); aux: aux_rows (the reference residual after each of
    those layers is appended to the outputs); valid: the real row count (Kernel A's row mask, both arms); kw: extra
    ws_dcp4_call keywords as (name, value) pairs."""
    base, per, scs, meta = _layers(t, nl_total, seed)
    sl, bt, cu, dist = meta
    rc = T.rc_for(t)
    L = nl_total
    # flat operand list: shared, per-layer (layer-major), scales
    names = ["qkv", "cos_sin", "rank", "res", "w13", "s13", "w2", "s2"]
    arrs = [base[k] for k in names]
    specs = [P("x"), P(), P("x"), P("x"), P("x"), P("x"), P("x"), P("x")]
    for l in range(L):
        for k in PER:
            names.append(f"{k}_{l}")
            arrs.append(per[l][k])
            specs.append(P("x") if k in SHARD else P())
    for k, s in enumerate(scs):
        names.append(f"sc_{k}")
        arrs.append(s)
        specs.append(P("x"))

    def body(*a):
        d = dict(zip(names, a))
        me = d["rank"]
        dr = jax.lax.rem(me, DCP)
        cfg = pro.PrologueCfg(kv_cache=d["kv_0"], index_cache=d["idx_0"], dcp=DCP, dcp4=True, index_heads=G)
        m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                         positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=d["cos_sin"])
        plan = pro.prologue(m, T=t, cfg=cfg)
        geom = dcp4_layer.Dcp4Geom(t=t, h=H)
        w13, s13, w2, s2 = (d[k][0] for k in ("w13", "s13", "w2", "s2"))
        ekw = dict(n=N, rank_axis="x", num_experts=E, local=LOCAL, chunk=F, interpret=True, overlap="a,b2,d",
                   scope=T.SC, row_chunk=rc if rc < t else None, ka_scope=T.KA)
        W = lambda k, l: d[f"{k}_{l}"]  # noqa: E731

        def moe(l):
            return (W("norm_w", l), W("gate_w", l), W("bias", l), W("sh_w1", l), W("sh_s1", l)[0], W("sh_w2", l),
                    W("sh_s2", l)[0], w13[None], s13[None], w2[None], s2[None])

        def nxt(l):
            return (W("nw2", l), W("wq", l), W("sq", l)[0])

        # reference: per-layer layers_dcp4 calls (one layer each), qkv / residual / scale pages chained
        qkv, res = d["qkv"], d["res"]
        scr = [d[f"sc_{k}"] for k in range(len(scs))]
        kvr, idxr, auxr = [], [], []
        with T.legacy_remote_shim():
            for l in range(L):
                att = dict(plan=plan, meta=(sl, bt, cu), qkv=qkv, cos_sin=d["cos_sin"], qk_tab=W("qkt", l),
                           kv=W("kv", l), idx=W("idx", l), sc=scr[l // 2], o_w=W("o_w", l), o_s=W("o_s", l), me=me,
                           dcp_rank=dr, row0=(l % 2) * 2 * G,
                           tail=dcp4_layer.ep_tail(t, res, *moe(l), jnp.zeros((), I32), nxt(l), valid=valid, **ekw))
                qkv, res, kv1, idx1, sc1 = dcp4_layer.layers_dcp4([att], geom=geom, interpret=True)
                kvr.append(kv1)
                idxr.append(idx1)
                scr[l // 2] = sc1
                if l in aux:
                    auxr.append(res)
            ref = (qkv, res, jnp.stack(kvr), jnp.stack(idxr), jnp.stack(scr)) + (
                (jnp.stack(auxr),) if aux else ())

            # the ws program on [L, ...] stacks
            st = lambda k, f=lambda x: x: jnp.stack([f(W(k, l)) for l in range(L)])  # noqa: E731
            ep = ws_dcp4.ep_stage_dcp4(t, n=N, h=H, f=F, e=E, is2=2 * IS, num_experts=E, local=LOCAL, nq=NQ,
                                       gate_dtype=BF16, sw_dtype=E4M3, scale_pairs=False, chunk=F, slots=3,
                                       interpret=True, scope=T.SC, row_chunk=rc if rc < t else None, ka_scope=T.KA,
                                       max_bucket=mb)
            ep_ops = dict(nw=st("norm_w", lambda x: x.reshape(1, H).astype(F32)),
                          bias=st("bias", lambda x: x.reshape(1, E).astype(F32)),
                          s1=st("sh_s1", lambda x: x[0].reshape(1, -1).astype(F32)),
                          s2=st("sh_s2", lambda x: x[0].reshape(1, H).astype(F32)),
                          gate=st("gate_w"), w1s=st("sh_w1"), w2s=st("sh_w2"),
                          w13=jnp.broadcast_to(w13[None], (L, *w13.shape)),
                          s13=jnp.broadcast_to(s13[None], (L, *s13.shape)),
                          w2=jnp.broadcast_to(w2[None], (L, *w2.shape)),
                          s2e=jnp.broadcast_to(s2[None], (L, *s2.shape)), moves=jnp.zeros((L, 2), I32))
            nxt_ops = dict(nw2=st("nw2", lambda x: x.reshape(1, H).astype(F32)), wq=st("wq"),
                           sq=st("sq", lambda x: x[0].reshape(1, NQ).astype(F32)))
            period = ws_dcp4.Period(nl=nl, n=L // nl, rows0=tuple((j % 2) * 2 * G for j in range(nl)), sc_share=2)
            if listed:  # the served form: per-layer caches / o_proj lists, the call's first layer as an operand
                caches = ([W("kv", l) for l in range(L)], [W("idx", l) for l in range(L)],
                          [d[f"sc_{k}"] for k in range(len(scs))])
                oproj = ([W("o_w", l) for l in range(L)], [W("o_s", l) for l in range(L)])
                extra = {"base": jnp.zeros((1,), I32)}
            else:
                caches = (st("kv"), st("idx"), jnp.stack([d[f"sc_{k}"] for k in range(len(scs))]))
                oproj = (st("o_w"), st("o_s"))
                extra = {}
            got = ws_dcp4.ws_dcp4_call(
                plan, (sl, bt, cu), d["qkv"], d["res"], d["cos_sin"], st("qkt"), *caches, *oproj, me,
                dr, ep_ops, nxt_ops, period=period, geom=geom, ep=ep, ovl=ovl, interpret=True, negctl=negctl,
                aux_rows=aux, valid=valid, **dict(kw), **extra)
            if listed:
                got = (got[0], got[1], jnp.stack(got[2]), jnp.stack(got[3]), jnp.stack(got[4]), *got[5:])
        return ref, tuple(got)

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    outs = ((P("x"), P("x"), P(None, "x"), P(None, "x"), P(None, "x")) + ((P(None, "x"),) if aux else ()),) * 2
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=outs, check_vma=False))
    a, b = f(*arrs)
    return [np.asarray(x) for x in a], [np.asarray(x) for x in b]


NAMES = ("qkv_next", "res_next", "kv", "idx", "sc", "aux")


def _diff(a, b):
    return {n: int((T._bits(x) != T._bits(y)).sum()) for n, x, y in zip(NAMES, a, b)
            if x.shape != y.shape or (T._bits(x) != T._bits(y)).any()}


@pytest.mark.parametrize("t,L,nl", [(96, 4, 2), (128, 4, 4)])
def test_ws_dcp4_matches_layers_dcp4_chain(t, L, nl):
    a, b = _run(t, L, nl)
    assert np.isfinite(a[0].astype(np.float32)).all() and np.abs(a[0].astype(np.float32)).max() > 0
    bad = _diff(a, b)
    assert not bad, bad


def test_ws_dcp4_negative_control():
    """Layer 1 reads (and writes) layer 0's cache rows: the program must differ from the chain."""
    a, b = _run(96, 4, 2, negctl=True)
    bad = _diff(a, b)
    assert bad and ("qkv_next" in bad or "res_next" in bad), bad


@pytest.mark.parametrize("t,L,nl,pre,ows", [(96, 4, 2, "bar+q", "0"), (96, 4, 2, "nobar+q", "1"),
                                             (128, 4, 2, "bar", "1")])
def test_ws_dcp4_stage_pre_matches_chain(t, L, nl, pre, ows, monkeypatch):
    """MKB_WSD_STAGE_PRE: one lane round per layer (bar: the stage's entry round folded into the KV gather's; nobar:
    none, persistent landing buffers), the stage's query-head copies issued after the q rotation (q), and
    MKB_WSD_OW_SCOPED (o_w / o_s in the attention scope): the same bits as the chain."""
    monkeypatch.setenv("MKB_WSD_STAGE_PRE", pre)
    monkeypatch.setenv("MKB_WSD_OW_SCOPED", ows)
    a, b = _run(t, L, nl, pre=pre + ows)
    assert np.isfinite(a[0].astype(np.float32)).all() and np.abs(a[0].astype(np.float32)).max() > 0
    bad = _diff(a, b)
    assert not bad, bad


@pytest.mark.parametrize("t,L,nl,pre,ows", [(96, 4, 2, "nobar+q", 0)])
def test_ws_dcp4_listed_matches_chain(t, L, nl, pre, ows):
    """The served form: per-layer kv / idx / o_proj lists and scale-page lists (refswitch per DMA), the first layer as
    a traced operand (base), the aux hidden state after layer 1, Kernel A's row mask from the real row count, stage_pre / ow_scoped as call keywords: same bits."""
    a, b = _run(t, L, nl, pre=pre + str(ows), listed=True, aux=(1,), valid=t - 16,
                kw=(("stage_pre", pre), ("ow_scoped", ows)))
    assert len(a) == len(b) == 6
    assert np.isfinite(a[0].astype(np.float32)).all() and np.abs(a[0].astype(np.float32)).max() > 0
    bad = _diff(a, b)
    assert not bad, bad


@pytest.mark.parametrize("t,L,nl,mb,ovl", [(96, 4, 2, 64, "a,d"), (128, 4, 2, 64, "a,d"), (96, 4, 2, 16, "a,d"),
                                            (128, 4, 2, 64, "a,h,d")])
def test_ws_dcp4_max_bucket_matches_chain(t, L, nl, mb, ovl):
    """WsdForm mb<rows> (EpGeom.max_bucket) with the c48 schedule ovl=a+d: fewer stream bucket bodies, groups past the
    cap (mb16: every slab-crossing entry) split into more entries, each streaming its expert again: the same bits as
    the default-plan chain. a,h,d (the c48 T128 form: shared expert right after the hit counts, so the stream loop gets
    its own imem overlay region) too."""
    a, b = _run(t, L, nl, mb=mb, ovl=ovl)
    assert np.isfinite(a[0].astype(np.float32)).all() and np.abs(a[0].astype(np.float32)).max() > 0
    bad = _diff(a, b)
    assert not bad, bad
