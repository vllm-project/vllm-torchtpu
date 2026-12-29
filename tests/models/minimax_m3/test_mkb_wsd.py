# SPDX-License-Identifier: Apache-2.0
"""MODE=ws ATTN_KIND=dcp4 (models/minimax_m3/mkb_wsd.py): the served call ops' body (mkb_wsd.call_body: one program,
two calls (base operand), the per-layer KV / index / scale-page caches as lists, the shared expert / next qkv
weights as per-layer lists, the other weights as served-layout stacks read at decoder / MoE rows
with offsets, the interleaved norm stack, the aux hidden state) against the per-layer dcp4 MK ops' body
(mkb_c48.group_body, one layer per call, per-layer operands), bit for bit: the residual stream after the program, the
aux hidden state after its first layer, and the last qkv.

Program: decoder layers 2..5 of a 6-layer stand-in (layer 0 dense: MoE rows = decoder id - 1), periods of 2, calls of
2 layers. Reduced sizes and interpreter setup of test_mkb_dcp4_layer_ep (8 CPU devices = TP 8, 2 DCP lanes; the
routed experts' stream skipped in both arms, MKB_EP_PROBE=routed_off; flat in-kernel all-reduces). The reference op
is the per-layer MK the c48 MK arms served (mkb_c48 MODE=full), whose attention is bitwise to the served DCP 4 ops
(test_mkb_dcp4_attn / test_mkb_dcp4_stage) and whose EP block is the GSM-gated Kernel A numerics."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

from tests.kernels.experimental import test_mkb_dcp4_layer_ep as T  # noqa: E402
from tests.kernels.experimental import test_mkb_ws_dcp4 as W  # noqa: E402
from tests.kernels.experimental.test_mkb_dcp4_layer_ep import _env  # noqa: E402,F401  (autouse)

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
N, H, E, LOCAL, F, NQ, DCP = T.N, T.H, T.E, T.LOCAL, T.F, T.NQ, T.DCP
FIRST, NDEC = 2, 6           # program = decoder layers 2..5 of 6
PER = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s", "norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2",
       "w13", "s13", "w2", "s2", "nw2", "wq", "sq")


@functools.lru_cache(maxsize=None)
def _run(t, pad=16, seed=0, kvs=False):
    """kvs: the program reads layer-major cache stacks (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: kv / idx row = decoder
    id, scale row = id // 2) instead of per-layer lists."""
    from vllm_torchtpu.models.minimax_m3 import mkb_c48, mkb_wsd

    L = NDEC - FIRST
    base, per, scs, meta = W._layers(t, L, seed)
    sl, bt, cu, dist = meta
    names = ["qkv", "cos_sin", "rank", "res", "w13", "s13", "w2", "s2"]
    arrs = [base[k] for k in names]
    specs = [P("x"), P(), P("x"), P("x"), P("x"), P("x"), P("x"), P("x")]
    for l in range(L):
        for k in W.PER:
            names.append(f"{k}_{l}")
            arrs.append(per[l][k])
            specs.append(P("x") if k in W.SHARD else P())
    for k, s in enumerate(scs):
        names.append(f"sc_{k}")
        arrs.append(s)
        specs.append(P("x"))
    rc = T.rc_for(t)
    kw = dict(axis="x", n=N, num_experts=E, local=LOCAL, chunk=F, topk=16, decode_rows=8, h=H, interpret=True)

    def body(*a):
        d = dict(zip(names, a))
        Wl = lambda k, l: d[f"{k}_{l}"]  # noqa: E731
        me = d["rank"]
        dr = jax.lax.rem(me, DCP).reshape(1)
        positions = jnp.zeros((t,), I32)
        is_padding = jnp.arange(t) >= t - pad
        meta_ops = (sl, bt, cu, dist, positions, dr, d["cos_sin"], is_padding, me.reshape(1, 1))
        w13, s13, w2, s2 = (d[k][0] for k in ("w13", "s13", "w2", "s2"))
        row0 = lambda l: (l % 2) * 2 * T.G  # noqa: E731

        def per_layer(l):
            return dict(qk_tab=Wl("qkt", l), kv=Wl("kv", l), idx=Wl("idx", l), sc=d[f"sc_{l // 2}"], o_w=Wl("o_w", l),
                        o_s=Wl("o_s", l), norm_w=Wl("norm_w", l), gate_w=Wl("gate_w", l), bias=Wl("bias", l),
                        sh_w1=Wl("sh_w1", l), sh_s1=Wl("sh_s1", l)[0], sh_w2=Wl("sh_w2", l), sh_s2=Wl("sh_s2", l)[0],
                        w13=w13, s13=s13, w2=w2, s2=s2, nw2=Wl("nw2", l), wq=Wl("wq", l), sq=Wl("sq", l)[0])

        with T.legacy_remote_shim():
            # reference: the per-layer dcp4 MK op body, one layer per call; the last layer's next qkv reads its own
            # weights (mkb_c48: the last site's nxt is itself), as the program's clamped qkvn rows
            qkv, res, aux_ref = d["qkv"], d["res"], None
            for l in range(L):
                c = mkb_c48.C48Cfg(row0s=(row0(l),), topk_e=4, routed_scale=2.0, eps=1e-6, skip_padded=True,
                                   forms=((t, mkb_c48.Form("flat", 3, rc, T.KA)),), scope=T.SC,
                                   **{k: v for k, v in kw.items() if k not in ("chunk",)}, chunk=F)
                p = per_layer(l)
                if l == L - 1:  # the last layer's next qkv = its own input norm / qkv (= layer L - 2's next)
                    p = dict(p, nw2=Wl("nw2", L - 2), wq=Wl("wq", L - 2), sq=Wl("sq", L - 2)[0])
                qkv, res = mkb_c48.group_body(c)(*meta_ops, qkv, res, [p[k] for k in PER])
                if l == 0:
                    aux_ref = res
            ref = (qkv, res, aux_ref[None])

            # the served form: stacks with served rows (decoder rows for o_proj / qkv / q-k tables, MoE rows =
            # decoder id - 1 for the MoE block, norms interleaved input / post at 2 id / 2 id + 1)
            def dec_stack(fn):  # rows 0..NDEC-1 by decoder id; rows < FIRST are filler (layer FIRST's values)
                return jnp.stack([fn(max(i - FIRST, 0)) for i in range(NDEC)])

            def moe_stack(fn):  # rows 0..NDEC-2 = decoder ids 1..NDEC-1
                return jnp.stack([fn(max(i + 1 - FIRST, 0)) for i in range(NDEC - 1)])

            # decoder i's input norm / qkv weights = the previous program layer's next-layer operands (rows <= FIRST:
            # filler); the last layer's next reads its own (clamped) rows, as the reference's stand-in
            src = lambda i: min(max(i - FIRST - 1, 0), L - 1)  # noqa: E731
            norms = jnp.stack([x for i in range(NDEC) for x in (Wl("nw2", src(i)), Wl("norm_w", max(i - FIRST, 0)))])
            qkt = dec_stack(lambda l: Wl("qkt", l))
            gate = moe_stack(lambda l: Wl("gate_w", l))
            bias = moe_stack(lambda l: Wl("bias", l))
            ep = [jnp.broadcast_to(x[None], (NDEC - 1, *x.shape)) for x in (w13, s13, w2, s2)]
            offs = (("qkt", 0, 1, None), ("nw", 1, 2, None), ("nw2", 2, 2, 2 * (NDEC - 1)),
                    *((nm, -1, 1, None) for nm in ("gate", "bias")), ("w13", -1, 1, None))
            # the served forward hands the step's rotary rows (rotary cache at positions), read at rows 0..T-1
            meta_ws = list(meta_ops)
            meta_ws[6] = jnp.take(d["cos_sin"], positions, axis=0, mode="clip")
            got_q, got_r, got_aux = d["qkv"], d["res"], None
            # one program (the same cfg) for both calls; the call's first layer is the base operand
            c = mkb_wsd.WsdCfg(t=t, base=FIRST, layers=2, nl=2, rows0=(row0(0), row0(1)), offs=offs,
                               aux_rows=(FIRST,),
                               form=mkb_wsd.WsdForm(pre="nobar+q", ows=0, slots=3, rc=0, ka=T.KA, scope=T.SC,
                                                    ar="flat"),
                               groups=LOCAL, num_moves=0, refine=0, skip_padded=True, kvs=kvs, **kw)
            body_ws = mkb_wsd.call_body(c)
            # the shared step prologue op (once per step): its plan leaves feed both calls
            kv_stk = jnp.stack([Wl("kv", max(i - FIRST, 0)) for i in range(NDEC)])
            idx_stk = jnp.stack([Wl("idx", max(i - FIRST, 0)) for i in range(NDEC)])
            sc_stk = jnp.stack([d[f"sc_{max(r - FIRST // 2, 0)}"] for r in range(NDEC // 2)])
            leaves = mkb_wsd.prologue_body(c)(sl, bt, cu, dist, dr, meta_ws[6], is_padding,
                                              kv_stk if kvs else Wl("kv", 0), idx_stk if kvs else Wl("idx", 0))
            meta_call = (sl, bt, cu, dist, dr, is_padding, me.reshape(1, 1), list(leaves))
            for k in range(2):
                span = (FIRST + 2 * k, FIRST + 2 * k + 1)
                ls = [s - FIRST for s in span]
                nx = [src(min(FIRST + l + 1, NDEC - 1)) for l in ls]  # the next decoder's qkv (the last: its own)
                caches = ([Wl("kv", l) for l in ls], [Wl("idx", l) for l in ls], [d[f"sc_{ls[0] // 2}"]])
                rest = ([Wl("o_w", l) for l in ls], [Wl("o_s", l) for l in ls], [Wl("sh_w1", l) for l in ls],
                        [Wl("sh_s1", l)[0] for l in ls], [Wl("sh_w2", l) for l in ls],
                        [Wl("sh_s2", l)[0] for l in ls], [Wl("wq", j) for j in nx], [Wl("sq", j)[0] for j in nx])
                lists = (*rest, kv_stk, idx_stk, sc_stk) if kvs else (*caches, *rest)
                args = (*meta_call, jnp.full((1,), span[0], I32), got_q, got_r, *lists, qkt, norms, bias, gate,
                        *ep)
                got_q, got_r, aux = body_ws(*args)
                if k == 0:
                    got_aux = aux
            got = (got_q, got_r, got_aux)
        return ref, got

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    outs = ((P("x"), P("x"), P(None, "x")),) * 2
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=outs, check_vma=False))
    a, b = f(*arrs)
    return [np.asarray(x) for x in a], [np.asarray(x) for x in b]


@pytest.mark.parametrize("kvs", [False, True])
def test_wsd_call_ops_match_per_layer_mk(kvs):
    a, b = _run(96, kvs=kvs)
    assert np.isfinite(a[1].astype(np.float32)).all() and np.abs(a[1].astype(np.float32)).max() > 0
    bad = {n: int((T._bits(x) != T._bits(y)).sum()) for n, x, y in zip(("qkv", "res", "aux"), a, b)
           if x.shape != y.shape or (T._bits(x) != T._bits(y)).any()}
    assert not bad, bad


def test_forms_and_refusals():
    from vllm_torchtpu.models.minimax_m3 import mkb_wsd

    fm = mkb_wsd.forms("192=pre=nobar:ows=0:s2:rc96;256=rc0:sc=x+a+g+r+p+k+c1024")
    assert fm[192] == mkb_wsd.WsdForm(pre="nobar", ows=0, slots=2, rc=96, ka="a+y",
                                       scope=mkb_wsd.EP_SCOPE + "+c1024")
    assert fm[256].rc == 0 and fm[256].scope.endswith("c1024") and fm[96].pre == "nobar+q"
    assert mkb_wsd.form_refusals(fm, (96, 192), num_moves=16)  # rc96 at T192 with moves
    assert not mkb_wsd.form_refusals(fm, (96, 128, 256), num_moves=16)
    fmb = mkb_wsd.forms("96=ovl=a+d:mb64;128=ovl=a+d:mb64")
    assert fmb[96].mb == 64 and fmb[128].ovl == "a,d" and fmb[192].mb == 0 and mkb_wsd.WsdForm().mb == 0
    assert not mkb_wsd.form_refusals(fmb, (96, 128, 192), num_moves=16)
    assert mkb_wsd.form_refusals(mkb_wsd.forms("96=mb40"), (96,), num_moves=16)  # not whole 16-row tiles
    env = {"TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_MK_BACKBONE_MODE": "ws",
           "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND": "dcp4", "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE": "1",
           "TPU_SHAPE_VARIANTS_STRICT_KEY": "1", "TPU_MINIMAX_M3_NORM_STACK": "1",
           "TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL": "1", "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
           "TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS": "96", "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS": "256",
           "TPU_MINIMAX_M3_MK_WS_BUCKETS": "96+128+192+256"}
    assert mkb_wsd.env_refusals(env) == []
    assert mkb_wsd.env_refusals(dict(env, TPU_MINIMAX_M3_MK_BACKBONE_RESTACK="0"))
    assert mkb_wsd.env_refusals(dict(env, TPU_MINIMAX_M3_NORM_STACK="0"))
    assert mkb_wsd.env_refusals(dict(env, TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS="shared+qkv"))
