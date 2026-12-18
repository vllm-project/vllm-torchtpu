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
"""TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: the call-site op body (mkb_c32_ep.op_body -> mkb.ep_layer.ep_moe) vs the served
c32 EP MoE block (mkb/tools/c32b_cases.served_ep_c32_fn: AR1 + fused add/norm + GateLinear + shared split-e4m3 +
router_topk + skip-padded + replica_moves(refine 1) + route_prep / gmm_decode_stream + AR2), CPU Pallas interpret on
8 host devices, reduced c32 geometry (H 1024, F 512, 128 experts = 8 x 16 native + 2 rx2 = 18 slots, bf16-pair expert
scales, shared slice 128), padded rows at the end of the step.

Not bitwise (the EP segment's RMSNorm mean, router / shared matmuls and the AR forms are Kernel A's; interpret
runs flat in-kernel ARs vs lax.psum): moe_out within REL_L2 of served, the residual within 1 bf16 ulp. Negative
controls: a wrong replica-moves table, a gate whose rows are not the experts' (wrong permutation) and a wrong padding
mask each move the result far past the tolerance."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

# c32b_cases applies its served c32 env at import (one file per process)
from vllm_torchtpu.kernels.experimental.mkb.tools import c32b_cases as cc  # noqa: E402

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.megablox import scale_pairs  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep as ep  # noqa: E402

N, H, F, IS = 8, 1024, 512, 128
G = cc.Geom(h=H, f=F, ep=N, is_=IS, chunk=F)
E, LOCAL, GROUPS = G.e, G.local, G.groups
F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
FP4, E4M3 = jnp.float4_e2m1fn, jnp.float8_e4m3fn
REL_L2 = 2e-2  # moe_out vs served (relative L2 over the valid rows)


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs 8 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _pairs(rng, shape, boost=1.0):
    full = (*shape[:-1], 2 * shape[-1])
    u = rng.uniform(0.002, 0.008, full)
    u[LOCAL:] *= boost  # the redundant slots (boost: tell their routes apart from the native copies')
    return np.asarray(scale_pairs.pack(jnp.asarray(u, F32).astype(BF16).astype(F32)))


def _operands(t, seed, boost=1.0):
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    return dict(
        xa=jnp.asarray(g(N, t, H) * 0.3, BF16),
        res=jnp.broadcast_to(jnp.asarray(g(1, t, H), BF16), (N, t, H)),
        norm_w=jnp.asarray(1 + 0.1 * g(H), F32),
        gate_w=jnp.asarray(g(E, H) * 0.05, F32),
        bias=jnp.asarray(g(E) * 0.01, F32),
        sh_w1=jnp.asarray(g(N, H, 2 * IS) * 64).astype(E4M3),
        sh_s1=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, 2 * IS)), BF16),
        sh_w2=jnp.asarray(g(N, IS, H) * 64).astype(E4M3),
        sh_s2=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, H)), BF16),
        w13=jnp.asarray(g(N, GROUPS, H, 2 * F) * 2).astype(FP4),
        s13=jnp.asarray(np.stack([_pairs(rng, (GROUPS, H // 128, 1, F)) for _ in range(N)]), I32),
        w2=jnp.asarray(g(N, GROUPS, F, H) * 2).astype(FP4),
        s2=jnp.asarray(np.stack([_pairs(rng, (GROUPS, F // 128, 1, H // 2), boost) for _ in range(N)]), I32),
        moves=jnp.asarray(cc.moves(G), I32),
    )


REP = ("norm_w", "gate_w", "bias", "moves")
ORDER = ("xa", "res", "norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "w13", "s13", "w2", "s2", "moves")


def _cfg(t, ar="flat", slots=3, ovl=()):
    return ep.EpCfg(axis="x", n=N, num_experts=E, local=LOCAL, groups=GROUPS, topk=4, routed_scale=2.0, eps=1e-6,
                    refine=1, skip_padded=True, chunk=F, forms=((t, ep.EpForm(ar, slots, tuple(ovl))),),
                    interpret=True)


def _run_mkb(o, t, valid, ovl=()):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    body = ep.op_body(_cfg(t, ovl=ovl))
    pad = jnp.asarray(np.arange(t + 128) >= valid)  # the step's whole mask buffer (TokenPaddingState: T + 128)

    def f(*a):
        a = [x if nm in REP else x[0] for nm, x in zip(ORDER, a)] + [a[-1]]
        mo, r = body(*a)
        return mo[None], r[None]

    specs = tuple(P() if nm in REP else P("x") for nm in ORDER) + (P(),)
    out = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x")), check_vma=False))(
        *[o[nm] for nm in ORDER], pad)
    return [np.asarray(x, np.float32) for x in out]


def _run_served(o, t, valid):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def f(*a):
        a = {nm: (x if nm in REP else x[0]) for nm, x in zip(ORDER, a)}
        mo, r = cc.served_ep_c32_fn(a["xa"], a["res"], a["norm_w"], a["gate_w"], a["bias"], a["sh_w1"], a["sh_s1"],
                                    a["sh_w2"], a["sh_s2"], a["w13"], a["s13"], a["w2"], a["s2"], a["moves"], t=t,
                                    valid=valid, g=G, interpret=True)
        return mo[None], r[None]

    specs = tuple(P() if nm in REP else P("x") for nm in ORDER)
    out = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x")), check_vma=False))(
        *[o[nm] for nm in ORDER])
    return [np.asarray(x, np.float32) for x in out]


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _ulp_ok(a, b):
    """|a - b| <= 1 bf16 ulp of max(|a|, |b|) elementwise."""
    m = np.maximum(np.abs(a), np.abs(b))
    ulp = np.where(m > 0, 2.0 ** (np.floor(np.log2(np.maximum(m, 1e-30))) - 7), 0)
    return bool(np.all(np.abs(a - b) <= ulp + 1e-30))


def _bad_rows(a, b, tol=0.05):
    num = np.linalg.norm(a - b, axis=-1)
    den = np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
    return int(np.sum(num / den > tol))


_CACHE = {}


def _pair(t, valid, seed):
    key = (t, valid, seed)
    if key not in _CACHE:
        o = _operands(t, seed)
        _CACHE[key] = (o, _run_mkb(o, t, valid), _run_served(o, t, valid))
    return _CACHE[key]


@pytest.mark.parametrize("t,valid", [(48, 45), (64, 64)])
def test_c32_ep_op_matches_served(t, valid):
    o, (mo, res), (smo, sres) = _pair(t, valid, seed=t)
    assert np.isfinite(mo).all() and np.isfinite(res).all()
    for r in range(N):  # every rank holds the reduced sum / the same residual
        assert np.array_equal(mo[r], mo[0]) and np.array_equal(res[r], res[0])
    v = slice(0, valid)
    rel = _rel(mo[0][v], smo[0][v])
    assert rel < REL_L2, rel
    assert _ulp_ok(res[0], sres[0]), float(np.abs(res[0] - sres[0]).max())
    # padded rows: no routed contribution (weights zeroed, routes skipped); the shared part still runs on them
    if valid < t:
        assert _rel(mo[0][valid:], smo[0][valid:]) < REL_L2


def test_c32_ep_op_overlap_knobs_same_bits():
    """The per-T form's overlap knobs (T64 / T96: a, b2, d) are schedule-only: the same bits as no knob."""
    t, valid = 64, 64
    o, (mo, res), _ = _pair(t, valid, seed=t)
    mo2, res2 = _run_mkb(o, t, valid, ovl=("a", "b2", "d"))
    assert np.array_equal(mo2, mo) and np.array_equal(res2, res)


def test_c32_ep_op_f32_shared_scales_same_bits():
    """arm's f32 shared-scale copies (mkb_c32_ep.persist_f32_scales): the same bits as the bf16 scales."""
    t, valid = 48, 45
    o, (mo, res), _ = _pair(t, valid, seed=t)
    o32 = dict(o, sh_s1=o["sh_s1"].astype(F32), sh_s2=o["sh_s2"].astype(F32))
    mo2, res2 = _run_mkb(o32, t, valid)
    assert np.array_equal(mo2, mo) and np.array_equal(res2, res)


def test_c32_ep_op_bf16_router_same_bits():
    """arm's bf16 router copy (mkb_c32_ep.persist_bf16_router): the same bits as the f32 router weight (the op routes
    on bf16(gate) either way)."""
    t, valid = 48, 45
    o, (mo, res), _ = _pair(t, valid, seed=t)
    o16 = dict(o, gate_w=o["gate_w"].astype(jnp.bfloat16))
    mo2, res2 = _run_mkb(o16, t, valid)
    assert np.array_equal(mo2, mo) and np.array_equal(res2, res)


def test_negative_controls():
    t, valid = 48, 45
    o, (mo, _), (smo, _) = _pair(t, valid, seed=t)
    v = slice(0, valid)
    base = _rel(mo[0][v], smo[0][v])
    # 1. a different replica-moves table. Real redundant slots hold copies (a wrong table would not change the math);
    # here the redundant slots' down scales are 4x, so a route sent to the wrong slot shows
    ob = _operands(t, seed=t + 100, boost=4.0)
    mb_ok, _ = _run_mkb(ob, t, valid)
    sb, _ = _run_served(ob, t, valid)
    base_b = _rel(mb_ok[0][v], sb[0][v])
    assert base_b < 2 * REL_L2, base_b  # the boosted replicas amplify the routed part (and its top-k flips)
    m1, _ = _run_mkb(dict(ob, moves=jnp.asarray(cc.moves(G, shift=4), I32)), t, valid)
    # a wrong table only moves the routes of the replicated experts: count the rows it breaks (row rel-L2 > 5%)
    ok_rows, bad_rows = _bad_rows(mb_ok[0][v], sb[0][v]), _bad_rows(m1[0][v], sb[0][v])
    assert bad_rows >= 3 * ok_rows + 3, (bad_rows, ok_rows)
    # 2. gate rows not matching the experts (an unapplied expert permutation): swap halves of the router rows
    perm = np.concatenate([np.arange(E // 2, E), np.arange(E // 2)])
    bad_g = dict(o, gate_w=o["gate_w"][perm], bias=o["bias"][perm])
    m2, _ = _run_mkb(bad_g, t, valid)
    # 3. a wrong padding mask (no padded rows)
    m3, _ = _run_mkb(o, t, t)
    assert _rel(m2[0][v], smo[0][v]) > max(5 * base, REL_L2)  # past the tolerance
    assert _rel(m3[0][valid:], smo[0][valid:]) > 10 * REL_L2 / 10


def test_c32_ep_qkvn_op_matches_front():
    """C32_EP_FORM ':q' (mkb_c32_ep.op_body qkvn): the op also runs the next layer's input norm + qkv projection
    (Kernel A qkvn, chunk form). Its residual is bf16(moe_out + residual) of the plain op, bitwise; its qkv is the
    served front (bf16 add, f32 Gemma RMSNorm with the hoisted 1 + w, split-e4m3 qkv_proj) on that, within 1e-2."""
    from vllm_torchtpu.models.minimax_m3.fp8_split import split_e4m3_matmul

    t, valid, nq, eps2 = 64, 64, 384, 1e-6
    o, (mo, res), _ = _pair(t, valid, seed=t)
    rng = np.random.default_rng(5)
    nw2 = jnp.asarray(0.1 * rng.standard_normal(H), F32)  # the raw Gemma weight (+ 1 in the op: plus_one)
    wq = jnp.asarray(rng.standard_normal((N, H, nq)) * 64).astype(E4M3)
    sq = jnp.asarray(2.0 ** rng.integers(-12, -9, (N, nq)), BF16)
    cfg = ep.EpCfg(axis="x", n=N, num_experts=E, local=LOCAL, groups=GROUPS, topk=4, routed_scale=2.0, eps=1e-6,
                   refine=1, skip_padded=True, chunk=F, forms=((t, ep.EpForm("flat", 3, (), None, True)),),
                   interpret=True)
    body = ep.op_body(cfg, None, (True, eps2))
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pad = jnp.asarray(np.arange(t + 128) >= valid)

    def f(*a):
        base = [x if nm in REP else x[0] for nm, x in zip(ORDER, a[:len(ORDER)])]
        q, r = body(*base, a[len(ORDER)], a[len(ORDER) + 1], a[len(ORDER) + 2][0], a[len(ORDER) + 3][0])
        return q[None], r[None]

    specs = tuple(P() if nm in REP else P("x") for nm in ORDER) + (P(), P(), P("x"), P("x"))
    q, rn = [np.asarray(x, np.float32) for x in jax.jit(jax.shard_map(
        f, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x")), check_vma=False))(
        *[o[nm] for nm in ORDER], pad, nw2, wq, sq)]
    for r in range(N):
        x = jnp.asarray(mo[r], BF16) + jnp.asarray(res[r], BF16)
        assert np.array_equal(rn[r], np.asarray(x.astype(F32))), r
        xf = x.astype(F32)
        xn = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps2) * (nw2 + 1.0)).astype(BF16)
        want = np.asarray(split_e4m3_matmul(xn, wq[r], sq[r]).astype(F32))
        rel = _rel(q[r], want)
        assert rel < 1e-2, (r, rel)


def test_parse_forms_qkvn():
    f = ep.parse_forms("64=rh_i8@4:s3:ovl=a+b2+d:q;96=rh_bf16@4:s2")
    assert f[64].qkvn and not f[96].qkvn and f[64].slots == 3 and f[96].slots == 2
