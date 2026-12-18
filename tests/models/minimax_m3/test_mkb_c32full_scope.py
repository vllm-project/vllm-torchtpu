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
"""MKB_EP_SCOPE (c32 MODE=full EP block at T56..T128): the scope knobs (ep_routed.scope_knobs: x stream out in the
gathered-rows buffer, a one stream accumulator, g column-block gather / combine, r no routed-out buffer, k router
weight in a phase scope, c<N> stream chunk rows) change only the VMEM layout: the EP block (mkb_c32_ep.op_body ->
ep_layer.ep_moe, with and without qkv_next) is bitwise to the old layout at T64 / T96 / T128, for the served overlap
knobs (a, b2, d) and none; and within tolerance of the served c32 EP MoE block (c32b_cases.served_ep_c32_fn) at T128.
CPU Pallas interpret on 8 host devices, the reduced c32 geometry of test_mkb_c32_ep_numerics."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.models.minimax_m3 import test_mkb_c32_ep_numerics as base  # noqa: E402  (applies the served c32 env)
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep as ep  # noqa: E402

N, H, F = base.N, base.H, base.F
F32, BF16 = jnp.float32, jnp.bfloat16
E4M3 = jnp.float8_e4m3fn
ALL = "x+a+g+r+p+k+c256"  # c256: the stream chunk rows differ from the old layout's (F = 512)
NQ = 256


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs 8 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    monkeypatch.setattr(epr, "GC_COLS", 256)  # 4 column blocks at H 1024
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _run(o, t, valid, scope, ovl=(), qkvn=None):
    cfg = ep.EpCfg(axis="x", n=N, num_experts=base.E, local=base.LOCAL, groups=base.GROUPS, topk=4, routed_scale=2.0,
                   eps=1e-6, refine=1, skip_padded=True, chunk=F,
                   forms=((t, ep.EpForm("flat", 3, tuple(ovl), None, qkvn is not None, scope)),), interpret=True)
    body = ep.op_body(cfg, None, None if qkvn is None else (True, 1e-6))
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pad = jnp.asarray(np.arange(t + 128) >= valid)
    order, rep = base.ORDER, base.REP
    nx = () if qkvn is None else qkvn

    def f(*a):
        b = [x if nm in rep else x[0] for nm, x in zip(order, a[:len(order)])]
        extra = a[len(order) + 1:]
        if extra:
            extra = (extra[0], extra[1][0], extra[2][0])
        mo, r = body(*b, a[len(order)], *extra)
        return mo[None], r[None]

    specs = tuple(P() if nm in rep else P("x") for nm in order) + (P(),) + ((P(), P("x"), P("x")) if nx else ())
    out = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x")), check_vma=False))(
        *[o[nm] for nm in order], pad, *nx)
    return [np.asarray(x, np.float32) for x in out]


def _qkvn_ops():
    rng = np.random.default_rng(7)
    return (jnp.asarray(0.1 * rng.standard_normal(H), F32), jnp.asarray(rng.standard_normal((N, H, NQ)) * 64).astype(E4M3),
            jnp.asarray(2.0 ** rng.integers(-12, -9, (N, NQ)), BF16))


def test_scope_parse():
    assert epr.scope_knobs("") == frozenset()
    assert epr.scope_knobs("1") == frozenset("xagrkp")
    assert epr.scope_knobs("64=x+a;*=g", 64) == {"x", "a"} and epr.scope_knobs("64=x+a;*=g", 96) == {"g"}
    assert epr.scope_chunk(epr.scope_knobs("x+c768"), 1536) == 768
    with pytest.raises(AssertionError):
        epr.scope_knobs("x+q")
    with pytest.raises(AssertionError):
        epr.scope_knobs("c100")
    f = ep.parse_forms("128=rh_i8@4:s4:ovl=a+b2+d:sc=x+a+g+r+c768:q")[128]
    assert f.scope == "a+c768+g+r+x" and f.slots == 4 and f.qkvn
    assert ep.parse_forms("64=flat")[64].scope is None


@pytest.mark.parametrize("t,valid", [(64, 61), (96, 96), (128, 125)])
def test_scope_bitwise_served_knobs(t, valid):
    """ovl a+b2+d (the served c32 forms' knobs): every scope knob together = the old layout's bits."""
    o = base._operands(t, seed=t)
    old = _run(o, t, valid, "", ("a", "b2", "d"))
    new = _run(o, t, valid, ALL, ("a", "b2", "d"))
    assert np.isfinite(new[0]).all()
    for a, b in zip(new, old):
        assert np.array_equal(a, b)


def test_scope_bitwise_no_knobs_and_singles():
    """No overlap knob (the masked combine path), and each scope knob on its own, at T96."""
    t, valid = 96, 90
    o = base._operands(t, seed=3)
    old = _run(o, t, valid, "")
    for sc in (ALL, "x", "a", "g", "c256"):
        new = _run(o, t, valid, sc)
        assert all(np.array_equal(a, b) for a, b in zip(new, old)), sc
    old_d = _run(o, t, valid, "", ("a", "d"))
    for sc in ("x+r", "r", "x+g+r"):
        new = _run(o, t, valid, sc, ("a", "d"))
        assert all(np.array_equal(a, b) for a, b in zip(new, old_d)), sc


@pytest.mark.parametrize("t,valid", [(96, 93), (128, 128)])
def test_scope_bitwise_qkvn(t, valid):
    """The ws_period interface (ep_moe qkv_next: the next layer's add + norm + qkv in AR2): scoped = old bits."""
    o = base._operands(t, seed=t + 1)
    nx = _qkvn_ops()
    old = _run(o, t, valid, "", ("a", "b2", "d"), qkvn=nx)
    new = _run(o, t, valid, ALL, ("a", "b2", "d"), qkvn=nx)
    assert np.isfinite(new[0]).all()
    for a, b in zip(new, old):
        assert np.array_equal(a, b)


def test_scope_t128_matches_served():
    """T128 (512 routes, the largest one-hot / route_prep bucket): the scoped block vs the served c32 EP MoE block."""
    t, valid = 128, 125
    o = base._operands(t, seed=11)
    mo, res = _run(o, t, valid, ALL, ("a", "b2", "d"))
    smo, sres = base._run_served(o, t, valid)
    for r in range(N):
        assert np.array_equal(mo[r], mo[0]) and np.array_equal(res[r], res[0])
    rel = base._rel(mo[0][:valid], smo[0][:valid])
    assert rel < base.REL_L2, rel
    assert base._ulp_ok(res[0], sres[0])
    # negative control: a wrong padding mask moves the padded rows far off
    m3, _ = _run(o, t, t, ALL, ("a", "b2", "d"))
    assert base._rel(m3[0][valid:], smo[0][valid:]) > base.REL_L2


@pytest.mark.parametrize("t,valid", [(64, 60), (128, 128)])
def test_scope_k_bf16_gate_bitwise(t, valid):
    """scope k (router weight in Kernel A's part + output rows): the bf16 gate copy + k = the f32 gate's bits (the
    router reads bf16(gate) either way), plain and qkvn."""
    o = base._operands(t, seed=t + 2)
    ob = dict(o, gate_w=o["gate_w"].astype(BF16))
    for ovl, nx in ((("a", "b2", "d"), None), ((), _qkvn_ops())):
        old = _run(o, t, valid, "", ovl, qkvn=nx)
        for sc in ("k", ALL):
            new = _run(ob, t, valid, sc, ovl, qkvn=nx)
            assert all(np.array_equal(a, b) for a, b in zip(new, old)), (sc, ovl, nx is None)


def _run_direct(o, t, valid, *, groups, moves, row_chunk, scope=""):
    """ep_layer.ep_moe directly (no redundant experts: moves None, groups == local)."""
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    order, rep = base.ORDER[:-1], ("norm_w", "gate_w", "bias")

    def f(*a):
        d = {nm: (x if nm in rep else x[0]) for nm, x in zip(order, a)}
        g = slice(0, groups)
        mo, r = ep_layer.ep_moe(
            d["xa"], d["res"], d["norm_w"], d["gate_w"], d["bias"], d["sh_w1"], d["sh_s1"], d["sh_w2"], d["sh_s2"],
            d["w13"][g][None], d["s13"][g][None], d["w2"][g][None], d["s2"][g][None], moves, jnp.zeros((), jnp.int32),
            n=N, rank_axis="x", num_experts=base.E, local=base.LOCAL, groups=groups, refine=0, skip_padded=True,
            valid=valid, chunk=F, interpret=True, overlap="a,b2,d", scope=scope, row_chunk=row_chunk)
        return mo[None], r[None]

    specs = tuple(P() if nm in rep else P("x") for nm in order)
    out = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x")), check_vma=False))(
        *[o[nm] for nm in order])
    return [np.asarray(x, np.float32) for x in out]


def test_no_redundant_experts_row_chunks_bitwise():
    """No redundant experts (moves None, groups == local: the c48 / c56 geometry, logical ids = slots): token row
    chunks (row_chunk 32 / 64 at T128, with the scope knobs) give the same bits as one chunk (per token the same
    expert rows and combine)."""
    t, valid = 128, 120
    o = base._operands(t, seed=21)
    one = _run_direct(o, t, valid, groups=base.LOCAL, moves=None, row_chunk=None)
    assert np.isfinite(one[0]).all()
    for rc in (64, 32):
        ch = _run_direct(o, t, valid, groups=base.LOCAL, moves=None, row_chunk=rc, scope=ALL.replace("+k", ""))
        assert all(np.array_equal(a, b) for a, b in zip(ch, one)), rc
    # the routed part is live: a different expert stack moves the output
    o2 = dict(o, w2=o["w2"][:, ::-1])
    other = _run_direct(o2, t, valid, groups=base.LOCAL, moves=None, row_chunk=None)
    assert base._rel(other[0][:valid], one[0][:valid]) > base.REL_L2


@pytest.mark.parametrize("t,valid", [(64, 61), (128, 128)])
def test_spec_prefetch_bitwise(t, valid):
    """WP#4 (2) / (3): knob e (slot 0's first chunks at the routed region's entry, W0 early list) and knob s (at
    Kernel A's entry, into the ring ep_layer._parent opens around Kernel A) are prefetches: the same bits as off, with
    the old layout and with the scope knobs (p yields to them), plain and qkvn."""
    o = base._operands(t, seed=t + 5)
    nx = _qkvn_ops()
    for sc in ("", ALL):
        for q in (None, nx):
            off = _run(o, t, valid, sc, ("a", "b2", "d"), qkvn=q)
            for kn in ("e", "s"):
                on = _run(o, t, valid, sc, ("a", "b2", "d", kn), qkvn=q)
                assert all(np.array_equal(a, b) for a, b in zip(on, off)), (sc, kn, q is None)


def test_spec_prefetch_miss_and_empty_bitwise():
    """The speculation's other outcomes: slot 0 never routed on any rank (bias -inf on every rank's slot 0 expert:
    entry 0 is another slot, the stream drains the copies and issues its own), and no route at all (every row
    padding: no chunk streams, the copies are only waited for). Same bits as off; no-knob (masked) path too."""
    t = 96
    o = base._operands(t, seed=9)
    bias = np.asarray(o["bias"]).copy()
    bias[::base.LOCAL] = -1e9  # logical expert r * 16 = rank r's native slot 0
    om = dict(o, bias=jnp.asarray(bias, F32))
    for ovl in (("a", "b2", "d"), ()):
        for sc in ("", ALL):
            for valid, oo in ((90, om), (0, o)):
                off = _run(oo, t, valid, sc, ovl)
                for kn in ("e", "s"):
                    on = _run(oo, t, valid, sc, tuple(ovl) + (kn,))
                    assert all(np.array_equal(a, b) for a, b in zip(on, off)), (ovl, sc, valid, kn)
