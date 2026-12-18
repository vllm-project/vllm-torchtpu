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
"""MKB_KA_SCOPE (Kernel A's VMEM phase layout in the EP block, mega_moe._build ka_scope): o (o_proj partial in a
phase-A scope, residual in the residual output), a (AR1 landing buffers + routing table in the phase-A scope),
y (qkvn: the second all-reduce's result in the normed rows' buffer) change only the layout: ep_layer.ep_moe gives
the same bits as without them, for every AR form (flat, hier_full, rh_bf16, rh_i8), with and without qkv_next and
the router weight borrow (scope k, E > T: gate_b; E <= T: both halves in part), at the c32 geometry (redundant
experts) and the c48 one (no redundant experts, row chunks). CPU Pallas interpret on 8 host devices, the reduced
c32 geometry of test_mkb_c32_ep_numerics (H 1024, F 512, E 128)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.models.minimax_m3 import (
    test_mkb_c32_ep_numerics as base,  # noqa: E402  (applies the served c32 env)
)
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import (
    c32b_mb,  # noqa: E402
    ep_layer,  # noqa: E402
)
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr  # noqa: E402

N, H, F = base.N, base.H, base.F
F32, BF16 = jnp.float32, jnp.bfloat16
E4M3 = jnp.float8_e4m3fn
SC = "x+a+g+r+p+k+c256"  # the c32full scope knobs (k: router weight borrow, with the bf16 gate copy)
NQ = 256


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs 8 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    monkeypatch.setattr(epr, "GC_COLS", 256)
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _tab(ar):
    if ar == "flat":
        return None
    return c32b_mb._canonical_tab("hier_full" if ar.startswith("hier_") else "rh_bf16", N)


def _run(o, t, valid, ar, ka, *, qkvn=True, c48=False, row_chunk=None, scope=SC):
    """ep_layer.ep_moe per rank. c48: no redundant experts (moves None, groups == local, refine 0)."""
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    order, rep = base.ORDER, base.REP
    rng = np.random.default_rng(7)
    nx = (jnp.asarray(0.1 * rng.standard_normal(H), F32),
          jnp.asarray(rng.standard_normal((N, H, NQ)) * 64).astype(E4M3),
          jnp.asarray(2.0 ** rng.integers(-12, -9, (N, NQ)), BF16))
    groups = base.LOCAL if c48 else base.GROUPS

    def f(*a):
        d = {nm: (x if nm in rep else x[0]) for nm, x in zip(order, a)}
        g = slice(0, groups)
        mo, r = ep_layer.ep_moe(
            d["xa"], d["res"], d["norm_w"], d["gate_w"], d["bias"], d["sh_w1"], d["sh_s1"], d["sh_w2"], d["sh_s2"],
            d["w13"][g][None], d["s13"][g][None], d["w2"][g][None], d["s2"][g][None], None if c48 else d["moves"],
            jnp.zeros((), jnp.int32), n=N, rank_axis="x", num_experts=base.E, local=base.LOCAL, groups=groups,
            refine=0 if c48 else 1, skip_padded=True, valid=valid, chunk=F, interpret=True, overlap="a,b2,d",
            scope=scope, row_chunk=row_chunk, ar=ar, ar_tab=_tab(ar), ka_scope=ka,
            qkv_next=(a[-3], a[-2][0], a[-1][0]) if qkvn else None)
        return mo[None], r[None]

    specs = tuple(P() if nm in rep else P("x") for nm in order) + (P(), P("x"), P("x"))
    out = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=specs, out_specs=(P("x"), P("x")), check_vma=False))(
        *[o[nm] for nm in order], *nx)
    return [np.asarray(x, np.float32) for x in out]


def _ops(t, seed):
    o = base._operands(t, seed=seed)
    return dict(o, gate_w=o["gate_w"].astype(BF16))  # the bf16 router copy (scope k borrows its VMEM)


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_ka_scope_parse():
    assert ep_layer.ka_scope_knobs("") == frozenset()
    assert ep_layer.ka_scope_knobs("1") == {"o", "a", "y"}
    assert ep_layer.ka_scope_knobs("192=o+a;*=y", 192) == {"o", "a"}
    assert ep_layer.ka_scope_knobs("192=o+a;*=y", 96) == {"y"}
    with pytest.raises(AssertionError):
        ep_layer.ka_scope_knobs("o+q")


@pytest.mark.parametrize("t,valid,ar", [(64, 61, "rh_i8@4"), (96, 93, "rh_bf16@4"), (48, 48, "hier_full"),
                                        (128, 125, "flat")])
def test_ka_scope_bitwise_c32(t, valid, ar):
    """c32 geometry (redundant experts, refine 1), qkv_next (the ws_period interface): o+a+y = the call-lifetime
    layout's bits. T48 / T64 / T96: E > T (gate_b); T128: both router weight halves in part."""
    o = _ops(t, seed=t)
    old = _run(o, t, valid, ar, "")
    assert np.isfinite(old[0]).all()
    assert _same(_run(o, t, valid, ar, "o+a+y"), old)


def test_ka_scope_singles_and_plain():
    """Each knob alone (qkvn, T96 rh_bf16), and o+a+y without qkv_next (y is then a no-op) or scope k."""
    t, valid, ar = 96, 90, "rh_bf16@4"
    o = _ops(t, seed=5)
    old = _run(o, t, valid, ar, "")
    for ka in ("o", "a", "y", "a+y"):
        assert _same(_run(o, t, valid, ar, ka), old), ka
    old_p = _run(o, t, valid, ar, "", qkvn=False, scope="x+a+g+r+p+c256")
    assert _same(_run(o, t, valid, ar, "o+a+y", qkvn=False, scope="x+a+g+r+p+c256"), old_p)


@pytest.mark.parametrize("qkvn", [True, False])
def test_ka_scope_bitwise_c48(qkvn):
    """c48 geometry: no redundant experts (moves None), row chunks of 96 at T192 (the c48 rc96 form), rh_bf16@4:
    o+a+y = the call-lifetime layout's bits; the routed part is live (another expert stack moves the output)."""
    t, valid, ar = 192, 187, "rh_bf16@4"
    o = _ops(t, seed=48)
    old = _run(o, t, valid, ar, "", qkvn=qkvn, c48=True, row_chunk=96)
    assert np.isfinite(old[0]).all()
    assert _same(_run(o, t, valid, ar, "o+a+y", qkvn=qkvn, c48=True, row_chunk=96), old)
    if qkvn:
        other = _run(dict(o, w2=o["w2"][:, ::-1]), t, valid, ar, "o+a+y", c48=True, row_chunk=96)
        assert not np.array_equal(other[0], old[0])


def test_ka_scope_a_needs_entry_barrier():
    """Knob a scopes remote-written buffers: a parent that skips Kernel A's entry barrier (ws_period
    MKB_WS_KA_BARRIER_SKIP) is refused at trace time."""
    t = 64
    o = _ops(t, seed=1)
    mk.BARRIER_SKIP[0] = True
    try:
        with pytest.raises(Exception, match="KA scope a"):
            _run(o, t, t, "flat", "a")
    finally:
        mk.BARRIER_SKIP[0] = False
