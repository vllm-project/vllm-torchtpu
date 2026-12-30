# SPDX-License-Identifier: Apache-2.0
"""Two issue-order / overlap flags of the MKB whole-step program, each against the same program with the flag off,
bitwise (qkv carry, residual, KV / index / scale caches), CPU interpret mode, 8 ranks, reduced geometry (H 1024):

  MKB_AR_XOR=1        (tp_all_reduce.XOR_ORDER) every exchange round's remote copies to me ^ m, m = n - 1 .. 1
                      (Kernel A's flat all-reduces, the attention's group_exchange gather / all-to-all)
  MKB_WS_OPROJ_AR1=1  (ws_period) the o_proj computed inside Kernel A's AR1, one column chunk per reduce-scatter
                      copy (mega_moe.Ar1Fill); MKB_WS_OPROJ_AR1_UNROLL=1 the chunk loop unrolled

Forms: the c16 EP program (c32split attention + EP tail) at T16 (flat AR) and T32 (hier full AR, the served c16 T32
/ T48 form), the mixed KA / EP program at T8, and the c1 / c4 hybrid (c4 attention + Kernel A TP-dense on every layer)
at T8. Each interpreter run of a program is ~5-10 min. Run with XLA_FLAGS=--xla_force_host_platform_device_count=8.
"""

import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001,F401
from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ws_mb, ws_period  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402
from tests.kernels.experimental.test_mkb_ws_ka import (  # noqa: E402,F401
    N, NL, _bits, _check_prologue, _small, c4_env, served_interp)

NL4 = 4


def _run(case, mesh, pool):
    jax.clear_caches()  # the flags are read at trace time: no reuse of a program traced under the other setting
    one, _, outs, _ = harness.programs(case, mesh, donate=False)
    return dict(zip(outs, one(*pool.args(case))))


def _set(monkeypatch, xor=False, oar1=False, unroll=False):
    monkeypatch.setattr(tar, "XOR_ORDER", [bool(xor)])
    monkeypatch.setenv(ws_period.OPROJ_AR1_ENV, "1" if oar1 else "0")
    monkeypatch.setattr(ws_period, "OPROJ_AR1_UNROLL", bool(unroll))


def _same(ref, got, nl):
    sn = [k for k in ref if k.endswith("_stk") and k not in ("kv_stk", "idx_stk")]
    for k in ("qkv", "residual", "kv_stk", "idx_stk", *sn):
        a = np.asarray(ref[k])
        assert np.isfinite(a.astype(np.float32)).all() if a.dtype.kind == "f" else True, k
        assert np.array_equal(_bits(a), _bits(np.asarray(got[k]))), k


def _ab(monkeypatch, make, flags):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    _set(monkeypatch)
    ref = _run(make(), mesh, pool)
    for f in flags:
        _set(monkeypatch, **f)
        got = _run(make(), mesh, pool)
        _same(ref, got, None)
    _set(monkeypatch)


def test_send_order_is_a_permutation_per_slot():
    """Both issue orders: per round slot, the targets of the n ranks are a permutation (no incast), every rank sends
    to each peer once, the slots are distinct; send_at walks the same order then lands on the rank itself."""
    import jax.numpy as jnp
    for xor in (False, True):
        tar.XOR_ORDER[0] = xor
        try:
            for n in (4, 8):
                orders = {me: [(int(s), int(t)) for s, t in tar.send_order(jnp.int32(me), n)] for me in range(n)}
                for me, o in orders.items():
                    assert sorted(t for _, t in o) == [r for r in range(n) if r != me]
                    assert sorted(s for s, _ in o) == list(range(1, n))
                    walk = [int(tar.send_at(jnp.int32(i), jnp.int32(me), n)[1]) for i in range(n)]
                    assert walk == [t for _, t in o] + [me]
                for k in range(n - 1):
                    assert sorted(orders[me][k][1] for me in range(n)) == list(range(n))
                if xor:
                    assert [t for _, t in orders[0]] == list(range(n - 1, 0, -1))
        finally:
            tar.XOR_ORDER[0] = False


@pytest.mark.parametrize("flags", ["xor", "oar1", "both_unroll"])
def test_ws_period_ep_t16_flags_bitwise(served_interp, monkeypatch, flags):
    """c16 EP program at T16 (flat AR): each flag on == off."""
    cfg = _small(monkeypatch)
    f = {"xor": dict(xor=True), "oar1": dict(oar1=True),
         "both_unroll": dict(xor=True, oar1=True, unroll=True)}[flags]
    _ab(monkeypatch, lambda: ws_mb.ws_period(16, cfg, nl=NL4), [f])


def test_ws_period_ep_t32_hier_oar1_bitwise(served_interp, monkeypatch):
    """c16 EP program at T32 with the served hier full AR (the interpreter runs the two-level protocol on the
    canonical tpu7x layout table): MKB_WS_OPROJ_AR1 (+ XOR, which leaves hier's own order) on == off."""
    from vllm_torchtpu.kernels.experimental.mkb import c32b_mb as B
    cfg = _small(monkeypatch)
    monkeypatch.setattr(ws_mb, "_form", lambda t, c: ("hier_full", B._canonical_tab("full", 8)))
    _ab(monkeypatch, lambda: ws_mb.ws_period(32, cfg, nl=NL4), [dict(oar1=True, xor=True)])


def test_ws_period_mix_t8_flags_bitwise(served_interp, monkeypatch):
    """Mixed KA / EP program at T8 (KA segment + EP tail, both Kernel A bodies), served barrier skip + KA pre:
    both flags on == off."""
    _check_prologue(8)
    cfg = _small(monkeypatch)
    _ab(monkeypatch, lambda: ws_mb.ws_period(8, cfg, nl=NL, moe="mix", bskip=True, pre=True),
        [dict(xor=True, oar1=True)])


def test_ws_period_kall_c4_t8_flags_bitwise(served_interp, c4_env, monkeypatch):
    """The c1 / c4 hybrid (c4 attention, Kernel A TP-dense on every layer) at T8: both flags on == off."""
    cfg = _small(monkeypatch)
    _ab(monkeypatch, lambda: ws_mb.ws_period_kall_c4(8, cfg, nl=NL4), [dict(xor=True, oar1=True)])


def test_oproj_ar1_gate():
    os.environ.pop(ws_period.OPROJ_AR1_ENV, None)
    assert not ws_period.oproj_ar1_on(16)
    os.environ[ws_period.OPROJ_AR1_ENV] = "16+48"
    try:
        assert ws_period.oproj_ar1_on(16) and ws_period.oproj_ar1_on(48) and not ws_period.oproj_ar1_on(32)
    finally:
        os.environ.pop(ws_period.OPROJ_AR1_ENV, None)
