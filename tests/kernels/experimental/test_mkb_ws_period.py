# SPDX-License-Identifier: Apache-2.0
"""MKB c32 whole-step period program (mkb.ws_period, M1) vs the chain of per-layer calls (c32_split_layer, then
ep_layer.ep_moe with qkvn) on the same arrays (ws_mb cases), CPU interpret mode, 8 ranks: the 4 layers' qkv carry,
residual, and the KV / index / scale caches, bitwise. Reduced geometry (H 1024 = 2F), flat AR (the
hier / RH kernels have no interpreter path). Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001
from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ws_mb  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402

N = 8
CTX = (2000, 30000)


class _InterpretPl:
    def __getattr__(self, name):
        if name == "pallas_call":
            return functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams())
        return getattr(pl, name)


@pytest.fixture
def served_interp(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    # the TPU-semantic interpreter of this jax has no ref bitcast in load / store: test_mkb_ws_ka's patch
    from tests.kernels.experimental.test_mkb_ws_ka import _bitcast_aware_interpreter
    _bitcast_aware_interpreter(monkeypatch)
    monkeypatch.setattr(tar, "pl", _InterpretPl())
    tar._group_call.cache_clear()
    yield
    tar._group_call.cache_clear()


def _bits(x):
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def _run(case, mesh, pool):
    one, _, outs, _ = harness.programs(case, mesh, donate=False)
    return dict(zip(outs, one(*pool.args(case))))


@pytest.mark.parametrize("t,att_scoped", [(32, "0"), (32, "1"), (16, "0"), (8, "0"), (8, "1"), (24, "0")])
def test_ws_period_matches_layer_chain(served_interp, monkeypatch, t, att_scoped):
    # reduced: H 1024, EP F 512 (the stream slots assume H == 2F), shared slice 128 (served H fills host RAM)
    # att_scoped: MKB_WS_ATT_SCOPED (the attention-only buffers in a per-layer scope): same bits as the layer chain
    monkeypatch.setenv("MKB_WS_ATT_SCOPED", att_scoped)
    monkeypatch.setattr(ws_mb.B, "F_EP", 512)
    cfg = C.served(layers=1, interpret=True, ctx=CTX, h=1024, is_=128)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    ref = _run(ws_mb.ws_seq(t, cfg, nl=4), mesh, pool)
    got = _run(ws_mb.ws_period(t, cfg, nl=4), mesh, pool)
    sn = C._scale_name(ws_mb._cfg(cfg), 0)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
    assert np.array_equal(_bits(ref[sn]), _bits(np.asarray(got[f"{sn}_stk"]).reshape(np.asarray(ref[sn]).shape)))
    kv, idx = np.asarray(got["kv_stk"]), np.asarray(got["idx_stk"])
    for l in range(4):
        # stacked outputs are [n * L, ...] global (per rank [L, ...]); per-layer refs [n * pages, ...]
        assert np.array_equal(_bits(kv.reshape(N, 4, -1)[:, l]), _bits(np.asarray(ref[f"kv_{l:02d}"]).reshape(N, -1))), l
        assert np.array_equal(_bits(idx.reshape(N, 4, -1)[:, l]),
                              _bits(np.asarray(ref[f"idx_{l:02d}"]).reshape(N, -1))), l


def test_ws_period_case_shapes():
    cfg = C.served(layers=1, ctx=CTX)
    case = ws_mb.ws_period(32, cfg, nl=8)
    shp = {o.name: o.shape for o in case.operands}
    assert shp["kv_stk"][0] == 8 and shp["wo_stk"][0] == 8 and shp["ep_w13_stk"][:2] == (8, 18)
    assert shp["nxt_wq_stk"] == (8, 6144, 1536)
    assert ws_mb._cfg(cfg).first_layer % 4 == 0


@pytest.mark.xfail(reason="the Pallas TPU interpreter of this jax fails the ws program (BitcastTransform has no "
                   "indices; test_ws_period_matches_layer_chain fails the same way since before 7127eeb76d): "
                   "validate WS_SPLIT / the hook on TPU (mb: WS_SPLIT=2 vs 1 bitwise)", strict=False)
def test_ws_period_split_and_hook(served_interp, monkeypatch):
    # D2-MK mb0: the step as 2 programs (Period.base offsets, qkv / residual carried) equals one program bitwise; a
    # hook's aliased operand / scratch semaphore / layer-entry DMA (started at the first layer, waited at the end)
    # round-trips its data and leaves the program's outputs unchanged.
    from vllm_torchtpu.kernels.experimental.mkb import ws_period

    monkeypatch.setattr(ws_mb.B, "F_EP", 512)
    cfg = C.served(layers=1, interpret=True, ctx=CTX, h=1024, is_=128)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    one = _run(ws_mb.ws_period(32, cfg, nl=8), mesh, pool)

    def hook(k, o):
        src = o["residual"] + 1
        base = 4 * k

        def at_layer(lay, j, h):
            if j == 0:
                @pl.when(lay == base)
                def _():
                    pltpu.make_async_copy(h.ins[0], h.outs[0], h.scratch[0].at[0]).start()

        def at_end(h):
            pltpu.make_async_copy(h.ins[0], h.outs[0], h.scratch[0].at[0]).wait()

        return ws_period.WsHook(operands=(src, jax.numpy.zeros_like(src)), alias=(1,),
                                scratch=(pltpu.SemaphoreType.DMA((1,)),), at_layer=at_layer, at_end=at_end)

    monkeypatch.setattr(ws_mb, "SPLIT", 2)
    monkeypatch.setattr(ws_mb, "HOOK", hook)
    case = ws_mb.ws_period(32, cfg, nl=8)
    fn = case.fn
    outs = list(case.outputs)

    def fn2(o, **kw):
        r = fn(o, **kw)
        assert set(r) >= {"hook0_0", "hook1_0"}, sorted(r)
        d0 = r["hook0_0"] - (o["residual"] + 1)
        return {**{k: r[k] for k in outs}, "hook_ok": jax.numpy.max(jax.numpy.abs(d0.astype(jax.numpy.float32))).reshape(1)}

    case = C.Case(case.name, case.t, case.cfg, case.operands, fn2, (*outs, "hook_ok"), case.carry,
                  compare=case.compare, family=case.family, meta=case.meta)
    two = _run(case, mesh, pool)
    for k in ("qkv", "residual", "kv_stk", "idx_stk"):
        assert np.array_equal(_bits(one[k]), _bits(two[k])), k
    assert float(np.max(np.asarray(two["hook_ok"]))) == 0.0
