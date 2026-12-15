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


@pytest.mark.parametrize("t", [32])
def test_ws_period_matches_layer_chain(served_interp, monkeypatch, t):
    # reduced: H 1024, EP F 512 (the stream slots assume H == 2F), shared slice 128 (served H fills host RAM)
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
