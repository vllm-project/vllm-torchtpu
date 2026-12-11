# SPDX-License-Identifier: Apache-2.0
"""MKB dense segment (WS10 D3): layers_call(moe=DENSE), the served dense layers 0-2 (attention stages + o_proj + the
served TP all-reduce body + add/norm + split-e4m3 MLP + all-reduce + the next layer's add/norm + split-e4m3 qkv).
- structure: no stage uses the call's barrier semaphore (each AR round has its own REGULAR semaphore), the
  overrides are reset, the caches of every layer reach the call HBM-pinned;
- the served AR protocol of each c16 bucket under the dash env;
Step 7's numerics: test_mkb_dense_tail.py (bitwise vs the served composition in the TPU interpreter). The whole
dense call cannot run in a CPU interpreter (the old one lacks remote semaphore signals, the TPU one the attention
stages' ref bitcasts): the served_dense / mkb_dense pair (mkb.dense_chain) is the TPU bitwise check.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import re

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.kernels.experimental import mkb_layer_builder as b  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import dense_chain, dense_stage, layer as ly  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_dcp_fused  # noqa: E402

@pytest.fixture(autouse=True)
def _served(monkeypatch):
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "rows+mt+pk+rp+et+cs")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    yield


def _jaxpr(T=16, nl=3, ar="flat"):
    shp, max_tiles, mr = b.dense_shapes(T, NB=64, di=256)
    names = list(shp)
    mesh = Mesh(np.array(jax.devices()[:b.N]), ("x",))
    f = jax.shard_map(b.dense_body_fn(T, names, max_tiles, mr, nl=nl, ar=ar, dense_i=256), mesh=mesh,
                      in_specs=(P("x"),) * len(names), out_specs=(P("x"), P("x")), check_vma=False)
    args = [jax.ShapeDtypeStruct((b.N,) + s, d) for s, d in shp.values()]
    return jax.make_jaxpr(f)(*args), shp


@pytest.mark.parametrize("ar", ["flat", "hier_full"])
def test_dense_no_call_barrier(ar):
    jx, _ = _jaxpr(ar=ar, T=24 if ar != "flat" else 16)
    txt = str(jx)
    assert "mkb_layers_dense-l3" in txt
    assert "get_barrier_semaphore" not in txt, "a stage still uses the call's barrier semaphore"
    assert len(re.findall(r"semaphore_signal", txt)) > 0
    assert flat.BARRIER_OVERRIDE[0] is None and hier.BARRIER_OVERRIDE[0] is None
    assert msa_dcp_fused.BARRIER_OVERRIDE[0] is None


def test_dense_without_override_the_call_barrier_shows_up(monkeypatch):
    import contextlib
    monkeypatch.setattr(ly, "barrier", lambda module, sem: contextlib.nullcontext())
    assert "get_barrier_semaphore" in str(_jaxpr()[0])


def test_served_ar_keeps_call_barrier():
    """The served calls (override None) still take the call's barrier semaphore: same kernels as before."""
    for p in (flat.parts(8, 16, 1024), hier.parts(16, 1024, True)):
        assert p.collective_id is not None
    txt = str(jax.make_jaxpr(lambda x, r: flat._call(8, 16, 1024)(r, x))(
        jax.ShapeDtypeStruct((16, 1024), jax.numpy.bfloat16), jax.ShapeDtypeStruct((1,), jax.numpy.int32)))
    assert "get_barrier_semaphore" in txt


def test_dense_caches_pinned_hbm():
    from jax._src import core as jcore
    from jax.experimental.pallas import tpu as pltpu

    def calls(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "pallas_call":
                yield eqn
            for sub in jcore.jaxprs_in_params(eqn.params):
                yield from calls(sub)

    jx, shp = _jaxpr()
    (eqn,) = [e for e in calls(jx.jaxpr) if e.params["name"].startswith("mkb_layers_")]
    hbm = [v.aval.shape for v in eqn.invars if getattr(v.aval, "memory_space", None) == pltpu.HBM]
    assert hbm == [shp[n][0] for n in ("kv", "idx", "sc")] * 3, hbm


def test_served_ar_mode_dash_env():
    env = dict(dense_chain.AR_ENV)
    got = {t: dense_stage.served_ar_mode(t, env=env) for t in (4, 8, 16, 24, 32)}
    assert got == {4: "flat", 8: "flat", 16: "flat", 24: "hier_full", 32: "hier_full"}, got
    assert dense_stage.served_ar_mode(32, env=dict(env, TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE="ag")) == "hier_ag"
    assert dense_stage.served_ar_mode(32, env=dict(env, TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS="0")) == "flat"
    with pytest.raises(NotImplementedError):  # rh from 64 rows: no in-kernel form
        dense_stage.served_ar_mode(64, env=env)
