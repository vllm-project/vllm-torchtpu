# SPDX-License-Identifier: Apache-2.0
"""MKB layer: no stage may use the call's barrier semaphore (shared counts let a peer already in a later stage satisfy
an earlier stage's wait while this rank's receive scratch is not live). Each barrier round must run on its own REGULAR
semaphore. Structural check on the traced kernel jaxpr (the CPU interpreters run ranks in lockstep and skip or
serialize barriers, so a skewed-peer run cannot show the race).
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import re

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.kernels.experimental import mkb_layer_builder as b  # noqa: E402
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_dcp_fused  # noqa: E402


@pytest.fixture(autouse=True)
def _served(monkeypatch):
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "rows+mt+pk+rp+et+cs")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    mk._build.cache_clear()
    yield
    mk._build.cache_clear()


def _jaxpr_text(T=16):
    shp, max_tiles, mr = b.shapes(T, NB=64)
    names = list(shp)
    mesh = Mesh(np.array(jax.devices()[:b.N]), ("x",))
    f = jax.shard_map(b.body_fn(T, names, max_tiles, mr), mesh=mesh, in_specs=(P("x"),) * len(names),
                      out_specs=(P("x"), P("x")), check_vma=False)
    args = [jax.ShapeDtypeStruct((b.N,) + s, d) for s, d in shp.values()]
    return str(jax.make_jaxpr(f)(*args))


def test_no_call_barrier_and_overrides_reset():
    txt = _jaxpr_text()
    assert "mkb_layers_ka" in txt
    assert "get_barrier_semaphore" not in txt, "a stage still uses the call's barrier semaphore"
    assert len(re.findall(r"semaphore_signal", txt)) > 0
    assert mk.BARRIER_OVERRIDE[0] is None and msa_dcp_fused.BARRIER_OVERRIDE[0] is None


def test_without_override_the_call_barrier_shows_up(monkeypatch):
    # negative control: with the override disabled, the check above must fail
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly
    import contextlib
    monkeypatch.setattr(ly, "barrier", lambda module, sem: contextlib.nullcontext())
    assert "get_barrier_semaphore" in _jaxpr_text()


def test_layer_caches_pinned_hbm():
    """The c16 layer writes its kv / idx / scale caches through (no input_output_aliases): they must reach the call
    HBM-constrained, or XLA may prefetch a small one into VMEM and the writes land in that copy (see
    test_mkb_c32_split.test_c32_split_layer_caches_pinned_hbm)."""
    from jax._src import core as jcore
    from jax.experimental.pallas import tpu as pltpu

    def calls(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "pallas_call":
                yield eqn
            for sub in jcore.jaxprs_in_params(eqn.params):
                yield from calls(sub)

    T = 16
    shp, max_tiles, mr = b.shapes(T, NB=64)
    names = list(shp)
    mesh = Mesh(np.array(jax.devices()[:b.N]), ("x",))
    f = jax.shard_map(b.body_fn(T, names, max_tiles, mr), mesh=mesh, in_specs=(P("x"),) * len(names),
                      out_specs=(P("x"), P("x")), check_vma=False)
    args = [jax.ShapeDtypeStruct((b.N,) + s, d) for s, d in shp.values()]
    jx = jax.make_jaxpr(f)(*args)
    (eqn,) = [e for e in calls(jx.jaxpr) if e.params["name"].startswith("mkb_layers_")]
    hbm = [v.aval.shape for v in eqn.invars if getattr(v.aval, "memory_space", None) == pltpu.HBM]
    want = [shp[n][0] for n in ("kv", "idx", "sc")]
    assert hbm == want, (hbm, want)


@pytest.mark.parametrize("mode", ["full", "ag", "rh"])
def test_ka_layer_moe_hier_traces(mode):
    """LayerGeom.moe_hier (TPU_MINIMAX_M3_MK_MOE_AR): the KA layer call takes the layout table as one more SMEM
    operand, runs Kernel A's two-level all-reduces (8 semaphore rows) with the qkvn epilogue, and keeps the caches
    HBM-pinned at the shifted operand indices."""
    from jax._src import core as jcore
    from jax.experimental.pallas import tpu as pltpu

    def calls(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "pallas_call":
                yield eqn
            for sub in jcore.jaxprs_in_params(eqn.params):
                yield from calls(sub)

    T = 16
    shp, max_tiles, mr = b.shapes(T, NB=64)
    jx = {}
    for hier in ("", mode):
        s = dict(shp, ar_tab=((13 if hier == "rh" else 7, b.N), np.int32)) if hier else shp
        names = list(s)
        mesh = Mesh(np.array(jax.devices()[:b.N]), ("x",))
        f = jax.shard_map(b.body_fn(T, names, max_tiles, mr, moe_hier=hier), mesh=mesh,
                          in_specs=(P("x"),) * len(names), out_specs=(P("x"), P("x")), check_vma=False)
        args = [jax.ShapeDtypeStruct((b.N,) + sh, d) for sh, d in s.values()]
        (eqn,) = [e for e in calls(jax.make_jaxpr(f)(*args).jaxpr) if e.params["name"].startswith("mkb_layers_")]
        hbm = [v.aval.shape for v in eqn.invars if getattr(v.aval, "memory_space", None) == pltpu.HBM]
        assert hbm == [shp[n][0] for n in ("kv", "idx", "sc")], (hier, hbm)
        jx[hier] = eqn
    flat, hier = jx[""], jx[mode]
    assert len(hier.invars) == len(flat.invars) + 1
    n_pre = lambda e: e.params["grid_mapping"].num_index_operands  # noqa: E731
    assert n_pre(hier) == n_pre(flat) + 1
    # the two-level protocol's 8 semaphore rows (flat: 4; rh: its flat array of the served kernel's semaphores x
    # parts, mega_moe kernel _rh_nsem) in the Kernel A scratch
    pat = f"({mk._rh_nsem('bf16', mk.RH_DEFAULT_PARTS)},)" if mode == "rh" else "(8, 8)"
    assert str(flat).count(pat) < str(hier).count(pat)
