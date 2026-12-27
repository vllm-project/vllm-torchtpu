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
"""Unit and adversarial tests for the in-process Mosaic TPU lowering cache."""

from __future__ import annotations

import collections
import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax._src import config as jax_config
from jax._src import core as jax_core
from jax._src import layout as jax_layout
from jax._src import tpu_custom_call
from jax._src.interpreters import mlir, partial_eval
from jax._src.pallas import core as pallas_core
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic import pallas_call_registration as pcr
from jax.experimental import pallas as pl
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu import envs, patch_registry
from vllm_torchtpu.compilation import kernel_reload, pallas_lowering_cache


@dataclasses.dataclass(frozen=True)
class _StaticCfg:
    tile_rows: int
    flag: bool
    window: slice


@dataclasses.dataclass(slots=True)
class _SlottedCfg:
    tile_rows: int
    extra_slot: int = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.extra_slot = self.tile_rows * 2


class _StaticPair(NamedTuple):
    a: int
    b: str


class _OpaqueObject:
    """Non-dataclass custom class that must be rejected as uncacheable."""

    def __init__(self, value: int) -> None:
        self.value = value


@dataclasses.dataclass(frozen=True)
class _FakeGridMapping:
    num_dynamic_grid_bounds: int = 0
    grid: tuple[int, ...] = (1,)


def _unwrap(fn: Any) -> Any:
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


@pytest.fixture(autouse=True)
def _reset_pallas_cache():
    pallas_lowering_cache.clear_pallas_lowering_cache()
    yield
    pallas_lowering_cache.clear_pallas_lowering_cache()


@pytest.fixture
def isolated_jax_hooks(monkeypatch):
    """Restore raw JAX private hooks before and after tests."""
    raw_cfg = _unwrap(tpu_custom_call._lower_to_custom_call_config)
    raw_pallas = _unwrap(pcr.pallas_call_tpu_lowering_rule)
    raw_mpmd = _unwrap(pcr.mpmd_map_tpu_lowering_rule)

    monkeypatch.setattr(tpu_custom_call, "_lower_to_custom_call_config", raw_cfg)
    monkeypatch.setattr(pcr, "pallas_call_tpu_lowering_rule", raw_pallas)
    monkeypatch.setattr(pcr, "mpmd_map_tpu_lowering_rule", raw_mpmd)
    pallas_core.register_lowering_rule(tpu_core.CompilerParams, raw_pallas, "tpu")
    yield SimpleNamespace(
        cfg=raw_cfg,
        pallas=raw_pallas,
        mpmd=raw_mpmd,
    )
    pallas_core.register_lowering_rule(tpu_core.CompilerParams, raw_pallas, "tpu")


def _make_fake_ctx(
    avals_in: tuple[Any, ...],
    avals_out: tuple[Any, ...],
    tag: str = "l0",
) -> Any:
    mod_ctx = SimpleNamespace(
        axis_context=None,
        context=f"mlir_ctx_{tag}",
        get_backend=lambda optional=True: SimpleNamespace(
            platform_version="tpu_test_backend"
        ),
    )
    ctx = SimpleNamespace(
        module_context=mod_ctx,
        avals_in=avals_in,
        avals_out=avals_out,
        is_forward_compat=lambda: False,
    )

    def _replace(**kw):
        return _make_fake_ctx(
            tuple(kw.get("avals_in", ctx.avals_in)),
            tuple(kw.get("avals_out", ctx.avals_out)),
            tag=tag,
        )

    ctx.replace = _replace
    return ctx


def _find_pallas_eqns(jaxpr: Any) -> list[Any]:
    found: list[Any] = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name in ("pallas_call", "mpmd_map"):
            found.append(eqn)
        for val in eqn.params.values():
            if hasattr(val, "eqns"):
                found.extend(_find_pallas_eqns(val))
            elif hasattr(val, "jaxpr") and hasattr(val.jaxpr, "eqns"):
                found.extend(_find_pallas_eqns(val.jaxpr))
    return found


def test_canonical_hasher_key_invariants_and_fail_closed():
    h1 = pallas_lowering_cache._CanonicalHasher()
    h2 = pallas_lowering_cache._CanonicalHasher()
    cfg = _StaticCfg(tile_rows=128, flag=True, window=slice(0, 64, 2))
    pair = _StaticPair(a=4, b="fp8")
    arr = np.arange(8, dtype=np.int32)
    h1.feed((cfg, pair, arr))
    h2.feed((_StaticCfg(128, True, slice(0, 64, 2)), _StaticPair(4, "fp8"), arr.copy()))
    assert h1.digest() == h2.digest()

    h3 = pallas_lowering_cache._CanonicalHasher()
    h3.feed((_StaticCfg(64, True, slice(0, 64, 2)), pair, arr))
    assert h3.digest() != h1.digest()

    # Slotted dataclass extra non-init slot mutations must affect the digest.
    s1 = _SlottedCfg(16)
    s2 = _SlottedCfg(16)
    s2.extra_slot = 999
    hs1 = pallas_lowering_cache._CanonicalHasher()
    hs2 = pallas_lowering_cache._CanonicalHasher()
    hs1.feed(s1)
    hs2.feed(s2)
    assert hs1.digest() != hs2.digest()

    # Multi-field effects with `.input` plus extra fields must include all fields.
    class _MultiFieldEffect:
        __slots__ = ("input", "tag")

        def __init__(self, inp: Any, tag: str) -> None:
            self.input = inp
            self.tag = tag

    var_sentinel = object()
    he1 = pallas_lowering_cache._CanonicalHasher()
    he2 = pallas_lowering_cache._CanonicalHasher()
    he1._feed_single_effect(_MultiFieldEffect(var_sentinel, "a"), {id(var_sentinel): 0})
    he2._feed_single_effect(_MultiFieldEffect(var_sentinel, "b"), {id(var_sentinel): 0})
    assert he1.digest() != he2.digest()

    # Live JAX arrays, opaque custom objects, user classes, and Python functions
    # must fail closed at the pure-IR boundary.
    for uncacheable in (
        jnp.zeros((4,), dtype=jnp.float32),
        _OpaqueObject(7),
        _OpaqueObject,
        lambda x: x,
    ):
        with pytest.raises(pallas_lowering_cache._UncacheableError):
            pallas_lowering_cache._CanonicalHasher().feed(uncacheable)

    # dynamic_grid_dim sentinel must serialize canonically and differ from ints.
    h_dg1 = pallas_lowering_cache._CanonicalHasher()
    h_dg2 = pallas_lowering_cache._CanonicalHasher()
    h_dg1.feed((pallas_core.dynamic_grid_dim, 4))
    h_dg2.feed((pallas_core.dynamic_grid_dim, 4))
    assert h_dg1.digest() == h_dg2.digest()
    h_dg3 = pallas_lowering_cache._CanonicalHasher()
    h_dg3.feed((1, 4))
    assert h_dg3.digest() != h_dg1.digest()

    # Canonical Jaxpr hashing ignores distinct Var identities for identical IR.
    def _same_fn(x):
        return x * 2.0 + 1.0

    def _diff_fn(x):
        return x * 3.0 + 1.0

    j1 = jax.make_jaxpr(_same_fn)(jnp.zeros((8,), dtype=jnp.float32)).jaxpr
    j2 = jax.make_jaxpr(_same_fn)(jnp.zeros((8,), dtype=jnp.float32)).jaxpr
    j3 = jax.make_jaxpr(_diff_fn)(jnp.zeros((8,), dtype=jnp.float32)).jaxpr
    hj1 = pallas_lowering_cache._CanonicalHasher()
    hj2 = pallas_lowering_cache._CanonicalHasher()
    hj3 = pallas_lowering_cache._CanonicalHasher()
    hj1.feed_jaxpr(j1)
    hj2.feed_jaxpr(j2)
    hj3.feed_jaxpr(j3)
    assert hj1.digest() == hj2.digest()
    assert hj1.digest() != hj3.digest()


def test_ml_dtypes_no_v1_hash_collision_across_hasher_and_tier2():
    """ml_dtypes sharing `dtype.str == '<V1'` must produce distinct Tier-2 keys."""
    quant_dtypes = (
        jnp.float8_e4m3fn,
        jnp.float8_e5m2,
        jnp.float8_e8m0fnu,
        jnp.float4_e2m1fn,
        jnp.int4,
        jnp.uint4,
        jnp.bfloat16,
    )
    assert np.dtype(ml_dtypes.float8_e4m3fn).str == "<V1"
    assert np.dtype(ml_dtypes.int4).str == "<V1"
    assert np.dtype(ml_dtypes.float8_e8m0fnu).str == "<V1"
    assert np.dtype(ml_dtypes.float4_e2m1fn).str == "<V1"

    dtype_digests = set()
    arr_digests = set()
    scalar_digests = set()
    tier2_keys = set()

    for dt in quant_dtypes:
        np_dt = np.dtype(dt)
        hd = pallas_lowering_cache._CanonicalHasher()
        hd.feed(np_dt)
        dtype_digests.add(hd.digest())

        ha = pallas_lowering_cache._CanonicalHasher()
        ha.feed(np.zeros((4,), dtype=np_dt))
        arr_digests.add(ha.digest())

        hs = pallas_lowering_cache._CanonicalHasher()
        hs.feed(np.zeros((1,), dtype=np_dt)[0])
        scalar_digests.add(hs.digest())

        def copy_kernel(x_ref, o_ref):
            o_ref[...] = x_ref[...]

        call = pl.pallas_call(
            copy_kernel,
            out_shape=jax.ShapeDtypeStruct((8, 128), dt),
            grid=(1,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
            name="quant_copy",
        )
        traced = jax.make_jaxpr(call)(jax.ShapeDtypeStruct((8, 128), dt))
        inner_jaxpr = traced.jaxpr.eqns[0].params["jaxpr"]
        aval = jax_core.ShapedArray((8, 128), dt)
        ctx = _make_fake_ctx((aval,), (aval,))
        mkey = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(inner_jaxpr,),
            grid_mapping=_FakeGridMapping(),
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
            unzip_debug_locations=False,
        )
        assert mkey is not None
        tier2_keys.add(mkey)

    assert len(dtype_digests) == len(quant_dtypes)
    assert len(arr_digests) == len(quant_dtypes)
    assert len(scalar_digests) == len(quant_dtypes)
    assert len(tier2_keys) == len(quant_dtypes)


def test_enclosing_axis_env_change_invalidates_mosaic_key(monkeypatch):
    """Distinct enclosing `AxisEnv` sizes must yield distinct Tier-2 keys."""
    aval = jax_core.ShapedArray((8, 128), jnp.float32)
    j = jax.make_jaxpr(lambda a: a + 1.0)(jnp.zeros((8, 128), dtype=jnp.float32)).jaxpr
    ctx = _make_fake_ctx((aval,), (aval,))

    with jax_core.extend_axis_env_nd([("tp", 2)]):
        k_tp2 = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(j,),
            grid_mapping=_FakeGridMapping(),
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
        )
    with jax_core.extend_axis_env_nd([("tp", 8)]):
        k_tp8 = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(j,),
            grid_mapping=_FakeGridMapping(),
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
        )
    assert k_tp2 is not None and k_tp8 is not None
    assert k_tp2 != k_tp8

    # Unavailable AxisEnv must fail closed (key=None) rather than silently
    # falling back to an empty tuple.
    monkeypatch.setattr(
        jax_core,
        "get_axis_env",
        lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert (
        pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(j,),
            grid_mapping=_FakeGridMapping(),
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
        )
        is None
    )


def test_eqn_ctx_ambient_jax_config_layout_and_top_level_tracer_consts():
    """`eqn.ctx`, JAX/Pallas config flags, `ShapedArray.layout`, and top-level
    `Tracer` consts are all hashed or rejected fail-closed."""
    # 1. `eqn.ctx` (`threefry_partitionable`) changes canonical Jaxpr digest.
    with jax_config.threefry_partitionable(True):
        j_t = jax.make_jaxpr(lambda a: a + 1.0)(
            jnp.zeros((8,), dtype=jnp.float32)
        ).jaxpr
    with jax_config.threefry_partitionable(False):
        j_f = jax.make_jaxpr(lambda a: a + 1.0)(
            jnp.zeros((8,), dtype=jnp.float32)
        ).jaxpr
    ht = pallas_lowering_cache._CanonicalHasher()
    hf = pallas_lowering_cache._CanonicalHasher()
    ht.feed_jaxpr(j_t)
    hf.feed_jaxpr(j_f)
    assert ht.digest() != hf.digest()

    # 2. Ambient JAX/Pallas config flags invalidate Tier-2 lowering keys.
    aval = jax_core.ShapedArray((8,), jnp.float32)
    ctx = _make_fake_ctx((aval,), (aval,))
    with jax_config.jax_pallas_poison_buffers(False):
        k_p0 = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(j_t,),
            grid_mapping=_FakeGridMapping(),
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
        )
    with jax_config.jax_pallas_poison_buffers(True):
        k_p1 = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(j_t,),
            grid_mapping=_FakeGridMapping(),
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
        )
    assert k_p0 is not None and k_p1 is not None
    assert k_p0 != k_p1

    # 3. `ShapedArray.layout` differences change the digest.
    sa_auto = jax_core.ShapedArray((8, 128), jnp.float32)
    sa_explicit = jax_core.ShapedArray(
        (8, 128),
        jnp.float32,
        layout=jax_layout.Layout((1, 0), ((8, 128),)),
    )
    hl1 = pallas_lowering_cache._CanonicalHasher()
    hl2 = pallas_lowering_cache._CanonicalHasher()
    hl1.feed(sa_auto)
    hl2.feed(sa_explicit)
    assert hl1.digest() != hl2.digest()

    # 4. Top-level Jaxpr with a Tracer in `.consts` must fail closed.
    fake_tracer = object.__new__(partial_eval.DynamicJaxprTracer)
    fake_tracer.aval = sa_auto
    fake_top_jaxpr = SimpleNamespace(
        debug_info=j_t.debug_info,
        constvars=(),
        invars=j_t.invars,
        eqns=j_t.eqns,
        outvars=j_t.outvars,
        consts=(fake_tracer,),
        effects=frozenset(),
    )
    with pytest.raises(pallas_lowering_cache._UncacheableError):
        pallas_lowering_cache._CanonicalHasher().feed_jaxpr(
            fake_top_jaxpr, allow_tracer_consts=False
        )
    assert (
        pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(fake_top_jaxpr,),
            grid_mapping=_FakeGridMapping(),
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
        )
        is None
    )
    # Nested equation sub-jaxpr allows DynamicJaxprTracer when constvars fit
    # within the enclosing equation's invars.
    h_nested = pallas_lowering_cache._CanonicalHasher()
    h_nested.feed_jaxpr(fake_top_jaxpr, allow_tracer_consts=True)
    assert len(h_nested.digest()) == 32


def test_private_api_drift_graceful_noop_and_kill_switch(
    monkeypatch, isolated_jax_hooks
):
    """Kill-switch, idempotency, missing private API, drifted signature, and
    independent registration in `patch_registry`."""
    target = (
        "vllm_torchtpu.compilation.pallas_lowering_cache:patch_pallas_lowering_cache"
    )
    entry = next(p for p in patch_registry.PATCHES if p.target == target)
    assert entry.stages == ("platform_activation", "worker_init")

    # 1. Kill-switch TPU_PALLAS_LOWERING_CACHE=False skips installation cleanly.
    monkeypatch.setattr(envs, "TPU_PALLAS_LOWERING_CACHE", False)
    pallas_lowering_cache.patch_pallas_lowering_cache()
    assert tpu_custom_call._lower_to_custom_call_config is isolated_jax_hooks.cfg
    assert pcr.pallas_call_tpu_lowering_rule is isolated_jax_hooks.pallas
    assert pcr.mpmd_map_tpu_lowering_rule is isolated_jax_hooks.mpmd
    monkeypatch.setattr(envs, "TPU_PALLAS_LOWERING_CACHE", True)

    # 2. Missing private JAX attribute fails open / no-op without partial hooks.
    monkeypatch.delattr(pcr, "mpmd_map_tpu_lowering_rule")
    pallas_lowering_cache.patch_pallas_lowering_cache()
    assert tpu_custom_call._lower_to_custom_call_config is isolated_jax_hooks.cfg
    assert pcr.pallas_call_tpu_lowering_rule is isolated_jax_hooks.pallas
    monkeypatch.setattr(
        pcr, "mpmd_map_tpu_lowering_rule", isolated_jax_hooks.mpmd, raising=False
    )

    # 3. Signature drift on a hooked private API fails open / no-op cleanly.
    def drifted_lower_cfg(module, *, unexpected_new_kwarg=None):
        return None

    monkeypatch.setattr(
        tpu_custom_call, "_lower_to_custom_call_config", drifted_lower_cfg
    )
    pallas_lowering_cache.patch_pallas_lowering_cache()
    assert pcr.pallas_call_tpu_lowering_rule is isolated_jax_hooks.pallas
    assert pcr.mpmd_map_tpu_lowering_rule is isolated_jax_hooks.mpmd

    # 4. Valid installation is idempotent on repeated calls.
    monkeypatch.setattr(
        tpu_custom_call, "_lower_to_custom_call_config", isolated_jax_hooks.cfg
    )
    pallas_lowering_cache.patch_pallas_lowering_cache()
    first_pallas = pcr.pallas_call_tpu_lowering_rule
    first_mpmd = pcr.mpmd_map_tpu_lowering_rule
    pallas_lowering_cache.patch_pallas_lowering_cache()
    assert pcr.pallas_call_tpu_lowering_rule is first_pallas
    assert pcr.mpmd_map_tpu_lowering_rule is first_mpmd


def test_mosaic_lowering_cache_pallas_call_and_mpmd_map(
    monkeypatch, isolated_jax_hooks
):
    """End-to-end Tier-2 cache coverage for both `pallas_call_tpu_lowering_rule`
    and `mpmd_map_tpu_lowering_rule` (including scalar expansion & multi-mesh)."""
    orig_pallas_calls: list[str] = []
    orig_mpmd_calls: list[str] = []
    lowered_configs: list[dict[str, Any]] = []
    custom_calls: list[dict[str, Any]] = []

    def fake_orig_pallas_rule(
        ctx,
        *in_nodes,
        jaxpr,
        grid_mapping,
        mesh,
        input_output_aliases,
        debug,
        interpret,
        compiler_params,
        cost_estimate,
        out_avals,
        metadata,
        name,
    ):
        orig_pallas_calls.append(name or jaxpr.debug_info.func_name)
        fake_mod = SimpleNamespace(tag=f"pallas_mod_{len(orig_pallas_calls)}")
        return pcr._lower_to_custom_call(
            ctx,
            *in_nodes,
            mosaic_module=fake_mod,
            mosaic_params=compiler_params or tpu_core.CompilerParams(),
            kernel_type=tpu_core.CoreType.TC,
            num_dynamic_grid_bounds=0,
            input_output_aliases=input_output_aliases,
            cost_estimate=cost_estimate,
            out_avals=out_avals,
            effects=jaxpr.effects,
            metadata=metadata,
            name=name or jaxpr.debug_info.func_name,
            jax_mesh=None,
            collective_id_tag="barrier_tag_a",
        )

    def fake_orig_mpmd_rule(
        ctx,
        *in_nodes,
        meshes,
        jaxprs,
        out_avals,
        input_output_aliases,
        compiler_params,
        interpret,
        debug,
        cost_estimate,
        metadata,
        name,
        external_meshes,
        num_scratch,
    ):
        resolved = name or "_".join(j.debug_info.func_name for j in jaxprs)
        orig_mpmd_calls.append(resolved)
        fake_mod = SimpleNamespace(tag=f"mpmd_mod_{len(orig_mpmd_calls)}")
        core_types = list({m.core_type for m in meshes})
        kernel_type = core_types[0] if len(core_types) == 1 else None
        return pcr._lower_to_custom_call(
            ctx,
            *in_nodes,
            mosaic_module=fake_mod,
            mosaic_params=compiler_params or tpu_core.CompilerParams(),
            kernel_type=kernel_type,
            num_dynamic_grid_bounds=0,
            input_output_aliases=tuple(input_output_aliases.items()),
            cost_estimate=cost_estimate,
            out_avals=out_avals,
            effects=set().union(*(j.effects for j in jaxprs)),
            metadata=metadata,
            name=resolved,
            jax_mesh=None,
            collective_id_tag="mpmd_tag_b",
        )

    def fake_lower_to_custom_call(
        ctx,
        *in_nodes,
        mosaic_module,
        name,
        metadata,
        kernel_type=None,
        input_output_aliases=(),
        collective_id_tag=None,
        **kw,
    ):
        cfg = tpu_custom_call._lower_to_custom_call_config(
            mosaic_module,
            vmem_limit_bytes=None,
            cost_estimate=None,
            flags=None,
            allow_input_fusion=None,
            internal_scratch_in_bytes=None,
            collective_id=None,
            collective_id_tag=collective_id_tag,
            serialization_format=1,
            ir_version=18,
            ctx=ctx,
        )
        custom_calls.append(
            {
                "name": name,
                "metadata": metadata,
                "kernel_type": kernel_type,
                "aliases": input_output_aliases,
                "in_nodes": in_nodes,
                "avals_in": ctx.avals_in,
                "collective_id_tag": collective_id_tag,
                "cfg": cfg,
            }
        )
        return [f"out:{name}:{cfg['asm'].decode()}"]

    def fake_lower_mosaic_to_asm(module, *, ir_version, unzip_debug_locations):
        return (f"asm:{module.tag}".encode(), (False, False), None)

    def fake_lowered_to_cfg(lowered_module_asm, **kwargs):
        entry = {"asm": lowered_module_asm, "ctx": kwargs.get("ctx")}
        lowered_configs.append(entry)
        return entry

    monkeypatch.setattr(pcr, "pallas_call_tpu_lowering_rule", fake_orig_pallas_rule)
    monkeypatch.setattr(pcr, "mpmd_map_tpu_lowering_rule", fake_orig_mpmd_rule)
    monkeypatch.setattr(pcr, "_lower_to_custom_call", fake_lower_to_custom_call)
    monkeypatch.setattr(tpu_custom_call, "_get_device_type", lambda m: None)
    monkeypatch.setattr(tpu_custom_call, "_get_active_core_count", lambda m: 1)
    monkeypatch.setattr(
        tpu_custom_call, "_lower_mosaic_module_to_asm", fake_lower_mosaic_to_asm
    )
    monkeypatch.setattr(
        tpu_custom_call, "_lowered_to_custom_call_config", fake_lowered_to_cfg
    )
    monkeypatch.setattr(tpu_custom_call, "get_ir_version", lambda ctx: 18)
    monkeypatch.setattr(tpu_dialect, "register_dialect", lambda mlir_ctx: None)
    monkeypatch.setattr(
        mlir,
        "lower_fun",
        lambda fn, multiple_results=False: (
            lambda expand_ctx, node: [f"expanded({node})"]
        ),
    )

    pallas_lowering_cache.patch_pallas_lowering_cache()

    aval = jax_core.ShapedArray((8, 128), jnp.float32)
    scalar_aval = jax_core.ShapedArray((), jnp.int32)

    def _add_one(x):
        return x + 1.0

    def _add_two(x):
        return x + 2.0

    j1 = jax.make_jaxpr(_add_one)(jnp.zeros((8, 128), dtype=jnp.float32)).jaxpr
    j2 = jax.make_jaxpr(_add_one)(jnp.zeros((8, 128), dtype=jnp.float32)).jaxpr
    j_diff = jax.make_jaxpr(_add_two)(jnp.zeros((8, 128), dtype=jnp.float32)).jaxpr
    gm = _FakeGridMapping()

    # 1. `pallas_call_tpu_lowering_rule` miss -> hit -> diff miss -> debug &
    #    uncacheable bypasses.
    out1 = pcr.pallas_call_tpu_lowering_rule(
        _make_fake_ctx((aval,), (aval,), "layer0"),
        "in0",
        jaxpr=j1,
        grid_mapping=gm,
        mesh=None,
        input_output_aliases=(),
        debug=False,
        interpret=False,
        compiler_params=tpu_core.CompilerParams(),
        cost_estimate=None,
        out_avals=(aval,),
        metadata={"layer": "0"},
        name="dense_l0",
    )
    out2 = pcr.pallas_call_tpu_lowering_rule(
        _make_fake_ctx((aval,), (aval,), "layer1"),
        "in1",
        jaxpr=j2,
        grid_mapping=gm,
        mesh=None,
        input_output_aliases=(),
        debug=False,
        interpret=False,
        compiler_params=tpu_core.CompilerParams(),
        cost_estimate=None,
        out_avals=(aval,),
        metadata={"layer": "1"},
        name="dense_l1",
    )
    out3 = pcr.pallas_call_tpu_lowering_rule(
        _make_fake_ctx((aval,), (aval,), "layer2"),
        "in2",
        jaxpr=j_diff,
        grid_mapping=gm,
        mesh=None,
        input_output_aliases=(),
        debug=False,
        interpret=False,
        compiler_params=tpu_core.CompilerParams(),
        cost_estimate=None,
        out_avals=(aval,),
        metadata={"layer": "2"},
        name="dense_l2",
    )
    pcr.pallas_call_tpu_lowering_rule(
        _make_fake_ctx((aval,), (aval,), "layer3"),
        "in3",
        jaxpr=j1,
        grid_mapping=gm,
        mesh=None,
        input_output_aliases=(),
        debug=True,
        interpret=False,
        compiler_params=tpu_core.CompilerParams(),
        cost_estimate=None,
        out_avals=(aval,),
        metadata={"layer": "3"},
        name="dense_dbg",
    )
    # Opaque grid_mapping must fail closed and increment mosaic_uncacheable.
    pcr.pallas_call_tpu_lowering_rule(
        _make_fake_ctx((aval,), (aval,), "layer4"),
        "in4",
        jaxpr=j1,
        grid_mapping=_OpaqueObject(9),
        mesh=None,
        input_output_aliases=(),
        debug=False,
        interpret=False,
        compiler_params=tpu_core.CompilerParams(),
        cost_estimate=None,
        out_avals=(aval,),
        metadata={"layer": "4"},
        name="dense_uncacheable",
    )

    assert len(orig_pallas_calls) == 4
    assert out1 == ["out:dense_l0:asm:pallas_mod_1"]
    assert out2 == ["out:dense_l1:asm:pallas_mod_1"]
    assert out3 == ["out:dense_l2:asm:pallas_mod_2"]
    assert custom_calls[1]["metadata"] == {"layer": "1"}
    assert custom_calls[1]["collective_id_tag"] == "barrier_tag_a"
    assert lowered_configs[1]["ctx"].module_context.context == "mlir_ctx_layer1"

    # 2. `mpmd_map_tpu_lowering_rule`: scalar expansion + multi-mesh core_type.
    @dataclasses.dataclass(frozen=True)
    class _FakeMesh:
        core_type: Any

    def _mpmd_scalar_fn(s, x):
        return x + s.astype(jnp.float32)

    jm1 = jax.make_jaxpr(_mpmd_scalar_fn)(
        jnp.int32(1), jnp.zeros((8, 128), dtype=jnp.float32)
    ).jaxpr
    jm2 = jax.make_jaxpr(_mpmd_scalar_fn)(
        jnp.int32(1), jnp.zeros((8, 128), dtype=jnp.float32)
    ).jaxpr
    single_mesh = (_FakeMesh(tpu_core.CoreType.SC_VECTOR_SUBCORE),)
    mixed_meshes = (
        _FakeMesh(tpu_core.CoreType.TC),
        _FakeMesh(tpu_core.CoreType.SC_VECTOR_SUBCORE),
    )

    m_out1 = pcr.mpmd_map_tpu_lowering_rule(
        _make_fake_ctx((scalar_aval, aval), (aval,), "mpmd0"),
        "s0",
        "x0",
        meshes=single_mesh,
        jaxprs=(jm1,),
        out_avals=(aval,),
        input_output_aliases={1: 0},
        compiler_params=tpu_core.CompilerParams(),
        interpret=False,
        debug=False,
        cost_estimate=None,
        metadata={"tile": "0"},
        name=None,
        external_meshes=(),
        num_scratch=0,
    )
    m_out2 = pcr.mpmd_map_tpu_lowering_rule(
        _make_fake_ctx((scalar_aval, aval), (aval,), "mpmd1"),
        "s1",
        "x1",
        meshes=single_mesh,
        jaxprs=(jm2,),
        out_avals=(aval,),
        input_output_aliases={1: 0},
        compiler_params=tpu_core.CompilerParams(),
        interpret=False,
        debug=False,
        cost_estimate=None,
        metadata={"tile": "1"},
        name="block_topk_t1",
        external_meshes=(),
        num_scratch=0,
    )
    pcr.mpmd_map_tpu_lowering_rule(
        _make_fake_ctx((scalar_aval, aval), (aval,), "mpmd_mix0"),
        "s2",
        "x2",
        meshes=mixed_meshes,
        jaxprs=(jm1, jm1),
        out_avals=(aval,),
        input_output_aliases={},
        compiler_params=tpu_core.CompilerParams(),
        interpret=False,
        debug=False,
        cost_estimate=None,
        metadata=None,
        name=None,
        external_meshes=(),
        num_scratch=0,
    )
    pcr.mpmd_map_tpu_lowering_rule(
        _make_fake_ctx((scalar_aval, aval), (aval,), "mpmd_mix1"),
        "s3",
        "x3",
        meshes=mixed_meshes,
        jaxprs=(jm2, jm2),
        out_avals=(aval,),
        input_output_aliases={},
        compiler_params=tpu_core.CompilerParams(),
        interpret=False,
        debug=False,
        cost_estimate=None,
        metadata=None,
        name=None,
        external_meshes=(),
        num_scratch=0,
    )

    assert len(orig_mpmd_calls) == 2
    assert m_out1 == ["out:_mpmd_scalar_fn:asm:mpmd_mod_1"]
    assert m_out2 == ["out:block_topk_t1:asm:mpmd_mod_1"]
    hit_call = custom_calls[-3]
    assert hit_call["name"] == "block_topk_t1"
    assert hit_call["metadata"] == {"tile": "1"}
    assert hit_call["kernel_type"] == tpu_core.CoreType.SC_VECTOR_SUBCORE
    assert hit_call["aliases"] == ((1, 0),)
    assert hit_call["in_nodes"] == ("expanded(s1)", "x1")
    assert hit_call["avals_in"][0].shape == (1,)
    assert hit_call["collective_id_tag"] == "mpmd_tag_b"
    mixed_hit_call = custom_calls[-1]
    assert mixed_hit_call["kernel_type"] is None
    assert mixed_hit_call["name"] == "_mpmd_scalar_fn__mpmd_scalar_fn"

    stats = pallas_lowering_cache.get_pallas_lowering_cache_stats()
    assert stats["mosaic_misses"] == 4
    assert stats["mosaic_hits"] == 3
    assert stats["mosaic_uncacheable"] == 1


def test_multithreaded_concurrency_lru_eviction_and_large_jaxpr_determinism():
    """Thread-safety under concurrent hashing/LRU updates, bounded LRU eviction,
    and deterministic digest memoization on a large multi-hundred-eqn Jaxpr."""
    # 1. Bounded LRU eviction semantics.
    small_cache: collections.OrderedDict[bytes, int] = collections.OrderedDict()
    for i in range(6):
        pallas_lowering_cache._lru_put(small_cache, f"k{i}".encode(), i, max_entries=3)
    assert list(small_cache.keys()) == [b"k3", b"k4", b"k5"]
    assert pallas_lowering_cache._lru_get(small_cache, b"k3") == 3
    pallas_lowering_cache._lru_put(small_cache, b"k6", 6, max_entries=3)
    assert list(small_cache.keys()) == [b"k5", b"k3", b"k6"]

    # 2. Large 600-equation Jaxpr digest determinism & _JAXPR_DIGEST_CACHE reuse.
    def _make_large_body():
        def large_body(v):
            y = v
            for i in range(100):
                y = y * 1.001 + jnp.float32(i)
                y = jnp.maximum(y, 0.0)
                y = y - jnp.mean(y)
            return y

        return large_body

    big_j1 = jax.make_jaxpr(_make_large_body())(
        jnp.zeros((16, 128), dtype=jnp.float32)
    ).jaxpr
    big_j2 = jax.make_jaxpr(_make_large_body())(
        jnp.zeros((16, 128), dtype=jnp.float32)
    ).jaxpr
    assert len(big_j1.eqns) >= 500
    assert big_j1 is not big_j2

    h1 = pallas_lowering_cache._CanonicalHasher()
    h1.feed_jaxpr(big_j1)
    d1 = h1.digest()
    assert (id(big_j1), True, False) in pallas_lowering_cache._JAXPR_DIGEST_CACHE

    h2 = pallas_lowering_cache._CanonicalHasher()
    h2.feed_jaxpr(big_j2)
    d2 = h2.digest()
    assert d1 == d2

    # 3. Multi-threaded parallel Tier-2 key computation and LRU put/get stress.
    aval = jax_core.ShapedArray((16, 128), jnp.float32)
    ctx = _make_fake_ctx((aval,), (aval,))
    gm = _FakeGridMapping()
    barrier = threading.Barrier(8)

    def _worker(tid: int) -> bytes:
        barrier.wait(timeout=10)
        jp = big_j1 if tid % 2 == 0 else big_j2
        key = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx,
            jaxprs=(jp,),
            grid_mapping=gm,
            mosaic_params=tpu_core.CompilerParams(),
            jax_mesh=None,
            ir_version=18,
        )
        assert key is not None
        pallas_lowering_cache._lru_put(
            pallas_lowering_cache._MOSAIC_CACHE,
            key,
            pallas_lowering_cache._CachedMosaicAsm(
                lowered_module_asm=b"asm",
                lowered_module_asm_version=18,
                has_communication=False,
                has_custom_barrier=False,
                debug_locations=None,
                device_type=None,
                active_core_count=1,
            ),
            max_entries=16,
        )
        assert (
            pallas_lowering_cache._lru_get(pallas_lowering_cache._MOSAIC_CACHE, key)
            is not None
        )
        return key

    with ThreadPoolExecutor(max_workers=8) as pool:
        keys = list(pool.map(_worker, range(8)))
    assert len(set(keys)) == 1


def test_real_dense_logits_v2_tier2_key_determinism():
    """Two independent traces of `dense_logits_v2.fp8_paged_mqa_logits` under an
    abstract TPU mesh must produce identical non-None Tier-2 lowering keys."""
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8 import dense_logits_v2
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
        PackedFP8Layout,
    )

    mesh = AbstractMesh(
        (),
        (),
        abstract_device=AbstractDevice(
            device_kind="TPU v6 lite", num_cores=1, platform="tpu"
        ),
    )
    with use_abstract_mesh(mesh):
        num_tokens, num_heads, head_dim = 128, 32, 128
        max_model_len, page_size, num_pages, max_num_seqs = 4096, 128, 256, 16
        pages_per_seq = max_model_len // page_size
        q = jax.ShapeDtypeStruct((num_tokens, num_heads, head_dim), jnp.float8_e4m3fn)
        kv_cache = jax.ShapeDtypeStruct((num_pages, 33, 4, page_size), jnp.uint8)
        weights = jax.ShapeDtypeStruct((num_tokens, num_heads), jnp.float32)
        context_lens = jax.ShapeDtypeStruct((max_num_seqs,), jnp.int32)
        block_table = jax.ShapeDtypeStruct((max_num_seqs, pages_per_seq), jnp.int32)
        query_start_loc = jax.ShapeDtypeStruct((max_num_seqs + 1,), jnp.int32)
        q_scale = jax.ShapeDtypeStruct((num_tokens, num_heads), jnp.float32)
        layout = PackedFP8Layout(num_pages, page_size=page_size)
        raw_fn = dense_logits_v2.fp8_paged_mqa_logits.__wrapped__

        def _trace():
            return jax.make_jaxpr(
                lambda q_, kv_, w_, cl_, bt_, qsl_, qs_: raw_fn(
                    q_,
                    kv_,
                    w_,
                    cl_,
                    bt_,
                    query_start_loc=qsl_,
                    max_model_len=max_model_len,
                    q_scale=qs_,
                    query_size=num_tokens,
                    cache_layout=layout,
                    query_count=num_tokens,
                    reuse_keys=False,
                    block_maxima=0,
                    visible_only=True,
                    ue8m0_scale=False,
                    issue_depth=0,
                    mxu_heads=True,
                )
            )(q, kv_cache, weights, context_lens, block_table, query_start_loc, q_scale)

        e1 = _find_pallas_eqns(_trace().jaxpr)[0]
        e2 = _find_pallas_eqns(_trace().jaxpr)[0]
        assert e1.primitive.name == "pallas_call"
        assert len(e1.params["jaxpr"].eqns) >= 100

        ctx1 = _make_fake_ctx(
            tuple(v.aval for v in e1.invars), tuple(v.aval for v in e1.outvars), "d1"
        )
        ctx2 = _make_fake_ctx(
            tuple(v.aval for v in e2.invars), tuple(v.aval for v in e2.outvars), "d2"
        )
        k1 = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx1,
            jaxprs=(e1.params["jaxpr"],),
            grid_mapping=e1.params["grid_mapping"],
            mosaic_params=e1.params["compiler_params"],
            jax_mesh=None,
            ir_version=18,
            unzip_debug_locations=False,
        )
        k2 = pallas_lowering_cache._build_mosaic_lowering_key(
            "pallas_call",
            ctx2,
            jaxprs=(e2.params["jaxpr"],),
            grid_mapping=e2.params["grid_mapping"],
            mosaic_params=e2.params["compiler_params"],
            jax_mesh=None,
            ir_version=18,
            unzip_debug_locations=False,
        )
        assert k1 is not None and k2 is not None
        assert k1 == k2


def test_kernel_reload_clears_pallas_lowering_cache():
    pallas_lowering_cache._lru_put(
        pallas_lowering_cache._MOSAIC_CACHE, b"k1", "v1", max_entries=10
    )
    pallas_lowering_cache._STATS["mosaic_hits"] = 7
    assert len(pallas_lowering_cache._MOSAIC_CACHE) == 1

    kernel_reload.reload_kernels(modules=[])

    assert len(pallas_lowering_cache._MOSAIC_CACHE) == 0
    assert len(pallas_lowering_cache._JAXPR_DIGEST_CACHE) == 0
    assert pallas_lowering_cache.get_pallas_lowering_cache_stats()["mosaic_hits"] == 0
