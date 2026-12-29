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
"""In-process deduplication cache for Mosaic TPU lowering of Pallas kernels.

During cold compilation of multi-layer TPU models under `EagerLikeFxInterpreter`,
identical Pallas kernels are lowered to Mosaic TPU bytecode dozens to hundreds
of times:
  1. Per-layer `pallas.jax_op` instances (`..._layers_0_...`, `..._layers_1_...`)
     miss `JaxCallable`'s per-instance cache on every layer.
  2. Unrolled multi-tile pipelines invoke `pl.pallas_call` / `mpmd_map`
     repeatedly with identical lowered `Jaxpr` IR and static parameters (only
     outer XLA `_scheduling_group_id` metadata differs).

This module installs a fail-closed, thread-safe in-process LRU cache strictly
at the pure-IR Mosaic TPU lowering boundary (`pallas_call_tpu_lowering_rule`
and `mpmd_map_tpu_lowering_rule`):
  - Reuses the serialized, context-independent Mosaic bytecode
    (`lowered_module_asm` and flags/metadata) when the canonical `Jaxpr` IR
    (including per-equation `eqn.ctx` and unambiguous `ml_dtypes` encoding),
    grid/mesh specs, `CompilerParams`, input/output avals (including
    `ShapedArray.layout`), enclosing `AxisEnv`, IR version, and ambient
    JAX/Pallas/TPU configuration match identically.
  - Always executes `_lowered_to_custom_call_config` and
    `_tpu_custom_call_lowering` fresh on the active `ctx`, preserving
    per-module `collective_id` allocation, caller `kernel_name`, `metadata`,
    `input_output_aliases`, and outer XLA scheduling metadata.

The cache is strictly fail-closed: any unserializable object, live `jax.Array`,
top-level `Tracer`, `debug=True`, or `TPU_PALLAS_LOWERING_CACHE=0` bypasses
caching and delegates directly to upstream JAX. On startup, private JAX API
signatures are verified and incompatible JAX versions gracefully fall back to
native JAX without installing partial hooks.

TODO(jax-ml/jax): Remove this patch once upstream JAX and TorchTPU deduplicate
Mosaic TPU lowering across calls.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import hashlib
import inspect
import struct
import threading
import types
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_MARKER = "_tpu_pallas_lowering_cache_patch"
_MAX_MOSAIC_CACHE_ENTRIES = 1024
_MAX_JAXPR_DIGEST_ENTRIES = 1024
_MAX_ARRAY_BYTES = 1 << 20  # 1 MiB cap for inline literal/numpy hashing.

# Static library type prefixes safe to appear inside traced IR params (e.g.
# scalar dtype classes such as `ml_dtypes.bfloat16` or `numpy.int64`).
_TRUSTED_IR_TYPE_PREFIXES = (
    "builtins",
    "collections",
    "dataclasses",
    "enum",
    "jax",
    "jaxlib",
    "ml_dtypes",
    "numpy",
)

_AMBIENT_CONFIG_NAMES = (
    "enable_x64",
    "default_matmul_precision",
    "jax_pallas_poison_buffers",
    "jax_pallas_enable_debug_checks",
    "use_emit_pipeline_primitive",
    "numpy_dtype_promotion",
    "numpy_rank_promotion",
    "default_prng_impl",
    "threefry_partitionable",
    "debug_nans",
    "debug_infs",
    "jax_mosaic_allow_hlo",
    "enable_checks",
)

_EXPECTED_LOWER_CFG_PARAMS = frozenset(
    {
        "module",
        "vmem_limit_bytes",
        "cost_estimate",
        "flags",
        "allow_input_fusion",
        "internal_scratch_in_bytes",
        "collective_id",
        "collective_id_tag",
        "serialization_format",
        "output_memory_spaces",
        "ir_version",
        "disable_bounds_checks",
        "disable_semaphore_checks",
        "input_memory_spaces",
        "skip_device_barrier",
        "allow_collective_id_without_custom_barrier",
        "shape_invariant_numerics",
        "needs_layout_passes",
        "tiling",
        "opt_level",
        "ctx",
    }
)

_EXPECTED_PALLAS_RULE_PARAMS = frozenset(
    {
        "ctx",
        "in_nodes",
        "jaxpr",
        "grid_mapping",
        "mesh",
        "input_output_aliases",
        "debug",
        "interpret",
        "compiler_params",
        "cost_estimate",
        "out_avals",
        "metadata",
        "name",
    }
)

_EXPECTED_MPMD_RULE_PARAMS = frozenset(
    {
        "ctx",
        "in_nodes",
        "meshes",
        "jaxprs",
        "out_avals",
        "input_output_aliases",
        "compiler_params",
        "interpret",
        "debug",
        "cost_estimate",
        "metadata",
        "name",
        "external_meshes",
        "num_scratch",
    }
)

_PACK_I = struct.Struct("!I").pack
_PACK_INT64 = struct.Struct("!cq").pack
_PACK_DOUBLE = struct.Struct("!cd").pack
_PACK_COMPLEX = struct.Struct("!cdd").pack
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


class _UncacheableError(Exception):
    """Raised when a cache key component cannot be canonically serialized."""


@dataclasses.dataclass(frozen=True, slots=True)
class _CachedMosaicAsm:
    """Pure, context-independent output of Mosaic MLIR lowering + serde."""

    lowered_module_asm: bytes
    lowered_module_asm_version: int | None
    has_communication: bool
    has_custom_barrier: bool
    debug_locations: bytes | None
    device_type: str | None
    active_core_count: int | None
    collective_id_tag: Any = None


class _CachedModuleSentinel:
    """Carrier passed through `_lower_to_custom_call` on a Mosaic cache hit."""

    __slots__ = ("cached",)

    def __init__(self, cached: _CachedMosaicAsm) -> None:
        self.cached = cached


_CACHE_LOCK = threading.RLock()
_DTYPE_BYTES_CACHE: dict[tuple[type[Any], str], bytes] = {}
_MOSAIC_CACHE: collections.OrderedDict[bytes, _CachedMosaicAsm] = (
    collections.OrderedDict()
)
_JAXPR_DIGEST_CACHE: collections.OrderedDict[
    tuple[int, bool, bool], tuple[Any, bytes]
] = collections.OrderedDict()
_STATS: dict[str, int] = {
    "mosaic_hits": 0,
    "mosaic_misses": 0,
    "mosaic_uncacheable": 0,
}
_CAPTURE = threading.local()


@dataclasses.dataclass(frozen=True, slots=True)
class _JaxRefs:
    """Lazily resolved JAX types cached once to keep hot-loop hashing import-free."""

    jax_array: type[Any]
    tracer: type[Any]
    dynamic_jaxpr_tracer: type[Any]
    literal: type[Any]
    jaxpr: type[Any]
    closed_jaxpr: type[Any] | None
    shaped_array: type[Any]
    abstract_token: type[Any]
    extended_dtype: type[Any]
    flat_tree: type[Any]
    typed_int: type[Any]
    typed_float: type[Any]
    typed_complex: type[Any]
    typed_ndarray: type[Any]
    typed_literals: tuple[type[Any], ...]
    unspecified_value: type[Any]
    abstract_ref: type[Any]
    pytree_def: type[Any]
    frozen_dict: type[Any]
    squeezed: type[Any]
    dynamic_grid_dim: Any
    partition_spec: type[Any]
    mesh: type[Any]
    abstract_mesh: type[Any]
    named_sharding: type[Any]
    shape_dtype_struct: type[Any]
    auto_layout: type[Any]
    layout: type[Any]
    sanitize_name: Any


_JAX_REFS: _JaxRefs | None = None


def _get_jax_refs() -> _JaxRefs:
    global _JAX_REFS
    if _JAX_REFS is not None:
        return _JAX_REFS
    with _CACHE_LOCK:
        if _JAX_REFS is not None:
            return _JAX_REFS
        import jax
        from jax._src import core as jax_core
        from jax._src import dtypes as jax_dtypes
        from jax._src import flattree as ft
        from jax._src import layout as jax_layout
        from jax._src import literals as jax_literals
        from jax._src import sharding_impls, state, tree_util
        from jax._src.frozen_dict import FrozenDict
        from jax._src.interpreters import mlir, partial_eval
        from jax._src.pallas import core as pallas_core

        _JAX_REFS = _JaxRefs(
            jax_array=jax.Array,
            tracer=jax_core.Tracer,
            dynamic_jaxpr_tracer=partial_eval.DynamicJaxprTracer,
            literal=jax_core.Literal,
            jaxpr=jax_core.Jaxpr,
            closed_jaxpr=getattr(jax_core, "ClosedJaxpr", None),
            shaped_array=jax_core.ShapedArray,
            abstract_token=jax_core.AbstractToken,
            extended_dtype=jax_dtypes.ExtendedDType,
            flat_tree=ft.FlatTree,
            typed_int=jax_literals.TypedInt,
            typed_float=jax_literals.TypedFloat,
            typed_complex=jax_literals.TypedComplex,
            typed_ndarray=jax_literals.TypedNdArray,
            typed_literals=(
                jax_literals.TypedInt,
                jax_literals.TypedFloat,
                jax_literals.TypedComplex,
                jax_literals.TypedNdArray,
            ),
            unspecified_value=sharding_impls.UnspecifiedValue,
            abstract_ref=state.AbstractRef,
            pytree_def=tree_util.PyTreeDef,
            frozen_dict=FrozenDict,
            squeezed=pallas_core.Squeezed,
            dynamic_grid_dim=pallas_core.dynamic_grid_dim,
            partition_spec=jax.sharding.PartitionSpec,
            mesh=jax.sharding.Mesh,
            abstract_mesh=jax.sharding.AbstractMesh,
            named_sharding=jax.sharding.NamedSharding,
            shape_dtype_struct=jax.ShapeDtypeStruct,
            auto_layout=jax_layout.AutoLayoutSingleton,
            layout=jax_layout.Layout,
            sanitize_name=mlir.sanitize_name,
        )
        return _JAX_REFS


def clear_pallas_lowering_cache() -> None:
    """Clear all cached Mosaic bytecodes and Jaxpr digests (e.g. hot-reload/tests)."""
    with _CACHE_LOCK:
        _MOSAIC_CACHE.clear()
        _JAXPR_DIGEST_CACHE.clear()
        for key in _STATS:
            _STATS[key] = 0


def get_pallas_lowering_cache_stats() -> dict[str, int]:
    """Return a snapshot of Mosaic lowering cache counters."""
    with _CACHE_LOCK:
        return dict(_STATS)


def _lru_get(cache: collections.OrderedDict[bytes, Any], key: bytes) -> Any | None:
    with _CACHE_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_put(
    cache: collections.OrderedDict[bytes, Any],
    key: bytes,
    val: Any,
    max_entries: int,
) -> None:
    with _CACHE_LOCK:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)


def _matches_module_prefix(mod_name: str | None, prefixes: tuple[str, ...]) -> bool:
    if not mod_name:
        return False
    return any(mod_name == p or mod_name.startswith(f"{p}.") for p in prefixes)


def _all_slots(cls: type[Any]) -> tuple[str, ...]:
    slots: set[str] = set()
    for base in cls.__mro__:
        s = getattr(base, "__slots__", ())
        if isinstance(s, str):
            slots.add(s)
        else:
            slots.update(s)
    slots.discard("__dict__")
    slots.discard("__weakref__")
    return tuple(sorted(slots))


def _encoded_dtype_bytes(dtype: np.dtype[Any]) -> bytes:
    """Return canonical length-prefixed wire bytes for `dtype` (memoized)."""
    cache_key = (dtype.type, dtype.str)
    cached = _DTYPE_BYTES_CACHE.get(cache_key)
    if cached is not None:
        return cached
    # Include `name`, `str`, and `type`: 18 1-byte `ml_dtypes` (including
    # float8_e4m3fn, float8_e8m0fnu, float4_e2m1fn, int4, uint4) all share
    # `dtype.str == '<V1'`.
    name_b = dtype.name.encode("utf-8")
    str_b = dtype.str.encode("ascii")
    cls = dtype.type
    mod_b = cls.__module__.encode("utf-8")
    qual_b = cls.__qualname__.encode("utf-8")
    encoded = b"".join(
        (
            b"DT(",
            _PACK_I(len(name_b)),
            name_b,
            _PACK_I(len(str_b)),
            str_b,
            b"TT(",
            _PACK_I(len(mod_b)),
            mod_b,
            _PACK_I(len(qual_b)),
            qual_b,
            _PACK_INT64(b"i", id(cls)),
            b"))",
        )
    )
    with _CACHE_LOCK:
        _DTYPE_BYTES_CACHE[cache_key] = encoded
    return encoded


class _CanonicalHasher:
    """Fail-closed canonical serializer feeding a 256-bit BLAKE2b digest."""

    def __init__(self, refs: _JaxRefs | None = None) -> None:
        self._h = hashlib.blake2b(digest_size=32)
        self._active_ids: set[int] = set()
        self._refs = refs if refs is not None else _get_jax_refs()

    def digest(self) -> bytes:
        return self._h.digest()

    def _raw(self, data: bytes) -> None:
        self._h.update(_PACK_I(len(data)))
        self._h.update(data)

    def _tag(self, tag: bytes) -> None:
        self._h.update(tag)

    def _feed_type_tag(self, cls: type[Any]) -> None:
        """Hash a class identity tag for an already-serialized IR instance."""
        self._tag(b"TT(")
        self._raw(cls.__module__.encode("utf-8"))
        self._raw(cls.__qualname__.encode("utf-8"))
        self._h.update(_PACK_INT64(b"i", id(cls)))
        self._tag(b")")

    def _sub_digest(self, obj: Any) -> bytes:
        sub = _CanonicalHasher(self._refs)
        sub._active_ids = set(self._active_ids)
        sub.feed(obj)
        return sub.digest()

    def feed_jaxpr(
        self,
        jaxpr: Any,
        *,
        include_func_name: bool = True,
        allow_tracer_consts: bool = False,
    ) -> None:
        """Canonically hash a JAX `Jaxpr` independent of global Var IDs."""
        cache_key = (id(jaxpr), include_func_name, allow_tracer_consts)
        with _CACHE_LOCK:
            entry = _JAXPR_DIGEST_CACHE.get(cache_key)
            if entry is not None and entry[0] is jaxpr:
                _JAXPR_DIGEST_CACHE.move_to_end(cache_key)
                self._tag(b"JD")
                self._raw(entry[1])
                return

        sub = _CanonicalHasher(self._refs)
        sub._active_ids = set(self._active_ids)
        sub._feed_jaxpr_uncached(
            jaxpr,
            include_func_name=include_func_name,
            allow_tracer_consts=allow_tracer_consts,
        )
        digest = sub.digest()

        with _CACHE_LOCK:
            _JAXPR_DIGEST_CACHE[cache_key] = (jaxpr, digest)
            _JAXPR_DIGEST_CACHE.move_to_end(cache_key)
            while len(_JAXPR_DIGEST_CACHE) > _MAX_JAXPR_DIGEST_ENTRIES:
                _JAXPR_DIGEST_CACHE.popitem(last=False)

        self._tag(b"JD")
        self._raw(digest)

    def _feed_eqn_param_value(self, val: Any, outer_num_invars: int) -> None:
        refs = self._refs
        if isinstance(val, refs.jaxpr):
            allow_tracers = len(val.constvars) <= outer_num_invars
            self.feed_jaxpr(val, allow_tracer_consts=allow_tracers)
            return
        if refs.closed_jaxpr is not None and isinstance(val, refs.closed_jaxpr):
            allow_tracers = len(val.jaxpr.constvars) <= outer_num_invars
            self._tag(b"CJ(")
            self.feed_jaxpr(val.jaxpr, allow_tracer_consts=allow_tracers)
            self.feed(len(val.consts))
            for c in val.consts:
                self._feed_literal_val(c)
            self._tag(b")")
            return
        if type(val) is tuple and any(isinstance(x, refs.jaxpr) for x in val):
            self._tag(b"TU(")
            self.feed(len(val))
            for item in val:
                self._feed_eqn_param_value(item, outer_num_invars)
            self._tag(b")")
            return
        self.feed(val)

    def _feed_eqn_ctx(self, eqn_ctx: Any) -> None:
        self._tag(b"CX(")
        self.feed(eqn_ctx.compute_type)
        self.feed(eqn_ctx.threefry_partitionable)
        self.feed(eqn_ctx.cur_abstract_mesh)
        self.feed(eqn_ctx.cur_layout_mode)
        self.feed(eqn_ctx.remove_size_one_mesh_axis)
        self.feed(eqn_ctx.no_collectives)
        self.feed(eqn_ctx.xla_metadata)
        self._tag(b")")

    def _feed_jaxpr_uncached(
        self,
        jaxpr: Any,
        *,
        include_func_name: bool = True,
        allow_tracer_consts: bool = False,
    ) -> None:
        refs = self._refs
        literal_cls = refs.literal
        shaped_array_cls = refs.shaped_array
        feed = self.feed
        h_update = self._h.update

        h_update(b"JX{")
        if include_func_name:
            dbg = getattr(jaxpr, "debug_info", None)
            fname = refs.sanitize_name(dbg.func_name) if dbg is not None else ""
            feed(fname)
            feed(getattr(dbg, "func_src_info", None))

        var_ids: dict[int, int] = {}
        aval_ids: dict[Any, int] = {}
        ctx_ids: dict[int, int] = {}
        ctx_refs: list[Any] = []

        def _feed_var_aval(aval: Any) -> None:
            if type(aval) is shaped_array_cls:
                try:
                    akey = (
                        aval.shape,
                        aval.dtype.type,
                        aval.dtype.str,
                        aval.weak_type,
                        aval.memory_space,
                        aval.sharding,
                        aval.layout,
                        aval.manual_axis_type,
                    )
                    aid = aval_ids.get(akey)
                except TypeError:
                    feed(aval)
                    return
                if aid is None:
                    aid = len(aval_ids)
                    aval_ids[akey] = aid
                    h_update(b"AD")
                    h_update(_PACK_INT64(b"i", aid))
                    feed(aval)
                else:
                    h_update(b"AR")
                    h_update(_PACK_INT64(b"i", aid))
                return
            feed(aval)

        def _bind_var(v: Any) -> None:
            vid = len(var_ids)
            var_ids[id(v)] = vid
            h_update(b"VB")
            h_update(_PACK_INT64(b"i", vid))
            _feed_var_aval(v.aval)

        def _ref_atom(atom: Any) -> None:
            if isinstance(atom, literal_cls):
                h_update(b"LT")
                _feed_var_aval(atom.aval)
                self._feed_literal_val(atom.val)
            else:
                vid = var_ids.get(id(atom))
                if vid is None:
                    raise _UncacheableError(f"Unbound jaxpr var: {atom!r}")
                h_update(b"VR")
                h_update(_PACK_INT64(b"i", vid))

        h_update(b"CV[")
        for v in jaxpr.constvars:
            _bind_var(v)
        h_update(b"]IV[")
        for v in jaxpr.invars:
            _bind_var(v)
        h_update(b"]EQ[")
        for eqn in jaxpr.eqns:
            h_update(b"E(")
            pname = eqn.primitive.name.encode("utf-8")
            h_update(_PACK_I(len(pname)))
            h_update(pname)
            h_update(_PACK_INT64(b"i", id(eqn.primitive)))
            h_update(b"I[")
            eqn_invars = eqn.invars
            for atom in eqn_invars:
                _ref_atom(atom)
            h_update(b"]O[")
            for v in eqn.outvars:
                _bind_var(v)
            h_update(b"]P{")
            params = eqn.params
            if params:
                outer_n = len(eqn_invars)
                for k in sorted(params):
                    kb = k.encode("utf-8")
                    h_update(_PACK_I(len(kb)))
                    h_update(kb)
                    self._feed_eqn_param_value(params[k], outer_n)
            h_update(b"}C[")
            eqn_ctx = eqn.ctx
            cid = ctx_ids.get(id(eqn_ctx))
            if cid is None:
                cid = len(ctx_ids)
                ctx_ids[id(eqn_ctx)] = cid
                ctx_refs.append(eqn_ctx)
                h_update(b"CD")
                h_update(_PACK_INT64(b"i", cid))
                self._feed_eqn_ctx(eqn_ctx)
            else:
                h_update(b"CR")
                h_update(_PACK_INT64(b"i", cid))
            h_update(b"]F[")
            self._feed_effects(eqn.effects, var_ids)
            h_update(b"])")
        h_update(b"]OV[")
        for atom in jaxpr.outvars:
            _ref_atom(atom)
        h_update(b"]CS[")
        consts = getattr(jaxpr, "consts", ())
        h_update(_PACK_INT64(b"i", len(consts)))
        dyn_tracer_cls = refs.dynamic_jaxpr_tracer
        for c in consts:
            if allow_tracer_consts and isinstance(c, dyn_tracer_cls):
                # Nested Jaxprs (e.g. `run_scoped`) retain tracing-time
                # `DynamicJaxprTracer` placeholders in `.consts` while passing
                # live values through the enclosing equation's `invars`
                # (already hashed above).
                h_update(b"CT")
                _feed_var_aval(c.aval)
            else:
                self._feed_literal_val(c)
        h_update(b"]EF[")
        self._feed_effects(jaxpr.effects, var_ids)
        h_update(b"]}")

    def _feed_single_effect(self, eff: Any, var_ids: dict[int, int]) -> None:
        self._tag(b"EF")
        eff_type = type(eff)
        self._feed_type_tag(eff_type)
        has_mapped_input = False
        eff_input = getattr(eff, "input", None)
        if eff_input is not None and id(eff_input) in var_ids:
            self._tag(b"EV")
            self._h.update(_PACK_INT64(b"i", var_ids[id(eff_input)]))
            has_mapped_input = True
        if hasattr(eff, "__dict__"):
            for k in sorted(eff.__dict__):
                if has_mapped_input and k == "input":
                    continue
                self._raw(k.encode("utf-8"))
                v = eff.__dict__[k]
                vid = var_ids.get(id(v))
                if vid is not None:
                    self._tag(b"EV")
                    self._h.update(_PACK_INT64(b"i", vid))
                else:
                    self.feed(v)
        elif hasattr(eff, "__slots__"):
            for k in _all_slots(eff_type):
                if has_mapped_input and k == "input":
                    continue
                if hasattr(eff, k):
                    self._raw(k.encode("utf-8"))
                    v = getattr(eff, k)
                    vid = var_ids.get(id(v))
                    if vid is not None:
                        self._tag(b"EV")
                        self._h.update(_PACK_INT64(b"i", vid))
                    else:
                        self.feed(v)
        elif not has_mapped_input:
            self.feed(repr(eff))

    def _feed_effects(self, effs: Any, var_ids: dict[int, int]) -> None:
        if not effs:
            return
        if len(effs) == 1:
            self._tag(b"E1")
            self._feed_single_effect(next(iter(effs)), var_ids)
            return
        digests: list[bytes] = []
        for eff in effs:
            sub = _CanonicalHasher(self._refs)
            sub._active_ids = set(self._active_ids)
            sub._feed_single_effect(eff, var_ids)
            digests.append(sub.digest())
        for d in sorted(digests):
            self._raw(d)

    def _feed_literal_val(self, val: Any) -> None:
        refs = self._refs
        if isinstance(val, refs.typed_literals):
            self.feed(val)
            return
        if isinstance(val, (int, bool, float, complex, np.generic)):
            self.feed(val)
            return
        if isinstance(val, np.ndarray):
            self.feed(val)
            return
        if isinstance(val, refs.jax_array):
            # Only hash small concrete host-materializable literal arrays.
            if val.nbytes > _MAX_ARRAY_BYTES:
                raise _UncacheableError("Literal jax.Array too large")
            try:
                arr = np.asarray(val)
            except Exception as exc:
                raise _UncacheableError(f"Non-concrete jax.Array: {exc}") from exc
            self.feed(arr)
            return
        raise _UncacheableError(f"Unsupported literal type: {type(val).__name__}")

    def _feed_mapping(self, obj: Any) -> None:
        self._tag(b"DI(")
        n = len(obj)
        self._h.update(_PACK_INT64(b"i", n))
        if n == 0:
            self._tag(b")")
            return
        if all(type(k) is str for k in obj):
            self._tag(b"S")
            for k in sorted(obj):
                self._raw(k.encode("utf-8"))
                self.feed(obj[k])
        else:
            self._tag(b"G")
            pairs = sorted(
                (self._sub_digest(k), self._sub_digest(v)) for k, v in obj.items()
            )
            for kd, vd in pairs:
                self._raw(kd)
                self._raw(vd)
        self._tag(b")")

    def feed(self, obj: Any) -> None:  # noqa: C901
        if obj is None:
            self._tag(b"N;")
            return
        obj_type = type(obj)
        if obj_type is int:
            if _INT64_MIN <= obj <= _INT64_MAX:
                self._h.update(_PACK_INT64(b"i", obj))
            else:
                self._tag(b"I")
                self._raw(str(obj).encode("ascii"))
            return
        if obj_type is str:
            self._tag(b"S")
            self._raw(obj.encode("utf-8"))
            return
        if obj_type is bool:
            self._tag(b"B1;" if obj else b"B0;")
            return
        if obj_type is float:
            self._h.update(_PACK_DOUBLE(b"F", obj))
            return
        if obj_type is tuple:
            self._tag(b"TU(")
            self._h.update(_PACK_INT64(b"i", len(obj)))
            for item in obj:
                self.feed(item)
            self._tag(b")")
            return
        if obj_type is complex:
            self._h.update(_PACK_COMPLEX(b"C", obj.real, obj.imag))
            return
        if obj_type in (bytes, bytearray):
            self._tag(b"Y")
            self._raw(bytes(obj))
            return
        if obj is Ellipsis:
            self._tag(b"EL;")
            return
        if obj_type is slice:
            self._tag(b"SL(")
            self.feed(obj.start)
            self.feed(obj.stop)
            self.feed(obj.step)
            self._tag(b")")
            return
        if obj_type is range:
            self._tag(b"RG(")
            self.feed(obj.start)
            self.feed(obj.stop)
            self.feed(obj.step)
            self._tag(b")")
            return
        refs = self._refs
        if isinstance(obj, refs.shaped_array):
            self._tag(b"SA(")
            self._h.update(_PACK_INT64(b"i", len(obj.shape)))
            for d in obj.shape:
                if type(d) is int:
                    self._h.update(_PACK_INT64(b"i", d))
                else:
                    self._tag(b"DM")
                    self._raw(str(d).encode("utf-8"))
            self.feed(obj.dtype)
            self._tag(b"W1" if obj.weak_type else b"W0")
            self.feed(obj.memory_space)
            self.feed(obj.sharding)
            self.feed(obj.layout)
            mat = obj.manual_axis_type
            self.feed(repr(mat) if mat is not None else None)
            self._tag(b")")
            return
        if isinstance(obj, refs.auto_layout):
            self._tag(b"AL;")
            return
        if isinstance(obj, refs.layout):
            self._tag(b"LY(")
            self.feed(obj.major_to_minor)
            self.feed(obj.tiling)
            self.feed(obj.sub_byte_element_size_in_bits)
            self._tag(b")")
            return
        if isinstance(obj, np.dtype):
            self._h.update(_encoded_dtype_bytes(obj))
            return
        if isinstance(obj, refs.typed_int):
            self._tag(b"TI(")
            self.feed(int(obj))
            self.feed(obj.dtype)
            self._tag(b")")
            return
        if isinstance(obj, refs.typed_float):
            self._tag(b"TF(")
            self.feed(float(obj))
            self.feed(obj.dtype)
            self._tag(b")")
            return
        if isinstance(obj, refs.typed_complex):
            self._tag(b"TC(")
            self.feed(complex(obj))
            self.feed(obj.dtype)
            self._tag(b")")
            return
        if isinstance(obj, refs.typed_ndarray):
            self._tag(b"TN(")
            self.feed(np.asarray(obj))
            self.feed(obj.dtype)
            self._tag(b")")
            return
        if isinstance(obj, enum.Enum):
            self._tag(b"EN(")
            self._feed_type_tag(obj_type)
            self.feed(obj.name)
            self.feed(obj.value)
            self._tag(b")")
            return
        if isinstance(obj, type):
            if _matches_module_prefix(
                obj.__module__, _TRUSTED_IR_TYPE_PREFIXES
            ) or issubclass(obj, enum.Enum):
                self._tag(b"TY(")
                self._feed_type_tag(obj)
                self._tag(b")")
                return
            raise _UncacheableError(
                f"Non-library class reference: {obj.__module__}.{obj.__qualname__}"
            )
        if isinstance(obj, refs.extended_dtype):
            self._tag(b"ED(")
            self._feed_type_tag(obj_type)
            self.feed(getattr(obj, "name", None))
            self.feed(repr(obj))
            self._tag(b")")
            return
        if isinstance(obj, np.generic):
            self._tag(b"NG(")
            self.feed(obj.dtype)
            self._raw(obj.tobytes())
            self._tag(b")")
            return
        if isinstance(obj, np.ndarray):
            if obj.nbytes > _MAX_ARRAY_BYTES or obj.dtype == object:
                raise _UncacheableError("Unsupported ndarray for cache key")
            self._tag(b"NA(")
            self.feed(obj.shape)
            self.feed(obj.dtype)
            self._raw(np.ascontiguousarray(obj).tobytes())
            self._tag(b")")
            return
        # Reject live JAX arrays and tracers (never cache over dynamic runtime data).
        if isinstance(obj, (refs.tracer, refs.jax_array)):
            raise _UncacheableError(f"Live JAX value {obj_type.__name__}")
        if isinstance(obj, tuple) and hasattr(obj_type, "_fields"):
            self._tag(b"NT(")
            self._feed_type_tag(obj_type)
            for item in obj:
                self.feed(item)
            self._tag(b")")
            return
        if obj_type is list:
            self._tag(b"LI(")
            self._h.update(_PACK_INT64(b"i", len(obj)))
            for item in obj:
                self.feed(item)
            self._tag(b")")
            return
        if obj_type in (set, frozenset):
            self._tag(b"SE(" if obj_type is set else b"FS(")
            n = len(obj)
            self._h.update(_PACK_INT64(b"i", n))
            if n == 1:
                self._tag(b"1")
                self.feed(next(iter(obj)))
            elif n > 1:
                if all(type(x) is str for x in obj):
                    self._tag(b"S")
                    for s in sorted(obj):
                        self._raw(s.encode("utf-8"))
                else:
                    self._tag(b"G")
                    for d in sorted(self._sub_digest(x) for x in obj):
                        self._raw(d)
            self._tag(b")")
            return
        if obj_type in (dict, types.MappingProxyType, refs.frozen_dict):
            self._feed_mapping(obj)
            return
        if refs.closed_jaxpr is not None and isinstance(obj, refs.closed_jaxpr):
            self._tag(b"CJ(")
            self.feed_jaxpr(obj.jaxpr)
            self.feed(len(obj.consts))
            for c in obj.consts:
                self._feed_literal_val(c)
            self._tag(b")")
            return
        if isinstance(obj, refs.jaxpr):
            self.feed_jaxpr(obj)
            return
        if isinstance(obj, refs.partition_spec):
            self._tag(b"PS(")
            self.feed(tuple(obj))
            self._tag(b")")
            return
        if isinstance(obj, refs.mesh):
            self._tag(b"MS(")
            self.feed(obj.axis_names)
            self.feed(obj.devices.shape)
            self.feed(
                tuple(
                    None
                    if d is None
                    else (
                        int(d.id),
                        getattr(d, "device_kind", ""),
                        int(getattr(d, "process_index", 0)),
                    )
                    for d in obj.devices.flat
                )
            )
            self.feed(getattr(obj, "axis_types", ()))
            self._tag(b")")
            return
        if isinstance(obj, refs.abstract_mesh):
            self._tag(b"AM(")
            self.feed(obj.axis_sizes)
            self.feed(obj.axis_names)
            self.feed(obj.axis_types)
            abs_dev = getattr(obj, "abstract_device", None)
            self.feed(repr(abs_dev) if abs_dev is not None else None)
            self._tag(b")")
            return
        if isinstance(obj, refs.named_sharding):
            self._tag(b"NS(")
            self.feed(obj.mesh)
            self.feed(obj.spec)
            self.feed(obj.memory_kind)
            self._tag(b")")
            return
        if isinstance(obj, refs.abstract_ref):
            self._tag(b"AR(")
            self._feed_type_tag(obj_type)
            self.feed(obj.inner_aval)
            self.feed(getattr(obj, "memory_space", None))
            self.feed(getattr(obj, "kind", None))
            self._tag(b")")
            return
        if isinstance(obj, refs.shape_dtype_struct):
            self._tag(b"SDS(")
            self.feed(obj.shape)
            self.feed(obj.dtype)
            self.feed(obj.sharding)
            self.feed(obj.weak_type)
            self._tag(b")")
            return
        if isinstance(obj, refs.pytree_def):
            self._tag(b"PT(")
            self.feed(repr(obj))
            self._tag(b")")
            return
        if isinstance(obj, refs.flat_tree):
            oid = id(obj)
            if oid in self._active_ids:
                raise _UncacheableError("Cyclic FlatTree")
            self._active_ids.add(oid)
            try:
                self._tag(b"FT(")
                self._feed_type_tag(obj_type)
                self.feed(tuple(obj.vals))
                if hasattr(obj, "__dict__"):
                    for k in sorted(obj.__dict__):
                        if k != "vals":
                            self._raw(k.encode("utf-8"))
                            self.feed(obj.__dict__[k])
                else:
                    for k in _all_slots(obj_type):
                        if k != "vals" and hasattr(obj, k):
                            self._raw(k.encode("utf-8"))
                            self.feed(getattr(obj, k))
                self._tag(b")")
            finally:
                self._active_ids.discard(oid)
            return
        if isinstance(obj, refs.squeezed):
            self._tag(b"SQ;")
            return
        if obj is refs.dynamic_grid_dim:
            self._tag(b"DG;")
            return
        if isinstance(obj, refs.unspecified_value):
            self._tag(b"UN;")
            return
        if isinstance(obj, refs.abstract_token):
            self._tag(b"AT;")
            return
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            oid = id(obj)
            if oid in self._active_ids:
                raise _UncacheableError("Cyclic dataclass")
            self._active_ids.add(oid)
            try:
                self._tag(b"DC(")
                self._feed_type_tag(obj_type)
                field_names = {f.name for f in dataclasses.fields(obj)}
                for fname in sorted(field_names):
                    self._raw(fname.encode("utf-8"))
                    self.feed(getattr(obj, fname))
                if hasattr(obj, "__dict__"):
                    extras = sorted(set(obj.__dict__) - field_names)
                    self._h.update(_PACK_INT64(b"i", len(extras)))
                    for extra in extras:
                        self._raw(extra.encode("utf-8"))
                        self.feed(obj.__dict__[extra])
                else:
                    slot_extras = [
                        s
                        for s in _all_slots(obj_type)
                        if s not in field_names and hasattr(obj, s)
                    ]
                    self._h.update(_PACK_INT64(b"i", len(slot_extras)))
                    for extra in slot_extras:
                        self._raw(extra.encode("utf-8"))
                        self.feed(getattr(obj, extra))
                self._tag(b")")
            finally:
                self._active_ids.discard(oid)
            return
        raise _UncacheableError(
            f"Unsupported type: {obj_type.__module__}.{obj_type.__qualname__}"
        )


def _ambient_tpu_info_key() -> tuple[Any, ...]:
    try:
        from jax._src.pallas.mosaic import tpu_info

        info = tpu_info.get_tpu_info()
        sc = info.sparse_core
        sc_key = (
            (sc.num_cores, sc.num_subcores, sc.num_lanes, sc.vmem_capacity_bytes)
            if sc is not None
            else None
        )
        return (
            info.chip_version,
            info.generation,
            info.num_cores,
            info.num_lanes,
            info.num_sublanes,
            info.vmem_capacity_bytes,
            sc_key,
        )
    except Exception:
        return ()


def _feed_enclosing_axis_env(h: _CanonicalHasher) -> None:
    from jax._src import core as jax_core

    try:
        env = jax_core.get_axis_env()
        axis_sizes = env.axis_sizes
        spmd_axis_names = env.spmd_axis_names
        explicit_mesh_axis_names = env.explicit_mesh_axis_names
    except Exception as exc:
        raise _UncacheableError(f"Unavailable enclosing AxisEnv: {exc}") from exc
    h._tag(b"AE(")
    h.feed(axis_sizes)
    h.feed(spmd_axis_names)
    h.feed(explicit_mesh_axis_names)
    h._tag(b")")


def _feed_ambient_jax_config(h: _CanonicalHasher) -> None:
    from jax._src import config
    from jax._src.pallas import core as pallas_core

    h._tag(b"JC(")
    for name in _AMBIENT_CONFIG_NAMES:
        h.feed(getattr(config, name).value)
    h.feed(bool(pallas_core.dynamic_shapes_export_enabled()))
    h._tag(b")")


def _build_mosaic_lowering_key(
    rule_kind: str,
    ctx: Any,
    *,
    jaxprs: Sequence[Any],
    mosaic_params: Any,
    jax_mesh: Any,
    grid_mapping: Any = None,
    meshes: Any = None,
    external_meshes: Any = None,
    num_scratch: int = 0,
    ir_version: int | None = None,
    unzip_debug_locations: bool = False,
) -> bytes | None:
    h = _CanonicalHasher()
    try:
        h.feed("mosaic_asm_v3")
        h.feed(rule_kind)
        h.feed(len(jaxprs))
        for j in jaxprs:
            h.feed_jaxpr(j, include_func_name=True, allow_tracer_consts=False)
        h.feed(grid_mapping)
        h.feed(meshes)
        h.feed(external_meshes)
        h.feed(num_scratch)
        h.feed(mosaic_params)
        h.feed(jax_mesh)
        h.feed(tuple(ctx.avals_in))
        h.feed(tuple(ctx.avals_out))
        h.feed(ir_version)
        h.feed(bool(ctx.is_forward_compat()))
        h.feed(bool(unzip_debug_locations))
        _feed_enclosing_axis_env(h)
        _feed_ambient_jax_config(h)
        backend = ctx.module_context.get_backend(optional=True)
        h.feed(getattr(backend, "platform_version", None))
        h.feed(_ambient_tpu_info_key())
        return h.digest()
    except _UncacheableError as exc:
        logger.debug("[pallas_lowering_cache] Mosaic key skipped: %s", exc)
        return None


def _unzip_debug_locations_enabled(ctx: Any) -> bool:
    from jax._src import cloud_tpu_init, config

    return bool(
        config.jax_mosaic_unzip_debug_locations.value
        and (ctx is None or not ctx.is_forward_compat())
        and cloud_tpu_init.is_libtpu_at_least("0.0.50")
    )


def _validate_jax_private_apis(
    *,
    config: Any,
    pallas_core: Any,
    pcr: Any,
    tpu_custom_call: Any,
    tpu_dialect: Any,
) -> str | None:
    """Return an incompatibility reason string if private JAX APIs drifted."""
    required_attrs = (
        (pallas_core, "register_lowering_rule"),
        (pallas_core, "dynamic_shapes_export_enabled"),
        (tpu_custom_call, "_lower_to_custom_call_config"),
        (tpu_custom_call, "_lowered_to_custom_call_config"),
        (tpu_custom_call, "_lower_mosaic_module_to_asm"),
        (tpu_custom_call, "_get_device_type"),
        (tpu_custom_call, "_get_active_core_count"),
        (tpu_custom_call, "get_ir_version"),
        (pcr, "pallas_call_tpu_lowering_rule"),
        (pcr, "mpmd_map_tpu_lowering_rule"),
        (pcr, "_lower_to_custom_call"),
        (tpu_dialect, "register_dialect"),
    )
    for mod, attr in required_attrs:
        if not hasattr(mod, attr):
            return f"missing {getattr(mod, '__name__', mod)}.{attr}"

    for cfg_name in _AMBIENT_CONFIG_NAMES:
        if not hasattr(config, cfg_name):
            return f"missing jax._src.config.{cfg_name}"

    expected_sigs = (
        (
            "tpu_custom_call._lower_to_custom_call_config",
            tpu_custom_call._lower_to_custom_call_config,
            _EXPECTED_LOWER_CFG_PARAMS,
        ),
        (
            "pcr.pallas_call_tpu_lowering_rule",
            pcr.pallas_call_tpu_lowering_rule,
            _EXPECTED_PALLAS_RULE_PARAMS,
        ),
        (
            "pcr.mpmd_map_tpu_lowering_rule",
            pcr.mpmd_map_tpu_lowering_rule,
            _EXPECTED_MPMD_RULE_PARAMS,
        ),
    )
    for label, fn, expected_params in expected_sigs:
        try:
            actual_params = frozenset(inspect.signature(fn).parameters)
        except (TypeError, ValueError) as exc:
            return f"cannot inspect {label}: {exc}"
        if actual_params != expected_params:
            missing = sorted(expected_params - actual_params)
            extra = sorted(actual_params - expected_params)
            return f"signature mismatch on {label} (missing={missing}, extra={extra})"
    return None


def patch_pallas_lowering_cache() -> None:
    """Install in-process Mosaic TPU lowering cache for Pallas kernels."""
    if not envs.TPU_PALLAS_LOWERING_CACHE:
        logger.info(
            "Skipping TPU Pallas lowering cache patch (TPU_PALLAS_LOWERING_CACHE=0)."
        )
        return

    with _CACHE_LOCK:
        try:
            from jax._src import cloud_tpu_init, config, sharding_impls, tpu_custom_call
            from jax._src import core as jax_core
            from jax._src.interpreters import mlir
            from jax._src.pallas import core as pallas_core
            from jax._src.pallas.mosaic import core as tpu_core
            from jax._src.pallas.mosaic import pallas_call_registration as pcr
            from jax.experimental.mosaic.dialects import tpu as tpu_dialect
        except ImportError as exc:
            logger.warning_once(
                "[pallas_lowering_cache] Skipping Pallas lowering cache: "
                "failed to import private JAX modules (%s).",
                exc,
            )
            return

        orig_pallas_attr = getattr(pcr, "pallas_call_tpu_lowering_rule", None)
        if orig_pallas_attr is not None and getattr(
            orig_pallas_attr, _PATCH_MARKER, False
        ):
            return

        incompat = _validate_jax_private_apis(
            config=config,
            pallas_core=pallas_core,
            pcr=pcr,
            tpu_custom_call=tpu_custom_call,
            tpu_dialect=tpu_dialect,
        )
        if incompat is not None:
            logger.warning_once(
                "[pallas_lowering_cache] Skipping Pallas lowering cache: "
                "incompatible JAX private API (%s).",
                incompat,
            )
            return

        # 1. Wrap `tpu_custom_call._lower_to_custom_call_config` to support
        #    `_CachedModuleSentinel` (on hit) and capture `_CachedMosaicAsm` (on miss).
        orig_lower_cfg = tpu_custom_call._lower_to_custom_call_config

        @functools.wraps(orig_lower_cfg)
        def cached_lower_to_custom_call_config(
            module: Any,
            *,
            vmem_limit_bytes: int | None,
            cost_estimate: Any,
            flags: dict[str, bool | int | float] | None,
            allow_input_fusion: Sequence[bool] | None,
            internal_scratch_in_bytes: int | None,
            collective_id: int | None,
            collective_id_tag: Any = None,
            serialization_format: int | None,
            output_memory_spaces: Any = None,
            ir_version: int | None = None,
            disable_bounds_checks: bool = False,
            disable_semaphore_checks: bool = False,
            input_memory_spaces: Any = None,
            skip_device_barrier: bool = False,
            allow_collective_id_without_custom_barrier: bool = False,
            shape_invariant_numerics: bool = False,
            needs_layout_passes: bool | None = None,
            tiling: Any = None,
            opt_level: Any = None,
            ctx: Any = None,
        ):
            needs_hlo_passes = config.jax_mosaic_allow_hlo.value
            if isinstance(module, _CachedModuleSentinel):
                entry = module.cached
                resolved_needs_layout = needs_layout_passes or not entry.device_type
                return tpu_custom_call._lowered_to_custom_call_config(
                    entry.lowered_module_asm,
                    lowered_module_asm_version=entry.lowered_module_asm_version,
                    vmem_limit_bytes=vmem_limit_bytes,
                    cost_estimate=cost_estimate,
                    flags=flags,
                    allow_input_fusion=allow_input_fusion,
                    internal_scratch_in_bytes=internal_scratch_in_bytes,
                    collective_id=collective_id,
                    collective_id_tag=collective_id_tag,
                    device_type=entry.device_type,
                    serialization_format=serialization_format,
                    has_custom_barrier=entry.has_custom_barrier,
                    has_communication=entry.has_communication,
                    needs_hlo_passes=needs_hlo_passes,
                    needs_layout_passes=resolved_needs_layout,
                    output_memory_spaces=output_memory_spaces,
                    disable_bounds_checks=disable_bounds_checks,
                    disable_semaphore_checks=disable_semaphore_checks,
                    active_core_count=entry.active_core_count,
                    input_memory_spaces=input_memory_spaces,
                    skip_device_barrier=skip_device_barrier,
                    allow_collective_id_without_custom_barrier=(
                        allow_collective_id_without_custom_barrier
                    ),
                    shape_invariant_numerics=shape_invariant_numerics,
                    tiling=tiling,
                    opt_level=opt_level,
                    ctx=ctx,
                    debug_locations=entry.debug_locations,
                )

            capture_box: list[_CachedMosaicAsm] | None = getattr(_CAPTURE, "box", None)
            if capture_box is None:
                return orig_lower_cfg(
                    module,
                    vmem_limit_bytes=vmem_limit_bytes,
                    cost_estimate=cost_estimate,
                    flags=flags,
                    allow_input_fusion=allow_input_fusion,
                    internal_scratch_in_bytes=internal_scratch_in_bytes,
                    collective_id=collective_id,
                    collective_id_tag=collective_id_tag,
                    serialization_format=serialization_format,
                    output_memory_spaces=output_memory_spaces,
                    ir_version=ir_version,
                    disable_bounds_checks=disable_bounds_checks,
                    disable_semaphore_checks=disable_semaphore_checks,
                    input_memory_spaces=input_memory_spaces,
                    skip_device_barrier=skip_device_barrier,
                    allow_collective_id_without_custom_barrier=(
                        allow_collective_id_without_custom_barrier
                    ),
                    shape_invariant_numerics=shape_invariant_numerics,
                    needs_layout_passes=needs_layout_passes,
                    tiling=tiling,
                    opt_level=opt_level,
                    ctx=ctx,
                )

            device_type = tpu_custom_call._get_device_type(module)
            resolved_needs_layout = needs_layout_passes or not device_type
            unzip_debug_locations = (
                config.jax_mosaic_unzip_debug_locations.value
                and (ctx is None or not ctx.is_forward_compat())
                and cloud_tpu_init.is_libtpu_at_least("0.0.50")
            )
            (
                lowered_module_asm,
                (has_communication, has_custom_barrier),
                debug_locations,
            ) = tpu_custom_call._lower_mosaic_module_to_asm(
                module,
                ir_version=ir_version,
                unzip_debug_locations=unzip_debug_locations,
            )
            active_core_count = tpu_custom_call._get_active_core_count(module)
            capture_box.append(
                _CachedMosaicAsm(
                    lowered_module_asm=lowered_module_asm,
                    lowered_module_asm_version=ir_version,
                    has_communication=has_communication,
                    has_custom_barrier=has_custom_barrier,
                    debug_locations=debug_locations,
                    device_type=device_type,
                    active_core_count=active_core_count,
                    collective_id_tag=collective_id_tag,
                )
            )
            return tpu_custom_call._lowered_to_custom_call_config(
                lowered_module_asm,
                lowered_module_asm_version=ir_version,
                vmem_limit_bytes=vmem_limit_bytes,
                cost_estimate=cost_estimate,
                flags=flags,
                allow_input_fusion=allow_input_fusion,
                internal_scratch_in_bytes=internal_scratch_in_bytes,
                collective_id=collective_id,
                collective_id_tag=collective_id_tag,
                device_type=device_type,
                serialization_format=serialization_format,
                has_custom_barrier=has_custom_barrier,
                has_communication=has_communication,
                needs_hlo_passes=needs_hlo_passes,
                needs_layout_passes=resolved_needs_layout,
                output_memory_spaces=output_memory_spaces,
                disable_bounds_checks=disable_bounds_checks,
                disable_semaphore_checks=disable_semaphore_checks,
                active_core_count=active_core_count,
                input_memory_spaces=input_memory_spaces,
                skip_device_barrier=skip_device_barrier,
                allow_collective_id_without_custom_barrier=(
                    allow_collective_id_without_custom_barrier
                ),
                shape_invariant_numerics=shape_invariant_numerics,
                tiling=tiling,
                opt_level=opt_level,
                ctx=ctx,
                debug_locations=debug_locations,
            )

        # 2. Wrap `pallas_call_tpu_lowering_rule`.
        orig_pallas_rule = pcr.pallas_call_tpu_lowering_rule

        @functools.wraps(orig_pallas_rule)
        def cached_pallas_call_tpu_lowering_rule(
            ctx: Any,
            *in_nodes: Any,
            jaxpr: Any,
            grid_mapping: Any,
            mesh: Any,
            input_output_aliases: Any,
            debug: bool,
            interpret: bool,
            compiler_params: Any,
            cost_estimate: Any,
            out_avals: Any,
            metadata: Any,
            name: str | None,
        ):
            if debug:
                return orig_pallas_rule(
                    ctx,
                    *in_nodes,
                    jaxpr=jaxpr,
                    grid_mapping=grid_mapping,
                    mesh=mesh,
                    input_output_aliases=input_output_aliases,
                    debug=debug,
                    interpret=interpret,
                    compiler_params=compiler_params,
                    cost_estimate=cost_estimate,
                    out_avals=out_avals,
                    metadata=metadata,
                    name=name,
                )

            mosaic_params = (
                tpu_core.CompilerParams()
                if compiler_params is None
                else compiler_params
            )
            jax_mesh = None
            axis_context = ctx.module_context.axis_context
            if isinstance(axis_context, sharding_impls.SPMDAxisContext):
                jax_mesh = axis_context.mesh

            ir_version = tpu_custom_call.get_ir_version(ctx)
            unzip_debug = _unzip_debug_locations_enabled(ctx)
            key = _build_mosaic_lowering_key(
                "pallas_call",
                ctx,
                jaxprs=(jaxpr,),
                grid_mapping=grid_mapping,
                mosaic_params=mosaic_params,
                jax_mesh=jax_mesh,
                ir_version=ir_version,
                unzip_debug_locations=unzip_debug,
            )
            if key is None:
                with _CACHE_LOCK:
                    _STATS["mosaic_uncacheable"] += 1
                return orig_pallas_rule(
                    ctx,
                    *in_nodes,
                    jaxpr=jaxpr,
                    grid_mapping=grid_mapping,
                    mesh=mesh,
                    input_output_aliases=input_output_aliases,
                    debug=debug,
                    interpret=interpret,
                    compiler_params=compiler_params,
                    cost_estimate=cost_estimate,
                    out_avals=out_avals,
                    metadata=metadata,
                    name=name,
                )

            cached = _lru_get(_MOSAIC_CACHE, key)
            if cached is not None:
                with _CACHE_LOCK:
                    _STATS["mosaic_hits"] += 1
                tpu_dialect.register_dialect(ctx.module_context.context)
                return pcr._lower_to_custom_call(
                    ctx,
                    *in_nodes,
                    mosaic_module=cast(Any, _CachedModuleSentinel(cached)),
                    mosaic_params=mosaic_params,
                    kernel_type=tpu_core.CoreType.TC,
                    num_dynamic_grid_bounds=grid_mapping.num_dynamic_grid_bounds,
                    input_output_aliases=input_output_aliases,
                    cost_estimate=cost_estimate,
                    out_avals=out_avals,
                    effects=jaxpr.effects,
                    metadata=metadata,
                    name=name or jaxpr.debug_info.func_name,
                    jax_mesh=jax_mesh,
                    collective_id_tag=cached.collective_id_tag,
                )

            with _CACHE_LOCK:
                _STATS["mosaic_misses"] += 1
            prev_box = getattr(_CAPTURE, "box", None)
            box: list[_CachedMosaicAsm] = []
            _CAPTURE.box = box
            try:
                out = orig_pallas_rule(
                    ctx,
                    *in_nodes,
                    jaxpr=jaxpr,
                    grid_mapping=grid_mapping,
                    mesh=mesh,
                    input_output_aliases=input_output_aliases,
                    debug=debug,
                    interpret=interpret,
                    compiler_params=compiler_params,
                    cost_estimate=cost_estimate,
                    out_avals=out_avals,
                    metadata=metadata,
                    name=name,
                )
            finally:
                _CAPTURE.box = prev_box
            if len(box) == 1:
                _lru_put(_MOSAIC_CACHE, key, box[0], _MAX_MOSAIC_CACHE_ENTRIES)
            return out

        # 3. Wrap `mpmd_map_tpu_lowering_rule`.
        orig_mpmd_rule = pcr.mpmd_map_tpu_lowering_rule

        @functools.wraps(orig_mpmd_rule)
        def cached_mpmd_map_tpu_lowering_rule(
            ctx: Any,
            *in_nodes: Any,
            meshes: Any,
            jaxprs: Any,
            out_avals: Any,
            input_output_aliases: Any,
            compiler_params: Any,
            interpret: Any,
            debug: bool,
            cost_estimate: Any,
            metadata: Any,
            name: str | None,
            external_meshes: Any,
            num_scratch: int,
        ):
            if debug:
                return orig_mpmd_rule(
                    ctx,
                    *in_nodes,
                    meshes=meshes,
                    jaxprs=jaxprs,
                    out_avals=out_avals,
                    input_output_aliases=input_output_aliases,
                    compiler_params=compiler_params,
                    interpret=interpret,
                    debug=debug,
                    cost_estimate=cost_estimate,
                    metadata=metadata,
                    name=name,
                    external_meshes=external_meshes,
                    num_scratch=num_scratch,
                )

            mosaic_params = (
                tpu_core.CompilerParams()
                if compiler_params is None
                else compiler_params
            )
            jax_mesh = None
            axis_context = ctx.module_context.axis_context
            if isinstance(axis_context, sharding_impls.SPMDAxisContext):
                jax_mesh = axis_context.mesh

            ir_version = tpu_custom_call.get_ir_version(ctx)
            unzip_debug = _unzip_debug_locations_enabled(ctx)
            key = _build_mosaic_lowering_key(
                "mpmd_map",
                ctx,
                jaxprs=jaxprs,
                meshes=meshes,
                external_meshes=external_meshes,
                num_scratch=num_scratch,
                mosaic_params=mosaic_params,
                jax_mesh=jax_mesh,
                ir_version=ir_version,
                unzip_debug_locations=unzip_debug,
            )
            if key is None:
                with _CACHE_LOCK:
                    _STATS["mosaic_uncacheable"] += 1
                return orig_mpmd_rule(
                    ctx,
                    *in_nodes,
                    meshes=meshes,
                    jaxprs=jaxprs,
                    out_avals=out_avals,
                    input_output_aliases=input_output_aliases,
                    compiler_params=compiler_params,
                    interpret=interpret,
                    debug=debug,
                    cost_estimate=cost_estimate,
                    metadata=metadata,
                    name=name,
                    external_meshes=external_meshes,
                    num_scratch=num_scratch,
                )

            cached = _lru_get(_MOSAIC_CACHE, key)
            if cached is not None:
                with _CACHE_LOCK:
                    _STATS["mosaic_hits"] += 1
                tpu_dialect.register_dialect(ctx.module_context.context)
                core_types = list({m.core_type for m in meshes})
                kernel_type = core_types[0] if len(core_types) == 1 else None
                resolved_name = name
                if resolved_name is None:
                    resolved_name = "_".join(j.debug_info.func_name for j in jaxprs)

                some_jaxpr = jaxprs[0]
                is_scalar_input = [
                    isinstance(v.aval, jax_core.ShapedArray) and not v.aval.shape
                    for v in some_jaxpr.invars
                ]

                def _maybe_expand_scalar(
                    is_scalar: bool, in_node: Any, aval: Any
                ) -> Any:
                    if not is_scalar:
                        return in_node
                    expand_ctx = ctx.replace(
                        avals_in=[aval],
                        avals_out=[aval.update(shape=(1,))],
                    )
                    return mlir.lower_fun(lambda x: x[None], multiple_results=False)(
                        expand_ctx, in_node
                    )[0]

                expanded_nodes = [
                    _maybe_expand_scalar(is_s, node, aval)
                    for is_s, node, aval in zip(is_scalar_input, in_nodes, ctx.avals_in)
                ]
                expanded_ctx = ctx.replace(
                    avals_in=[
                        aval.update(shape=(1,)) if is_s else aval
                        for is_s, aval in zip(is_scalar_input, ctx.avals_in)
                    ]
                )
                return pcr._lower_to_custom_call(
                    expanded_ctx,
                    *expanded_nodes,
                    mosaic_module=cast(Any, _CachedModuleSentinel(cached)),
                    mosaic_params=mosaic_params,
                    kernel_type=kernel_type,
                    num_dynamic_grid_bounds=0,
                    input_output_aliases=tuple(input_output_aliases.items()),
                    cost_estimate=cost_estimate,
                    out_avals=out_avals,
                    effects=set().union(*(j.effects for j in jaxprs)),
                    metadata=metadata,
                    name=resolved_name,
                    jax_mesh=jax_mesh,
                    collective_id_tag=cached.collective_id_tag,
                )

            with _CACHE_LOCK:
                _STATS["mosaic_misses"] += 1
            prev_box = getattr(_CAPTURE, "box", None)
            box = []
            _CAPTURE.box = box
            try:
                out = orig_mpmd_rule(
                    ctx,
                    *in_nodes,
                    meshes=meshes,
                    jaxprs=jaxprs,
                    out_avals=out_avals,
                    input_output_aliases=input_output_aliases,
                    compiler_params=compiler_params,
                    interpret=interpret,
                    debug=debug,
                    cost_estimate=cost_estimate,
                    metadata=metadata,
                    name=name,
                    external_meshes=external_meshes,
                    num_scratch=num_scratch,
                )
            finally:
                _CAPTURE.box = prev_box
            if len(box) == 1:
                _lru_put(_MOSAIC_CACHE, key, box[0], _MAX_MOSAIC_CACHE_ENTRIES)
            return out

        # Install all three hooks atomically under _CACHE_LOCK and set the patch
        # marker only once every hook is in place.
        tpu_custom_call._lower_to_custom_call_config = (
            cached_lower_to_custom_call_config
        )
        pcr.pallas_call_tpu_lowering_rule = cached_pallas_call_tpu_lowering_rule
        pcr.mpmd_map_tpu_lowering_rule = cached_mpmd_map_tpu_lowering_rule
        pallas_core.register_lowering_rule(
            tpu_core.CompilerParams, cached_pallas_call_tpu_lowering_rule, "tpu"
        )
        cached_pallas_call_tpu_lowering_rule.__dict__[_PATCH_MARKER] = True

        logger.info("Applied TPU patch: in-process Mosaic TPU lowering cache.")
