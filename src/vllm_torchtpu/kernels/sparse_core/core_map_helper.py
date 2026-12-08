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
"""Run single-mesh SparseCore kernels through ``pl.kernel``.

Delegates directly to ``pl.kernel`` (``mpmd_map`` with explicit ``out_type``)
wrapped in ``@jax.jit`` rather than pre-allocating output buffers via
``lax.empty`` + ``jax_core.new_ref`` + ``core_map``.

Pre-allocating output refs via ``lax.empty`` emits zero-operand
``stablehlo.custom_call @AllocateBuffer()`` ops with ``has_side_effect = false``
and aliases kernel outputs to those inputs via ``output_operand_aliases``. When
``torch_tpu`` inlines custom-kernel functions across chunks/layers and runs
``mlir::createCSEPass()``, all identical ``AllocateBuffer`` ops are merged into
a single shared SSA value, forcing XLA ``CopyInsertion`` to insert hundreds of
HBM-to-HBM ``copy(%empty)`` operations per step. Passing ``out_type`` directly
to ``pl.kernel`` produces pure ``tpu_custom_call`` outputs with zero
``AllocateBuffer`` calls.
"""

import inspect
from typing import Any

from jax._src import api
from jax.experimental import pallas as pl


class _ScopedLoweringCache:
    """Dict view that namespaces keys in ``pallas_lowering_cache``."""

    __slots__ = ("_cache", "_scope")

    def __init__(self, cache: dict[Any, Any], scope: bool) -> None:
        self._cache = cache
        self._scope = scope

    def get(self, key: Any, default: Any = None) -> Any:
        return self._cache.get((self._scope, key), default)

    def __getitem__(self, key: Any) -> Any:
        return self._cache[(self._scope, key)]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._cache[(self._scope, key)] = value

    def __contains__(self, key: Any) -> bool:
        return (self._scope, key) in self._cache


def patch_jax_pallas_lowering_cache_key() -> None:
    """Partition JAX 0.12.0 Pallas lowering cache by ``needs_layout_passes``.

    In JAX 0.12.0, ``PallasLoweringCacheKey`` omits ``needs_layout_passes``,
    even though SparseCore ``get_p`` / ``swap_p`` lowering emits ``tpu.load`` /
    ``tpu.store`` when ``needs_layout_passes=False`` and ``tpu.vector_load`` /
    ``tpu.vector_store`` when ``needs_layout_passes=True``. When one JAX module
    lowers both kinds of SparseCore kernels, matching equations collide in
    ``module_context.pallas_lowering_cache`` and crash Mosaic-SC's
    ``InferVectorLayoutPass``.
    """
    from jax._src.pallas.mosaic import lowering

    cache_key_cls = getattr(lowering, "PallasLoweringCacheKey", None)
    ctx_cls = getattr(lowering, "UnpipelinedLoweringContext", None)
    if (
        cache_key_cls is None
        or ctx_cls is None
        or "needs_layout_passes" in getattr(cache_key_cls, "__dataclass_fields__", ())
    ):
        return
    orig_from_mesh = ctx_cls.from_mesh.__func__
    marker = "_tpu_sc_layout_cache_patch"
    if orig_from_mesh.__dict__.get(marker, False):
        return
    sig = inspect.signature(orig_from_mesh)

    def _from_mesh(cls: Any, *args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(cls, *args, **kwargs)
        bound.apply_defaults()
        if bound.arguments.get("needs_layout_passes"):
            cache = bound.arguments.get("lowering_cache")
            if isinstance(cache, dict):
                bound.arguments["lowering_cache"] = _ScopedLoweringCache(cache, True)
        return orig_from_mesh(*bound.args, **bound.kwargs)

    _from_mesh.__dict__[marker] = True
    ctx_cls.from_mesh = classmethod(_from_mesh)


patch_jax_pallas_lowering_cache_key()


def kernel(
    body,
    *,
    out_type,
    mesh,
    scratch_types=(),
    compiler_params=None,
    interpret=False,
    cost_estimate=None,
    debug=False,
    name=None,
    metadata=None,
):
    """JIT-wrapped ``pl.kernel`` for single-mesh SparseCore kernels."""
    return api.jit(
        pl.kernel(
            body,
            out_type=out_type,
            mesh=mesh,
            scratch_types=scratch_types,
            compiler_params=compiler_params,
            interpret=interpret,
            cost_estimate=cost_estimate,
            debug=debug,
            name=name,
            metadata=metadata,
        )
    )
