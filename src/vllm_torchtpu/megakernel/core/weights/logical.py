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
"""All-ranks declarative parameter sharding (`load_logical_weights`) and packing."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from ..decls import HFParamDecl, ModuleBinding, ResolvedModuleGeometry
from ..exec_spec import ExecSpec
from ..model_def import ModelDef
from ..module import Module
from ..modules.norm import NormModule
from ..modules.transforms import apply_hf_transforms
from ..pool.config import cache_exec
from ..spec import ModelSpec
from .spec_inputs import (
    _coerce_canonical_hf_entry,
    coerce_canonical_hf_entry,
    shard_eplb_hf_params,
)
from .spec_pack import pack_spec_logical_weights, switch_branch_for_layer


def _resolve_norm_mod(
    binding_or_mod: Any, g: Any, *, default_small_field: str | None = None
) -> Module | None:
    if binding_or_mod is None or isinstance(binding_or_mod, Module):
        if (
            isinstance(binding_or_mod, NormModule)
            and binding_or_mod.small_field is None
            and default_small_field is not None
        ):
            return NormModule(
                binding_or_mod.prefix,
                geometry=binding_or_mod.geometry or g,
                zero_centered=binding_or_mod.zero_centered,
                eps=binding_or_mod.eps,
                param_name=binding_or_mod.param_name,
                small_field=default_small_field,
            )
        return binding_or_mod
    if isinstance(binding_or_mod, ModuleBinding):
        b = binding_or_mod
        vals = {
            "hidden": int(g.H),
            "H": int(g.H),
            "eps": float(g.eps),
        }
        opts = {
            **b.options,
            "small_field": b.options.get("small_field") or default_small_field,
        }
        res = ResolvedModuleGeometry(
            b.module_cls, b.prefix, vals, opts, b.rename, b.transforms
        )
        return b.module_cls._from_resolved(res)
    return None


def resolve_spec_and_norms(
    model_def: Any, ex: ExecSpec | None = None, g: Any = None
) -> tuple[ModelSpec, Any, Module | None, Module | None, Module | None]:
    """Resolve `(ModelSpec, geometry, pre_norm, post_norm, final_norm)`; with
    `ex`, the spec's pool pages are `ex`'s page size."""
    if not (isinstance(model_def, type) and issubclass(model_def, ModelDef)):
        raise TypeError(f"Expected a ModelDef subclass, got {model_def!r}")
    geom = model_def.geometry() if g is None else g
    ms = model_def.to_model_spec(geom, R=None if ex is None else ex.R)
    lay = None if ms.cache_backend is None else ms.cache_backend.layout
    if ex is not None and lay is not None:
        page_size = cache_exec(ex).page_size
        if lay.page_size != page_size:
            ms = ms.with_layout(dataclasses.replace(lay, page_size=page_size))
    sched = model_def.schedule
    pre_n = (
        _resolve_norm_mod(sched.pre_norm, geom, default_small_field="in_norm")
        if sched is not None
        else None
    )
    post_n = (
        _resolve_norm_mod(sched.post_norm, geom, default_small_field="post_norm")
        if sched is not None
        else None
    )
    final_n = _resolve_norm_mod(model_def.final_norm, geom, default_small_field=None)
    return ms, geom, pre_n, post_n, final_n


def load_logical_weights(
    model_def: Any,
    ex: ExecSpec,
    hf: Mapping[str, Any],
    *,
    g: Any = None,
    e_cores: list[list[list[int]]] | None = None,
) -> dict[str, Any]:
    """Shard layer-stacked canonical parameter arrays across `R = ex.R` ranks.

    `hf` maps canonical `HFParamDecl.name` (or `fuse_into`) keys to arrays
    stacked over layers in either `d.hf_shape` or canonical `d.shape` layout
    (not raw HF checkpoint dotted names). `e_cores` is only valid for EPLB
    geometries (`moe_tp=False` and `EW(R) > ER(R)`); passing it otherwise
    raises `ValueError`.
    """
    ms, geom, pre_n, post_n, final_n = resolve_spec_and_norms(model_def, ex, g=g)
    geom.check(ex)
    R = ex.R
    er, ew = int(geom.ER(R)), int(geom.EW(R))
    moe_tp = bool(geom.moe_tp)

    mods_l = [m for m in (pre_n, post_n) if m is not None] + list(ms.all_modules())
    per_layer = [d for m in mods_l for d in m.hf_params(g=geom)]
    final_d = final_n.hf_params(g=geom) if final_n is not None else []
    decls = [*per_layer, *final_d]

    fuse_members: dict[str, list[HFParamDecl]] = {}
    for d in decls:
        if d.transform.fuse_into is not None:
            fuse_members.setdefault(d.transform.fuse_into, []).append(d)
    for grp in fuse_members.values():
        grp.sort(key=lambda m: m.transform.fuse_order)

    canon_hf = {
        d.name: _coerce_canonical_hf_entry(
            d, hf, fuse_members, has_layer_dim=(d not in final_d)
        )
        for d in decls
    }

    if not moe_tp and ew > er:
        return shard_eplb_hf_params(decls, canon_hf, geom, R, e_cores=e_cores)
    if e_cores is not None:
        raise ValueError(
            "e_cores is only valid for EPLB geometries (moe_tp=False and "
            f"EW={ew} > ER={er}), got moe_tp={moe_tp}, EW={ew}, ER={er}"
        )

    return apply_hf_transforms(decls, canon_hf, R=R)


def pack_logical_weights(
    model_def: Any,
    ex: ExecSpec,
    logical_weights: Mapping[str, Any],
    *,
    g: Any = None,
    merged_tiles: bool = False,
) -> dict[str, Any]:
    """Pack all-ranks `logical_weights` into tiled megakernel weights (`weights_mk`)."""
    ms, _, pre_n, post_n, final_n = resolve_spec_and_norms(model_def, ex, g=g)
    return pack_spec_logical_weights(
        ms,
        ex,
        logical_weights,
        pre_norm=pre_n,
        post_norm=post_n,
        final_norm=final_n,
        merged_tiles=merged_tiles,
    )


def load_hf(
    model_def: Any, ex: ExecSpec, hf: Mapping[str, Any], *, g: Any = None, **kw: Any
) -> dict[str, Any]:
    """Shard and pack layer-stacked canonical parameters across `R = ex.R` ranks."""
    mt = bool(kw.pop("merged_tiles", False))
    logical = load_logical_weights(model_def, ex, hf, g=g, **kw)
    return pack_logical_weights(model_def, ex, logical, g=g, merged_tiles=mt)


__all__ = [
    "coerce_canonical_hf_entry",
    "load_hf",
    "load_logical_weights",
    "pack_logical_weights",
    "pack_spec_logical_weights",
    "resolve_spec_and_norms",
    "switch_branch_for_layer",
]
