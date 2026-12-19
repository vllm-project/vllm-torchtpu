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
"""`ModelSpec`-driven synthetic weight and input generators."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from .. import kernel
from ..decls import HFParamDecl
from ..errors import MegakernelConfigError
from ..exec_spec import ExecSpec
from ..modules.transforms import _validate_decl_and_array, apply_hf_transforms
from ..ops import BF16, F32, FP8, I32
from ..pool.config import POOL_STATE_NAME
from ..spec import ModelSpec, SwitchSlot
from .eplb import default_eplb_cores, encode_eplb_ecopy
from .spec_pack import pack_spec_logical_weights, switch_branch_for_layer


def _transpose_with_lead(
    arr: jax.Array, lead: tuple[int, ...], perm: tuple[int, ...]
) -> jax.Array:
    return jnp.transpose(arr, (0, *(ax + 1 for ax in perm)) if lead else perm)


def _coerce_canonical_hf_entry(
    d: HFParamDecl,
    hf: Mapping[str, Any],
    fuse_members: Mapping[str, list[HFParamDecl]],
    *,
    has_layer_dim: bool = True,
) -> jax.Array:
    """Resolve `d` from `hf` (supporting pre-fused keys and declared HF shapes)."""
    if d.name in hf:
        arr = jnp.asarray(hf[d.name])
    elif d.transform.fuse_into and d.transform.fuse_into in hf:
        f_arr = jnp.asarray(hf[d.transform.fuse_into])
        ax = int(has_layer_dim) + (d.transform.fuse_axis % len(d.shape))
        off, arr = 0, f_arr
        for m in fuse_members[d.transform.fuse_into]:
            w = int(m.shape[d.transform.fuse_axis % len(m.shape)])
            if m.name == d.name:
                sl = [slice(None)] * f_arr.ndim
                sl[ax] = slice(off, off + w)
                arr = f_arr[tuple(sl)]
                break
            off += w
    else:
        raise KeyError(f"Missing parameter {d.name!r} in HF weight mapping")
    rank = len(d.shape)
    if not has_layer_dim:
        lead, trail = (), arr.shape
    elif arr.ndim >= 2:
        lead, trail = (arr.shape[0],), arr.shape[1:]
    else:
        raise ValueError(
            f"HF parameter {d.name!r} has invalid shape {arr.shape}, "
            f"expected shape={d.shape} or hf_shape={d.hf_shape}"
        )
    if trail == d.hf_shape:
        if d.transform.split_slice is not None:
            sl = [slice(None)] * arr.ndim
            sl[len(lead)] = slice(*d.transform.split_slice)
            arr = arr[tuple(sl)]
            trail = arr.shape[len(lead) :]
        tp = d.transform.transpose
        if len(trail) == rank:
            if tp is not None:
                arr = _transpose_with_lead(arr, lead, tp)
            if arr.shape[len(lead) :] == d.shape:
                return arr
        elif len(trail) < rank:
            if math.prod(trail) == math.prod(d.shape):
                if rank == 3 and len(trail) == 2 and tp == (0, 2, 1):
                    arr_3d = arr.reshape((*lead, d.shape[0], d.shape[2], d.shape[1]))
                    return _transpose_with_lead(arr_3d, lead, (0, 2, 1))
                return arr.reshape((*lead, *d.shape))
            if len(trail) == 1 and rank == 2 and trail[0] == d.shape[-1]:
                return jnp.broadcast_to(
                    arr.reshape((*lead, 1, trail[0])), (*lead, *d.shape)
                )
        elif math.prod(trail) == math.prod(d.shape):
            if (
                d.transform.flatten_tail
                and rank == 2
                and trail == (d.shape[1], 1, d.shape[0])
            ):
                arr_2d = arr.reshape((*lead, d.shape[1], d.shape[0]))
                return _transpose_with_lead(arr_2d, lead, (1, 0))
            if tp is not None and len(tp) == len(trail):
                arr = _transpose_with_lead(arr, lead, tp)
            return arr.reshape((*lead, *d.shape))
    if trail == d.shape:
        return arr
    raise ValueError(
        f"HF parameter {d.name!r} has trailing shape {trail}, "
        f"expected shape={d.shape} or hf_shape={d.hf_shape}"
    )


coerce_canonical_hf_entry = _coerce_canonical_hf_entry


def _module_layer_counts(ms: Any, L: int) -> dict[str, int]:
    counts: dict[str, int] = {m.name: 0 for m in ms.all_modules()}
    for s in ms.layer_type.slots:
        if isinstance(s, SwitchSlot):
            for lyr in range(L):
                b_mod, _ = switch_branch_for_layer(s, lyr)
                counts[b_mod.name] = counts.get(b_mod.name, 0) + 1
        else:
            counts[s.name] = counts.get(s.name, 0) + L
    return counts


def _require_full_eplb_layers(mod_name: str, n_l: int, L: int) -> None:
    if n_l != L:
        raise MegakernelConfigError(
            f"EPLB redundant expert placement on module {mod_name!r} "
            f"requires all L={L} layers, got {n_l}"
        )


def draw_hf_param(key: jax.Array, d: HFParamDecl, lead: tuple[int, ...]) -> jax.Array:
    """Draw a synthetic HF tensor for `d` at `(*lead, *(d.hf_shape or d.shape))`."""
    hf_sh = d.shape if d.hf_shape is None else d.hf_shape
    sh = (*lead, *hf_sh)
    if d.transform.scale_for is not None:
        return jnp.abs(jax.random.normal(key, sh, dtype=F32)) * 0.02 + 0.01
    if d.transform.quantize is not None or jnp.dtype(d.dtype) == jnp.dtype(FP8):
        return (jax.random.normal(key, sh, dtype=F32) * 0.25).astype(FP8)
    mean = 0.0 if d.init is None else float(d.init.mean)
    std = 0.05 if d.init is None else float(d.init.std)
    raw = jax.random.normal(key, sh, dtype=d.dtype) * std
    return jnp.ones(sh, dtype=d.dtype) + raw if mean == 1.0 else raw + mean


def shard_eplb_hf_params(
    decls: Sequence[HFParamDecl],
    canon_hf: Mapping[str, jax.Array],
    geom: Any,
    R: int,
    *,
    e_cores: list[list[list[int]]] | None = None,
) -> dict[str, Any]:
    """Shard non-expert decls and EPLB-gather expert decls across `R` ranks."""
    L = int(geom.L)
    resolved_cores = default_eplb_cores(geom, R) if e_cores is None else e_cores
    known_names = {d.name for d in decls}
    non_exp = [d for d in decls if d.transform.expert_axis is None]
    exp_decls = [d for d in decls if d.transform.expert_axis is not None]
    out: dict[str, Any] = apply_hf_transforms(non_exp, canon_hf, R=R)
    idx = jnp.maximum(jnp.asarray(resolved_cores, dtype=I32), 0)
    l_idx = jnp.arange(L, dtype=I32)[:, None, None]
    exp_sharded: dict[str, jax.Array] = {}
    exp_fuse: dict[str, list[HFParamDecl]] = {}
    for d in exp_decls:
        arr_d = canon_hf[d.name]
        _validate_decl_and_array(d, arr_d, known_names)
        if arr_d.shape != (L, *d.shape):
            raise ValueError(f"EPLB {d.name!r} shape {arr_d.shape} != {(L, *d.shape)}")
        gathered = arr_d[l_idx, idx]
        exp_sharded[d.name] = jnp.transpose(gathered, (1, 0, *range(2, gathered.ndim)))
        if d.transform.fuse_into is not None:
            exp_fuse.setdefault(d.transform.fuse_into, []).append(d)
        else:
            out[d.name] = exp_sharded[d.name]
    for target, members in exp_fuse.items():
        ms_sorted = sorted(members, key=lambda m: m.transform.fuse_order)
        m0 = ms_sorted[0]
        fuse_ax = 2 + (m0.transform.fuse_axis % len(m0.shape))
        out[target] = jnp.concatenate(
            [exp_sharded[m.name] for m in ms_sorted],
            axis=fuse_ax,
        )
    out["e_cores"] = resolved_cores
    out["ecopy"] = encode_eplb_ecopy(geom, R, resolved_cores)
    return out


def random_spec_logical_weights(
    key: jax.Array, model_spec: ModelSpec, ex: ExecSpec
) -> dict[str, Any]:
    """Synthesize all-ranks logical weights directly from a `ModelSpec`."""
    geom = model_spec.config
    geom.check(ex)
    R, L = ex.R, int(geom.L)
    counts = _module_layer_counts(model_spec, L)
    active_mods = [
        (m, counts[m.name])
        for m in model_spec.all_modules()
        if counts.get(m.name, 0) > 0
    ]
    n_keys = 32 + sum(
        (
            len(m.hf_params(g=geom))
            if m.has_hf_params
            else sum(
                len(w.fuse_from or (w.name,)) * (1 if w.layout == "stacked" else nl)
                for w in m.weights(geom, ex)
            )
        )
        + len(m.smalls(geom, ex))
        for m, nl in active_mods
    )
    it = iter(jax.random.split(key, max(32, n_keys)))

    logical_weights: dict[str, Any] = {}
    moe_tp = bool(geom.moe_tp)
    has_eplb = not moe_tp and int(geom.E) > 0 and int(geom.EW(R)) > int(geom.ER(R))

    for mod, n_l in active_mods:
        if mod.has_hf_params:
            decls = mod.hf_params(g=geom)
            hf_mod: dict[str, jax.Array] = {}
            split_sources: dict[str, jax.Array] = {}
            fuse_members: dict[str, list[HFParamDecl]] = {}
            for d in decls:
                if d.transform.fuse_into is not None:
                    fuse_members.setdefault(d.transform.fuse_into, []).append(d)
                if d.transform.split_from is not None:
                    if d.transform.split_from not in split_sources:
                        split_sources[d.transform.split_from] = draw_hf_param(
                            next(it), d, (n_l,)
                        )
                    hf_mod[d.name] = split_sources[d.transform.split_from]
                else:
                    hf_mod[d.name] = draw_hf_param(next(it), d, (n_l,))
            for grp in fuse_members.values():
                grp.sort(key=lambda m: m.transform.fuse_order)
            canon_hf = {
                d.name: _coerce_canonical_hf_entry(
                    d, hf_mod, fuse_members, has_layer_dim=True
                )
                for d in decls
            }
            if has_eplb and any(d.transform.expert_axis is not None for d in decls):
                _require_full_eplb_layers(mod.name, n_l, L)
                logical_weights.update(shard_eplb_hf_params(decls, canon_hf, geom, R))
            else:
                logical_weights.update(apply_hf_transforms(decls, canon_hf, R=R))
        else:
            for wd in mod.weights(geom, ex):
                t_names = wd.fuse_from if wd.fuse_from else (wd.name,)
                n_part = wd.N // len(t_names)
                is_fp8 = jnp.dtype(wd.dtype) == jnp.dtype(FP8)
                scale, dt = (0.25, FP8) if is_fp8 else (0.05, wd.dtype)
                for t_name in t_names:
                    if t_name in logical_weights:
                        continue
                    if wd.layout == "stacked":
                        sh = (R, n_l, *wd.lead_dims, wd.K, n_part)
                        logical_weights[t_name] = (
                            jax.random.normal(next(it), sh, dtype=F32) * scale
                        ).astype(dt)
                    else:
                        sh = (R, *wd.lead_dims, wd.K, n_part)
                        logical_weights[t_name] = tuple(
                            (jax.random.normal(next(it), sh, dtype=F32) * scale).astype(
                                dt
                            )
                            for _ in range(n_l)
                        )

        mapped_sfs = (
            {
                d.transform.small_field
                for d in mod.hf_params(g=geom)
                if d.transform.small_field is not None
                and (d.transform.fuse_into or d.name) in logical_weights
            }
            if mod.has_hf_params
            else set()
        )
        norm_base = 0.0 if geom.zero_centered_norm else 1.0
        for sf in mod.smalls(geom, ex):
            if sf.name == "ecopy":
                if "ecopy" not in logical_weights and has_eplb:
                    _require_full_eplb_layers(mod.name, n_l, L)
                    e_cores = default_eplb_cores(geom, R)
                    logical_weights["e_cores"] = e_cores
                    logical_weights["ecopy"] = encode_eplb_ecopy(geom, R, e_cores)
                continue
            if sf.name in mapped_sfs or sf.name in logical_weights:
                continue
            if sf.name in ("in_norm", "post_norm"):
                logical_weights[sf.name] = (
                    norm_base
                    + jax.random.normal(next(it), (L, sf.width), dtype=F32) * 0.05
                )
            elif sf.name == mod.input_norm or sf.name.endswith("norm"):
                base_n = (
                    norm_base
                    + jax.random.normal(next(it), (1, n_l, sf.width), dtype=F32) * 0.05
                )
                logical_weights[sf.name] = jnp.broadcast_to(base_n, (R, n_l, sf.width))
            elif sf.name.endswith("_s"):
                logical_weights[sf.name] = (
                    jnp.abs(jax.random.normal(next(it), (R, n_l, sf.width), dtype=F32))
                    * 0.02
                    + 0.01
                )
            else:
                logical_weights[sf.name] = (
                    jax.random.normal(next(it), (R, n_l, sf.width), dtype=F32) * 0.05
                )

    if "final_norm" not in logical_weights:
        fn_base = 0.0 if geom.zero_centered_norm else 1.0
        logical_weights["final_norm"] = (
            fn_base + jax.random.normal(next(it), (int(geom.H),), dtype=F32) * 0.05
        )
    return logical_weights


def random_spec_inputs(
    key: jax.Array,
    model_spec: ModelSpec,
    ex: ExecSpec,
    *,
    logical_weights: dict[str, Any] | None = None,
) -> tuple[jax.Array, jax.Array, dict[str, Any], dict[str, Any]]:
    """Generate logical `(pos, hidden, w_log, states)` from `model_spec`."""
    geom = model_spec.config
    geom.check(ex)
    counts = _module_layer_counts(model_spec, int(geom.L))
    mods = [m for m in model_spec.all_modules() if counts.get(m.name, 0) > 0]
    keys = jax.random.split(key, 2 + len(mods))
    k_w, k_hid, *k_mods = keys

    raw_base = jnp.arange(1, ex.NS + 1, dtype=I32) * min(16, max(1, ex.ctx // 4))
    base_pos = raw_base % max(1, ex.ctx - ex.T + 1)
    pos = (
        base_pos
        if ex.T == 1
        else (base_pos[:, None] + jnp.arange(ex.T, dtype=I32)[None, :]).reshape(ex.B)
    )
    hidden = jax.random.normal(k_hid, (ex.B, int(geom.H)), dtype=BF16) * 0.1
    w_log = (
        random_spec_logical_weights(k_w, model_spec, ex)
        if logical_weights is None
        else dict(logical_weights)
    )

    logical_states: dict[str, Any] = {}
    for k_m, mod in zip(k_mods, mods):
        n_l = counts[mod.name]
        mod_st = dict(mod.init_logical_states(k_m, geom, ex, n_l))
        for sd in mod.states(geom, ex):
            if sd.name in (POOL_STATE_NAME, "page_table") or sd.name in mod_st:
                continue
            sh = (ex.R, n_l, *sd.shape) if sd.per_layer else (ex.R, *sd.shape)
            mod_st[sd.name] = jnp.zeros(sh, dtype=sd.dtype)
        logical_states.update(mod_st)
    return pos, hidden, w_log, logical_states


def pack_spec_inputs(
    pos: jax.Array,
    hidden: jax.Array,
    logical_weights: Mapping[str, Any],
    logical_states: Mapping[str, Any],
    model_spec: ModelSpec,
    ex: ExecSpec,
    *,
    mesh: Any = None,
    pre_norm: Any = None,
    post_norm: Any = None,
    final_norm: Any = None,
) -> tuple[jax.Array, jax.Array, dict[str, Any], dict[str, Any]]:
    """Pack logical weights and states for a `ModelSpec` into megakernel layout."""
    geom = model_spec.config
    counts = _module_layer_counts(model_spec, int(geom.L))
    R, B, M = ex.R, ex.B, ex.M
    hid_pad = jnp.pad(hidden[:B], ((0, M - B), (0, 0)))
    hid_mk = jnp.tile(hid_pad[None, :, :], (R, 1, 1)).reshape(R * M, int(geom.H))
    weights_mk = pack_spec_logical_weights(
        model_spec,
        ex,
        logical_weights,
        pre_norm=pre_norm,
        post_norm=post_norm,
        final_norm=final_norm,
    )

    states_mk: dict[str, Any] = {}
    for mod in model_spec.all_modules():
        if counts.get(mod.name, 0) > 0:
            states_mk.update(mod.pack_logical_states(logical_states, geom, ex))
            for sd in mod.states(geom, ex):
                if sd.name not in states_mk and sd.name in logical_states:
                    states_mk[sd.name] = kernel.fold(logical_states[sd.name])

    if mesh is not None:
        rep, tp = NamedSharding(mesh, P()), NamedSharding(mesh, P("tp"))
        pos, hid_mk = jax.device_put(pos, rep), jax.device_put(hid_mk, tp)

        def _put(d: dict[str, Any]) -> dict[str, Any]:
            return {
                k: tuple(jax.device_put(x, tp) for x in v)
                if isinstance(v, tuple)
                else jax.device_put(v, tp)
                for k, v in d.items()
            }

        weights_mk, states_mk = _put(weights_mk), _put(states_mk)
    return pos, hid_mk, weights_mk, states_mk


__all__ = [
    "coerce_canonical_hf_entry",
    "draw_hf_param",
    "pack_spec_inputs",
    "random_spec_inputs",
    "random_spec_logical_weights",
    "shard_eplb_hf_params",
]
