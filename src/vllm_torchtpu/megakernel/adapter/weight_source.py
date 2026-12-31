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
"""Generic vLLM weight source (`VLLMWeightSource`, `load_vllm_weights`).

Walks live vLLM decoder backbones via `megakernel.core.weights.load_weights`:
- Routed experts (`ex.stack_e=False`) pass through their 3D `Parameter` base
  buffers zero-copy for `megakernel.core.kernel.make_step` (bitcastable unpack).
- Non-expert weights stack into contiguous, exact-storage base buffers so
  `torch_tpu` avoids per-step `tt_jit_execute_as_strided` copies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import jax.numpy as jnp
import torch
import torch.nn.functional as F

from vllm_torchtpu.megakernel.adapter.backbone import find_backbone

if TYPE_CHECKING:
    from vllm_torchtpu.megakernel.core.decls import HFParamDecl, VLLMAlias
    from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
    from vllm_torchtpu.megakernel.core.weights import ArrayOps


# Copies of `vllm_torchtpu.layers.adapter.linear_common` layout markers
# (cannot be imported here without crossing the adapter import boundary;
# parity is pinned by `test_weight_source.py`).
WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"

# Float8 dtypes materialized through bfloat16 in `_fresh_buffer` (matching
# `vllm_torchtpu.utils.fresh_buffer`; torch_tpu has no float8 `add` kernel).
_FLOAT8_DTYPES = frozenset(
    {
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e8m0fnu,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    }
)


_TORCH_DTYPE_MAP: dict[Any, torch.dtype] = {
    jnp.dtype(jnp.float8_e4m3fn): torch.float8_e4m3fn,
    jnp.dtype(jnp.bfloat16): torch.bfloat16,
    jnp.dtype(jnp.float32): torch.float32,
    jnp.dtype(jnp.int32): torch.int32,
}


def _to_torch_dtype(dtype: Any) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    return _TORCH_DTYPE_MAP[jnp.dtype(dtype)]


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"megakernel.adapter.weight_source: {msg}")


def _is_owned_buffer(x: torch.Tensor) -> bool:
    """True if `x` is a contiguous, zero-offset base buffer of its storage."""
    if x._is_view() or x.storage_offset() != 0 or not x.is_contiguous():
        return False
    return x.untyped_storage().nbytes() == x.numel() * x.element_size()


def _fresh_buffer(x: torch.Tensor, *, force_tpu_op: bool = False) -> torch.Tensor:
    """Inlined `vllm_torchtpu.utils.fresh_buffer` (keeps adapter import-portable).

    On TPU, `torch.empty(...).copy_(x)` or a plain `clone()` of a view may
    alias the view's base storage and trigger per-step `tt_jit_as_strided`
    programs; a real op (bfloat16 round-trip for float8, `+ 0` otherwise)
    forces a fresh device buffer of `x`'s logical shape. `force_tpu_op` is
    test-only to exercise the TPU materialization branch on CPU.

    TODO: replace with a plain clone (and drop `_is_owned_buffer` /
    `_FLOAT8_DTYPES`) once the pinned torch_tpu has the fix for
    https://github.com/google-pytorch/torch_tpu/issues/7425.
    """
    out = torch.clone(x, memory_format=torch.contiguous_format)
    if force_tpu_op or out.device.type == "tpu":
        if out.dtype in _FLOAT8_DTYPES:
            out = out.to(torch.bfloat16).to(out.dtype)
        else:
            out = out + 0
    return out


def _own(x: torch.Tensor) -> torch.Tensor:
    """Return `x` as a contiguous base buffer owning its exact storage."""
    if _is_owned_buffer(x):
        return x
    return _fresh_buffer(x)


def _stack(xs: Sequence[torch.Tensor]) -> torch.Tensor:
    """`torch.stack(xs, 0)` that returns a base buffer instead of a view."""
    return torch.cat([x.unsqueeze(0) for x in xs], dim=0)


class TorchArrayOps:
    """`ArrayOps` implementation backed by `torch.Tensor`."""

    def __init__(self, device: torch.device | None = None) -> None:
        self._dev = device

    def slice_axis(
        self, x: torch.Tensor, axis: int, start: int, stop: int
    ) -> torch.Tensor:
        ax = axis % x.ndim
        if start == 0 and stop == x.shape[ax]:
            return x
        return x.narrow(ax, start, stop - start)

    def concat(self, xs: Sequence[torch.Tensor], axis: int) -> torch.Tensor:
        return torch.cat(list(xs), dim=axis)

    def reshape(self, x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        return x.view(*shape) if x.is_contiguous() else x.reshape(*shape)

    def transpose(self, x: torch.Tensor, perm: tuple[int, ...]) -> torch.Tensor:
        return x.permute(*perm)

    def pad(
        self, x: torch.Tensor, pad_widths: Sequence[tuple[int, int]]
    ) -> torch.Tensor:
        torch_pad: list[int] = []
        for before, after in reversed(pad_widths):
            torch_pad.extend((before, after))
        if not any(torch_pad):
            return x
        if x.dtype == torch.float8_e4m3fn:
            x_u8 = (x if (x.ndim == 0 or x.stride(-1) == 1) else x.contiguous()).view(
                torch.uint8
            )
            return F.pad(x_u8, tuple(torch_pad), value=0).view(torch.float8_e4m3fn)
        return F.pad(x, tuple(torch_pad), value=0)

    def cast(self, x: torch.Tensor, dtype: Any) -> torch.Tensor:
        td = _to_torch_dtype(dtype)
        return x if x.dtype == td else x.to(td)

    def is_fp8(self, x: torch.Tensor) -> bool:
        return x.dtype == torch.float8_e4m3fn

    def dequantize(
        self, x: torch.Tensor, scale: torch.Tensor, dtype: Any
    ) -> torch.Tensor:
        return (x.float() * scale.float()).to(_to_torch_dtype(dtype))

    def quantize_fp8(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_nk_f32 = x.transpose(0, 1).float()
        amax = w_nk_f32.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax == 0.0, torch.ones_like(amax), amax * (1.0 / 448.0))
        w_fp8_kn = (
            (w_nk_f32 / scale)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .transpose(0, 1)
            .contiguous()
        )
        return w_fp8_kn, scale.squeeze(-1).float().contiguous()

    def zeros(self, shape: tuple[int, ...], dtype: Any) -> torch.Tensor:
        return torch.zeros(shape, dtype=_to_torch_dtype(dtype), device=self._dev)

    def stack_layers(self, xs: Sequence[torch.Tensor]) -> torch.Tensor:
        return _stack(xs)

    def own(self, x: torch.Tensor) -> torch.Tensor:
        return _own(x)


def _orient_2d_kn(
    w: torch.Tensor,
    explicit_flip: bool | None,
    source_name: str,
    valid_k: set[int],
    valid_n: set[int],
) -> torch.Tensor:
    """Orient a 2D weight tensor `w` to `[K, N]` layout, raising on ambiguity."""
    r0, r1 = w.shape[0], w.shape[1]
    if explicit_flip is True and r0 in valid_k and r1 in valid_n:
        return w
    if explicit_flip is False and r0 in valid_n and r1 in valid_k:
        return w.transpose(0, 1)
    if r0 == r1 and r0 in valid_k and r1 in valid_n:
        raise ValueError(
            f"Ambiguous square weight shape {tuple(w.shape)} for {source_name!r} "
            f"without explicit {WEIGHT_FLIPPED_ATTR!r} or {KEEP_VLLM_LAYOUT_ATTR!r} "
            "attribute"
        )
    if r0 in valid_k and r1 in valid_n:
        return w
    if r0 in valid_n and r1 in valid_k:
        return w.transpose(0, 1)
    raise ValueError(
        f"Unexpected weight shape {tuple(w.shape)} for {source_name!r}; "
        f"expected K in {sorted(valid_k)}, N in {sorted(valid_n)}"
    )


def _explicit_flip_attr(
    val: Any, parent: Any, alias: VLLMAlias, *, is_direct_tensor: bool
) -> bool | None:
    """Resolve explicit 2D weight orientation from layout markers on a projection.

    `WEIGHT_FLIPPED_ATTR` takes precedence; if unset and `KEEP_VLLM_LAYOUT_ATTR`
    is truthy (e.g. GDN `in_proj_qkvz`), the weight stays in vLLM `[N, K]`
    layout (`explicit_flip=False`).
    """
    objs = (val, parent) if is_direct_tensor else (val,)
    for obj in objs:
        flipped = getattr(obj, WEIGHT_FLIPPED_ATTR, None)
        if flipped is not None:
            return bool(flipped)
    for obj in objs:
        if getattr(obj, KEEP_VLLM_LAYOUT_ATTR, False):
            return False
    return alias.flipped if is_direct_tensor else None


def _unwrap_experts(experts: Any) -> Any:
    routed = getattr(experts, "routed_experts", None)
    return experts if routed is None else routed


def _find_routed_experts(mlp: Any) -> Any | None:
    experts = getattr(mlp, "experts", None)
    target = mlp if experts is None else _unwrap_experts(experts)
    if hasattr(target, "w13_weight") and hasattr(target, "w2_weight"):
        return target
    return None


def get_routed_experts(mlp: Any) -> Any:
    """Locate both expert weights on a direct module or a wrapped vLLM MLP."""
    target = _find_routed_experts(mlp)
    _need(
        target is not None,
        f"cannot locate routed experts (w13_weight/w2_weight) on {type(mlp).__name__}",
    )
    return target


def _get_attr_or_scale_variant(obj: Any, leaf: str) -> tuple[str, Any] | None:
    base = leaf.removesuffix("_inv")
    names: tuple[str, ...] = (leaf,)
    if base.endswith("_scale"):
        inv = f"{base}_inv"
        names = (inv, base) if leaf == inv else (base, inv)
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return name, val
    return None


def _expert_scale(
    scale: torch.Tensor, weight: torch.Tensor, source: str
) -> torch.Tensor:
    ew, _, width = weight.shape
    _need(
        scale.ndim >= 2
        and scale.shape[0] == ew
        and scale.shape[-1] == width
        and scale.numel() == ew * width,
        f"Expert scale for {source!r} has shape {tuple(scale.shape)}, expected "
        f"per-channel with leading EW={ew}, trailing {width}, numel={ew * width}",
    )
    return scale.reshape(ew, width)


def _walk_attr(root: Any, dotted: str) -> tuple[Any, str, Any] | None:
    """Resolve `dotted` path on `root` into `(parent_obj, leaf_name, leaf_val)`."""
    parts = dotted.split(".")
    leaf = parts[-1]
    cur = root
    for attr in parts[:-1]:
        if attr == "experts":
            cur = _find_routed_experts(cur)
            if leaf.endswith("_scale"):
                leaf = f"{leaf}_inv"
        else:
            cur = getattr(cur, attr, None)
        if cur is None:
            return None
    found = _get_attr_or_scale_variant(cur, leaf)
    if found is None:
        return None
    actual_leaf, val = found
    return cur, actual_leaf, val


class VLLMWeightSource:
    """`WeightSource` backed by a live vLLM decoder `backbone` (`layers` + `norm`)."""

    def __init__(
        self, backbone: Any, g: Any, *, device: torch.device | None = None
    ) -> None:
        self._backbone = backbone
        self._dev = device
        if g is not None:
            _need(
                len(self._backbone.layers) == g.L,
                f"expected {g.L} layers, got {len(self._backbone.layers)}",
            )
            if self._dev is None:
                self._dev = backbone.norm.weight.device
        self._ops = TorchArrayOps(device=self._dev)

    @classmethod
    def from_layers(
        cls, layers: Sequence[Any], *, device: torch.device | None = None
    ) -> VLLMWeightSource:
        """Resolve aliases on a sequence of layers without requiring a final norm."""
        return cls(SimpleNamespace(layers=layers), None, device=device)

    @property
    def ops(self) -> ArrayOps:
        return self._ops

    def has_layer_alias(self, lyr: int, ord_idx: int, source_name: str) -> bool:
        del ord_idx
        res = _walk_attr(self._backbone.layers[lyr], source_name)
        if res is None:
            return False
        _, _, val = res
        return isinstance(val, torch.Tensor) or isinstance(
            getattr(val, "weight", None), torch.Tensor
        )

    def has_layer_param(self, lyr: int, ord_idx: int, param_name: str) -> bool:
        return self.has_layer_alias(lyr, ord_idx, param_name)

    def _read_scale(
        self,
        layer: Any,
        proj_or_parent: Any,
        alias: VLLMAlias,
        *,
        is_direct_tensor: bool = False,
    ) -> torch.Tensor | None:
        if alias.scale_source is not None:
            res = _walk_attr(layer, alias.scale_source)
            if res is not None and isinstance(res[2], torch.Tensor):
                return res[2].data
        if not is_direct_tensor and hasattr(proj_or_parent, "weight"):
            for s_attr in ("weight_scale_inv", "weight_scale"):
                s = getattr(proj_or_parent, s_attr, None)
                if s is not None and isinstance(s, torch.Tensor):
                    return s.data
        return None

    def resolve_alias(
        self,
        lyr: int,
        ord_idx: int,
        alias: VLLMAlias,
        target_decls: Sequence[HFParamDecl],
        scale_decls: Mapping[str, HFParamDecl],
        *,
        R: int,
        tp_rank: int,
        fuse_groups: Mapping[str, tuple[str, ...]] | None = None,
    ) -> dict[str, Any]:
        from vllm_torchtpu.megakernel.core.weights import (
            slice_alias_targets,
            target_axis_widths,
        )

        del ord_idx
        layer = self._backbone.layers[lyr]
        res = _walk_attr(layer, alias.source)
        _need(res is not None, f"Layer {lyr}: missing {alias.source!r}")
        assert res is not None
        parent, _, val = res
        is_direct_tensor = isinstance(val, torch.Tensor)
        proj_obj = parent if is_direct_tensor else val
        weight = val if is_direct_tensor else getattr(val, "weight", None)
        if weight is None or not isinstance(weight, torch.Tensor):
            raise ValueError(f"Layer {lyr}: expected tensor for {alias.source!r}")
        d0 = target_decls[0]
        s_buf: torch.Tensor | None = None
        is_expert = d0.transform.expert_axis == 0
        w = weight if is_expert else weight.detach()
        if self._dev is None:
            self._dev = w.device
            self._ops._dev = w.device
        if is_expert:
            _need(w.ndim == 3, f"{alias.source} must be 3D, got shape {tuple(w.shape)}")
            _need(
                w.is_contiguous(),
                "expert weights must be contiguous for zero-copy views",
            )
            _need(
                w.storage_offset() == 0, "expert weights must have zero storage offset"
            )
            _need(
                _is_owned_buffer(w),
                f"{alias.source} must be an owned base buffer (not a view or "
                "oversized storage) for zero-copy passthrough",
            )
            _need(
                w.dtype in (torch.float8_e4m3fn, torch.bfloat16),
                f"{alias.source} dtype {w.dtype} must be float8_e4m3fn or bfloat16",
            )
            # bf16 (unquantized) experts carry no scale; fp8 experts must.
            if self._ops.is_fp8(w):
                s_raw = self._read_scale(
                    layer, proj_obj, alias, is_direct_tensor=is_direct_tensor
                )
                _need(
                    s_raw is not None,
                    f"FP8 expert weight {alias.source!r} is missing its scale "
                    "(per-channel weight_scale / weight_scale_inv)",
                )
                assert s_raw is not None
                s_buf = _expert_scale(s_raw, w, alias.source).float()
            else:
                # Bind live 3D bf16 fused expert Parameters directly (like fp8)
                # when already sharded and target dtypes match, avoiding the
                # slice + concat copy into a new HBM buffer.
                f_grp = d0.transform.fuse_into
                if (
                    alias.already_sharded
                    and not alias.scale_targets
                    and f_grp is not None
                    and fuse_groups is not None
                    and tuple(d.name for d in target_decls) == fuse_groups.get(f_grp)
                    and all(
                        d.transform.pad is None and _to_torch_dtype(d.dtype) == w.dtype
                        for d in target_decls
                    )
                ):
                    split_axis = (
                        alias.shard_axis if alias.shard_axis is not None else -1
                    )
                    norm_ax = split_axis % w.ndim
                    exp_w = sum(
                        target_axis_widths(d, R, split_axis)[1] for d in target_decls
                    )
                    _need(
                        w.shape[norm_ax] == exp_w,
                        f"Alias {alias.source!r} (already_sharded=True) axis "
                        f"{split_axis} width {w.shape[norm_ax]} != expected {exp_w}",
                    )
                    return {f_grp: w}
            w_buf = w
        elif len(target_decls) == 1 and len(d0.shape) == 1:
            w_buf = w.reshape(-1)
        elif w.ndim == 2 and not d0.transform.flatten_tail:
            k_full, k_shard = target_axis_widths(d0, R, 0)
            valid_k = {k_full, k_shard}
            n_widths = [target_axis_widths(d, R, -1) for d in target_decls]
            valid_n = {
                sum(fw for fw, _ in n_widths),
                sum(sw for _, sw in n_widths),
            }
            explicit_flip = _explicit_flip_attr(
                val, parent, alias, is_direct_tensor=is_direct_tensor
            )
            w_kn = _orient_2d_kn(w, explicit_flip, alias.source, valid_k, valid_n)

            if w_kn.dtype in _FLOAT8_DTYPES or w_kn.dtype == torch.int8:
                s_raw = self._read_scale(
                    layer, proj_obj, alias, is_direct_tensor=is_direct_tensor
                )
                _need(
                    s_raw is not None,
                    f"Quantized {w_kn.dtype} projection {alias.source!r} "
                    "is missing weight_scale",
                )
                assert s_raw is not None
                exp_n = w_kn.shape[1]
                _need(
                    s_raw.numel() == exp_n,
                    f"weight_scale for {alias.source!r} ({w_kn.dtype}) has shape "
                    f"{tuple(s_raw.shape)} ({s_raw.numel()} elems), expected {exp_n}",
                )
                s_vec = s_raw.float().reshape(exp_n).contiguous()
                if w_kn.dtype == torch.float8_e4m3fn:
                    s_buf = s_vec
                else:
                    # Dequantize per-channel int8 / non-e4m3 float8 linears
                    # before `slice_alias_targets` so their scale is not dropped.
                    w_kn = w_kn.float() * s_vec.reshape(1, exp_n)
            w_buf = w_kn.contiguous()
        else:
            w_buf = w

        return slice_alias_targets(
            self._ops,
            alias,
            w_buf,
            s_buf,
            target_decls,
            scale_decls,
            R=R,
            tp_rank=tp_rank,
            fuse_groups=fuse_groups,
        )

    def read_model_param(self, decl: HFParamDecl, *, R: int, tp_rank: int) -> Any:
        from vllm_torchtpu.megakernel.core.decls import VLLMAlias
        from vllm_torchtpu.megakernel.core.weights import slice_alias_targets

        candidates: list[tuple[str, VLLMAlias]] = [
            (al.source, al) for al in decl.vllm_aliases
        ]
        candidates.append(
            (
                decl.hf_name,
                VLLMAlias(
                    source=decl.hf_name,
                    targets=(decl.name,),
                    shard_axis=decl.transform.shard_axis,
                    already_sharded=False,
                    already_fp8=False,
                    flipped=False,
                ),
            )
        )
        for cand, matched_alias in candidates:
            paths = (
                (cand, cand.removeprefix("model."))
                if cand.startswith("model.")
                else (cand,)
            )
            for path in paths:
                res = _walk_attr(self._backbone, path)
                if res is not None:
                    val = res[2]
                    raw_t = (
                        val
                        if isinstance(val, torch.Tensor)
                        else getattr(val, "weight", None)
                    )
                    if not isinstance(raw_t, torch.Tensor):
                        continue
                    t = cast(torch.Tensor, raw_t).detach()
                    if self._dev is None:
                        self._dev = t.device
                        self._ops._dev = t.device
                    if decl.transform.shard_axis is not None:
                        res_slice = slice_alias_targets(
                            self._ops,
                            matched_alias,
                            t,
                            None,
                            (decl,),
                            {},
                            R=R,
                            tp_rank=tp_rank,
                        )[decl.name]
                        t_shape = tuple(res_slice.shape)
                        sh_ax = decl.transform.shard_axis % len(decl.shape)
                        exp_shape = tuple(
                            d // R if ax == sh_ax else d
                            for ax, d in enumerate(decl.shape)
                        )
                        _need(
                            t_shape == exp_shape,
                            f"Model parameter {decl.name!r} shard has shape "
                            f"{t_shape}, expected {exp_shape}",
                        )
                        return res_slice
                    t_shape = tuple(t.shape)
                    _need(
                        t_shape == decl.shape,
                        f"Model parameter {decl.name!r} has shape {t_shape}, "
                        f"expected {decl.shape}",
                    )
                    return t
        raise ValueError(f"Cannot resolve model parameter {decl.name!r} on backbone")

    def read_layer_ecopy(
        self,
        lyr: int,
        g: Any,
        ex: ExecSpec,
        *,
        expert_placement: Any = None,
        experts_path: str = "mlp.experts",
    ) -> torch.Tensor | None:
        from .weight_collector import extract_ecopy_layer

        return extract_ecopy_layer(
            lyr,
            self._backbone.layers[lyr],
            g,
            ex,
            self._dev,
            expert_placement=expert_placement,
            experts_path=experts_path,
        )

    def supports_passthrough(self) -> bool:
        return True


def load_vllm_weights(
    model_def: Any,
    backbone: Any,
    ex: ExecSpec,
    *,
    g: Any = None,
    tp_rank: int = 0,
    expert_placement: Any = None,
) -> dict[str, Any]:
    """Extract and pack all layers of `backbone` via `load_weights`."""
    from vllm_torchtpu.megakernel.core.weights import (
        load_weights,
        resolve_spec_and_norms,
    )

    _, geom, _, _, _ = resolve_spec_and_norms(model_def, ex, g=g)
    source = VLLMWeightSource(backbone, geom)
    return load_weights(
        model_def,
        ex,
        source,
        g=geom,
        tp_rank=tp_rank,
        expert_placement=expert_placement,
    )


__all__ = [
    "KEEP_VLLM_LAYOUT_ATTR",
    "WEIGHT_FLIPPED_ATTR",
    "TorchArrayOps",
    "VLLMWeightSource",
    "find_backbone",
    "get_routed_experts",
    "load_vllm_weights",
]
