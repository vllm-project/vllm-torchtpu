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
"""In-graph RoPE specification, registry, evaluator, cache stand-in, and Tier-1 mixin.

Tier 1 (`layers/adapter/rotary_embedding.py`, `mla_attention_op.py`) mixes in
`Tier1InGraphRopeMixin` to install a 0-row `_compute_cos_sin_cache` stub and a
`RopeInGraphSpec` + zero-HBM `InGraphCosSinCache` at `__init__` time. The
post-load sweep for plain `nn.Module` rotary classes and export recovery lives
in `vllm_torchtpu.rope_patch`.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensor
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers import rotary_embedding as upstream
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.layers.rotary_embedding.ernie45_vl_rope import (
    Ernie4_5_VLRotaryEmbedding,
)

from vllm_torchtpu import rope_in_graph_flag
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass(frozen=True)
class CosSinSegment:
    """Rows `[start, start + length)` of a cache: `[cos | sin](p * inv_freq) * mscale`.

    `p` counts from 0 at `start`; `inv_freq` holds one value per frequency.
    """

    start: int
    length: int
    inv_freq: tuple[float, ...]
    mscale: float = 1.0


@dataclasses.dataclass(frozen=True)
class RopeInGraphSpec:
    """Analytical in-graph specification for a rotary embedding module."""

    segments: tuple[CosSinSegment, ...]
    num_rows: int
    rotary_dim: int
    cache_dtype: torch.dtype
    match_query_dtype: bool = True
    is_neox_style: bool = True
    is_mrope: bool = False
    dim_modalities: tuple[int, ...] | None = None


@dataclasses.dataclass(frozen=True)
class RopeClassEntry:
    """How one upstream rotary class is computed in-graph."""

    # None: out of scope, the class keeps its table and forward.
    build_spec: Callable[[Any], RopeInGraphSpec | None] | None = None
    # Which OOT wrapper converts it at __init__; None: post-load sweep only.
    tier1: Literal["static", "mrope", "custom_op"] | None = None
    # M-RoPE only: (module, rotary_dim // 2) -> per-frequency modality.
    dim_modalities: Callable[[Any, int], tuple[int, ...] | None] | None = None


def mrope_aliases(mrope_cls: type) -> tuple[type, ...]:
    """Both `MRotaryEmbedding` and any plugin subclass alias replacing it."""
    return tuple(
        dict.fromkeys(
            (
                mrope_cls,
                *(c for c in mrope_cls.__mro__ if c.__name__ == "MRotaryEmbedding"),
            )
        )
    )


def unwrap_oot_rope_class(cls: type) -> type:
    """Unwraps one registered OOT `CustomOp` subclass layer to its upstream base."""
    for base in cls.__bases__:
        if op_registry_oot.get(base.__name__) is cls:
            return base
    return cls


def to_f32_tuple(inv_freq: torch.Tensor) -> tuple[float, ...]:
    """Returns `inv_freq` flattened to a tuple of its fp32 values."""
    return tuple(float(x) for x in inv_freq.detach().cpu().float().flatten().tolist())


def _scaled_num_rows(max_position_embeddings: int, scaling_factor: float) -> int:
    return max(0, math.ceil(float(max_position_embeddings) * float(scaling_factor)))


def _is_power_of_two(val: float) -> bool:
    return math.isfinite(val) and val > 0.0 and math.frexp(val)[0] == 0.5


def _section_to_modalities(
    section: Sequence[int],
    half: int,
    *,
    interleaved: bool,
) -> tuple[int, ...]:
    if interleaved:
        out_interleaved: list[int] = []
        for ch in range(half):
            if ch % 3 == 1 and ch < int(section[1]) * 3:
                out_interleaved.append(1)
            elif ch % 3 == 2 and len(section) > 2 and ch < int(section[2]) * 3:
                out_interleaved.append(2)
            else:
                out_interleaved.append(0)
        return tuple(out_interleaved)
    out_contig: list[int] = []
    for mod_idx, count in enumerate(section):
        out_contig.extend([mod_idx] * int(count))
    return tuple(out_contig)


def _mrope_section_modalities(rope: Any, half: int) -> tuple[int, ...] | None:
    sec = rope.mrope_section
    if not sec or len(sec) > 3 or sum(int(x) for x in sec) != half:
        return None
    interleaved = bool(rope.mrope_interleaved)
    if interleaved and len(sec) < 2:
        return None
    return _section_to_modalities(sec, half, interleaved=interleaved)


def _mrope_dim_modalities(rope: Any, half: int) -> tuple[int, ...] | None:
    mrope_dim = getattr(rope, "mrope_dim", None)
    return tuple(int(x) for x in mrope_dim[:half]) if mrope_dim is not None else None


def _ernie_modalities(rope: Any, half: int) -> tuple[int, ...] | None:
    sec = rope.mrope_section
    if not sec or len(sec) != 3:
        return None
    sec_h, sec_w, sec_t = int(sec[0]), int(sec[1]), int(sec[2])
    if sec_h != sec_w or sec_h + sec_w + sec_t != half:
        return None
    return tuple(([1, 2] * sec_h) + ([0] * sec_t))


def _bailing_modalities(rope: Any, half: int) -> tuple[int, ...] | None:
    spatial = int(rope.spatial_size)
    return tuple(
        [1 if i % 2 == 0 else 2 for i in range(spatial)] + [0] * (half - spatial)
    )


def compute_mrope_dim_modalities(module: nn.Module) -> tuple[int, ...] | None:
    """Returns the per-frequency modality `{0, 1, 2}` for `[3, N]` M-RoPE positions."""
    half = int(getattr(module, "rotary_dim", 0)) // 2
    if half <= 0:
        return None

    if isinstance(module, RotaryEmbeddingBase):
        entry = registry_entry(module)
        if entry is not None and entry.dim_modalities is not None:
            return entry.dim_modalities(module, half)
        return None

    mrope_dim = _mrope_dim_modalities(module, half)
    if mrope_dim is not None:
        return mrope_dim

    mrope_section = getattr(module, "mrope_section", None)
    if not mrope_section:
        return None
    interleaved = bool(getattr(module, "mrope_interleaved", False))
    if interleaved and len(mrope_section) < 2:
        return None
    return _section_to_modalities(mrope_section, half, interleaved=interleaved)


def _one_segment_spec(
    rope: Any,
    inv_freq: torch.Tensor,
    num_rows: int,
    *,
    mscale: float = 1.0,
    match_query_dtype: bool = True,
    cache_dtype: torch.dtype | None = None,
    is_mrope: bool = False,
    dim_modalities: tuple[int, ...] | None = None,
) -> RopeInGraphSpec:
    return RopeInGraphSpec(
        segments=(CosSinSegment(0, num_rows, to_f32_tuple(inv_freq), mscale),),
        num_rows=num_rows,
        rotary_dim=int(rope.rotary_dim),
        cache_dtype=rope.dtype if cache_dtype is None else cache_dtype,
        match_query_dtype=match_query_dtype,
        is_neox_style=bool(rope.is_neox_style),
        is_mrope=is_mrope,
        dim_modalities=dim_modalities,
    )


def _base_spec(rope: Any) -> RopeInGraphSpec:
    return _one_segment_spec(
        rope,
        rope._compute_inv_freq(rope.base),
        int(rope.max_position_embeddings),
    )


def _linear_spec(rope: Any) -> RopeInGraphSpec | None:
    # XLA's AlgebraicSimplifier rewrites `p / sf` to `p * (1 / sf)`, which is
    # only bit-exact when `sf` is a positive power of two. For a power of two,
    # `(p / sf) * f == p * (f / sf)` in float32, so the factor is folded into
    # the constants; non-power-of-two factors keep the precomputed table.
    if not all(_is_power_of_two(float(sf)) for sf in rope.scaling_factors):
        return None
    base_inv = rope._compute_inv_freq(rope.base)
    segs: list[CosSinSegment] = []
    offset = 0
    for sf in rope.scaling_factors:
        sf_f = float(sf)
        seg_len = _scaled_num_rows(rope.max_position_embeddings, sf_f)
        segs.append(CosSinSegment(offset, seg_len, to_f32_tuple(base_inv / sf_f)))
        offset += seg_len
    return RopeInGraphSpec(
        segments=tuple(segs),
        num_rows=offset,
        rotary_dim=int(rope.rotary_dim),
        cache_dtype=rope.dtype,
        match_query_dtype=True,
        is_neox_style=bool(rope.is_neox_style),
    )


def _dynamic_ntk_spec(rope: Any) -> RopeInGraphSpec:
    rotary_dim = int(rope.rotary_dim)
    sf_f = float(rope.scaling_factor)
    scaled_base = float(rope.base) * (
        (sf_f * float(rope.max_position_embeddings) / float(rope.max_trained_positions))
        - (sf_f - 1.0)
    ) ** (float(rotary_dim) / (float(rotary_dim) - 2.0))
    return _one_segment_spec(
        rope,
        rope._compute_inv_freq(scaled_base),
        int(rope.max_position_embeddings),
    )


def _ntk_alpha_spec(rope: Any) -> RopeInGraphSpec:
    rotary_dim = int(rope.rotary_dim)
    scaled_base = float(rope.base) * (
        float(rope.scaling_alpha) ** (float(rotary_dim) / (float(rotary_dim) - 2.0))
    )
    return _one_segment_spec(
        rope,
        rope._compute_inv_freq(scaled_base),
        int(rope.max_position_embeddings),
    )


def _yarn_spec(
    rope: Any,
    *,
    match_query_dtype: bool = True,
    cache_dtype: torch.dtype | None = None,
) -> RopeInGraphSpec:
    num_rows = _scaled_num_rows(rope.max_position_embeddings, rope.scaling_factor)
    return _one_segment_spec(
        rope,
        rope._compute_inv_freq(rope.scaling_factor),
        num_rows,
        mscale=float(rope.mscale),
        match_query_dtype=match_query_dtype,
        cache_dtype=cache_dtype,
    )


def longrope_segments(rope: Any) -> tuple[CosSinSegment, CosSinSegment]:
    """Returns the `(short, long)` `CosSinSegment` pair for a LongRoPE module."""
    short_len = int(rope.original_max_position_embeddings)
    long_len = int(rope.max_position_embeddings)
    short_inv = to_f32_tuple(rope._compute_inv_freq(rope.short_factor))
    long_inv = to_f32_tuple(rope._compute_inv_freq(rope.long_factor))
    short_mscale = float(getattr(rope, "short_mscale", 1.0) or 1.0)
    long_mscale = float(getattr(rope, "long_mscale", 1.0) or 1.0)
    return (
        CosSinSegment(0, short_len, short_inv, short_mscale),
        CosSinSegment(short_len, long_len, long_inv, long_mscale),
    )


def _longrope_spec(rope: Any) -> RopeInGraphSpec:
    short_seg, long_seg = longrope_segments(rope)
    return RopeInGraphSpec(
        segments=(short_seg, long_seg),
        num_rows=short_seg.length + long_seg.length,
        rotary_dim=int(rope.rotary_dim),
        cache_dtype=rope.long_short_cos_sin_cache.dtype,
        match_query_dtype=False,
        is_neox_style=True,
    )


def _mrope_spec(
    rope: Any,
    *,
    match_query_dtype: bool,
    sectionless_ok: bool = False,
    yarn_ok: bool = False,
) -> RopeInGraphSpec | None:
    if yarn_ok and rope.scaling_factor is not None:
        inv = rope._compute_inv_freq(rope.scaling_factor)
        num_rows = _scaled_num_rows(rope.max_position_embeddings, rope.scaling_factor)
        mscale = float(rope.mscale)
    else:
        inv = rope._compute_inv_freq(rope.base)
        num_rows = int(rope.max_position_embeddings)
        mscale = 1.0
    dim_mods = compute_mrope_dim_modalities(rope)
    if dim_mods is None and (not sectionless_ok or bool(rope.mrope_section)):
        return None
    return _one_segment_spec(
        rope,
        inv,
        num_rows,
        mscale=mscale,
        match_query_dtype=match_query_dtype,
        is_mrope=True,
        dim_modalities=dim_mods,
    )


@functools.cache
def _build_registry(mrope_cls: type) -> Mapping[type, RopeClassEntry]:
    mrope_entry = RopeClassEntry(
        build_spec=functools.partial(
            _mrope_spec, match_query_dtype=True, sectionless_ok=True, yarn_ok=True
        ),
        tier1="mrope",
        dim_modalities=_mrope_section_modalities,
    )
    entries: dict[type, RopeClassEntry] = {
        upstream.RotaryEmbedding: RopeClassEntry(build_spec=_base_spec, tier1="static"),
        upstream.Llama3RotaryEmbedding: RopeClassEntry(
            build_spec=_base_spec, tier1="static"
        ),
        upstream.Gemma4RotaryEmbedding: RopeClassEntry(
            build_spec=_base_spec, tier1="static"
        ),
        upstream.NTKScalingRotaryEmbedding: RopeClassEntry(
            build_spec=_base_spec, tier1="static"
        ),
        upstream.LinearScalingRotaryEmbedding: RopeClassEntry(
            build_spec=_linear_spec, tier1="static"
        ),
        upstream.DynamicNTKScalingRotaryEmbedding: RopeClassEntry(
            build_spec=_dynamic_ntk_spec, tier1="static"
        ),
        upstream.DynamicNTKAlphaRotaryEmbedding: RopeClassEntry(
            build_spec=_ntk_alpha_spec, tier1="static"
        ),
        upstream.YaRNScalingRotaryEmbedding: RopeClassEntry(
            build_spec=_yarn_spec, tier1="static"
        ),
        upstream.DeepseekScalingRotaryEmbedding: RopeClassEntry(
            build_spec=functools.partial(_yarn_spec, match_query_dtype=False),
            tier1="custom_op",
        ),
        # DeepseekV4ScalingRotaryEmbedding keeps cos_sin_cache in fp32
        # regardless of `rope.dtype`; DSv4 compressor, indexer, and
        # attention wrappers read it via `cos_sin_cache.index_select`.
        upstream.DeepseekV4ScalingRotaryEmbedding: RopeClassEntry(
            build_spec=functools.partial(
                _yarn_spec, match_query_dtype=False, cache_dtype=torch.float32
            ),
            tier1="custom_op",
        ),
        upstream.Phi3LongRoPEScaledRotaryEmbedding: RopeClassEntry(
            build_spec=_longrope_spec, tier1=None
        ),
    }
    # Aliases first so a plugin subclass alias precedes `MRotaryEmbedding` in
    # `TIER1_MROPE_CLASSES`.
    for alias in mrope_aliases(mrope_cls):
        entries[alias] = mrope_entry
    entries.update(
        {
            upstream.MRotaryEmbeddingInterleaved: RopeClassEntry(
                build_spec=functools.partial(_mrope_spec, match_query_dtype=False),
                tier1="mrope",
                dim_modalities=_mrope_dim_modalities,
            ),
            Ernie4_5_VLRotaryEmbedding: RopeClassEntry(
                build_spec=functools.partial(
                    _mrope_spec, match_query_dtype=False, sectionless_ok=True
                ),
                tier1="mrope",
                dim_modalities=_ernie_modalities,
            ),
            upstream.BailingMRotaryEmbedding: RopeClassEntry(
                build_spec=functools.partial(_mrope_spec, match_query_dtype=True),
                tier1="mrope",
                dim_modalities=_bailing_modalities,
            ),
            upstream.FourierRotaryEmbedding: RopeClassEntry(),
            upstream.Llama4VisionRotaryEmbedding: RopeClassEntry(),
            upstream.DualChunkRotaryEmbedding: RopeClassEntry(),
        }
    )
    return types.MappingProxyType(entries)


def rope_class_registry() -> Mapping[type, RopeClassEntry]:
    """The one table from exact upstream class to spec builder."""
    # Re-read `upstream.MRotaryEmbedding` each call: a plugin may alias it later.
    return _build_registry(upstream.MRotaryEmbedding)


def registry_entry(module: nn.Module) -> RopeClassEntry | None:
    """Returns the registry entry for `module`'s unwrapped exact class, or None."""
    return rope_class_registry().get(unwrap_oot_rope_class(type(module)))


def spec_from_module(module: nn.Module) -> RopeInGraphSpec | None:
    """Extracts an exact-class `RopeInGraphSpec` from `module` on CPU in FP32.

    Dispatches strictly on the unwrapped exact upstream class in
    `rope_class_registry()` (never `isinstance`) and returns `None` for
    out-of-scope or unrecognized classes.
    """
    existing = getattr(module, "_in_graph_spec", None)
    if isinstance(existing, RopeInGraphSpec):
        return existing
    entry = registry_entry(module)
    if entry is None or entry.build_spec is None:
        return None
    with torch.device("cpu"):
        return entry.build_spec(module)


_IN_GRAPH_TENSORS_ATTR = "_in_graph_tensors"


def _can_materialize_on_device(device: torch.device) -> bool:
    """Returns True if `device` can allocate a tensor right now."""
    if torch.compiler.is_compiling():
        return False
    if device.type in ("cpu", "meta"):
        return True
    # Inside FakeTensorMode (e.g. CPU tests simulating an accelerator), a probe
    # CPU tensor is a FakeTensor so `.to(device)` never touches a real driver.
    if isinstance(torch.empty(0, device="cpu"), FakeTensor):
        return True
    if not torch.accelerator.is_available():
        return False
    cur = torch.accelerator.current_accelerator()
    if cur is None or cur.type != device.type:
        return False
    if device.index is not None:
        return 0 <= device.index < torch.accelerator.device_count()
    return True


def _resolve_inv_freq_tensors(
    segments: tuple[CosSinSegment, ...],
    device: torch.device,
    inv_freq_tensors: tuple[torch.Tensor, ...] | None = None,
    *,
    materialize: bool = True,
) -> tuple[torch.Tensor, ...] | None:
    """Returns matching fp32 `inv_freq` tensors on `device`, or `None`."""
    if not materialize:
        return None
    if (
        inv_freq_tensors is not None
        and len(inv_freq_tensors) == len(segments)
        and all(
            t.device == device and t.dtype == torch.float32 for t in inv_freq_tensors
        )
    ):
        return inv_freq_tensors
    if _can_materialize_on_device(device):
        return tuple(_materialize_f32_vector(seg.inv_freq, device) for seg in segments)
    return None


def _materialize_f32_vector(
    values: tuple[float, ...],
    device: torch.device,
) -> torch.Tensor:
    """Materializes a 1-D fp32 tensor on `device` (empty on `meta`)."""
    if device.type == "meta":
        return torch.empty((len(values),), dtype=torch.float32, device="meta")
    # Build on CPU then transfer via `.to(device)` so FakeTensorMode tests using
    # a simulated accelerator device never invoke a real driver allocator.
    vec = torch.tensor(values, dtype=torch.float32, device="cpu")
    return vec if device.type == "cpu" else vec.to(device=device)


def _materialize_mrope_masks(
    dim_modalities: tuple[int, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materializes `(1, half)` bool masks selecting H (1) and W (2) axes."""
    half = len(dim_modalities)
    if device.type == "meta":
        return (
            torch.empty((1, half), dtype=torch.bool, device="meta"),
            torch.empty((1, half), dtype=torch.bool, device="meta"),
        )
    is_h = torch.tensor(
        [[mod == 1 for mod in dim_modalities]], dtype=torch.bool, device="cpu"
    )
    is_w = torch.tensor(
        [[mod == 2 for mod in dim_modalities]], dtype=torch.bool, device="cpu"
    )
    if device.type != "cpu":
        is_h = is_h.to(device=device)
        is_w = is_w.to(device=device)
    return is_h, is_w


class _InGraphTensorCache:
    """Holds pre-materialized fp32 `inv_freq` and bool M-RoPE mask tensors.

    Stored as a plain attribute (not an `nn.Module` buffer) so `module.buffers()`
    stays empty. Custom `__deepcopy__` re-materializes from `spec` so copying a
    CPU module inside `FakeTensorMode` never calls `torch.Tensor.__deepcopy__`.
    """

    def __init__(
        self,
        spec: RopeInGraphSpec,
        device: torch.device,
        *,
        inv_freq_tensors: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        self.spec = spec
        self.device = _normalize_device(device)
        self.inv_freq_tensors = _resolve_inv_freq_tensors(
            spec.segments, self.device, inv_freq_tensors
        )
        self.mrope_masks: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.inv_freq_tensors is not None and spec.dim_modalities is not None:
            self.mrope_masks = _materialize_mrope_masks(
                spec.dim_modalities, self.device
            )

    def __deepcopy__(self, memo: dict[int, Any]) -> _InGraphTensorCache:
        copied = _InGraphTensorCache(self.spec, self.device)
        memo[id(self)] = copied
        return copied


def install_in_graph_tensors(
    module: nn.Module,
    spec: RopeInGraphSpec,
    device: torch.device,
    *,
    inv_freq_tensors: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Attaches small fp32 `inv_freq` (and bool M-RoPE mask) tensors to `module`.

    Stored as a plain attribute in `module.__dict__` (not registered buffers) so
    `module.buffers()` stays empty while compiled traces read one pre-materialized
    1-D tensor per segment (~256 B for rotary_dim=128) instead of rebuilding
    `inv_freq` via `torch.stack([torch.full(...)])` in every layer.
    """
    cache = _InGraphTensorCache(spec, device, inv_freq_tensors=inv_freq_tensors)
    if cache.inv_freq_tensors is None:
        if not torch.compiler.is_compiling():
            logger.warning_once(
                "[rope_in_graph] Skipping pre-materialized inv_freq tensors on "
                "unavailable device %s; falling back to constant stack.",
                cache.device,
            )
        clear_in_graph_tensors(module)
        return None
    module.__dict__[_IN_GRAPH_TENSORS_ATTR] = cache
    return cache.inv_freq_tensors


def clear_in_graph_tensors(
    module: nn.Module, *, disable_materialize: bool = False
) -> None:
    """Removes pre-materialized in-graph RoPE tensors from `module` and caches."""
    module.__dict__.pop(_IN_GRAPH_TENSORS_ATTR, None)
    for val in module.__dict__.values():
        if isinstance(val, InGraphCosSinCache):
            val._inv_freq_tensors = None
            if disable_materialize:
                val._materialize = False


def module_inv_freq_tensors(
    module: nn.Module, spec: RopeInGraphSpec
) -> tuple[torch.Tensor, ...] | None:
    """Returns pre-materialized per-segment `inv_freq` tensors on `module`."""
    cache = getattr(module, _IN_GRAPH_TENSORS_ATTR, None)
    if (
        isinstance(cache, _InGraphTensorCache)
        and cache.inv_freq_tensors is not None
        and len(cache.inv_freq_tensors) == len(spec.segments)
    ):
        return cache.inv_freq_tensors
    return None


def module_mrope_masks(
    module: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Returns pre-materialized `(is_h, is_w)` M-RoPE masks on `module`."""
    cache = getattr(module, _IN_GRAPH_TENSORS_ATTR, None)
    if isinstance(cache, _InGraphTensorCache):
        return cache.mrope_masks
    return None


def _build_device_vector_f32(
    values: tuple[float, ...],
    device: torch.device,
) -> torch.Tensor:
    """Fallback materializing host-computed fp32 `inv_freq` values as constants.

    Used when no pre-materialized fp32 tensor is available on `device` (e.g.
    export lowering without concrete TPU tensors, direct `eval_spec_cos_sin`
    calls, or device mismatches). Stacking scalar constants avoids host-to-device
    data-dependent `torch.tensor` ops during tracing.
    """
    if not torch.compiler.is_compiling() and device.type == "cpu":
        return torch.tensor(values, dtype=torch.float32, device=device)
    return torch.stack(
        [torch.full((), float(v), dtype=torch.float32, device=device) for v in values]
    )


def _select_mrope_positions(
    pos_2d: torch.Tensor,
    dim_modalities: tuple[int, ...],
    *,
    mrope_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Selects per-frequency positions `[N, D/2]` from `pos_2d[3, N]` in pure HLO."""
    half = len(dim_modalities)
    dev = pos_2d.device
    t_pos = pos_2d[0].unsqueeze(1).expand(-1, half)
    h_pos = pos_2d[1].unsqueeze(1).expand(-1, half)
    w_pos = pos_2d[2].unsqueeze(1).expand(-1, half)

    if (
        mrope_masks is not None
        and mrope_masks[0].device == dev
        and mrope_masks[1].device == dev
        and mrope_masks[0].dtype == torch.bool
        and mrope_masks[1].dtype == torch.bool
    ):
        is_h, is_w = mrope_masks
    else:
        ch = torch.arange(half, dtype=torch.int32, device=dev).unsqueeze(0)
        is_h = torch.zeros((1, half), dtype=torch.bool, device=dev)
        is_w = torch.zeros((1, half), dtype=torch.bool, device=dev)
        for idx, mod in enumerate(dim_modalities):
            if mod == 1:
                is_h = is_h | (ch == idx)
            elif mod == 2:
                is_w = is_w | (ch == idx)
    return torch.where(is_w, w_pos, torch.where(is_h, h_pos, t_pos))


def _trig_rows(
    freqs: torch.Tensor,
    half: Literal["cos", "sin"] | None,
) -> torch.Tensor:
    if half == "cos":
        return freqs.cos()
    if half == "sin":
        return freqs.sin()
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def eval_spec_cos_sin(
    spec: RopeInGraphSpec,
    pos_for_freq: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    half: Literal["cos", "sin"] | None = None,
    inv_freq_tensors: Sequence[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Evaluates `[cos | sin]` (or one `half`) rows for 1-D or 2-D positions."""
    dev = pos_for_freq.device
    pos_2d = pos_for_freq.unsqueeze(-1) if pos_for_freq.ndim == 1 else pos_for_freq
    out: torch.Tensor | None = None
    for idx, seg in enumerate(spec.segments):
        rel = pos_2d - seg.start if seg.start else pos_2d
        pre = (
            inv_freq_tensors[idx]
            if inv_freq_tensors is not None and idx < len(inv_freq_tensors)
            else None
        )
        if pre is not None and pre.device == dev and pre.dtype == torch.float32:
            inv = pre
        else:
            inv = _build_device_vector_f32(seg.inv_freq, dev)
        freqs = rel.to(torch.float32) * inv
        seg_rows = _trig_rows(freqs, half)
        if seg.mscale != 1.0:
            seg_rows = seg_rows * float(seg.mscale)
        if out is None:
            out = seg_rows
        else:
            if pos_for_freq.ndim == 1:
                in_seg = (pos_for_freq >= seg.start).unsqueeze(-1)
            elif half is None:
                cond = pos_2d >= seg.start
                in_seg = torch.cat((cond, cond), dim=-1)
            else:
                in_seg = pos_2d >= seg.start
            out = torch.where(in_seg, seg_rows, out)
    assert out is not None
    rows = out.to(spec.cache_dtype)
    if target_dtype != spec.cache_dtype:
        rows = rows.to(target_dtype)
    return rows


def rotate_fp32(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_tokens: int,
    head_size: int,
    rotary_dim: int,
    is_neox_style: bool,
) -> torch.Tensor:
    """Rotates `x[..., :rotary_dim]` in FP32 and preserves trailing channels.

    FP32 like vLLM's CUDA kernel; `cos`/`sin` arrive already rounded to the
    cache dtype.
    """
    shape = x.shape
    x = x.view(num_tokens, -1, head_size)
    x_rot = ApplyRotaryEmb.forward_static(
        x[..., :rotary_dim], cos, sin, is_neox_style, enable_fp32_compute=True
    )
    return torch.cat((x_rot, x[..., rotary_dim:]), dim=-1).reshape(shape)


def _prepare_in_graph_positions(
    positions: torch.Tensor,
    dim_modalities: tuple[int, ...] | None,
    *,
    is_mrope: bool = False,
    mrope_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, int]:
    """Returns `(pos_for_freq, num_tokens)` for 1-D or 3-axis M-RoPE positions."""
    if positions.ndim >= 2:
        if dim_modalities is not None:
            if positions.shape[0] != 3:
                raise ValueError(
                    "In-graph M-RoPE requires positions with leading dimension 3 "
                    f"(T/H/W), got shape {tuple(positions.shape)}"
                )
            pos_2d = positions.reshape(3, -1)
            return (
                _select_mrope_positions(
                    pos_2d, dim_modalities, mrope_masks=mrope_masks
                ),
                pos_2d.shape[-1],
            )
        if is_mrope:
            raise ValueError(
                "In-graph M-RoPE requires mrope_section for multi-dimensional "
                f"positions, got shape {tuple(positions.shape)}"
            )
    pos_1d = positions.flatten()
    return pos_1d, pos_1d.shape[0]


def in_graph_spec_forward(
    self: Any,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unified in-graph rotary forward driven by `self._in_graph_spec`."""
    spec: RopeInGraphSpec = self._in_graph_spec
    # Upstream MRotaryEmbedding / BailingMRotaryEmbedding ignore `offsets`.
    if offsets is not None and not spec.is_mrope:
        positions = positions + offsets

    pos_for_freq, num_tokens = _prepare_in_graph_positions(
        positions,
        spec.dim_modalities,
        is_mrope=spec.is_mrope,
        mrope_masks=module_mrope_masks(self),
    )

    target_dtype = query.dtype if spec.match_query_dtype else spec.cache_dtype
    cos_sin = eval_spec_cos_sin(
        spec,
        pos_for_freq,
        target_dtype,
        inv_freq_tensors=module_inv_freq_tensors(self, spec),
    )
    cos, sin = cos_sin.chunk(2, dim=-1)
    query = rotate_fp32(
        query,
        cos,
        sin,
        num_tokens=num_tokens,
        head_size=self.head_size,
        rotary_dim=spec.rotary_dim,
        is_neox_style=spec.is_neox_style,
    )
    if key is not None:
        key = rotate_fp32(
            key,
            cos,
            sin,
            num_tokens=num_tokens,
            head_size=self.head_size,
            rotary_dim=spec.rotary_dim,
            is_neox_style=spec.is_neox_style,
        )
    return query, key


def in_graph_spec_get_cos_sin(
    self: Any,
    seqlen: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes `(cos, sin)` for `[0, seqlen)` from `self._in_graph_spec`."""
    spec: RopeInGraphSpec = self._in_graph_spec
    cache = getattr(self, "cos_sin_cache", None)
    device = (
        cache.device
        if isinstance(cache, InGraphCosSinCache)
        else getattr(self, "_in_graph_rope_device", torch.device("cpu"))
    )
    target_dtype = (
        cache.dtype if isinstance(cache, InGraphCosSinCache) else spec.cache_dtype
    )
    eager_accel = not torch.compiler.is_compiling() and device.type not in (
        "cpu",
        "meta",
    )
    # Eager VL callers pass varying grid sizes outside torch.compile; evaluate
    # on CPU so eager calls never trigger TPU compilations.
    eval_device = torch.device("cpu") if eager_accel else device
    positions = torch.arange(seqlen, dtype=torch.int32, device=eval_device)
    cos_sin = eval_spec_cos_sin(
        spec,
        positions,
        target_dtype,
        inv_freq_tensors=module_inv_freq_tensors(self, spec),
    )
    cos, sin = cos_sin.chunk(2, dim=-1)
    if eager_accel:
        return cos.to(device), sin.to(device)
    return cos, sin


def _normalize_device(dev: torch.device) -> torch.device:
    if dev.type not in ("cpu", "meta") and dev.index is None:
        return torch.device(dev.type, 0)
    return dev


_OPT_OUT_HINT = (
    "; pass --additional-config '{\"tpu_rope_in_graph\": false}' to use the "
    "precomputed table"
)


class InGraphCosSinCache:
    """Stands in for a rotary cos/sin buffer, computing looked-up rows in-graph.

    Supports what rotary forwards do with their cache: indexing rows by a
    position tensor or slice (`cache[idx]`, `cache[:seqlen]`,
    `cache.index_select(0, idx)`, `torch.index_select(cache, 0, idx)`), reading
    `.device` / `.dtype` / `.shape`, and `.to(device, dtype)`. Any other use
    raises, so a forward that needs the whole table fails at trace time.
    """

    def __init__(
        self,
        segments: Sequence[CosSinSegment],
        dtype: torch.dtype,
        num_rows: int,
        width: int,
        half: Literal["cos", "sin"] | None = None,
        *,
        device: torch.device | None = None,
        cache_dtype: torch.dtype | None = None,
        inv_freq_tensors: tuple[torch.Tensor, ...] | None = None,
        materialize: bool = True,
    ) -> None:
        self.segments = tuple(segments)
        # "cos" or "sin" for a table holding only that half, else `[cos | sin]`.
        self._half: Literal["cos", "sin"] | None = half
        self.dtype = dtype
        self.cache_dtype = dtype if cache_dtype is None else cache_dtype
        self.device = (
            torch.device("cpu") if device is None else _normalize_device(device)
        )
        self.shape = torch.Size((num_rows, width))
        self.ndim = 2
        self._spec = RopeInGraphSpec(
            self.segments,
            num_rows,
            rotary_dim=width * (2 if half else 1),
            cache_dtype=self.cache_dtype,
        )
        self._materialize = materialize
        self._inv_freq_tensors = _resolve_inv_freq_tensors(
            self.segments,
            self.device,
            inv_freq_tensors,
            materialize=materialize,
        )

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def __deepcopy__(self, memo: dict[int, Any]) -> InGraphCosSinCache:
        copied = InGraphCosSinCache(
            self.segments,
            self.dtype,
            *self.shape,
            half=self._half,
            device=self.device,
            cache_dtype=self.cache_dtype,
            materialize=self._materialize,
        )
        memo[id(self)] = copied
        return copied

    def to(self, *args: Any, **kwargs: Any) -> InGraphCosSinCache:
        device: torch.device | str | None = kwargs.get("device")
        dtype: torch.dtype | None = kwargs.get("dtype")
        for arg in args:
            if isinstance(arg, torch.dtype):
                dtype = arg
            elif isinstance(arg, (torch.device, str)):
                device = arg
            elif isinstance(arg, torch.Tensor):
                device = arg.device
                dtype = arg.dtype
        resolved_device = (
            torch.device(device)
            if isinstance(device, str)
            else (self.device if device is None else device)
        )
        if resolved_device.type == self.device.type and resolved_device.index is None:
            resolved_device = self.device
        else:
            resolved_device = _normalize_device(resolved_device)
        resolved_dtype = self.dtype if dtype is None else dtype
        if resolved_device == self.device and resolved_dtype == self.dtype:
            return self
        return InGraphCosSinCache(
            self.segments,
            resolved_dtype,
            *self.shape,
            half=self._half,
            device=resolved_device,
            cache_dtype=self.cache_dtype,
            inv_freq_tensors=(
                self._inv_freq_tensors if resolved_device == self.device else None
            ),
            materialize=self._materialize,
        )

    def index_select(self, dim: int, index: torch.Tensor) -> torch.Tensor:
        if dim != 0:
            raise NotImplementedError(
                f"rotary cache rows are selected on dim 0{_OPT_OUT_HINT}"
            )
        return self._rows(index)

    def __getitem__(self, index: Any) -> torch.Tensor:
        if isinstance(index, slice):
            start, stop, step = index.indices(self.shape[0])
            idx = torch.arange(start, stop, step, dtype=torch.int64, device=self.device)
            return self._rows(idx)
        if not isinstance(index, torch.Tensor):
            raise NotImplementedError(
                f"rotary cache indexed by {type(index).__name__}; only position "
                f"tensors or slices can be computed in-graph{_OPT_OUT_HINT}"
            )
        return self._rows(index)

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: Any,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        if func in (torch.index_select, torch.Tensor.index_select):
            named = dict(zip(("input", "dim", "index"), args), **(kwargs or {}))
            return named["input"].index_select(named["dim"], named["index"])
        raise NotImplementedError(
            f"{getattr(func, '__name__', func)} on an in-graph rotary cache"
            f"{_OPT_OUT_HINT}"
        )

    def _rows(self, index: torch.Tensor) -> torch.Tensor:
        if index.ndim == 1:
            return eval_spec_cos_sin(
                self._spec,
                index,
                self.dtype,
                half=self._half,
                inv_freq_tensors=self._inv_freq_tensors,
            )
        # eval_spec_cos_sin reads a 2-D input as per-frequency positions.
        rows = eval_spec_cos_sin(
            self._spec,
            index.reshape(-1),
            self.dtype,
            half=self._half,
            inv_freq_tensors=self._inv_freq_tensors,
        )
        return rows.reshape(*index.shape, rows.shape[-1])


def install_tier1_in_graph_rope(module: nn.Module) -> RopeInGraphSpec | None:
    """Finalizes a Tier-1 OOT rotary module after `super().__init__` completes.

    Returns the installed `RopeInGraphSpec`, or `None` if `module`'s config is
    not eligible for in-graph evaluation (the caller falls back to the
    precomputed table).
    """
    rope: Any = module
    spec = spec_from_module(module)
    if spec is None:
        logger.warning_once(
            "[rope_in_graph] Tier-1 rotary class %s produced no in-graph spec; "
            "falling back to the precomputed cos_sin_cache table "
            "(additional_config[%r]=false disables in-graph RoPE globally).",
            type(module).__qualname__,
            rope_in_graph_flag.KEY,
        )
        return None
    scaling_factors = getattr(rope, "scaling_factors", None)
    if isinstance(scaling_factors, Sequence) and not isinstance(
        scaling_factors, (str, bytes)
    ):
        rope._scaling_factor_to_offset = {
            float(sf): seg.start
            for sf, seg in zip(scaling_factors, spec.segments, strict=True)
        }
    had_cache = "cos_sin_cache" in module._buffers
    for buf_name in ("cos_sin_cache", "cos_sin_cache_bf16"):
        module._buffers.pop(buf_name, None)
        module.__dict__.pop(buf_name, None)
    rope.cos_sin_cache_bf16 = None
    resolved_device = _normalize_device(torch.get_default_device())
    rope._in_graph_spec = spec
    rope._in_graph_rope_device = resolved_device
    rope._tpu_in_graph_tier1 = True
    inv_tensors = install_in_graph_tensors(module, spec, resolved_device)
    if had_cache:
        rope.cos_sin_cache = InGraphCosSinCache(
            spec.segments,
            spec.cache_dtype,
            spec.num_rows,
            spec.rotary_dim,
            device=resolved_device,
            cache_dtype=spec.cache_dtype,
            inv_freq_tensors=inv_tensors,
        )
    return spec


def _restore_upstream_table(rope: Any) -> None:
    clear_in_graph_tensors(rope)
    for attr in (
        "cos_sin_cache",
        "_in_graph_spec",
        "_in_graph_rope_device",
        "_tpu_in_graph_tier1",
    ):
        rope.__dict__.pop(attr, None)
    cache = rope._compute_cos_sin_cache()
    if not rope.use_flashinfer:
        cache = cache.to(rope.dtype)
    rope.register_buffer("cos_sin_cache", cache, persistent=False)


class Tier1InGraphRopeMixin:
    """Mixin for Tier-1 0-row cache stub, `_apply` propagation, and `get_cos_sin`.

    Place before the upstream `RotaryEmbeddingBase` subclass in the bases
    tuple. When `tpu_rope_in_graph` is enabled (the default), `__init__`
    activates the Tier-1 0-row cache stub; a module whose `spec_from_module`
    returns `None` falls back to the precomputed table and
    `_on_table_cache_init`.
    """

    _in_graph_spec: RopeInGraphSpec | None = None

    def _on_table_cache_init(self) -> None:
        """Hook run after `super().__init__` when keeping a precomputed table."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        use_tier1 = rope_in_graph_flag.in_graph_enabled(
            get_current_vllm_config_or_none()
        )
        if use_tier1:
            self._tpu_skip_cos_sin_cache_alloc = True
        try:
            super().__init__(*args, **kwargs)
        finally:
            self.__dict__.pop("_tpu_skip_cos_sin_cache_alloc", None)
        if use_tier1:
            spec = install_tier1_in_graph_rope(cast(nn.Module, self))
            if spec is not None:
                return
            # Fallback: rebuild the precomputed cache exactly as
            # `RotaryEmbeddingBase.__init__` would have when `init_cache` ran.
            rope: Any = self
            if "cos_sin_cache" in rope._buffers:
                _restore_upstream_table(rope)
        self._on_table_cache_init()

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        if getattr(self, "_tpu_skip_cos_sin_cache_alloc", False):
            rotary_dim = cast(Any, self).rotary_dim
            return torch.empty((0, rotary_dim), dtype=torch.float32, device="cpu")
        return cast(Any, super())._compute_cos_sin_cache()

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        res = cast(Any, super())._apply(fn, recurse=recurse)
        apply_in_graph_cache_transform(cast(nn.Module, self), fn)
        return res

    def get_cos_sin(self, seqlen: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._in_graph_spec is not None:
            return in_graph_spec_get_cos_sin(self, seqlen)
        return cast(Any, super()).get_cos_sin(seqlen)


def apply_in_graph_cache_transform(module: nn.Module, fn: Any) -> None:
    """Propagates `nn.Module._apply` (`to` / `to_empty`) to in-graph RoPE state.

    Re-materializes the small fp32 `inv_freq` and bool M-RoPE mask tensors on
    device changes so `.to(bfloat16)` preserves fp32 frequency precision and
    `.to("meta").to_empty(device=...)` restores exact values.
    """
    cache = module.__dict__.get("cos_sin_cache")
    spec = getattr(module, "_in_graph_spec", None)
    prev_device: torch.device | None = None
    new_device: torch.device | None = None
    shared_inv: tuple[torch.Tensor, ...] | None = None
    if isinstance(cache, InGraphCosSinCache):
        prev_device = cache.device
        probe = fn(torch.empty(0, dtype=cache.dtype, device=cache.device))
        new_cache = cache.to(device=probe.device, dtype=probe.dtype)
        module.__dict__["cos_sin_cache"] = new_cache
        module.__dict__["_in_graph_rope_device"] = new_cache.device
        new_device = new_cache.device
        shared_inv = new_cache._inv_freq_tensors
    elif isinstance(spec, RopeInGraphSpec):
        cur_dev = module.__dict__["_in_graph_rope_device"]
        prev_device = _normalize_device(cur_dev)
        probe = fn(torch.empty(0, dtype=torch.float32, device=cur_dev))
        new_device = _normalize_device(probe.device)
        module.__dict__["_in_graph_rope_device"] = new_device
    if isinstance(spec, RopeInGraphSpec) and new_device is not None:
        cur_cache = module.__dict__.get(_IN_GRAPH_TENSORS_ATTR)
        needs_install = (
            new_device != prev_device
            or not isinstance(cur_cache, _InGraphTensorCache)
            or cur_cache.device != new_device
        )
        if needs_install:
            install_in_graph_tensors(
                module, spec, new_device, inv_freq_tensors=shared_inv
            )
