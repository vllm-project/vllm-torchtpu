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
"""Dual-API KV cache helpers across vLLM v0.34.0 and RFC #42449 part 2.

Remove once callers migrate directly to vLLM's RFC #42449 part 2 layer-config API.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import Field, dataclass, field, replace
from dataclasses import fields as dataclass_fields
from typing import Any, ClassVar, Protocol, TypeGuard, cast

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1 import kv_cache_interface as _kci
from vllm.v1.core import kv_cache_planning as _kv_planning
from vllm.v1.core import single_type_kv_cache_manager as _managers
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVCacheSpecKind,
    MambaSpec,
    MLAAttentionSpec,
)

# Feature detection for vLLM RFC #42449 part 2 (`KVCacheLayerConfig` / `KVCacheGroup`).
HAS_KV_CACHE_LAYER_CONFIG: bool = "KVCacheLayerConfig" in vars(_kci)
HAS_KV_CACHE_SPEC_REGISTRY: bool = (
    importlib.util.find_spec("vllm.v1.kv_cache_spec_registry") is not None
)

# Dynamic module handles for version-exclusive attributes so full-env
# type checking passes against both v0.34.0 and `vllm#61452`.
_kci_v1: Any = _kci
_managers_v2: Any = _managers
_kv_planning_v2: Any = _kv_planning


class ManagerConfigLike(Protocol):
    """Structural contract for vLLM RFC #42449 part 2 `ManagerConfig`."""

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]: ...

    @property
    def params(self) -> object: ...


class KVCacheLayerConfigLike(Protocol):
    """Structural contract for vLLM RFC #42449 part 2 `KVCacheLayerConfig`."""

    @property
    def manager_config(self) -> ManagerConfigLike: ...

    @property
    def spec(self) -> KVCacheSpec: ...

    @property
    def is_draft(self) -> bool: ...

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]: ...


class UniformTypeKVCacheSpecsLike(Protocol):
    """Structural contract for legacy vLLM `UniformTypeKVCacheSpecs`."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    @property
    def kv_cache_specs(self) -> Mapping[str, KVCacheSpec]: ...

    @property
    def first_spec(self) -> KVCacheSpec: ...

    @property
    def page_size_bytes(self) -> int: ...


class KVCacheGroupSpecLike(Protocol):
    """Structural contract for legacy vLLM `KVCacheGroupSpec`."""

    @property
    def layer_names(self) -> Sequence[str]: ...

    @property
    def kv_cache_spec(self) -> KVCacheSpec: ...


class KVCacheGroupLike(Protocol):
    """Structural contract for vLLM RFC #42449 part 2 `KVCacheGroup`."""

    @property
    def layer_names(self) -> Sequence[str]: ...

    @property
    def kv_cache_specs(self) -> Mapping[str, KVCacheSpec]: ...

    @property
    def distinct_specs(self) -> Sequence[KVCacheSpec]: ...

    @property
    def manager_config(self) -> ManagerConfigLike: ...

    @property
    def block_size(self) -> int: ...

    @property
    def page_size_bytes(self) -> int: ...

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int: ...


class PolicyCarrierLike(Protocol):
    """Structural contract for RFC #42449 part 2 objects carrying `ManagerConfig`."""

    @property
    def manager_config(self) -> ManagerConfigLike: ...

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]: ...


type KVCacheLayerEntry = KVCacheSpec | KVCacheLayerConfigLike
type KVCacheGroupEntry = KVCacheGroupSpecLike | KVCacheGroupLike
type KVCachePolicySubject = (
    KVCacheLayerEntry
    | KVCacheGroupEntry
    | PolicyCarrierLike
    | UniformTypeKVCacheSpecsLike
)

KVCacheLayerConfig: Any = None
KernelSlidingWindowLayerConfig: Any = None
ManagerConfig: Any = None
KVCacheGroup: Any = None
KVCacheGroupSpec: Any = None
UniformTypeKVCacheSpecs: Any = None
FullAttentionSpec: Any = None
SlidingWindowSpec: Any = None
SlidingWindowMLASpec: Any = None
ChunkedLocalAttentionSpec: Any = None
CircularBufferSpec: Any = None
EncoderOnlyAttentionSpec: Any = None
KVCacheSpecRegistry: Any = None
_GroupOffloadConfig: Any = None

if HAS_KV_CACHE_LAYER_CONFIG:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
        GroupOffloadConfig as _GroupOffloadConfig,
    )
    from vllm.v1.kv_cache_interface import (
        KVCacheGroup,
        KVCacheLayerConfig,
        ManagerConfig,
    )

    @dataclass(frozen=True, slots=True)
    class _KernelSlidingWindowLayerConfig(KVCacheLayerConfig):
        """Full-attention layer config whose kernel applies a sliding window.

        DCP drafters use `FullAttentionManager` because vLLM's
        `SlidingWindowManager` rejects DCP, while preserving the
        kernel-enforced window so Raiden `skip_draft_kv` recognizes the
        drafter. Excluded from equality so it never affects grouping.
        """

        kernel_sliding_window: int | None = field(
            default=None, kw_only=True, compare=False
        )

    KernelSlidingWindowLayerConfig = _KernelSlidingWindowLayerConfig
else:
    from vllm.v1.kv_cache_interface import (
        ChunkedLocalAttentionSpec,
        CircularBufferSpec,
        EncoderOnlyAttentionSpec,
        FullAttentionSpec,
        KVCacheGroupSpec,
        SlidingWindowMLASpec,
        SlidingWindowSpec,
        UniformTypeKVCacheSpecs,
    )

if HAS_KV_CACHE_SPEC_REGISTRY:
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry


def _composite_spec_map(spec: object) -> Mapping[str, KVCacheSpec] | None:
    """Return nested per-layer specs for legacy `UniformTypeKVCacheSpecs`."""
    if is_uniform_type_spec(spec):
        return spec.kv_cache_specs
    return None


def _is_group_with_spec(obj: object) -> TypeGuard[KVCacheGroupSpecLike]:
    """Return True for a legacy `KVCacheGroupSpec`."""
    return KVCacheGroupSpec is not None and isinstance(obj, KVCacheGroupSpec)


def _is_new_kv_cache_group(obj: object) -> TypeGuard[KVCacheGroupLike]:
    """Return True if `obj` is a vLLM RFC #42449 part 2 `KVCacheGroup`."""
    return KVCacheGroup is not None and isinstance(obj, KVCacheGroup)


def _is_policy_carrier(obj: object) -> TypeGuard[PolicyCarrierLike]:
    """Return True if `obj` carries a RFC #42449 part 2 `ManagerConfig`."""
    if not HAS_KV_CACHE_LAYER_CONFIG:
        return False
    return isinstance(obj, (KVCacheLayerConfig, KVCacheGroup, _GroupOffloadConfig))


def _manager_params(entry_or_group: object) -> Any:
    """Return `ManagerConfig.params` for new-API policy carriers, else None."""
    if _is_policy_carrier(entry_or_group):
        return entry_or_group.manager_config.params
    return None


def is_layer_config(entry: object) -> TypeGuard[KVCacheLayerConfigLike]:
    """Return True if `entry` is a vLLM `KVCacheLayerConfig`."""
    return KVCacheLayerConfig is not None and isinstance(entry, KVCacheLayerConfig)


def is_uniform_type_spec(spec: object) -> TypeGuard[UniformTypeKVCacheSpecsLike]:
    """Return True if `spec` is a legacy `UniformTypeKVCacheSpecs` wrapper."""
    return UniformTypeKVCacheSpecs is not None and isinstance(
        spec, UniformTypeKVCacheSpecs
    )


def unwrap_layer_spec(entry: KVCacheLayerEntry) -> KVCacheSpec:
    """Extract the `KVCacheSpec` from a `KVCacheLayerConfig` or return `entry`."""
    if is_layer_config(entry):
        return entry.spec
    return cast(KVCacheSpec, entry)


def replace_layer_spec[T: KVCacheLayerEntry](entry: T, spec: KVCacheSpec) -> T:
    """Return `entry` with its underlying `KVCacheSpec` replaced by `spec`."""
    if is_layer_config(entry):
        return cast(T, replace(cast(Any, entry), spec=spec))
    return cast(T, spec)


def replace_layer_manager_cls[T: KVCacheLayerConfigLike](
    entry: T, manager_cls: type[SingleTypeKVCacheManager]
) -> T:
    """Return `entry` with its `ManagerConfig.manager_cls` replaced."""
    assert ManagerConfig is not None
    return cast(
        T,
        replace(
            cast(Any, entry),
            manager_config=ManagerConfig(
                manager_cls, cast(Any, entry.manager_config.params)
            ),
        ),
    )


def mark_entry_as_draft[T: KVCacheLayerEntry](entry: T) -> T:
    """Return `entry` marked with `is_draft=True`."""
    return cast(T, replace(cast(Any, entry), is_draft=True))


def wrap_full_attention_entry(spec: KVCacheSpec) -> KVCacheLayerEntry:
    """Wrap a bare `KVCacheSpec` in `FullAttentionManager.layer_config`."""
    if HAS_KV_CACHE_LAYER_CONFIG:
        return _managers_v2.FullAttentionManager.layer_config(spec)
    return spec


def get_layer_kv_cache_entry(
    layer: object, vllm_config: VllmConfig
) -> KVCacheLayerEntry | None:
    """Fetch a layer's `KVCacheLayerConfig` (new API) or `KVCacheSpec` (old API)."""
    if HAS_KV_CACHE_LAYER_CONFIG:
        getter = getattr(layer, "get_kv_cache_config", None)
        if callable(getter):
            return cast(KVCacheLayerEntry | None, getter(vllm_config))
    return cast(Any, layer).get_kv_cache_spec(vllm_config)


def get_runner_kv_cache_entries(runner: object) -> dict[str, KVCacheLayerEntry]:
    """Fetch per-layer KV cache entries from a runner or worker."""
    if HAS_KV_CACHE_LAYER_CONFIG:
        getter = getattr(runner, "get_kv_cache_layer_configs", None)
        if callable(getter):
            return cast(dict[str, KVCacheLayerEntry], getter())
    return cast(Any, runner).get_kv_cache_spec()


def iter_leaf_entries(
    spec_or_group: KVCachePolicySubject,
    *,
    include_unprojected: bool = True,
) -> tuple[KVCacheLayerEntry, ...]:
    """Return per-layer entries preserving `ManagerConfig` policy on `vllm#61452`.

    When `include_unprojected` is False, empty projected `KVCacheGroup`s return
    `()` instead of falling back to `distinct_specs` / `unprojected_specs`.
    """
    if is_layer_config(spec_or_group):
        return (spec_or_group,)
    if _is_new_kv_cache_group(spec_or_group):
        specs = (
            spec_or_group.kv_cache_specs.values()
            if spec_or_group.kv_cache_specs or not include_unprojected
            else spec_or_group.distinct_specs
        )
        assert KVCacheLayerConfig is not None
        return tuple(
            KVCacheLayerConfig(
                manager_config=cast(Any, spec_or_group.manager_config), spec=leaf
            )
            for leaf in specs
        )
    if _is_group_with_spec(spec_or_group):
        return iter_leaf_entries(spec_or_group.kv_cache_spec)
    nested = _composite_spec_map(spec_or_group)
    if nested is not None:
        leaves: list[KVCacheLayerEntry] = []
        for child in nested.values():
            leaves.extend(iter_leaf_entries(child))
        return tuple(leaves)
    return (cast(KVCacheSpec, spec_or_group),)


def iter_leaf_specs(spec_or_group: KVCachePolicySubject) -> tuple[KVCacheSpec, ...]:
    """Return all leaf `KVCacheSpec`s inside a group, layer config, or spec."""
    if is_layer_config(spec_or_group):
        return (spec_or_group.spec,)
    if _is_new_kv_cache_group(spec_or_group):
        if spec_or_group.kv_cache_specs:
            return tuple(spec_or_group.kv_cache_specs.values())
        return tuple(spec_or_group.distinct_specs)
    if _is_group_with_spec(spec_or_group):
        return iter_leaf_specs(spec_or_group.kv_cache_spec)
    nested = _composite_spec_map(spec_or_group)
    if nested is not None:
        leaves: list[KVCacheSpec] = []
        for child in nested.values():
            leaves.extend(iter_leaf_specs(child))
        return tuple(leaves)
    return (cast(KVCacheSpec, spec_or_group),)


def group_named_specs(group: KVCacheGroupEntry) -> dict[str, KVCacheSpec]:
    """Return `{layer_name: KVCacheSpec}` for a KV cache group."""
    if _is_new_kv_cache_group(group):
        return dict(group.kv_cache_specs)
    legacy = cast(KVCacheGroupSpecLike, group)
    spec = legacy.kv_cache_spec
    nested = _composite_spec_map(spec)
    if nested is not None:
        return dict(nested)
    return {name: spec for name in legacy.layer_names}


def group_representative_spec(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return one representative leaf `KVCacheSpec` for `group`."""
    if _is_new_kv_cache_group(group):
        if group.kv_cache_specs:
            return next(iter(group.kv_cache_specs.values()))
        return group.distinct_specs[0]
    spec = cast(KVCacheGroupSpecLike, group).kv_cache_spec
    if is_uniform_type_spec(spec):
        return spec.first_spec
    return spec


def group_spec_for_builder(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return the spec object passed to `AttentionGroup` and metadata builders."""
    if _is_new_kv_cache_group(group):
        return group_representative_spec(group)
    return cast(KVCacheGroupSpecLike, group).kv_cache_spec


def group_block_size(group: KVCacheGroupEntry) -> int:
    """Return the token block size of `group`."""
    if _is_new_kv_cache_group(group):
        return int(group.block_size)
    return int(cast(KVCacheGroupSpecLike, group).kv_cache_spec.block_size)


def group_layer_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the per-layer page size in bytes for `group`.

    On `KVCacheGroup` (new API), `group.page_size_bytes` sums across all layers
    in the group, so callers needing a single layer's page size use this helper.
    """
    if _is_group_with_spec(group) and not is_uniform_type_spec(group.kv_cache_spec):
        return int(group.kv_cache_spec.page_size_bytes)
    leaves = iter_leaf_specs(group)
    return max(int(s.page_size_bytes) for s in leaves)


def group_total_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the total bytes per block across all layers in `group`."""
    if _is_new_kv_cache_group(group):
        return int(group.page_size_bytes)
    legacy = cast(KVCacheGroupSpecLike, group)
    spec = legacy.kv_cache_spec
    if is_uniform_type_spec(spec):
        return int(spec.page_size_bytes)
    return int(spec.page_size_bytes) * len(legacy.layer_names)


def get_manager_cls(
    entry_or_group: KVCachePolicySubject,
) -> type[SingleTypeKVCacheManager] | None:
    """Return the `SingleTypeKVCacheManager` subclass for `entry_or_group`."""
    if _is_policy_carrier(entry_or_group):
        return entry_or_group.manager_cls
    if KVCacheSpecRegistry is None:
        return None
    leaves = iter_leaf_specs(entry_or_group)
    if not leaves:
        return None
    return KVCacheSpecRegistry.get_manager_class(leaves[0])


def _representative_leaf_spec(entry_or_group: KVCachePolicySubject) -> KVCacheSpec:
    """Return one leaf `KVCacheSpec` from a group, layer config, or spec."""
    if _GroupOffloadConfig and isinstance(entry_or_group, _GroupOffloadConfig):
        raise TypeError(
            "GroupOffloadConfig carries no KVCacheSpec; inspect its manager policy."
        )
    if _is_new_kv_cache_group(entry_or_group) or _is_group_with_spec(entry_or_group):
        return group_representative_spec(cast(KVCacheGroupEntry, entry_or_group))
    if is_uniform_type_spec(entry_or_group):
        return entry_or_group.first_spec
    return unwrap_layer_spec(cast(KVCacheLayerEntry, entry_or_group))


def is_full_attention_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses full-attention allocation policy."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(entry_or_group.manager_cls, _managers.FullAttentionManager)
    spec = _representative_leaf_spec(entry_or_group)
    if FullAttentionSpec is not None:
        return isinstance(spec, FullAttentionSpec)
    # On RFC #42449 part 2, a bare AttentionSpec has no policy subclass, so
    # callers without a ManagerConfig treat AttentionSpec as full attention.
    return isinstance(spec, AttentionSpec)


def is_exact_full_attention_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True for plain (non-MLA, non-SWA, non-chunked) full attention."""
    if _GroupOffloadConfig and isinstance(entry_or_group, _GroupOffloadConfig):
        return False
    spec = _representative_leaf_spec(entry_or_group)
    if get_sliding_window(entry_or_group) is not None:
        return False
    if get_attention_chunk_size(entry_or_group) is not None:
        return False
    if _is_policy_carrier(entry_or_group):
        return (
            entry_or_group.manager_cls is _managers.FullAttentionManager
            and type(spec) is AttentionSpec
        )
    if FullAttentionSpec is not None:
        return type(spec) is FullAttentionSpec
    return type(spec) is AttentionSpec


def is_sliding_window_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses sliding-window allocation policy."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(entry_or_group.manager_cls, _managers.SlidingWindowManager)
    spec = _representative_leaf_spec(entry_or_group)
    if SlidingWindowSpec is not None:
        return isinstance(spec, SlidingWindowSpec)
    return get_sliding_window(entry_or_group) is not None


def is_encoder_only_spec(spec_or_group: KVCachePolicySubject) -> bool:
    """Return True for legacy `EncoderOnlyAttentionSpec` (absent on new API)."""
    if EncoderOnlyAttentionSpec is None:
        return False
    return isinstance(
        _representative_leaf_spec(spec_or_group), EncoderOnlyAttentionSpec
    )


def is_mamba_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` represents a Mamba/GDN/KDA state cache."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(entry_or_group.manager_cls, _managers.MambaManager)
    leaves = iter_leaf_specs(entry_or_group)
    return bool(leaves) and isinstance(leaves[0], MambaSpec)


def is_circular_buffer_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses circular-buffer ring allocation."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(
            entry_or_group.manager_cls, _managers_v2.CircularBufferManager
        )
    if CircularBufferSpec is None:
        return False
    return isinstance(_representative_leaf_spec(entry_or_group), CircularBufferSpec)


def get_sliding_window(entry_or_group: KVCachePolicySubject) -> int | None:
    """Return the sliding window size for a group, layer config, or spec."""
    params = _manager_params(entry_or_group)
    if params is not None:
        if isinstance(params, _managers_v2.SlidingWindowManager.Params):
            return int(params.sliding_window)
        return None
    leaves = iter_leaf_specs(entry_or_group)
    if not leaves:
        return None
    leaf = leaves[0]
    if SlidingWindowSpec is not None and isinstance(leaf, SlidingWindowSpec):
        return int(cast(Any, leaf).sliding_window)
    if FullAttentionSpec is not None and isinstance(leaf, FullAttentionSpec):
        window = cast(Any, leaf).sliding_window
        return int(window) if window is not None else None
    return None


def get_kernel_sliding_window(entry_or_group: KVCachePolicySubject) -> int | None:
    """Return the kernel-enforced sliding window on a full-attention entry.

    DCP drafters use `FullAttentionManager` because vLLM's
    `SlidingWindowManager` rejects DCP, while the attention kernel still
    enforces a sliding window; `make_full_attention_entry` preserves that
    window so Raiden `skip_draft_kv` still recognizes the drafter.
    """
    if HAS_KV_CACHE_LAYER_CONFIG:
        if KernelSlidingWindowLayerConfig is not None and isinstance(
            entry_or_group, KernelSlidingWindowLayerConfig
        ):
            window = cast(Any, entry_or_group).kernel_sliding_window
            return int(window) if window is not None else None
        return None
    return get_sliding_window(entry_or_group)


def get_attention_chunk_size(entry_or_group: KVCachePolicySubject) -> int | None:
    """Return the attention chunk size for a group, layer config, or spec."""
    params = _manager_params(entry_or_group)
    if params is not None:
        if isinstance(params, _managers_v2.ChunkedLocalAttentionManager.Params):
            return int(params.attention_chunk_size)
        return None
    leaves = iter_leaf_specs(entry_or_group)
    if not leaves:
        return None
    leaf = leaves[0]
    if ChunkedLocalAttentionSpec is not None and isinstance(
        leaf, ChunkedLocalAttentionSpec
    ):
        return int(cast(Any, leaf).attention_chunk_size)
    if FullAttentionSpec is not None and isinstance(leaf, FullAttentionSpec):
        chunk_size = cast(Any, leaf).attention_chunk_size
        return int(chunk_size) if chunk_size is not None else None
    return None


def get_mamba_num_speculative_blocks(entry_or_group: KVCachePolicySubject) -> int:
    """Return the number of speculative Mamba blocks for a group or layer."""
    params = _manager_params(entry_or_group)
    if params is not None:
        if isinstance(params, _managers_v2.MambaManager.Params):
            return int(params.num_speculative_blocks)
        return 0
    leaves = iter_leaf_specs(entry_or_group)
    # On the new API a bare MambaSpec carries no allocation policy.
    if HAS_KV_CACHE_LAYER_CONFIG or not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(cast(Any, leaves[0]).num_speculative_blocks)


def get_mamba_num_prefill_checkpoint_blocks(
    entry_or_group: KVCachePolicySubject,
) -> int:
    """Return the number of prefill checkpoint blocks for a Mamba group/layer."""
    params = _manager_params(entry_or_group)
    if params is not None:
        if isinstance(params, _managers_v2.MambaManager.Params):
            return int(params.num_prefill_checkpoint_blocks)
        return 0
    leaves = iter_leaf_specs(entry_or_group)
    if HAS_KV_CACHE_LAYER_CONFIG or not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(cast(Any, leaves[0]).num_prefill_checkpoint_blocks)


def get_mamba_prefill_checkpoint_alignment(
    entry_or_group: KVCachePolicySubject,
) -> int | None:
    """Return the prefill checkpoint alignment for a Mamba group or layer."""
    params = _manager_params(entry_or_group)
    if params is not None:
        if isinstance(params, _managers_v2.MambaManager.Params):
            return params.prefill_checkpoint_alignment
        return None
    leaves = iter_leaf_specs(entry_or_group)
    if HAS_KV_CACHE_LAYER_CONFIG or not leaves or not isinstance(leaves[0], MambaSpec):
        return None
    return cast(Any, leaves[0]).prefill_checkpoint_alignment


def group_max_num_blocks_per_req(
    group_or_spec: KVCacheGroupEntry | KVCacheLayerEntry,
    vllm_config: VllmConfig,
    max_len: int | None = None,
) -> int:
    """Return max block-table entries per request for a group or spec."""
    resolved_max_len = (
        vllm_config.model_config.max_model_len if max_len is None else max_len
    )
    if _is_new_kv_cache_group(group_or_spec):
        return int(group_or_spec.max_num_blocks_per_req(vllm_config, resolved_max_len))
    if is_layer_config(group_or_spec):
        spec = group_or_spec.spec
        return int(
            cast(Any, group_or_spec.manager_cls).max_num_blocks_per_req(
                group_or_spec.manager_config,
                spec.block_size,
                spec.dcp_sharded,
                vllm_config,
                resolved_max_len,
            )
        )
    if _is_group_with_spec(group_or_spec):
        return int(
            cast(Any, group_or_spec.kv_cache_spec).max_num_blocks_per_req(
                vllm_config, resolved_max_len
            )
        )
    if not HAS_KV_CACHE_LAYER_CONFIG and isinstance(group_or_spec, KVCacheSpec):
        return int(
            cast(Any, group_or_spec).max_num_blocks_per_req(
                vllm_config, resolved_max_len
            )
        )
    # Bare KVCacheSpec on RFC #42449 part 2 (no ManagerConfig): compute the
    # full-attention block count with DCP sharding accounted for.
    spec = unwrap_layer_spec(cast(KVCacheLayerEntry, group_or_spec))
    dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
    effective_len = (
        cdiv(resolved_max_len, dcp_world_size)
        if spec.dcp_sharded and dcp_world_size > 1
        else resolved_max_len
    )
    return int(cdiv(effective_len, spec.block_size))


def group_spec_kind(group: KVCacheGroupEntry) -> KVCacheSpecKind:
    """Return the `KVCacheSpecKind` for a KV cache group."""
    if _is_new_kv_cache_group(group):
        return _managers_v2.get_kv_cache_kind(
            group.manager_config, group.distinct_specs
        )
    return _kci_v1.get_kv_cache_spec_kind(
        cast(KVCacheGroupSpecLike, group).kv_cache_spec
    )


def can_layers_share_block_table(
    named_entries: Mapping[str, KVCacheLayerEntry],
) -> bool:
    """Return whether `named_entries` can share one KV cache group."""
    if not named_entries:
        return False
    if HAS_KV_CACHE_LAYER_CONFIG:
        wrapped: dict[str, Any] = {}
        for name, entry in named_entries.items():
            if is_layer_config(entry):
                wrapped[name] = entry
            elif isinstance(entry, MambaSpec):
                wrapped[name] = _managers_v2.MambaManager.layer_config(entry)
            else:
                wrapped[name] = _managers_v2.FullAttentionManager.layer_config(entry)
        return bool(_kv_planning_v2.can_share_block_table(wrapped))
    assert UniformTypeKVCacheSpecs is not None
    return bool(UniformTypeKVCacheSpecs.is_uniform_type(cast(Any, dict(named_entries))))


def make_full_attention_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a full-attention `KVCacheLayerConfig` or `FullAttentionSpec`.

    On vLLM v0.35+, if `sliding_window` is provided, the entry keeps
    `FullAttentionManager` (for DCP compatibility) while preserving the
    kernel-enforced window on `KernelSlidingWindowLayerConfig` so Raiden
    `skip_draft_kv` still recognizes sliding-window drafters.
    """
    if HAS_KV_CACHE_LAYER_CONFIG:
        is_draft = kwargs.pop("is_draft", False)
        sliding_window = kwargs.pop("sliding_window", None)
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            **kwargs,
        )
        cfg = _managers_v2.FullAttentionManager.layer_config(spec)
        if sliding_window is not None:
            return cast(Any, KernelSlidingWindowLayerConfig)(
                manager_config=cfg.manager_config,
                spec=cfg.spec,
                is_draft=is_draft,
                kernel_sliding_window=int(sliding_window),
            )
        return replace(cfg, is_draft=is_draft) if is_draft else cfg
    assert FullAttentionSpec is not None
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )


def _sliding_window_manager_params(
    *,
    sliding_window: int,
    extra_retained_tokens: int = 0,
    bounded_replay: bool = False,
    rebuilt_by_replay: bool = False,
) -> dict[str, Any]:
    """Build kwargs accepted by the installed `SlidingWindowManager.Params`."""
    supported = {
        f.name for f in dataclass_fields(_managers_v2.SlidingWindowManager.Params)
    }
    defaults: dict[str, Any] = {
        "extra_retained_tokens": 0,
        "bounded_replay": False,
        "rebuilt_by_replay": False,
    }
    candidates = {
        "sliding_window": sliding_window,
        "extra_retained_tokens": extra_retained_tokens,
        "bounded_replay": bounded_replay,
        "rebuilt_by_replay": rebuilt_by_replay,
    }
    unsupported = [
        k for k, v in candidates.items() if k not in supported and v != defaults.get(k)
    ]
    if unsupported:
        raise TypeError(
            "Installed SlidingWindowManager.Params does not support non-default "
            f"parameters: {unsupported}"
        )
    return {k: v for k, v in candidates.items() if k in supported}


def make_sliding_window_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    sliding_window: int,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a sliding-window `KVCacheLayerConfig` or `SlidingWindowSpec`."""
    if HAS_KV_CACHE_LAYER_CONFIG:
        is_draft = kwargs.pop("is_draft", False)
        extra_retained_tokens = kwargs.pop("extra_retained_tokens", 0)
        bounded_replay = kwargs.pop("bounded_replay", False)
        rebuilt_by_replay = kwargs.pop("rebuilt_by_replay", False)
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            **kwargs,
        )
        cfg = _managers_v2.SlidingWindowManager.layer_config(
            spec,
            **_sliding_window_manager_params(
                sliding_window=sliding_window,
                extra_retained_tokens=extra_retained_tokens,
                bounded_replay=bounded_replay,
                rebuilt_by_replay=rebuilt_by_replay,
            ),
        )
        return replace(cfg, is_draft=is_draft) if is_draft else cfg
    assert SlidingWindowSpec is not None
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        sliding_window=sliding_window,
        **kwargs,
    )


def make_mla_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Construct an MLA `KVCacheLayerConfig` (new) or `MLAAttentionSpec` (old)."""
    if HAS_KV_CACHE_LAYER_CONFIG:
        is_draft = kwargs.pop("is_draft", False)
        spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            **kwargs,
        )
        cfg = _managers_v2.FullAttentionManager.layer_config(spec)
        return replace(cfg, is_draft=is_draft) if is_draft else cfg
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )


def make_sliding_window_mla_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    sliding_window: int,
    bounded_replay: bool = False,
    rebuilt_by_replay: bool = False,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a sliding-window MLA layer config or `SlidingWindowMLASpec`."""
    if HAS_KV_CACHE_LAYER_CONFIG:
        is_draft = kwargs.pop("is_draft", False)
        spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            **kwargs,
        )
        cfg = _managers_v2.SlidingWindowManager.layer_config(
            spec,
            **_sliding_window_manager_params(
                sliding_window=sliding_window,
                bounded_replay=bounded_replay,
                rebuilt_by_replay=rebuilt_by_replay,
            ),
        )
        return replace(cfg, is_draft=is_draft) if is_draft else cfg
    assert SlidingWindowMLASpec is not None
    return SlidingWindowMLASpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        sliding_window=sliding_window,
        **kwargs,
    )
