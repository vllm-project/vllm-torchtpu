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
"""KV cache layer-config and group helpers for vLLM's RFC #42449 part 2 API.

Remove once callers migrate directly to `KVCacheLayerConfig` / `KVCacheGroup`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, TypeGuard, cast

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    GroupOffloadConfig as _GroupOffloadConfig,
)
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheSpecKind,
    MambaSpec,
    ManagerConfig,
    MLAAttentionSpec,
)

type KVCacheLayerEntry = KVCacheSpec | KVCacheLayerConfig
type KVCacheGroupEntry = KVCacheGroup
type KVCachePolicySubject = KVCacheLayerEntry | KVCacheGroup | _GroupOffloadConfig


@dataclass(frozen=True, slots=True, eq=False)
class KernelSlidingWindowLayerConfig(KVCacheLayerConfig):
    """Full-attention layer config whose kernel applies a sliding window.

    DCP drafters use `FullAttentionManager` because vLLM's
    `SlidingWindowManager` rejects DCP, while preserving the kernel-enforced
    window so Raiden `skip_draft_kv` still recognizes the drafter. Excluded
    from equality and hashing so it compares equal to a plain
    `KVCacheLayerConfig` with the same `manager_config` and `spec`.
    """

    # Excluded from comparisons by the explicit `__eq__` and `__hash__` below.
    kernel_sliding_window: int | None = field(default=None, kw_only=True)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, KVCacheLayerConfig) and (
            type(other) is KVCacheLayerConfig
            or isinstance(other, KernelSlidingWindowLayerConfig)
        ):
            other_cfg = cast(KVCacheLayerConfig, other)
            return (
                self.manager_config == other_cfg.manager_config
                and self.spec == other_cfg.spec
            )
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.manager_config, self.spec))


def _is_policy_carrier(obj: object) -> bool:
    return isinstance(obj, (KVCacheLayerConfig, KVCacheGroup, _GroupOffloadConfig))


def _manager_params(entry_or_group: object) -> Any:
    if _is_policy_carrier(entry_or_group):
        return cast(Any, entry_or_group).manager_config.params
    return None


def is_layer_config(entry: object) -> TypeGuard[KVCacheLayerConfig]:
    """Return True if `entry` is a vLLM `KVCacheLayerConfig`."""
    return isinstance(entry, KVCacheLayerConfig)


def is_uniform_type_spec(_spec: object) -> TypeGuard[Any]:
    """Legacy wrapper predicate; always False on vLLM v0.35+."""
    return False


def is_encoder_only_spec(_spec_or_group: KVCachePolicySubject) -> bool:
    """Legacy encoder-only spec predicate; always False on vLLM v0.35+."""
    return False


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


def replace_layer_manager_cls[T: KVCacheLayerConfig](
    entry: T, manager_cls: type[SingleTypeKVCacheManager]
) -> T:
    """Return `entry` with its `ManagerConfig.manager_cls` replaced."""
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


def wrap_full_attention_entry(spec: KVCacheSpec) -> KVCacheLayerConfig:
    """Wrap a bare `KVCacheSpec` in `FullAttentionManager.layer_config`."""
    return FullAttentionManager.layer_config(spec)


def get_layer_kv_cache_entry(
    layer: object, vllm_config: VllmConfig
) -> KVCacheLayerEntry | None:
    """Fetch a layer's `KVCacheLayerConfig` (falling back to `get_kv_cache_spec`)."""
    getter = getattr(layer, "get_kv_cache_config", None)
    if callable(getter):
        return cast(KVCacheLayerEntry | None, getter(vllm_config))
    return cast(Any, layer).get_kv_cache_spec(vllm_config)


def get_runner_kv_cache_entries(runner: object) -> dict[str, KVCacheLayerEntry]:
    """Fetch per-layer KV cache entries from a runner or adapter."""
    getter = getattr(runner, "get_kv_cache_layer_configs", None)
    if callable(getter):
        return cast(dict[str, KVCacheLayerEntry], getter())
    return cast(Any, runner).get_kv_cache_spec()


def iter_leaf_entries(
    spec_or_group: KVCachePolicySubject,
    *,
    include_unprojected: bool = True,
) -> tuple[KVCacheLayerEntry, ...]:
    """Return per-layer entries preserving `ManagerConfig` policy.

    When `include_unprojected` is False, empty projected `KVCacheGroup`s return
    `()` instead of falling back to `distinct_specs` / `unprojected_specs`.
    """
    if is_layer_config(spec_or_group):
        return (spec_or_group,)
    if isinstance(spec_or_group, KVCacheGroup):
        specs = (
            spec_or_group.kv_cache_specs.values()
            if spec_or_group.kv_cache_specs or not include_unprojected
            else spec_or_group.distinct_specs
        )
        return tuple(
            KVCacheLayerConfig(manager_config=spec_or_group.manager_config, spec=leaf)
            for leaf in specs
        )
    return (cast(KVCacheSpec, spec_or_group),)


def iter_leaf_specs(spec_or_group: KVCachePolicySubject) -> tuple[KVCacheSpec, ...]:
    """Return all leaf `KVCacheSpec`s inside a group, layer config, or spec."""
    if is_layer_config(spec_or_group):
        return (spec_or_group.spec,)
    if isinstance(spec_or_group, KVCacheGroup):
        if spec_or_group.kv_cache_specs:
            return tuple(spec_or_group.kv_cache_specs.values())
        return tuple(spec_or_group.distinct_specs)
    return (cast(KVCacheSpec, spec_or_group),)


def group_named_specs(group: KVCacheGroupEntry) -> dict[str, KVCacheSpec]:
    """Return `{layer_name: KVCacheSpec}` for a KV cache group."""
    return dict(group.kv_cache_specs)


def group_representative_spec(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return one representative leaf `KVCacheSpec` for `group`."""
    if group.kv_cache_specs:
        return next(iter(group.kv_cache_specs.values()))
    return group.distinct_specs[0]


def group_spec_for_builder(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return the spec object passed to `AttentionGroup` and metadata builders."""
    return group_representative_spec(group)


def group_block_size(group: KVCacheGroupEntry) -> int:
    """Return the token block size of `group`."""
    return int(group.block_size)


def group_layer_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the per-layer page size in bytes for `group`.

    `KVCacheGroup.page_size_bytes` sums across all layers in the group, so
    callers needing a single layer's page size use this helper.
    """
    return max(int(s.page_size_bytes) for s in iter_leaf_specs(group))


def group_total_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the total bytes per block across all layers in `group`."""
    return int(group.page_size_bytes)


def get_manager_cls(
    entry_or_group: KVCachePolicySubject,
) -> type[SingleTypeKVCacheManager] | None:
    """Return the `SingleTypeKVCacheManager` subclass for `entry_or_group`."""
    if _is_policy_carrier(entry_or_group):
        return cast(Any, entry_or_group).manager_cls
    return None


def _representative_leaf_spec(entry_or_group: KVCachePolicySubject) -> KVCacheSpec:
    """Return one leaf `KVCacheSpec` from a group, layer config, or spec."""
    if isinstance(entry_or_group, _GroupOffloadConfig):
        raise TypeError(
            "GroupOffloadConfig carries no KVCacheSpec; inspect its manager policy."
        )
    if isinstance(entry_or_group, KVCacheGroup):
        return group_representative_spec(entry_or_group)
    return unwrap_layer_spec(cast(KVCacheLayerEntry, entry_or_group))


def is_full_attention_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses full-attention allocation policy."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(cast(Any, entry_or_group).manager_cls, FullAttentionManager)
    return isinstance(_representative_leaf_spec(entry_or_group), AttentionSpec)


def is_exact_full_attention_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True for plain (non-MLA, non-SWA, non-chunked) full attention."""
    if isinstance(entry_or_group, _GroupOffloadConfig):
        return False
    spec = _representative_leaf_spec(entry_or_group)
    if _is_policy_carrier(entry_or_group):
        return (
            cast(Any, entry_or_group).manager_cls is FullAttentionManager
            and type(spec) is AttentionSpec
        )
    return type(spec) is AttentionSpec


def is_sliding_window_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses sliding-window allocation policy."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(cast(Any, entry_or_group).manager_cls, SlidingWindowManager)
    return False


def is_mamba_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` represents a Mamba/GDN/KDA state cache."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(cast(Any, entry_or_group).manager_cls, MambaManager)
    leaves = iter_leaf_specs(entry_or_group)
    return bool(leaves) and isinstance(leaves[0], MambaSpec)


def is_circular_buffer_entry(entry_or_group: KVCachePolicySubject) -> bool:
    """Return True if `entry_or_group` uses circular-buffer ring allocation."""
    if _is_policy_carrier(entry_or_group):
        return issubclass(cast(Any, entry_or_group).manager_cls, CircularBufferManager)
    return False


def get_sliding_window(entry_or_group: KVCachePolicySubject) -> int | None:
    """Return the sliding window size for a group or layer config."""
    params = _manager_params(entry_or_group)
    if isinstance(params, SlidingWindowManager.Params):
        return int(params.sliding_window)
    return None


def get_kernel_sliding_window(entry_or_group: KVCachePolicySubject) -> int | None:
    """Return the kernel-enforced sliding window on a full-attention entry."""
    if isinstance(entry_or_group, KernelSlidingWindowLayerConfig):
        window = cast(Any, entry_or_group).kernel_sliding_window
        return int(window) if window is not None else None
    return None


def get_mamba_num_speculative_blocks(entry_or_group: KVCachePolicySubject) -> int:
    """Return the number of speculative Mamba blocks for a group or layer."""
    params = _manager_params(entry_or_group)
    if isinstance(params, MambaManager.Params):
        return int(params.num_speculative_blocks)
    return 0


def get_mamba_num_prefill_checkpoint_blocks(
    entry_or_group: KVCachePolicySubject,
) -> int:
    """Return the number of prefill checkpoint blocks for a Mamba group/layer."""
    params = _manager_params(entry_or_group)
    if isinstance(params, MambaManager.Params):
        return int(params.num_prefill_checkpoint_blocks)
    return 0


def get_mamba_prefill_checkpoint_alignment(
    entry_or_group: KVCachePolicySubject,
) -> int | None:
    """Return the prefill checkpoint alignment for a Mamba group or layer."""
    params = _manager_params(entry_or_group)
    if isinstance(params, MambaManager.Params):
        return params.prefill_checkpoint_alignment
    return None


def group_max_num_blocks_per_req(
    group_or_spec: KVCacheGroupEntry | KVCacheLayerConfig,
    vllm_config: VllmConfig,
    max_len: int | None = None,
) -> int:
    """Return max block-table entries per request for a group or layer config."""
    resolved_max_len = (
        vllm_config.model_config.max_model_len if max_len is None else max_len
    )
    if isinstance(group_or_spec, KVCacheGroup):
        return int(group_or_spec.max_num_blocks_per_req(vllm_config, resolved_max_len))
    if is_layer_config(group_or_spec):
        spec = group_or_spec.spec
        return int(
            group_or_spec.manager_cls.max_num_blocks_per_req(
                group_or_spec.manager_config,
                spec.block_size,
                spec.dcp_sharded,
                vllm_config,
                resolved_max_len,
            )
        )
    raise TypeError(
        "Expected KVCacheGroup or KVCacheLayerConfig, "
        f"got {type(group_or_spec).__name__}"
    )


def group_spec_kind(group: KVCacheGroupEntry) -> KVCacheSpecKind:
    """Return the `KVCacheSpecKind` for a KV cache group."""
    return get_kv_cache_kind(group.manager_config, group.distinct_specs)


def can_layers_share_block_table(
    named_entries: Mapping[str, KVCacheLayerEntry],
) -> bool:
    """Return whether `named_entries` can share one KV cache group."""
    if not named_entries:
        return False
    wrapped: dict[str, KVCacheLayerConfig] = {}
    for name, entry in named_entries.items():
        if is_layer_config(entry):
            wrapped[name] = entry
        elif isinstance(entry, MambaSpec):
            wrapped[name] = MambaManager.layer_config(entry)
        else:
            wrapped[name] = FullAttentionManager.layer_config(unwrap_layer_spec(entry))
    return bool(can_share_block_table(wrapped))


def make_full_attention_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerConfig:
    """Build a full-attention `KVCacheLayerConfig`.

    If `sliding_window` is provided, the entry keeps `FullAttentionManager`
    (for DCP compatibility) while preserving the kernel-enforced window on
    `KernelSlidingWindowLayerConfig` so Raiden `skip_draft_kv` still recognizes
    sliding-window drafters.
    """
    is_draft = kwargs.pop("is_draft", False)
    sliding_window = kwargs.pop("sliding_window", None)
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )
    cfg = FullAttentionManager.layer_config(spec)
    if sliding_window is not None:
        return cast(Any, KernelSlidingWindowLayerConfig)(
            manager_config=cfg.manager_config,
            spec=cfg.spec,
            is_draft=is_draft,
            kernel_sliding_window=int(sliding_window),
        )
    return replace(cfg, is_draft=is_draft) if is_draft else cfg


def make_sliding_window_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    sliding_window: int,
    **kwargs: Any,
) -> KVCacheLayerConfig:
    """Build a sliding-window `KVCacheLayerConfig`."""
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
    cfg = SlidingWindowManager.layer_config(
        spec,
        sliding_window=sliding_window,
        extra_retained_tokens=extra_retained_tokens,
        bounded_replay=bounded_replay,
        rebuilt_by_replay=rebuilt_by_replay,
    )
    return replace(cfg, is_draft=is_draft) if is_draft else cfg


def make_mla_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerConfig:
    """Construct an MLA `KVCacheLayerConfig`."""
    is_draft = kwargs.pop("is_draft", False)
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )
    cfg = FullAttentionManager.layer_config(spec)
    return replace(cfg, is_draft=is_draft) if is_draft else cfg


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
) -> KVCacheLayerConfig:
    """Build a sliding-window MLA `KVCacheLayerConfig`."""
    is_draft = kwargs.pop("is_draft", False)
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )
    cfg = SlidingWindowManager.layer_config(
        spec,
        sliding_window=sliding_window,
        bounded_replay=bounded_replay,
        rebuilt_by_replay=rebuilt_by_replay,
    )
    return replace(cfg, is_draft=is_draft) if is_draft else cfg
