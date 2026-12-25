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
"""vLLM KV cache spec/group helpers decoupling TPU callers from v0.34 layouts.

Remove once callers migrate directly to vLLM's RFC #42449 part 2 layer-config API.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol, TypeGuard, cast

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import (
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheSpec,
    KVCacheSpecKind,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_kv_cache_spec_kind,
)


class KVCacheGroupSpecLike(Protocol):
    """Structural contract for `KVCacheGroupSpec` or test group stubs."""

    @property
    def layer_names(self) -> Sequence[str]: ...

    @property
    def kv_cache_spec(self) -> KVCacheSpec: ...


type KVCacheLayerEntry = KVCacheSpec
type KVCacheGroupEntry = KVCacheGroupSpecLike


def is_uniform_type_spec(spec: object) -> TypeGuard[UniformTypeKVCacheSpecs]:
    """Return True if `spec` is a `UniformTypeKVCacheSpecs` wrapper."""
    return isinstance(spec, UniformTypeKVCacheSpecs)


def unwrap_layer_spec(entry: KVCacheLayerEntry) -> KVCacheSpec:
    """Return the underlying `KVCacheSpec` for `entry`."""
    return entry


def replace_layer_spec[T: KVCacheLayerEntry](entry: T, spec: KVCacheSpec) -> T:
    """Return `entry` with its underlying `KVCacheSpec` replaced by `spec`."""
    del entry
    return cast(T, spec)


def mark_entry_as_draft[T: KVCacheLayerEntry](entry: T) -> T:
    """Return `entry` marked with `is_draft=True`."""
    return cast(T, replace(cast(Any, entry), is_draft=True))


def iter_leaf_specs(spec: KVCacheLayerEntry) -> tuple[KVCacheSpec, ...]:
    """Return all leaf `KVCacheSpec`s inside a `KVCacheSpec`."""
    if is_uniform_type_spec(spec):
        leaves: list[KVCacheSpec] = []
        for child in spec.kv_cache_specs.values():
            leaves.extend(iter_leaf_specs(child))
        return tuple(leaves)
    return (spec,)


def group_leaf_specs(group: KVCacheGroupEntry) -> tuple[KVCacheSpec, ...]:
    """Return all leaf `KVCacheSpec`s inside a KV cache group."""
    return iter_leaf_specs(group.kv_cache_spec)


def group_leaf_entries(group: KVCacheGroupEntry) -> tuple[KVCacheLayerEntry, ...]:
    """Return all per-layer entries inside a KV cache group."""
    return group_leaf_specs(group)


def group_named_specs(group: KVCacheGroupEntry) -> dict[str, KVCacheSpec]:
    """Return `{layer_name: KVCacheSpec}` for a KV cache group."""
    spec = group.kv_cache_spec
    if is_uniform_type_spec(spec):
        return dict(spec.kv_cache_specs)
    return {name: spec for name in group.layer_names}


def group_representative_spec(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return one representative leaf `KVCacheSpec` for `group`."""
    spec = group.kv_cache_spec
    if is_uniform_type_spec(spec):
        return spec.first_spec
    return spec


def group_representative_entry(group: KVCacheGroupEntry) -> KVCacheLayerEntry:
    """Return one representative layer entry for `group`."""
    return group_representative_spec(group)


def group_spec_for_builder(group: KVCacheGroupEntry) -> KVCacheSpec:
    """Return the spec object passed to `AttentionGroup` and metadata builders."""
    return group.kv_cache_spec


def group_block_size(group: KVCacheGroupEntry) -> int:
    """Return the token block size of `group`."""
    return int(group.kv_cache_spec.block_size)


def group_layer_page_size_bytes(group: KVCacheGroupEntry) -> int:
    """Return the per-layer page size in bytes for `group`."""
    spec = group.kv_cache_spec
    if not is_uniform_type_spec(spec):
        return int(spec.page_size_bytes)
    leaves = iter_leaf_specs(spec)
    return max(int(s.page_size_bytes) for s in leaves)


def _representative_leaf_spec(entry: KVCacheLayerEntry) -> KVCacheSpec:
    """Return one leaf `KVCacheSpec` from a layer entry."""
    if is_uniform_type_spec(entry):
        return entry.first_spec
    return entry


def is_full_attention_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True if `entry` uses full-attention allocation policy."""
    return isinstance(_representative_leaf_spec(entry), FullAttentionSpec)


def is_exact_full_attention_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True for plain (non-MLA, non-SWA, non-chunked) full attention."""
    spec = _representative_leaf_spec(entry)
    return (
        type(spec) is FullAttentionSpec
        and spec.sliding_window is None
        and spec.attention_chunk_size is None
    )


def is_sliding_window_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True if `entry` uses sliding-window allocation policy."""
    return isinstance(_representative_leaf_spec(entry), SlidingWindowSpec)


def is_encoder_only_spec(spec: KVCacheLayerEntry) -> bool:
    """Return True for `EncoderOnlyAttentionSpec`."""
    return isinstance(_representative_leaf_spec(spec), EncoderOnlyAttentionSpec)


def is_mamba_entry(entry: KVCacheLayerEntry) -> bool:
    """Return True if `entry` represents a Mamba/GDN/KDA state cache."""
    leaves = iter_leaf_specs(entry)
    return bool(leaves) and isinstance(leaves[0], MambaSpec)


def get_sliding_window(entry: KVCacheLayerEntry) -> int | None:
    """Return the sliding window size for a layer entry."""
    leaves = iter_leaf_specs(entry)
    if not leaves:
        return None
    leaf = leaves[0]
    if isinstance(leaf, SlidingWindowSpec):
        return int(leaf.sliding_window)
    if isinstance(leaf, FullAttentionSpec):
        return int(leaf.sliding_window) if leaf.sliding_window is not None else None
    return None


def get_mamba_num_speculative_blocks(entry: KVCacheLayerEntry) -> int:
    """Return the number of speculative Mamba blocks for a layer entry."""
    leaves = iter_leaf_specs(entry)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(leaves[0].num_speculative_blocks)


def get_mamba_num_prefill_checkpoint_blocks(entry: KVCacheLayerEntry) -> int:
    """Return the number of prefill checkpoint blocks for a Mamba layer entry."""
    leaves = iter_leaf_specs(entry)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return 0
    return int(leaves[0].num_prefill_checkpoint_blocks)


def get_mamba_prefill_checkpoint_alignment(entry: KVCacheLayerEntry) -> int | None:
    """Return the prefill checkpoint alignment for a Mamba layer entry."""
    leaves = iter_leaf_specs(entry)
    if not leaves or not isinstance(leaves[0], MambaSpec):
        return None
    return leaves[0].prefill_checkpoint_alignment


def group_max_num_blocks_per_req(
    group: KVCacheGroupEntry,
    vllm_config: VllmConfig,
    max_len: int | None = None,
) -> int:
    """Return max block-table entries per request for a KV cache group."""
    resolved_max_len = (
        vllm_config.model_config.max_model_len if max_len is None else max_len
    )
    return int(
        group.kv_cache_spec.max_num_blocks_per_req(vllm_config, resolved_max_len)
    )


def group_spec_kind(group: KVCacheGroupEntry) -> KVCacheSpecKind:
    """Return the `KVCacheSpecKind` for a KV cache group."""
    return get_kv_cache_spec_kind(group.kv_cache_spec)


def can_layers_share_block_table(
    named_entries: Mapping[str, KVCacheLayerEntry],
) -> bool:
    """Return whether `named_entries` can share one KV cache group."""
    if not named_entries:
        return False
    return bool(UniformTypeKVCacheSpecs.is_uniform_type(dict(named_entries)))


def make_full_attention_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a `FullAttentionSpec` layer entry."""
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )


def make_sliding_window_entry(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    sliding_window: int,
    **kwargs: Any,
) -> KVCacheLayerEntry:
    """Build a `SlidingWindowSpec` layer entry."""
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
    """Build an `MLAAttentionSpec` layer entry."""
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        **kwargs,
    )
