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
"""Config-only block-major layout contract for the Raiden offload path.

The block-major layout bundles the full-model KV cache into a single
contiguous array in HBM (`[kernel_blocks, F, *R]`). This aligns all layer
fragments of a logical block contiguously in memory, collapsing per-block
save/load/transfer operations from F independent DMAs into a single hardware DMA.

This module derives the layout contract ahead of physical tensor allocation:
`resolve_block_major_contract` derives fragment count, order, memory geometry,
and a deterministic logical fingerprint purely from the resolved engine and
KV cache configurations. Both the scheduler and worker ranks compute identical
contracts without requiring device pointers. When `VLLM_TPU_BLOCK_MAJOR_KV` is
disabled, it returns None; on unsupported geometries, it fails closed (raises)
to prevent cross-layout cache corruption.

The bundled attention op relies on the stock Pallas `jax_op` buffer donation
for in-place bundle updates, avoiding intermediate memory copies without
requiring dynamic capability probes.

The contract feeds three primary consumers:
- Offload namespace: Salts cache keys with the layout fingerprint to prevent
  cross-layout aliasing with layer-major entries in shared storage.
- Worker device view: Reconstructs the canonical array registered with Raiden
  for single-DMA transfers.
- Connector startup gate: Verifies layout compatibility and rejects unsupported
  model topologies early.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.kv_cache_materializer import (
    block_major_layer_indices,
    resolve_block_major_pool_layout,
    resolve_dense_block_major_geometry,
)
from vllm_torchtpu.logger import init_logger

__all__ = [
    "BLOCK_MAJOR_LAYOUT_VERSION",
    "BlockMajorContract",
    "block_major_layer_indices",
    "resolve_block_major_contract",
]

logger = init_logger(__name__)

# Schema version of the bundle memory layout (distinct from model-specific parameters).
# Included in the logical fingerprint and namespace salt to invalidate stale cache
# entries across layout format changes.
BLOCK_MAJOR_LAYOUT_VERSION = 1


@dataclass(frozen=True)
class BlockMajorContract:
    """Immutable specification of the bundled KV layout agreed upon across ranks.

    Attributes:
        fragment_count: Number of physical fragments folded into the bundle's layer
            dimension (dim 1).
        fragment_row_bytes: Byte size of a single fragment's row for one kernel block.
        bundle_row_bytes: Total contiguous byte length of one bundled kernel block
            across all fragments (= F * fragment_row_bytes).
        logical_fingerprint: Deterministic SHA-256 digest of layout parameters; must
            match across all serving peers.
    """

    fragment_count: int
    fragment_row_bytes: int
    bundle_row_bytes: int
    logical_fingerprint: str


def _canonical_layout_fingerprint(value: Mapping[str, Any]) -> str:
    """Computes a deterministic SHA-256 fingerprint from a canonical
    JSON layout payload."""
    encoded = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def resolve_block_major_contract(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
) -> BlockMajorContract | None:
    """Derives the block-major layout contract from engine and KV cache configurations.

    Args:
        vllm_config: Resolved vLLM engine configuration.
        kv_cache_config: Resolved KV cache configuration containing
            tensor specifications.

    Returns:
        A BlockMajorContract describing the bundled layout, or None if
        VLLM_TPU_BLOCK_MAJOR_KV is disabled.

    Raises:
        ValueError: If VLLM_TPU_BLOCK_MAJOR_KV is enabled but the KV cache geometry
            cannot be represented as a uniform bundle. Fails closed to prevent
            cross-layout cache corruption.
    """
    if not tpu_envs.VLLM_TPU_BLOCK_MAJOR_KV:
        return None

    # Deferred import to avoid circular dependency with raiden_store.
    from vllm_torchtpu.block_major_pool import unified_block_major_enabled
    from vllm_torchtpu.offload.raiden_store import (
        is_multi_shapes_geometry,
        resolve_kernel_geometry,
    )

    if unified_block_major_enabled(vllm_config):
        return _resolve_unified_pool_contract(vllm_config, kv_cache_config)

    (kernel_block_size, per_block_shape, kv_dtype, device_block_size) = (
        resolve_kernel_geometry(vllm_config, kv_cache_config)
    )
    if is_multi_shapes_geometry(per_block_shape):
        raise ValueError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1 not yet supported for multi-shapes KV cache."
        )

    import torch

    assert isinstance(per_block_shape, tuple)
    assert isinstance(kv_dtype, torch.dtype)
    geometry = resolve_dense_block_major_geometry(
        kv_cache_config,
        device_block_size=device_block_size,
        kernel_block_size=kernel_block_size,
        page_shape=per_block_shape,
        kv_dtype=kv_dtype,
    )
    fragment_row_bytes = geometry.fragment_row_bytes
    fragment_count = geometry.fragment_count
    fragment_layers: list[list[str]] = [[] for _ in range(fragment_count)]
    for name, index in geometry.layer_index_by_name.items():
        fragment_layers[index].append(name)
    fragment_order = tuple(
        f"{index}:{names[0]}(+{len(names) - 1})"
        for index, names in enumerate(fragment_layers)
    )

    logical_fingerprint = _canonical_layout_fingerprint(
        {
            "layout": "block-major",
            "layout_version": BLOCK_MAJOR_LAYOUT_VERSION,
            "fragment_count": fragment_count,
            "fragment_order": list(fragment_order),
            "fragment_row_bytes": fragment_row_bytes,
            "kernel_block_size": geometry.kernel_block_size,
            "device_block_size": geometry.device_block_size,
            "dtype": str(geometry.kv_dtype),
            "per_block_shape": list(geometry.page_shape),
        }
    )

    contract = BlockMajorContract(
        fragment_count=fragment_count,
        fragment_row_bytes=fragment_row_bytes,
        bundle_row_bytes=fragment_count * fragment_row_bytes,
        logical_fingerprint=logical_fingerprint,
    )
    logger.info(
        "Block-major contract: F=%d fragments x %d B kernel rows "
        "(bundle row %d B, kernel_block_size=%d, factor=1), "
        "logical_fingerprint=%s",
        contract.fragment_count,
        contract.fragment_row_bytes,
        contract.bundle_row_bytes,
        geometry.kernel_block_size,
        contract.logical_fingerprint,
    )
    return contract


def _resolve_unified_pool_contract(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
) -> BlockMajorContract:
    """Describes the merged unified pool as one block-major offload contract.

    Each fragment corresponds to one layer region's manager page (`split`
    kernel blocks), and each bundle row packs all `P` region pages for a single
    scheduler block contiguously so Raiden block indices map 1:1 to scheduler
    block IDs.
    """
    from vllm_torchtpu.offload.raiden_store import resolve_attention_geometry

    spec, kernel_block_size, per_block_shape = resolve_attention_geometry(
        vllm_config, kv_cache_config
    )
    layout = resolve_block_major_pool_layout(kv_cache_config, kernel_block_size)
    kv_dtype = spec.dtype
    device_block_size = spec.block_size
    fragment_row_bytes = layout.split * math.prod(per_block_shape) * kv_dtype.itemsize

    fragment_count = layout.num_pools
    fragment_layers = [[] for _ in range(fragment_count)]
    for name, index in layout.pool_index_by_layer.items():
        fragment_layers[index].append(name)
    fragment_order = tuple(
        f"{index}:{','.join(sorted(names))}"
        for index, names in enumerate(fragment_layers)
    )

    logical_fingerprint = _canonical_layout_fingerprint(
        {
            "layout": "block-major-unified-pool",
            "layout_version": BLOCK_MAJOR_LAYOUT_VERSION,
            "fragment_count": fragment_count,
            "fragment_order": list(fragment_order),
            "fragment_row_bytes": fragment_row_bytes,
            "device_block_size": device_block_size,
            "dtype": str(kv_dtype),
            "per_block_shape": [layout.split, *per_block_shape],
        }
    )
    contract = BlockMajorContract(
        fragment_count=fragment_count,
        fragment_row_bytes=fragment_row_bytes,
        bundle_row_bytes=fragment_count * fragment_row_bytes,
        logical_fingerprint=logical_fingerprint,
    )
    logger.info(
        "Block-major unified pool contract: P=%d regions x %d B pages "
        "(row %d B, block_size=%d), logical_fingerprint=%s",
        contract.fragment_count,
        contract.fragment_row_bytes,
        contract.bundle_row_bytes,
        device_block_size,
        contract.logical_fingerprint,
    )
    return contract
