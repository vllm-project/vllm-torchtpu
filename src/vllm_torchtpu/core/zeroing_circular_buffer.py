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
"""Circular-buffer spec and manager that record claimed blocks for zeroing.

vLLM's stock ``SingleTypeKVCacheManager.__init__`` excludes
``CircularBufferSpec`` from ``_record_new_block_ids`` even when
``needs_kv_cache_zeroing=True``. DeepSeek-V4.1's single-bank BLHNC pool
co-locates float32 compressor ring states inside mixed-dtype physical blocks;
``DeepseekCompressor`` reads ``state_cache[prev_blocks, prev_slot]`` as float32
score/state pairs before masking, where stale non-zero or NaN bit patterns from
a prior MLA/SWA/ring occupant corrupt the softmax gate. Newly claimed ring
blocks must therefore be zeroed on the worker before first use.

Mirroring ``core/runner_slot_mamba.py``, this module registers a dedicated
``ZeroingCircularBufferSpec`` / ``ZeroingCircularBufferManager`` pair via
``KVCacheSpecRegistry`` in ``TpuPlatform.register_custom_kv_cache_specs`` so
only DeepSeek-V4.1 ring groups opt in, leaving stock ``CircularBufferSpec``
and other ring models untouched with zero upstream monkey-patching.
"""

import dataclasses

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import CircularBufferSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry


@dataclasses.dataclass(frozen=True)
class ZeroingCircularBufferSpec(CircularBufferSpec):
    """A CircularBufferSpec whose newly claimed blocks are recorded for zeroing.

    Registered by ``register_zeroing_circular_buffer_spec``, not
    ``@register_kv_cache_spec``: import-time registration would run before
    vLLM's built-in specs and prevent them from loading.
    """


class ZeroingCircularBufferManager(CircularBufferManager):
    """CircularBufferManager that records newly claimed block IDs for zeroing."""

    def __init__(
        self,
        kv_cache_spec: CircularBufferSpec,
        block_pool: BlockPool,
        enable_caching: bool,
        kv_cache_group_id: int,
        scheduler_block_size: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        needs_kv_cache_zeroing: bool = False,
        max_admission_blocks_per_request: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            kv_cache_spec=kv_cache_spec,
            block_pool=block_pool,
            enable_caching=enable_caching,
            kv_cache_group_id=kv_cache_group_id,
            scheduler_block_size=scheduler_block_size,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            needs_kv_cache_zeroing=needs_kv_cache_zeroing,
            max_admission_blocks_per_request=max_admission_blocks_per_request,
            **kwargs,
        )
        if needs_kv_cache_zeroing:
            self._record_new_block_ids = True


def to_zeroing_circular_buffer_spec(
    spec: CircularBufferSpec,
) -> ZeroingCircularBufferSpec:
    """Convert a stock ``CircularBufferSpec`` into ``ZeroingCircularBufferSpec``."""
    if isinstance(spec, ZeroingCircularBufferSpec):
        return spec
    return ZeroingCircularBufferSpec(
        **{f.name: getattr(spec, f.name) for f in dataclasses.fields(spec) if f.init}
    )


def register_zeroing_circular_buffer_spec() -> None:
    """Map ZeroingCircularBufferSpec to ZeroingCircularBufferManager in vLLM."""
    KVCacheSpecRegistry.register(
        ZeroingCircularBufferSpec,
        ZeroingCircularBufferManager,
        uniform_type_base_spec=CircularBufferSpec,
    )
