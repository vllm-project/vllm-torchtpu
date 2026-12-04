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
"""Tests for ZeroingCircularBufferSpec / ZeroingCircularBufferManager registry."""

import pytest
import torch
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from vllm_torchtpu.core.zeroing_circular_buffer import (
    ZeroingCircularBufferManager,
    ZeroingCircularBufferSpec,
    register_zeroing_circular_buffer_spec,
    to_zeroing_circular_buffer_spec,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.kv_cache_dsv41 import DsV41KVCacheAllocator


def _make_circular_spec(
    *,
    spec_cls=CircularBufferSpec,
    block_size: int = 64,
) -> CircularBufferSpec:
    return spec_cls(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )


def _make_fp8_full_spec(block_size: int = 64) -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
    )


@pytest.fixture
def zeroing_circular_registered():
    """Register built-in specs first, then TPU custom specs idempotently."""
    KVCacheSpecRegistry.get_manager_class(_make_fp8_full_spec())
    TpuPlatform.register_custom_kv_cache_specs(None)


def test_registry_maps_only_zeroing_subclass_and_is_idempotent(
    zeroing_circular_registered,
):
    del zeroing_circular_registered
    stock_spec = _make_circular_spec(spec_cls=CircularBufferSpec)
    zeroing_spec = to_zeroing_circular_buffer_spec(stock_spec)
    assert type(zeroing_spec) is ZeroingCircularBufferSpec
    assert isinstance(zeroing_spec, CircularBufferSpec)
    assert to_zeroing_circular_buffer_spec(zeroing_spec) is zeroing_spec

    # Re-registering must be a no-op.
    register_zeroing_circular_buffer_spec()

    assert KVCacheSpecRegistry.get_manager_class(stock_spec) is CircularBufferManager
    assert (
        KVCacheSpecRegistry.get_manager_class(zeroing_spec)
        is ZeroingCircularBufferManager
    )
    assert (
        KVCacheSpecRegistry.get_uniform_type_base_spec(zeroing_spec)
        is CircularBufferSpec
    )


def test_stock_circular_buffer_spec_remains_unaffected_under_zeroing(
    zeroing_circular_registered,
):
    del zeroing_circular_registered
    stock_spec = _make_circular_spec(spec_cls=CircularBufferSpec)
    cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["attn.0"], kv_cache_spec=_make_fp8_full_spec()
            ),
            KVCacheGroupSpec(layer_names=["ring.0"], kv_cache_spec=stock_spec),
        ],
    )
    assert cfg.needs_kv_cache_zeroing is True
    mgr = KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=2048,
        scheduler_block_size=64,
        hash_block_size=64,
        enable_caching=False,
    )
    ring_mgr = mgr.coordinator.single_type_managers[1]
    assert type(ring_mgr) is CircularBufferManager
    mgr.coordinator.allocate_new_blocks(
        "req-0", num_tokens=128, num_tokens_main_model=128
    )
    assert ring_mgr.new_block_ids == []


def test_records_and_drains_zeroing_circular_buffer_blocks_and_external_allocs(
    zeroing_circular_registered,
):
    del zeroing_circular_registered
    zeroing_spec = _make_circular_spec(spec_cls=ZeroingCircularBufferSpec)
    cfg = KVCacheConfig(
        num_blocks=20,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["attn.0"], kv_cache_spec=_make_fp8_full_spec()
            ),
            KVCacheGroupSpec(layer_names=["state.0"], kv_cache_spec=zeroing_spec),
        ],
    )
    assert cfg.needs_kv_cache_zeroing is True
    kv_cache_mgr = KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=2048,
        scheduler_block_size=64,
        hash_block_size=64,
        enable_caching=False,
    )
    coord = kv_cache_mgr.coordinator
    ring_mgr = coord.single_type_managers[1]
    assert type(ring_mgr) is ZeroingCircularBufferManager

    # 1. allocate_new_blocks records newly claimed ring blocks once per request.
    claimed_r0 = coord.allocate_new_blocks(
        "req-0", num_tokens=128, num_tokens_main_model=128
    )
    claimed_r1 = coord.allocate_new_blocks(
        "req-1", num_tokens=128, num_tokens_main_model=128
    )
    claimed_r0_again = coord.allocate_new_blocks(
        "req-0", num_tokens=64, num_tokens_main_model=64
    )
    assert claimed_r0_again[1] == []
    expected_ring_ids = [claimed_r0[1][0].block_id, claimed_r1[1][0].block_id]
    assert len(set(expected_ring_ids)) == 2
    assert ring_mgr.new_block_ids == expected_ring_ids

    drained = kv_cache_mgr.take_new_block_ids()
    for ring_block_id in expected_ring_ids:
        assert ring_block_id in drained
    assert ring_mgr.new_block_ids == []
    assert kv_cache_mgr.take_new_block_ids() == []

    # 2. allocate_external_computed_blocks honors record_for_zeroing=True/False.
    ring_mgr.allocate_external_computed_blocks(
        "req-ext-rec",
        num_local_computed_tokens=0,
        num_external_computed_tokens=64,
        record_for_zeroing=True,
    )
    ext_rec_blocks = ring_mgr.req_to_blocks["req-ext-rec"]
    assert len(ext_rec_blocks) == 1
    assert ring_mgr.new_block_ids == [ext_rec_blocks[0].block_id]
    assert kv_cache_mgr.take_new_block_ids() == [ext_rec_blocks[0].block_id]

    ring_mgr.allocate_external_computed_blocks(
        "req-ext-norec",
        num_local_computed_tokens=0,
        num_external_computed_tokens=64,
        record_for_zeroing=False,
    )
    ext_norec_blocks = ring_mgr.req_to_blocks["req-ext-norec"]
    assert len(ext_norec_blocks) == 1
    assert ring_mgr.new_block_ids == []
    assert kv_cache_mgr.take_new_block_ids() == []


def test_skips_recording_when_zeroing_disabled(zeroing_circular_registered):
    del zeroing_circular_registered
    zeroing_spec = _make_circular_spec(spec_cls=ZeroingCircularBufferSpec)
    unzeroed_cfg = KVCacheConfig(
        num_blocks=12,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["state.0"], kv_cache_spec=zeroing_spec)
        ],
    )
    assert unzeroed_cfg.needs_kv_cache_zeroing is False
    kv_cache_mgr = KVCacheManager(
        kv_cache_config=unzeroed_cfg,
        max_model_len=2048,
        scheduler_block_size=64,
        hash_block_size=64,
        enable_caching=False,
    )
    coord = kv_cache_mgr.coordinator
    ring_mgr = coord.single_type_managers[0]
    assert type(ring_mgr) is ZeroingCircularBufferManager
    coord.allocate_new_blocks("req-0", num_tokens=256, num_tokens_main_model=256)
    assert len(coord.get_blocks("req-0")[0]) == 1
    assert ring_mgr.new_block_ids == []
    assert kv_cache_mgr.take_new_block_ids() == []


def test_dsv41_prepare_kv_cache_specs_upgrades_state_ring_to_zeroing_spec():
    raw_specs = {
        "model.layers.2.attn": MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            state_content_bytes=640,
            alignment=512,
            tokens_per_state=2,
        ),
        "model.layers.2.attn.compressor.state_cache": CircularBufferSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=1024,
            head_size_v=0,
            dtype=torch.float32,
        ),
    }
    prepared = DsV41KVCacheAllocator.prepare_kv_cache_specs(raw_specs, 16)
    state_spec = prepared["model.layers.2.attn.compressor.state_cache"]
    assert type(state_spec) is ZeroingCircularBufferSpec
    assert isinstance(state_spec, CircularBufferSpec)
    assert state_spec.block_size == 8
    assert state_spec.dtype == torch.float32
