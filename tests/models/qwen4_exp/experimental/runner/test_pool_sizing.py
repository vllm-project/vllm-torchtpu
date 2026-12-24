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
"""Unified pool sized from profiled HBM, after profiling on a scratch pool.

The pool used to be fixed before profiling at min(max_num_seqs x the blocks
of a max_model_len request, QWEN4_EXP_MAX_POOL_BYTES), so with 32 sequences
it was the 48 GiB default cap. Profiling then compiled its forward with
that pool allocated, and every compiled forward holds a second pool-sized
buffer: a 40 GiB pool failed the profiling compile at 96.89 GiB of 94.74.
"""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups

from tests.models.qwen4_exp.experimental.qwen38_test_utils import pin_plan
from tests.models.qwen4_exp.experimental.runner.test_pool import pool_config
from vllm_torchtpu.models.qwen4_exp.experimental import config as qconfig
from vllm_torchtpu.models.qwen4_exp.experimental import pooled_cache
from vllm_torchtpu.models.qwen4_exp.experimental.pool_layout import (
    pooled_cache_specs,
)
from vllm_torchtpu.utils import HbmBudget

GiB = 1024**3
PAGE = 512 * 1024


def test_pool_reserves_headroom_but_no_graph_copy_by_default():
    # Measured after an 8192-token profile on v7x: 15.9 GiB resident.
    blocks = qconfig.pooled_pool_blocks(
        PAGE,
        cap_available=int(87.16 * GiB) - int(15.9 * GiB),
        physical_available=int(94.74 * GiB) - int(15.9 * GiB),
        min_blocks=1,
    )
    assert blocks == (int(87.16 * GiB) - int(15.9 * GiB) - 6 * GiB) // PAGE


def test_without_graph_copies_the_utilization_cap_binds():
    blocks = qconfig.pooled_pool_blocks(
        PAGE, cap_available=70 * GiB, physical_available=78 * GiB, min_blocks=1
    )
    assert blocks == 64 * GiB // PAGE


def test_max_pool_bytes_still_caps(monkeypatch):
    pin_plan(monkeypatch, QWEN4_EXP_MAX_POOL_BYTES=20 * GiB)
    blocks = qconfig.pooled_pool_blocks(
        PAGE, cap_available=70 * GiB, physical_available=78 * GiB, min_blocks=1
    )
    assert blocks == 20 * GiB // PAGE


def test_pool_must_hold_one_max_model_len_request():
    with pytest.raises(ValueError, match="max_model_len"):
        qconfig.pooled_pool_blocks(
            PAGE, cap_available=8 * GiB, physical_available=8 * GiB, min_blocks=9000
        )


def test_hbm_sizing_is_default_unless_blocks_are_overridden(monkeypatch):
    monkeypatch.setattr(qconfig, "use_unified_pool", lambda: True)
    cfg = pool_config()
    assert qconfig.hbm_pool_sizing(cfg)
    cfg.cache_config.num_gpu_blocks_override = 1000
    assert not qconfig.hbm_pool_sizing(cfg)


class _Attention:
    cache_owners = ()
    compressed_owner = None
    main_owner = None

    def bind_pool(self, pool, compressed_owner=None, main_owner=None):
        self.cache_owners = (pool,)
        self.compressed_owner = compressed_owner
        self.main_owner = main_owner


def _model(text):
    layers = []
    for index, kind in enumerate(text.layer_types):
        ple = _Attention() if index + 1 in text.ple_layer_ids else None
        if kind == "linear_attention":
            layers.append(NS(layer_type=kind, linear_attn=NS(kv_cache=None), ple=ple))
        else:
            layers.append(NS(layer_type=kind, self_attn=_Attention(), ple=ple))
    return NS(model=NS(layers=layers))


def _cache(monkeypatch, tp=1, gpu_blocks_override=None, pp_handoff_reserve=0):
    monkeypatch.setattr(qconfig, "use_unified_pool", lambda: True)
    monkeypatch.setattr(pooled_cache, "hbm_pool_sizing", qconfig.hbm_pool_sizing)
    monkeypatch.setattr(pooled_cache, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(pooled_cache, "AttentionMetadataBuilder", lambda *a, **k: None)
    cfg = pool_config(tp)
    cfg.cache_config.num_gpu_blocks_override = gpu_blocks_override
    layout, _ = pooled_cache_specs(cfg)
    cfg.cache_config.block_size = cfg.cache_config.mamba_block_size = layout.block_size
    cfg.cache_config.gpu_memory_utilization = 0.9
    cfg.compilation_config = NS(static_forward_context={})
    runner = NS(
        vllm_config=cfg,
        cache_config=cfg.cache_config,
        max_model_len=cfg.model_config.max_model_len,
        device=torch.device("cpu"),
        kv_cache_dtype=torch.float8_e4m3fn,
        enforce_eager=True,
        may_reinitialize_input_batch=lambda *a: None,
        _build_mamba_copy_plan=lambda *a: None,
        _precompile_mamba_state_seed_copies=lambda: None,
        pp_handoff_hbm_reserve_bytes=lambda: pp_handoff_reserve,
    )
    model = _model(cfg.model_config.hf_text_config)
    return pooled_cache.Qwen4ExpPooledCache(runner, model), runner, model


def _budget(monkeypatch, used):
    budget = HbmBudget(
        total_limit=100 * GiB,
        total_used=used,
        cap=90 * GiB,
        available=90 * GiB - used,
    )
    monkeypatch.setattr(pooled_cache, "compute_hbm_budget", lambda *a: budget)


def test_dummy_pages_is_exactly_what_warmup_addresses(monkeypatch):
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    cache, _, _ = _cache(monkeypatch)
    metadata = AttentionMetadata(
        input_positions=torch.arange(700, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 700] + [700] * 6, dtype=torch.int32),
        seq_lens=torch.tensor([1, 699] + [0] * 6, dtype=torch.int32),
    )
    cache.pages = cache.dummy_pages([1, 699], active_rows=2)
    cache.dummy_metadata(metadata, active_rows=2)
    cache.pages -= 1
    with pytest.raises(AssertionError, match="dummy owner pages"):
        cache.dummy_metadata(metadata, active_rows=2)


def test_profile_on_scratch_then_planned_pool(monkeypatch):
    cache, runner, model = _cache(monkeypatch)
    _budget(monkeypatch, used=10 * GiB)
    # The dummy forward sizes a scratch pool to what it addresses.
    cache.allocate(16)
    assert (cache.pages, cache.final) == (16, False)
    scratch = cache.materialized.raw_tensors[0]
    attention = next(
        layer.self_attn for layer in model.model.layers if hasattr(layer, "self_attn")
    )
    assert attention.cache_owners[0].untyped_storage().data_ptr() == (
        scratch.untyped_storage().data_ptr()
    )
    cache.allocate(8)  # a smaller dummy reuses it
    assert cache.materialized.raw_tensors[0] is scratch

    # The worker's budget adds the scratch pool back (initialize frees it).
    budget = cache.memory_budget()
    scratch_bytes = 16 * cache.block_bytes
    physical = 90 * GiB + scratch_bytes
    # No graph-time pool copy by default: the utilization cap binds.
    expected_blocks = min(80 * GiB + scratch_bytes - 6 * GiB, physical - 6 * GiB)
    assert budget == expected_blocks // cache.block_bytes * cache.block_bytes

    # The engine plans from that budget; initialize swaps in the planned pool.
    planned = get_kv_cache_config_from_groups(
        runner.vllm_config, cache.groups, 64 * cache.block_bytes
    )
    planned.kv_cache_layout = runner.cache_config.kv_cache_layout
    _budget(monkeypatch, used=10 * GiB)
    cache.initialize(planned)
    assert (cache.pages, cache.final) == (64, True)
    pool = cache.materialized.raw_tensors[0]
    assert pool is not scratch
    assert attention.cache_owners[0].untyped_storage().data_ptr() == (
        pool.untyped_storage().data_ptr()
    )
    assert runner.kv_cache_raw_tensors == [pool]
    # Later dummy forwards (graph capture) run on the planned pool.
    cache.allocate(16)
    assert cache.materialized.raw_tensors[0] is pool


def test_memory_budget_subtracts_pp_handoff_reserve_before_headroom(monkeypatch):
    pp_handoff = 4 * GiB
    cache, _, _ = _cache(monkeypatch, pp_handoff_reserve=pp_handoff)
    _budget(monkeypatch, used=10 * GiB)
    cache.allocate(16)
    scratch_bytes = 16 * cache.block_bytes
    expected_bytes = 80 * GiB + scratch_bytes - pp_handoff - 6 * GiB
    assert cache.memory_budget() == (
        expected_bytes // cache.block_bytes * cache.block_bytes
    )


def test_blocks_override_keeps_the_fixed_pool(monkeypatch):
    cache, _, _ = _cache(monkeypatch, gpu_blocks_override=1000)
    assert cache.pages == qconfig.native_cache_capacity(
        cache.runner.vllm_config, cache.specs
    )
    assert cache.pages > 0


def test_packed_pool_plans_fewer_groups_and_binds_every_slot(monkeypatch):
    """Profiling scratch and planned pools bind packed owners and slots."""
    cache, runner, model = _cache(monkeypatch)
    attention = {
        f"model.layers.{i}.self_attn": layer.self_attn
        for i, layer in enumerate(model.model.layers)
        if hasattr(layer, "self_attn")
    }
    slots = cache.layout.compressed_slots
    compressed = [g for g in cache.groups if g.layer_names[0].endswith(".compressed_k")]
    assert len(compressed) == -(-len(attention) // slots)
    assert cache.block_bytes == cache.layout.page_bytes
    _budget(monkeypatch, used=10 * GiB)
    cache.allocate(16)
    planned = get_kv_cache_config_from_groups(
        runner.vllm_config, cache.groups, 64 * cache.block_bytes
    )
    planned.kv_cache_layout = runner.cache_config.kv_cache_layout
    for config in (None, planned):
        if config is not None:
            cache.initialize(config)
        pool = cache.materialized.raw_tensors[0]
        owners = {}
        for name, layer in attention.items():
            assert layer.cache_owners[0] is pool
            assert layer.compressed_owner == cache.layout.compressed_owner(name)
            owner, slot = layer.compressed_owner
            assert owner in cache.materialized.kv_caches
            owners.setdefault(owner, []).append(slot)
        assert all(s == list(range(len(s))) for s in owners.values())
        assert max(map(len, owners.values())) == min(slots, len(attention))


def test_paired_main_kv_pool_binds_owner_pages_and_slots(monkeypatch):
    """Profiling scratch and planned pools bind paired main KV owners."""
    pin_plan(monkeypatch, QWEN4_EXP_PACK_MAIN_KV=False)
    cache, _, _ = _cache(monkeypatch, tp=8)
    unpaired_groups = len(cache.groups)
    pin_plan(monkeypatch, QWEN4_EXP_PACK_MAIN_KV=True)
    cache, runner, model = _cache(monkeypatch, tp=8)
    attention = {
        f"model.layers.{i}.self_attn": layer.self_attn
        for i, layer in enumerate(model.model.layers)
        if hasattr(layer, "self_attn")
    }
    assert len(cache.groups) == unpaired_groups - len(attention) // 2
    _budget(monkeypatch, used=10 * GiB)
    cache.allocate(16)
    planned = get_kv_cache_config_from_groups(
        runner.vllm_config, cache.groups, 64 * cache.block_bytes
    )
    planned.kv_cache_layout = runner.cache_config.kv_cache_layout
    for config in (None, planned):
        if config is not None:
            cache.initialize(config)
        pool = cache.materialized.raw_tensors[0]
        owners = {}
        for name, layer in attention.items():
            assert layer.cache_owners[0] is pool
            assert layer.main_owner == cache.layout.main_owner(name)
            owner, slot = layer.main_owner
            assert owner in cache.materialized.kv_caches
            owners.setdefault(owner, []).append(slot)
        assert sorted(owners.values()) == [[0, 1]] * (len(attention) // 2)
