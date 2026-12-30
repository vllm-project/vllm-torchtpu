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
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core import single_type_kv_cache_manager as _managers
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpecKind,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_torchtpu.core import kv_cache_compat as kcc
from vllm_torchtpu.core.runner_slot_mamba import (
    RunnerSlotMambaManager,
    check_runner_slot_groups,
    maybe_runner_slot_mamba_spec,
    register_runner_slot_mamba_spec,
)
from vllm_torchtpu.kv_cache_spec_normalizer import normalize_kv_cache_specs_for_tpu
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.offload import raiden_store
from vllm_torchtpu.runner.pcp.head_tail_sharding_plan import mla_kv_page_size
from vllm_torchtpu.runner.tpu_pooling import compute_pooling_kv_cache_cap_bytes


def _make_kv_cache_group(
    layer_names: list[str],
    entry_or_specs: kcc.KVCacheLayerEntry | Mapping[str, kcc.KVCacheLayerEntry],
    **kwargs: Any,
) -> kcc.KVCacheGroupEntry:
    assert kcc.HAS_KV_CACHE_LAYER_CONFIG
    assert kcc.KVCacheGroup is not None
    if isinstance(entry_or_specs, Mapping):
        first = next(iter(entry_or_specs.values()))
        if kcc.is_layer_config(first):
            return kcc.KVCacheGroup.from_layers(
                cast(Any, dict(entry_or_specs)), **kwargs
            )
        first_spec = kcc.unwrap_layer_spec(first)
        manager_config = kwargs.pop(
            "manager_config",
            kcc.ManagerConfig(
                _managers.FullAttentionManager,
                _managers.FullAttentionManager.Params(),
            ),
        )
        block_size = kwargs.pop("block_size", first_spec.block_size)
        dcp_sharded = kwargs.pop("dcp_sharded", first_spec.dcp_sharded)
        return kcc.KVCacheGroup(
            kv_cache_specs={
                name: kcc.unwrap_layer_spec(entry)
                for name, entry in entry_or_specs.items()
            },
            manager_config=manager_config,
            block_size=block_size,
            dcp_sharded=dcp_sharded,
            **kwargs,
        )
    if kcc.is_layer_config(entry_or_specs):
        return kcc.KVCacheGroup.from_layers(
            cast(Any, {name: entry_or_specs for name in layer_names}), **kwargs
        )
    spec = kcc.unwrap_layer_spec(entry_or_specs)
    mgr_cls: Any = (
        _managers.MambaManager
        if isinstance(spec, MambaSpec)
        else _managers.FullAttentionManager
    )
    manager_config = kwargs.pop(
        "manager_config", kcc.ManagerConfig(mgr_cls, mgr_cls.Params())
    )
    block_size = kwargs.pop("block_size", spec.block_size)
    dcp_sharded = kwargs.pop("dcp_sharded", spec.dcp_sharded)
    return kcc.KVCacheGroup(
        kv_cache_specs={name: spec for name in layer_names},
        manager_config=manager_config,
        block_size=block_size,
        dcp_sharded=dcp_sharded,
        **kwargs,
    )


def test_layer_entry_construction_and_predicates():
    fa = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    fa_draft = kcc.make_full_attention_entry(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
        is_draft=True,
    )
    swa = kcc.make_sliding_window_entry(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    mla = kcc.make_mla_entry(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    swa_mla = kcc.make_sliding_window_mla_entry(
        block_size=16,
        num_kv_heads=1,
        head_size=1024,
        dtype=torch.uint8,
        sliding_window=128,
        rebuilt_by_replay=True,
    )
    ring = _managers.CircularBufferManager.layer_config(
        AttentionSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=512,
            head_size_v=0,
            dtype=torch.float32,
        )
    )

    assert kcc.is_full_attention_entry(fa)
    assert kcc.is_exact_full_attention_entry(fa)
    assert not kcc.is_sliding_window_entry(fa)
    assert fa_draft.is_draft is True
    assert fa.is_draft is False

    assert kcc.is_sliding_window_entry(swa)
    assert not kcc.is_full_attention_entry(swa)
    assert kcc.get_sliding_window(swa) == 128

    assert kcc.is_full_attention_entry(mla)
    assert not kcc.is_exact_full_attention_entry(mla)
    assert isinstance(kcc.unwrap_layer_spec(mla), MLAAttentionSpec)

    assert kcc.is_sliding_window_entry(swa_mla)
    assert kcc.get_sliding_window(swa_mla) == 128
    if kcc.is_layer_config(swa_mla):
        assert swa_mla.manager_config.params.rebuilt_by_replay is True
        assert swa_mla.manager_config.params.bounded_replay is False

    assert kcc.is_circular_buffer_entry(ring)
    assert not kcc.is_full_attention_entry(ring)

    chunked = _managers.ChunkedLocalAttentionManager.layer_config(
        AttentionSpec(
            block_size=16,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.bfloat16,
        ),
        attention_chunk_size=64,
    )
    assert kcc.get_attention_chunk_size(chunked) == 64
    assert kcc.get_attention_chunk_size(fa) is None
    assert not kcc.is_exact_full_attention_entry(chunked)


def test_group_max_num_blocks_per_req_dispatches_layer_config():
    ring = _managers.CircularBufferManager.layer_config(
        AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            head_size_v=0,
            dtype=torch.float32,
        )
    )
    dummy_vcfg = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(max_model_len=1024),
    )
    # Full attention would require 1024 // 16 = 64 blocks; circular buffer
    # dispatches to CircularBufferManager.max_num_blocks_per_req (-> 1).
    assert kcc.group_max_num_blocks_per_req(ring, dummy_vcfg, 1024) == 1


def test_sliding_window_params_rejects_unsupported_non_default(monkeypatch):
    if not kcc.HAS_KV_CACHE_LAYER_CONFIG:
        return

    @dataclass(frozen=True)
    class _MinimalParams:
        sliding_window: int

    monkeypatch.setattr(_managers.SlidingWindowManager, "Params", _MinimalParams)
    with pytest.raises(TypeError, match="rebuilt_by_replay"):
        kcc._sliding_window_manager_params(sliding_window=128, rebuilt_by_replay=True)
    assert kcc._sliding_window_manager_params(sliding_window=128) == {
        "sliding_window": 128
    }


def test_normalizer_and_pooling_cap_preserve_policy():
    fa = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    swa = kcc.make_sliding_window_entry(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    norm = normalize_kv_cache_specs_for_tpu(
        {"l0": fa, "l1": swa},
        torch.bfloat16,
        attention_backend=PallasAttentionBackend,
    )
    assert kcc.is_full_attention_entry(norm["l0"])
    assert kcc.is_sliding_window_entry(norm["l1"])
    assert kcc.get_sliding_window(norm["l1"]) == 128
    assert isinstance(kcc.unwrap_layer_spec(norm["l0"]), AttentionSpec)

    cap = compute_pooling_kv_cache_cap_bytes(
        {"l0": norm["l0"], "l1": norm["l0"]},
        max_model_len=128,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        async_scheduling=False,
        long_prefill_token_threshold=0,
    )
    assert cap is not None and cap > 0


def test_group_page_sizes_and_raiden_helpers(monkeypatch):
    fa = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    per_layer = kcc.unwrap_layer_spec(fa).page_size_bytes
    grp_fa = _make_kv_cache_group(["l0", "l1"], fa)
    assert kcc.group_block_size(grp_fa) == 16
    assert kcc.group_layer_page_size_bytes(grp_fa) == per_layer
    assert kcc.group_total_page_size_bytes(grp_fa) == 2 * per_layer
    assert kcc.group_spec_kind(grp_fa) is KVCacheSpecKind.FULL_ATTENTION

    mla = kcc.make_mla_entry(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    mla_pg = kcc.unwrap_layer_spec(mla).page_size_bytes
    grp_mla = _make_kv_cache_group(["m0"], mla)
    cfg_mla = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[
            KVCacheTensor(
                size=8 * mla_pg,
                layers=["m0"],
                layer_stride=8 * mla_pg,
                block_stride=mla_pg,
            )
        ],
        kv_cache_groups=[grp_mla],
    )
    assert mla_kv_page_size(cfg_mla) == 16
    assert raiden_store._worker_kv_bytes_per_block(cfg_mla) == mla_pg

    swa_mla = kcc.make_sliding_window_mla_entry(
        block_size=16,
        num_kv_heads=1,
        head_size=1024,
        dtype=torch.uint8,
        sliding_window=128,
        bounded_replay=True,
    )
    if kcc.is_layer_config(swa_mla):
        assert swa_mla.manager_config.params.bounded_replay is True
        assert swa_mla.manager_config.params.rebuilt_by_replay is False
    grp_swa_mla = _make_kv_cache_group(["s0"], swa_mla)
    cfg_multi = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[grp_mla, grp_swa_mla],
    )
    monkeypatch.setattr(raiden_store, "_all_ranks_leaf_kv_cache_specs", None)
    leaves = raiden_store.record_all_ranks_leaf_kv_cache_specs([cfg_multi])
    assert len(leaves) == 2
    assert raiden_store.has_multi_shapes_kv_caches() is True


def test_runner_slot_mamba_dual_api():
    assert (
        kcc.get_manager_cls(
            kcc.make_full_attention_entry(
                block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
            )
        )
        is _managers.FullAttentionManager
    )
    register_runner_slot_mamba_spec()
    mamba_spec = MambaSpec(
        shapes=((4, 16), (4, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    if kcc.HAS_KV_CACHE_LAYER_CONFIG:
        entry = _managers.MambaManager.layer_config(mamba_spec)
    else:
        entry = mamba_spec
    dummy_vcfg = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        speculative_config=None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(max_model_len=128),
    )
    rs_entry = maybe_runner_slot_mamba_spec(entry, dummy_vcfg, runner_owns_slots=True)
    assert kcc.get_manager_cls(rs_entry) is RunnerSlotMambaManager
    grp_rs = _make_kv_cache_group(["g0"], rs_entry)
    assert kcc.group_max_num_blocks_per_req(rs_entry, dummy_vcfg, 128) == 1
    assert kcc.group_max_num_blocks_per_req(grp_rs, dummy_vcfg, 128) == 1
    cfg_rs = KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[grp_rs])
    check_runner_slot_groups(cfg_rs, runner_owns_slots=True)
    with pytest.raises(RuntimeError):
        check_runner_slot_groups(cfg_rs, runner_owns_slots=False)

    grp_plain = _make_kv_cache_group(["g0"], entry)
    cfg_plain = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[grp_plain]
    )
    check_runner_slot_groups(cfg_plain, runner_owns_slots=False)


def test_can_layers_share_block_table_wraps_mamba_and_mixed_entries():
    fa = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    swa = kcc.make_sliding_window_entry(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    bare_fa = AttentionSpec(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    assert kcc.can_layers_share_block_table({}) is False
    assert kcc.can_layers_share_block_table({"l0": fa, "l1": fa}) is True
    assert kcc.can_layers_share_block_table({"l0": fa, "l1": swa}) is False
    assert kcc.can_layers_share_block_table({"l0": fa, "l1": bare_fa}) is True
    assert kcc.can_layers_share_block_table({"l0": bare_fa, "l1": bare_fa}) is True

    mamba_a = MambaSpec(
        shapes=((4, 16), (4, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mamba_b = MambaSpec(
        shapes=((4, 32), (4, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    assert kcc.can_layers_share_block_table({"m0": mamba_a, "m1": mamba_a}) is True
    assert kcc.can_layers_share_block_table({"m0": mamba_a, "m1": mamba_b}) is False
    if kcc.HAS_KV_CACHE_LAYER_CONFIG:
        wrapped_a = _managers.MambaManager.layer_config(mamba_a)
        assert (
            kcc.can_layers_share_block_table({"m0": wrapped_a, "m1": mamba_a}) is True
        )
        offload_cfg = kcc._GroupOffloadConfig(
            group_idx=0,
            tokens_per_block=16,
            tokens_per_chunk=16,
            hashes_per_chunk=1,
            kv_event_group_spec=None,
            sliding_window_size_in_chunks=None,
            block_size=16,
            manager_config=_managers.FullAttentionManager.config(),
        )
        assert kcc.is_exact_full_attention_entry(offload_cfg) is False
        with pytest.raises(TypeError, match="GroupOffloadConfig"):
            kcc._representative_leaf_spec(offload_cfg)


def test_make_full_attention_entry_preserves_kernel_sliding_window():
    plain = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    windowed = kcc.make_full_attention_entry(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    assert kcc.is_full_attention_entry(windowed)
    assert kcc.is_exact_full_attention_entry(windowed)
    assert not kcc.is_sliding_window_entry(windowed)
    assert kcc.get_sliding_window(windowed) is None
    assert kcc.get_kernel_sliding_window(plain) is None
    assert kcc.get_kernel_sliding_window(windowed) == 128

    draft = kcc.mark_entry_as_draft(windowed)
    replaced = kcc.replace_layer_spec(
        draft,
        AttentionSpec(
            block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
        ),
    )
    unpickled = pickle.loads(pickle.dumps(replaced))
    assert kcc.get_kernel_sliding_window(unpickled) == 128
    assert raiden_store.is_draft_kv_layer_config(unpickled) is True
    assert not raiden_store.is_draft_kv_layer_config(kcc.mark_entry_as_draft(plain))
