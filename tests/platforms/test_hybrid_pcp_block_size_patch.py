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
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu import _patch_vllm_hybrid_pcp_block_sizes


def _config(
    *, pcp: int, enable_prefix_caching: bool = False, connector_enabled: bool = False
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=512,
            enable_prefix_caching=enable_prefix_caching,
            enable_extensible_kv_cache=False,
            prefix_match_unit=None,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
            # PallasAttentionBackend's default layout.
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=pcp,
        ),
        max_in_flight_tokens=65536,
        kv_transfer_config=object() if connector_enabled else None,
        attention_config=SimpleNamespace(hisparse_config=None),
    )


def _full_layer(block_size: int = 512):
    return FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.bfloat16,
        )
    )


def _mamba_layer(block_size: int = 4096):
    return MambaManager.layer_config(
        MambaSpec(
            block_size=block_size,
            shapes=((3, 8192),),
            dtypes=(torch.bfloat16,),
        ),
        enable_prefix_caching=True,
    )


def _sliding_layer():
    return SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=512,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.bfloat16,
        ),
        sliding_window=1024,
    )


def _kv_cache_config(layers: dict[str, KVCacheLayerConfig], num_blocks: int = 8):
    """One KV cache group per layer."""
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({name: layer}) for name, layer in layers.items()
        ],
    )


def _resolve_outcome(resolver, kv_cache_config, vllm_config):
    try:
        return "return", resolver(kv_cache_config, vllm_config)
    except ValueError as error:
        return "value_error", str(error)


def test_hybrid_full_attention_mamba_pcp_resolves_effective_block_size():
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.engine import core as engine_core

    assert engine_core.resolve_kv_cache_block_sizes is resolve_kv_cache_block_sizes

    kv_cache_config = _kv_cache_config({"attn": _full_layer(), "gdn": _mamba_layer()})

    assert resolve_kv_cache_block_sizes(kv_cache_config, _config(pcp=8)) == (
        32768,
        32768,
    )
    assert resolve_kv_cache_block_sizes(
        kv_cache_config, _config(pcp=8, enable_prefix_caching=True)
    ) == (32768, 4096)


def test_hybrid_pcp_non_caching_mamba_backs_off_hash_block_size_with_connector():
    """Without Mamba prefix caching, a KV connector must still back off to
    `(scheduler_block_size, scheduler_block_size)` matching upstream
    `kv_cache_utils.resolve_kv_cache_block_sizes`, avoiding gcd shrinkage or
    `prefix_match_unit` divisibility errors on `mamba_block_size = max_model_len`."""
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    non_caching_mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=66560,
            shapes=((3, 8192),),
            dtypes=(torch.bfloat16,),
        ),
        enable_prefix_caching=False,
    )
    kv_cache_config = _kv_cache_config(
        {"attn": _full_layer(block_size=8192), "gdn": non_caching_mamba}
    )
    vllm_config = _config(pcp=8, enable_prefix_caching=False, connector_enabled=True)
    vllm_config.cache_config.prefix_match_unit = 4096
    # Effective block sizes: attn = 8192 * 8 = 65536, mamba = 66560 * 8 = 532480.
    # lcm(65536, 532480) = 4259840.
    assert resolve_kv_cache_block_sizes(kv_cache_config, vllm_config) == (
        4259840,
        4259840,
    )


def test_hybrid_pcp_projected_groups_use_distinct_specs():
    """Groups projected onto a pipeline stage can have empty `kv_cache_specs`
    while retaining `unprojected_specs` (`distinct_specs`)."""
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    attn_512 = _full_layer(block_size=512)
    attn_1024 = _full_layer(block_size=1024)
    mamba_layer = _mamba_layer()
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={},
                manager_config=attn_512.manager_config,
                block_size=512,
                # Two distinct specs with lcm 1024 (> group.block_size=512) so
                # dropping the `distinct_specs` branch would produce 4096
                # instead of 8192 for the hash block size.
                unprojected_specs=(attn_512.spec, attn_1024.spec),
            ),
            KVCacheGroup(
                kv_cache_specs={},
                manager_config=mamba_layer.manager_config,
                block_size=mamba_layer.spec.block_size,
                unprojected_specs=(mamba_layer.spec,),
            ),
        ],
    )

    assert resolve_kv_cache_block_sizes(kv_cache_config, _config(pcp=8)) == (
        32768,
        32768,
    )
    assert resolve_kv_cache_block_sizes(
        kv_cache_config, _config(pcp=8, enable_prefix_caching=True)
    ) == (32768, 8192)

    from vllm.v1.core.kv_cache_coordinator import (
        HybridKVCacheCoordinator,
        get_kv_cache_coordinator,
    )

    # Cross-worker `needs_kv_cache_zeroing` is set after projection; `replace`
    # must preserve it even when local `kv_cache_specs` are empty on this stage.
    kv_cache_config.needs_kv_cache_zeroing = True
    coordinator = get_kv_cache_coordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=65536,
        max_in_flight_tokens=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=32768,
        hash_block_size=8192,
    )
    assert isinstance(coordinator, HybridKVCacheCoordinator)
    assert coordinator.kv_cache_config.needs_kv_cache_zeroing is True
    assert [
        tuple(spec.block_size for spec in group.unprojected_specs)
        for group in coordinator.kv_cache_config.kv_cache_groups
    ] == [(4096, 8192), (32768,)]
    assert [
        tuple(spec.block_size for spec in group.unprojected_specs)
        for group in kv_cache_config.kv_cache_groups
    ] == [(512, 1024), (4096,)]


def test_hybrid_dcp_empty_groups_use_manager_policy():
    """Empty `KVCacheGroup`s (no `kv_cache_specs` or `distinct_specs`) must be
    scaled by their `dcp_sharded` flag under DCP, matching upstream vLLM:
    non-DCP-sharded groups (e.g. `MambaManager`) stay unscaled while
    `dcp_sharded=True` groups scale by `max(pcp, dcp)`."""
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_coordinator import (
        HybridKVCacheCoordinator,
        get_kv_cache_coordinator,
    )

    attn_layer = _full_layer(block_size=512)
    replicated_attn_layer = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=2048,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        )
    )
    mamba_layer = _mamba_layer(block_size=2048)
    empty_mamba_group = KVCacheGroup(
        kv_cache_specs={},
        manager_config=mamba_layer.manager_config,
        block_size=2048,
        dcp_sharded=False,
    )
    empty_replicated_attn_group = KVCacheGroup(
        kv_cache_specs={},
        manager_config=attn_layer.manager_config,
        block_size=2048,
        dcp_sharded=False,
    )
    empty_attn_group = KVCacheGroup(
        kv_cache_specs={},
        manager_config=attn_layer.manager_config,
        block_size=1024,
        dcp_sharded=True,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"attn": attn_layer}),
            KVCacheGroup.from_layers({"replicated_attn": replicated_attn_layer}),
            KVCacheGroup.from_layers({"gdn": mamba_layer}),
            empty_mamba_group,
            empty_replicated_attn_group,
            empty_attn_group,
        ],
    )
    # With dcp=4:
    # - attn(512, dcp_sharded=True) -> 2048,
    #   replicated_attn(2048, dcp_sharded=False) -> 2048,
    #   gdn(2048, dcp_sharded=False) -> 2048,
    #   empty_mamba(2048, dcp_sharded=False) -> 2048,
    #   empty_replicated_attn(2048, dcp_sharded=False) -> 2048,
    #   empty_attn(1024, dcp_sharded=True) -> 4096, so
    #   physical_scheduler_block_size = 4096 and logical_pcp_world_size = 1.
    # - If replicated_attn, empty_mamba, or empty_replicated_attn were scaled
    #   by DCP, lcm would inflate to 8192 and raise ValueError against
    #   scheduler_block_size=4096.
    # - If empty_attn were NOT scaled by DCP, lcm would stay 2048, inferring
    #   logical_pcp_world_size = 2 and raising ValueError because hybrid PCP
    #   does not support DCP.
    coordinator = get_kv_cache_coordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=65536,
        max_in_flight_tokens=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=4,
        scheduler_block_size=4096,
        hash_block_size=2048,
        allow_partial_hash_hits=False,
    )
    assert isinstance(coordinator, HybridKVCacheCoordinator)
    assert [m.block_size for m in coordinator.single_type_managers] == [
        2048,
        2048,
        2048,
        2048,
        2048,
        4096,
    ]


@pytest.mark.parametrize("allow_partial_hash_hits", [False, True])
def test_hybrid_full_attention_mamba_pcp_builds_prefix_cache_coordinator(
    allow_partial_hash_hits,
):
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_coordinator import (
        HybridKVCacheCoordinator,
        get_kv_cache_coordinator,
    )
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    kv_cache_config = _kv_cache_config(
        {"attn": _full_layer(block_size=4096), "gdn": _mamba_layer()}
    )
    vllm_config = _config(pcp=8, enable_prefix_caching=True, connector_enabled=True)
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )

    assert (scheduler_block_size, hash_block_size) == (32768, 32768)
    # The scheduler folds PCP into scheduler_block_size and passes no PCP size.
    coordinator = get_kv_cache_coordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=65536,
        max_in_flight_tokens=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size // 2,
        allow_partial_hash_hits=allow_partial_hash_hits,
    )

    assert isinstance(coordinator, HybridKVCacheCoordinator)
    assert coordinator.enable_partial_hash_hits is allow_partial_hash_hits
    assert [
        group.block_size for group in coordinator.kv_cache_config.kv_cache_groups
    ] == [32768, 32768]
    assert [manager.block_size for manager in coordinator.single_type_managers] == [
        32768,
        32768,
    ]
    # PCP is folded into the groups the coordinator sees, so it never
    # multiplies the block sizes a second time. The caller's config is left
    # untouched, i.e. still holds the physical, rank-local page sizes.
    assert [group.block_size for group in kv_cache_config.kv_cache_groups] == [
        4096,
        4096,
    ]


def test_hybrid_pcp_coordinator_recovers_pcp_folded_by_vllm_scheduler():
    """The scheduler folds PCP into scheduler blocks and passes no PCP size."""
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator

    kv_cache_config = _kv_cache_config(
        {"attn": _full_layer(block_size=2304), "gdn": _mamba_layer(block_size=2304)}
    )

    coordinator = get_kv_cache_coordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        max_in_flight_tokens=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=9216,
        hash_block_size=9216,
    )

    assert [manager.block_size for manager in coordinator.single_type_managers] == [
        9216,
        9216,
    ]


def test_hybrid_full_attention_mamba_dcp_recovers_pcp_1():
    """DCP multiplies AttentionSpec but not MambaSpec; PCP=1 must not inflate."""
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator

    kv_cache_config = _kv_cache_config(
        {"attn": _full_layer(block_size=512), "gdn": _mamba_layer(block_size=512)}
    )

    coordinator = get_kv_cache_coordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        max_in_flight_tokens=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=4,
        scheduler_block_size=2048,
        hash_block_size=512,
    )

    assert coordinator.dcp_world_size == 4
    assert [manager.block_size for manager in coordinator.single_type_managers] == [
        2048,
        512,
    ]


def test_hybrid_pcp_patch_keeps_non_mamba_scope():
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core import kv_cache_utils

    kv_cache_config = _kv_cache_config(
        {"attn": _full_layer(), "sliding": _sliding_layer()}
    )

    patched_resolver = kv_cache_utils.resolve_kv_cache_block_sizes
    original_resolver = kv_cache_utils._tpu_original_resolve_kv_cache_block_sizes
    vllm_config = _config(pcp=8)

    assert _resolve_outcome(
        patched_resolver,
        kv_cache_config,
        vllm_config,
    ) == _resolve_outcome(
        original_resolver,
        kv_cache_config,
        vllm_config,
    )


def test_hybrid_pcp_coordinator_patch_keeps_non_mamba_scope():
    """Only attention + Mamba groups get logical PCP blocks: other layouts
    reach the coordinator with their own block sizes, even when the scheduler
    block is larger."""
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator

    kv_cache_config = _kv_cache_config(
        {"attn": _full_layer(), "sliding": _sliding_layer()}
    )

    coordinator = get_kv_cache_coordinator(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        max_in_flight_tokens=4096,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=4096,
        hash_block_size=512,
    )

    assert coordinator.kv_cache_config is kv_cache_config
    assert [manager.block_size for manager in coordinator.single_type_managers] == [
        512,
        512,
    ]


@pytest.mark.parametrize(
    ("pcp", "dcp", "length", "expected_pages"),
    [
        (1, 1, 1048576, 2048),
        (16, 1, 1048576, 128),
        (16, 1, 1048577, 129),
        (1, 8, 1048576, 256),
        (1, 8, 1048577, 257),
    ],
)
def test_full_attention_capacity_counts_rank_local_pages(
    pcp, dcp, length, expected_pages
):
    _patch_vllm_hybrid_pcp_block_sizes()
    config = _config(pcp=pcp)
    config.parallel_config.decode_context_parallel_size = dcp
    config.model_config = SimpleNamespace(max_model_len=length)
    # Two FP8 KV heads on each TP2 rank of the production model.
    layer = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=512, num_kv_heads=2, head_size=256, dtype=torch.float8_e4m3fn
        )
    )
    assert layer.max_memory_usage_bytes(config) == expected_pages * 512 * 1024
    assert layer.spec.block_size == 512
    assert config.model_config.max_model_len == length


def test_pcp_1m_hybrid_capacity_admission_and_autofit():
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core import kv_cache_planning

    config = _config(pcp=16)
    config.model_config = SimpleNamespace(max_model_len=1048576)
    page_bytes = 512 * 1024
    fa = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=512, num_kv_heads=2, head_size=256, dtype=torch.float8_e4m3fn
        )
    )
    gdn = MambaManager.layer_config(
        MambaSpec(
            block_size=512,
            shapes=((3, 768), (4, 128, 128)),
            dtypes=(torch.bfloat16, torch.bfloat16),
            page_size_padded=page_bytes,
        ),
        enable_prefix_caching=True,
    )
    groups = [KVCacheGroup.from_layers({f"fa.{i}": fa for i in range(23)})]
    groups += [
        KVCacheGroup.from_layers({f"gdn.{j}.{i}": gdn for i in range(23)})
        for j in range(3)
    ]
    # FA uses 128 local pages; each of three GDN groups retains two states.
    builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    needed = kv_cache_planning._max_memory_usage_bytes_from_groups(
        builder, config, groups
    )
    assert needed == (128 + 3 * 2) * 23 * page_bytes
    usable = (1024 - 1) * 23 * page_bytes
    kv_cache_planning._check_enough_kv_cache_memory(builder, config, groups, usable)
    assert (
        kv_cache_planning._estimate_max_model_len_from_groups(
            builder, config, groups, usable
        )
        == 1048576
    )
    assert config.model_config.max_model_len == 1048576


@pytest.mark.parametrize("pcp", [4, 16])
def test_no_prefix_cache_admits_950k_with_rank_local_capacity(pcp):
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm import SamplingParams
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.request import Request

    fa = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=512, num_kv_heads=2, head_size=256, dtype=torch.float8_e4m3fn
        )
    )
    mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=1048576,
            shapes=((3, 768), (4, 128, 128)),
            dtypes=(torch.bfloat16, torch.bfloat16),
            page_size_padded=512 * 1024,
        )
    )
    config = _kv_cache_config(
        {**{f"gdn.{i}": mamba for i in range(3)}, "fa": fa}, num_blocks=1024
    )
    scheduler_block, hash_block = resolve_kv_cache_block_sizes(config, _config(pcp=pcp))
    # As the upstream Scheduler builds it: PCP folded into the block sizes.
    manager = KVCacheManager(
        config,
        max_model_len=1048576,
        max_in_flight_tokens=65536,
        scheduler_block_size=scheduler_block,
        hash_block_size=hash_block,
        enable_caching=False,
    )
    request = Request(
        "long",
        prompt_token_ids=[1] * 972800,
        sampling_params=SamplingParams(max_tokens=100),
        pooling_params=None,
    )
    blocks = manager.allocate_slots(request, 32768, full_sequence_must_fit=True)
    assert blocks is not None
    assert [m.block_size for m in manager.coordinator.single_type_managers] == (
        [1048576 * pcp] * 3 + [512 * pcp]
    )
    assert [len(b) for b in blocks.blocks] == [1, 1, 1, 32768 // (512 * pcp)]
    request.num_computed_tokens = 32768
    while request.num_computed_tokens < request.num_prompt_tokens:
        chunk = min(32768, request.num_prompt_tokens - request.num_computed_tokens)
        assert (
            manager.allocate_slots(request, chunk, full_sequence_must_fit=True)
            is not None
        )
        request.num_computed_tokens += chunk
    expected_fa_blocks = (972800 + 512 * pcp - 1) // (512 * pcp)
    assert [len(b) for b in manager.get_blocks(request.request_id).blocks] == (
        [1, 1, 1, expected_fa_blocks]
    )
    manager.free(request)
    assert manager.block_pool.get_num_free_blocks() == 1023
    # Normalization is local to the coordinator; physical storage is untouched.
    assert config.kv_cache_groups[-1].block_size == 512


def test_unpromotable_specs_are_planned_unchanged():
    """Upstream raises when local layers cannot be promoted to one type (full
    attention next to Mamba). The patch keeps the layers as they are, so hybrid
    planning neither drops them nor logs a promotion it did not make."""
    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core import kv_cache_planning

    layers = {
        "attn": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
            )
        ),
        "ssm": MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((2, 8),), dtypes=(torch.bfloat16,)),
            enable_prefix_caching=True,
        ),
    }
    assert kv_cache_planning._promote_local_kv_cache_specs(dict(layers)) == layers
    planned = dict(layers)
    kv_cache_planning.unify_hybrid_kv_cache_specs(planned)
    assert planned == layers
