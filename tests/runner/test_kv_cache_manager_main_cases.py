"""Main's test cases for `test_kv_cache_manager.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

import dataclasses


import math


import re


from types import SimpleNamespace


from unittest.mock import MagicMock, PropertyMock, patch


import pytest


import torch


from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    get_current_vllm_config_or_none,
    set_current_vllm_config,
)


from vllm.model_executor.layers.attention import Attention, MLAAttention


from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase


from vllm.model_executor.layers.mamba.abstract import MambaBase


from vllm.v1.attention.backend import AttentionType


from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum


from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)


from vllm.v1.worker.utils import AttentionGroup


from tests.runner.runner_input_test_utils import (
    attention_layer_mock as _attention_layer_mock,
)


from vllm_torchtpu import utils


from vllm_torchtpu.core.runner_slot_mamba import RunnerSlotMambaSpec


from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackend,
    PallasMLAttentionBackend,
    VllmTPUDeepseekV32IndexerBackend,
)


from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_compressor import (
    RunLocalStateSpec,
)


from vllm_torchtpu.layers.adapter.owned_kv_cache import TpuOwnedKVCache


from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadataBuilder


from vllm_torchtpu.platforms.tpu_platform import TpuPlatform


from vllm_torchtpu.runner.kv_cache_dsv4 import DsV4KVCacheAllocator


from vllm_torchtpu.runner.kv_cache_manager import (
    KVCacheManager,
    check_kv_caches_cover_block_ids,
    copy_kv_blocks,
    sparse_mla_page_size_bytes,
)


from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


from vllm_torchtpu.worker.tpu_worker import TPUWorker


class DummyMamba(MambaBase):
    def __init__(self):
        super().__init__()

    def get_kv_cache_spec(self, vllm_config):
        return MambaSpec(
            block_size=16,
            shapes=[(4, 128), (8, 64, 32)],
            dtypes=[torch.bfloat16, torch.float32],
            page_size_padded=vllm_config.cache_config.mamba_page_size_padded,
        )

    def get_state_dtype(self):
        return (torch.bfloat16, torch.float32)

    def get_state_shape(self):
        return ((4, 128), (8, 64, 32))

    @property
    def mamba_type(self):
        return "dummy"


class DummyGdn(DummyMamba):
    """DummyMamba reporting the GDN backend, as Qwen's GDN layers do."""

    def get_kv_cache_spec(self, vllm_config):
        return dataclasses.replace(
            super().get_kv_cache_spec(vllm_config),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        )


class DummyKda(DummyMamba):
    """DummyMamba reporting LINEAR, as the KDA layers (Kimi, OLMo 3.5) do."""

    def get_kv_cache_spec(self, vllm_config):
        return dataclasses.replace(
            super().get_kv_cache_spec(vllm_config),
            mamba_type=MambaAttentionBackendEnum.LINEAR,
        )


class DummyMamba2(DummyMamba):
    """DummyMamba reporting the MAMBA2 backend, as Mamba-2 and Mamba-3 layers do."""

    def __init__(self, shapes=None):
        super().__init__()
        self._shapes = shapes

    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        return dataclasses.replace(
            spec,
            shapes=(
                tuple(self._shapes) if self._shapes is not None else tuple(spec.shapes)
            ),
            dtypes=tuple(spec.dtypes),
            mamba_type=MambaAttentionBackendEnum.MAMBA2,
        )


class _FakeReserveSpec:
    """Offloading-spec stand-in resolved via kv_connector_extra_config by
    utils.estimate_kv_connector_hbm_reserve (same lookup as vLLM's
    OffloadingSpecFactory)."""

    RESERVE_BYTES = 1024 * 1024 * 1024  # 1 GiB

    @classmethod
    def estimate_hbm_reserve_bytes(cls, vllm_config):
        return cls.RESERVE_BYTES


def _build_mock_cpu_runner(
    *,
    block_size: int = 16,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    kv_cache_layout: str = "LBNHC",
) -> MagicMock:
    """Construct a CPU-backed `TPUModelRunner` mock wired to a real `KVCacheManager`."""
    model_config = ModelConfig(
        tokenizer_mode="auto",
        trust_remote_code=False,
        seed=0,
        dtype=torch.bfloat16,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
    )
    cache_config.kv_cache_layout = kv_cache_layout
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_model_len=1024,
        is_encoder_decoder=False,
    )
    parallel_config = ParallelConfig(
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
    )
    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        parallel_config=parallel_config,
        observability_config={},
        additional_config={},
    )

    runner = MagicMock(spec=TPUModelRunner)
    runner.device = torch.device("cpu")
    runner.block_size = block_size
    runner.kv_cache_dtype = kv_cache_dtype
    runner.use_spmd = False
    runner.vllm_config = vllm_config
    runner.cache_config = vllm_config.cache_config
    runner.scheduler_config = vllm_config.scheduler_config
    runner.parallel_config = vllm_config.parallel_config
    runner._hybrid_uniform_page_size_bytes = None
    runner._subpage_kernel_block_size = None
    runner.max_num_reqs = 16
    runner.max_model_len = 1024
    runner.max_num_tokens = 2048
    runner.pin_memory = False
    runner.model_config = vllm_config.model_config
    runner.shared_kv_cache_layers = {}
    runner.runner_only_attn_layers = set()
    runner.enforce_eager = False
    runner.speculative_config = None
    runner.drafter = None
    runner.pcp_manager = None
    runner.lora_slot_write_hbm_bytes.return_value = 0
    runner.pp_handoff_hbm_reserve_bytes.return_value = 0
    runner.megakernel_hbm_reserve_bytes.return_value = 0
    # Dummy values. post_profile_hbm_reserves reads them to size the
    # routed-experts reserve, which is 0 because capture is off.
    runner.num_tokens_paddings = []
    runner.num_reqs_max_model_len = 1
    runner.post_profile_hbm_reserves = TPUModelRunner.post_profile_hbm_reserves.__get__(
        runner
    )
    runner._mamba_slot_stride = 1
    runner.kv_cache_manager = KVCacheManager(runner)
    runner._mamba_num_blocks = None
    runner._uniform_mamba_layout = vllm_config.kv_transfer_config is not None
    runner._unified_kv_layout = False
    runner.kv_cache_raw_tensors = []
    runner.get_kv_cache_spec = TPUModelRunner.get_kv_cache_spec.__get__(runner)
    runner.initialize_kv_cache = TPUModelRunner.initialize_kv_cache.__get__(runner)
    return runner


class _DsV4SWABackend(PallasMLAttentionBackend):
    """Stands in for `VllmDeepseekSparseSWABackend`."""


class _DsV4AttentionBackend(PallasAttentionBackend):
    """Stands in for `DeepseekV4TPUAttentionBackend`, a
    `PallasAttentionBackend` subclass."""


@pytest.fixture
def owned_runner():
    """A CPU runner mock for the `TpuOwnedKVCache` tests."""
    with patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
    ):
        yield _build_mock_cpu_runner()


def _owned_cache(spec, shape=None):
    """A `TpuOwnedKVCache` that declares `spec` and, if given, owns
    `shape[1:]` per block."""

    class _OwnedCache(TpuOwnedKVCache):
        def get_kv_cache_spec(self, vllm_config):
            return spec

        def kv_cache_shape(self, num_blocks):
            return None if shape is None else (num_blocks, *shape[1:])

        def get_attn_backend(self):
            return PallasMLAttentionBackend

    return _OwnedCache()


_GET_LAYERS = "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config"


def _pad_owned_regions(groups, owned_block_shapes):
    """`_pad_native_attention_regions` on `groups` ((layer names, spec) pairs)
    with the pool unshareable, so every group's native geometry is budgeted."""
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

    manager = object.__new__(KVCacheManager)
    manager.runner = SimpleNamespace(vllm_config=None)
    specs = {name: spec for names, spec in groups for name in names}
    kv_groups = [KVCacheGroupSpec(list(names), spec) for names, spec in groups]
    with (
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.can_share_attention_cache",
            return_value=False,
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_kv_cache_groups",
            return_value=kv_groups,
        ),
    ):
        return manager._pad_native_attention_regions(
            specs, PallasAttentionBackend, owned_block_shapes
        )


def _draft_dcp_impl() -> PallasAttentionBackendImpl:
    """A drafter layer's impl under DCP 2: KV whole on every rank."""
    impl = PallasAttentionBackendImpl(
        num_heads=4,
        head_size=128,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="bf16",
        kv_cache_quantized_dtype=None,
    )
    impl.kv_replicated_over_dcp = True
    return impl


def _draft_dcp_runner():
    """CPU runner under DCP 2 with one drafter attention layer `draft.0`."""
    runner = _build_mock_cpu_runner(block_size=16)
    runner.vllm_config.parallel_config.decode_context_parallel_size = 2
    runner.scheduler_config.disable_hybrid_kv_cache_manager = True
    with set_current_vllm_config(runner.vllm_config):
        impl = _draft_dcp_impl()
    layer = _attention_layer_mock(num_kv_heads=1, head_size=128)
    layer.impl = impl
    layers = {"draft.0": layer}
    runner.vllm_config.compilation_config.static_forward_context = layers
    return runner, layers


def test_get_kv_cache_spec_and_allocation_draft_kv_under_dcp():
    # Whole on every rank: the spec keeps block_size 16 (so it groups with the
    # DCP-sharded target) and budgets a 16 * 2-token page.
    kv_heads, page_tokens = 1, 32
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    runner, layers = _draft_dcp_runner()
    page_bytes = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        page_tokens, kv_heads, 128, torch.bfloat16
    )
    with patch(
        "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
        return_value=layers,
    ):
        specs = runner.get_kv_cache_spec()
    spec = specs["draft.0"]
    assert type(spec) is FullAttentionSpec
    assert (spec.block_size, spec.num_kv_heads) == (16, kv_heads)
    assert spec.page_size_bytes == page_bytes

    num_blocks = 4
    groups = get_kv_cache_groups(runner.vllm_config, specs)
    config = get_kv_cache_config_from_groups(
        runner.vllm_config, groups, num_blocks * page_bytes
    )
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(
                max_num_blocks_per_req=num_blocks,
                get_cpu_tensor=lambda: runner.block_table_cpu,
            )
        ]
    )
    with (
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        runner.initialize_kv_cache(config)
    cache = bind.call_args.args[0]["draft.0"]
    assert config.num_blocks == num_blocks
    assert tuple(cache.shape) == tuple(
        PallasAttentionBackend.get_kv_cache_shape(
            num_blocks, page_tokens, kv_heads, 128, torch.bfloat16
        )
    )
    assert cache.nbytes == num_blocks * page_bytes


@pytest.mark.parametrize(
    ("cause", "match"),
    [
        ("hma", "needs --disable-hybrid-kv-cache-manager"),
        ("unified", "no unified KV layout"),
        ("hybrid_uniform_page", "keeps its KV whole under DCP"),
    ],
)
def test_get_kv_cache_spec_rejects_draft_kv_under_dcp_layouts(cause, match):
    runner, layers = _draft_dcp_runner()
    if cause == "hma":
        runner.scheduler_config.disable_hybrid_kv_cache_manager = False
    elif cause == "unified":
        runner._unified_kv_layout = True
    else:
        runner._hybrid_uniform_page_size_bytes = 1 << 20
    with (
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value=layers,
        ),
        pytest.raises(NotImplementedError, match=match),
    ):
        runner.get_kv_cache_spec()


@pytest.mark.parametrize(
    ("hma_enabled", "has_mamba", "unified_kv_layout", "bad"),
    [
        (False, False, False, False),
        (True, False, False, True),
        (False, True, False, True),
        (False, False, True, True),
    ],
)
def test_reject_dcp_draft_layout(hma_enabled, has_mamba, unified_kv_layout, bad):
    from vllm_torchtpu.runner.kv_cache_manager import _reject_dcp_draft_layout

    def check():
        _reject_dcp_draft_layout(
            "draft.0",
            hma_enabled=hma_enabled,
            has_mamba=has_mamba,
            unified_kv_layout=unified_kv_layout,
        )

    if bad:
        with pytest.raises(NotImplementedError, match="draft.0"):
            check()
    else:
        check()


def test_draft_kv_under_dcp_shares_the_target_group_with_its_own_page():
    # A DCP-sharded target layer with the draft's KV heads and head size: one
    # KV cache group (one block table) holds both, with target pages of
    # block_size (16) tokens and draft pages of block_size * dcp (32) tokens.
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    kv_heads, head_size, num_blocks = 1, 128, 4
    runner, layers = _draft_dcp_runner()
    layers["target.0"] = _attention_layer_mock(
        num_kv_heads=kv_heads, head_size=head_size
    )
    target_page, draft_page = (
        PallasAttentionBackend.get_kv_cache_page_size_bytes(
            tokens, kv_heads, head_size, torch.bfloat16
        )
        for tokens in (16, 32)
    )
    assert draft_page > target_page
    with patch(
        "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
        return_value=layers,
    ):
        specs = runner.get_kv_cache_spec()
    assert {name: spec.block_size for name, spec in specs.items()} == {
        "draft.0": 16,
        "target.0": 16,
    }
    assert specs["target.0"].page_size_bytes == target_page
    assert specs["draft.0"].page_size_bytes == draft_page

    groups = get_kv_cache_groups(runner.vllm_config, specs)
    assert len(groups) == 1
    assert sorted(groups[0].layer_names) == ["draft.0", "target.0"]
    config = get_kv_cache_config_from_groups(
        runner.vllm_config, groups, num_blocks * (target_page + draft_page)
    )
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(
                max_num_blocks_per_req=num_blocks,
                get_cpu_tensor=lambda: runner.block_table_cpu,
            )
        ]
    )
    with (
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        runner.initialize_kv_cache(config)
    caches = bind.call_args.args[0]
    assert config.num_blocks == num_blocks
    for name, tokens, page in (
        ("target.0", 16, target_page),
        ("draft.0", 32, draft_page),
    ):
        assert tuple(caches[name].shape) == tuple(
            PallasAttentionBackend.get_kv_cache_shape(
                num_blocks, tokens, kv_heads, head_size, torch.bfloat16
            )
        ), name
        assert caches[name].nbytes == num_blocks * page, name


@pytest.mark.parametrize("unified", [False, True], ids=["per-layer", "unified"])
def test_initialize_kv_cache_defers_connector_registration(unified):
    """Both per-layer and unified initialize_kv_cache paths stash pending
    caches when a KV connector is active, deferring registration until
    register_kv_connector_caches() runs inside set_current_vllm_config."""
    num_blocks = 4
    block_size = 16
    per_layer_shape = (block_size, 4, 1, 128)
    per_layer_bytes = 16384
    layer_names = ["attn.0", "attn.1"]
    attn_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        page_size_padded=per_layer_bytes,
    )
    kv_cache_groups = [
        KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=attn_spec)
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=per_layer_bytes * num_blocks,
                layers=[layer_name],
                layer_stride=per_layer_bytes,
                block_stride=per_layer_bytes,
            )
            for layer_name in layer_names
        ],
        kv_cache_groups=kv_cache_groups,
    )

    runner = _build_mock_cpu_runner(block_size=block_size)
    runner._unified_kv_layout = unified
    runner._resolve_tpu_group_backend.return_value = PallasAttentionBackend
    runner.vllm_config.compilation_config.static_forward_context = {}
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(
                max_num_blocks_per_req=num_blocks,
                get_cpu_tensor=lambda: runner.block_table_cpu,
            )
        ]
    )
    runner.register_kv_connector_caches = (
        TPUModelRunner.register_kv_connector_caches.__get__(runner)
    )

    calls: list[tuple[str, object, object]] = []

    class FakeConnector:
        def register_kv_caches(self, caches):
            calls.append(
                ("register_kv_caches", caches, get_current_vllm_config_or_none())
            )

        def set_host_xfer_buffer_ops(self, op):
            calls.append(
                ("set_host_xfer_buffer_ops", op, get_current_vllm_config_or_none())
            )

        def register_runner(self, reg_runner):
            calls.append(
                ("register_runner", reg_runner, get_current_vllm_config_or_none())
            )

    connector = FakeConnector()
    with (
        patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        ),
        patch.object(
            PallasAttentionBackend,
            "get_kv_cache_shape",
            return_value=(num_blocks,) + per_layer_shape,
        ),
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
        patch("vllm_torchtpu.runner.kv_cache_manager.synchronize_tensors"),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_kv_transfer_group",
            return_value=connector,
        ),
    ):
        runner.initialize_kv_cache(kv_cache_config)
        bound_kv_caches = mock_bind.call_args.args[0]
        assert calls == []
        assert runner.kv_cache_manager._pending_kv_caches is bound_kv_caches
        assert runner.kv_cache_manager.has_pending_kv_connector_caches is True
        assert TPUModelRunner.has_pending_kv_connector_caches.fget(runner) is True

        runner.register_kv_connector_caches()
        assert runner.kv_cache_manager._pending_kv_caches is None
        assert runner.kv_cache_manager.has_pending_kv_connector_caches is False
        assert TPUModelRunner.has_pending_kv_connector_caches.fget(runner) is False
        # Subsequent calls are no-ops once pending caches have been consumed.
        runner.register_kv_connector_caches()

    assert [name for name, _, _ in calls] == [
        "register_kv_caches",
        "set_host_xfer_buffer_ops",
        "register_runner",
    ]
    assert calls[0][1] is bound_kv_caches
    assert calls[1][1] is copy_kv_blocks
    assert calls[2][1] is runner
    assert all(cfg is runner.vllm_config for _, _, cfg in calls)
    runner._update_num_xla_graphs.assert_called_once_with(
        "register_kv_connector_caches"
    )
