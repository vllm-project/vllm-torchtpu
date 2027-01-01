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
"""Tests for the KV-cache spec, sizing and allocation paths.

Moved verbatim out of `tests/runner/test_tpu_runner.py` alongside the code
they cover; see vllm-project/vllm-torchtpu#713.
"""

import dataclasses
import math
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
from model_features_test_utils import turn_on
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
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import AttentionGroup

from tests.runner.runner_input_test_utils import (
    attention_layer_mock as _attention_layer_mock,
)
from vllm_torchtpu import utils
from vllm_torchtpu.core.mamba_checkpoint_retention import (
    OFF,
    OWN,
    OWN_AND_HIT,
    RetainedCheckpointMambaSpec,
)
from vllm_torchtpu.core.runner_slot_mamba import RunnerSlotMambaSpec
from vllm_torchtpu.kv_cache_materializer import MaterializedKVCache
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
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import mm_encoder_rows
from vllm_torchtpu.runner.kv_cache_dsv4 import DsV4KVCacheAllocator
from vllm_torchtpu.runner.kv_cache_manager import (
    KVCacheManager,
    _mla_with_full_attention_only,
    check_kv_caches_cover_block_ids,
    copy_kv_blocks,
    sparse_block_tokens,
    sparse_mla_page_size_bytes,
    sparse_page_tokens,
)
from vllm_torchtpu.runner.model_adapters import ModelHooks, SparseMLAKVLayout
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


@pytest.mark.parametrize("allocated_blocks", [0, 2, 3])
def test_check_kv_caches_cover_block_ids_rejects_short_cache(allocated_blocks):
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        page_size_padded=16384,
    )
    tensor = KVCacheTensor(
        size=16384 * 8,
        layers=["attn.0", "attn.1"],
        layer_stride=16384 * 4,
        block_stride=16384,
    )

    with pytest.raises(ValueError, match="scheduler can issue block IDs") as exc:
        check_kv_caches_cover_block_ids(
            {name: torch.empty((allocated_blocks, 1)) for name in tensor.layers},
            [tensor],
            4,
            lambda _: spec,
        )
    assert f"attn.0 holds {allocated_blocks} blocks" in str(exc.value)
    assert "2 layer(s) in this 131072-byte backing allocation" in str(exc.value)


def test_check_kv_caches_cover_block_ids_rejects_missing_attention_cache():
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    tensor = KVCacheTensor(
        size=spec.page_size_bytes * 8,
        layers=["attn.0", "attn.1"],
        layer_stride=spec.page_size_bytes * 4,
        block_stride=spec.page_size_bytes,
    )
    with pytest.raises(ValueError, match="Missing KV cache.*attn.1"):
        check_kv_caches_cover_block_ids(
            {"attn.0": torch.empty((4, 1))}, [tensor], 4, lambda _: spec
        )


@pytest.mark.parametrize("rope_layout", ["sparsecore", "tensorcore"])
@pytest.mark.parametrize("use_sparse", [False, True])
def test_sparse_mla_page_size_bytes(monkeypatch, rope_layout, use_sparse):
    """Sparse MLA layers measure their allocated (nope, rope) page size
    (576 B/token on SparseCore, 640 B/token on TensorCore); dense MLA layers
    and unconfigured mocks return None."""
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", rope_layout)
    layer = SimpleNamespace(head_size=576, use_sparse=use_sparse)
    got = sparse_mla_page_size_bytes(layer, 256, torch.float8_e4m3fn)
    expected = (
        None if not use_sparse else (576 if rope_layout == "sparsecore" else 640) * 256
    )
    assert got == expected
    assert (
        sparse_mla_page_size_bytes(
            MagicMock(spec=MLAAttention), 256, torch.float8_e4m3fn
        )
        is None
    )


@pytest.mark.parametrize("layout", ["sparsecore", "tensorcore"])
def test_get_kv_cache_spec_sparse_mla(monkeypatch, layout):
    """By default (SparseCore), a sparse MLA layer publishes its 576 B/token
    page and the TPU normalizer preserves it; on TensorCore it publishes the
    640 B/token padded page. Runs on CPU."""
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", layout)
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", layout)
    runner = _sparse_mla_spec_runner(block_size=16)
    mock_mla = MagicMock(spec=MLAAttention)
    mock_mla.num_kv_heads = 1
    mock_mla.head_size = 576
    mock_mla.use_sparse = True
    spec = _sparse_mla_specs(runner, {"mla_0": mock_mla})["mla_0"]

    token_bytes = 576 if layout == "sparsecore" else 640
    assert isinstance(spec, MLAAttentionSpec)
    assert spec.page_size_bytes == token_bytes * runner.block_size
    assert spec.state_content_bytes == token_bytes
    assert spec.num_head_slots == 1


def _sparse_mla_spec_runner(block_size: int) -> MagicMock:
    """A runner mock whose real `get_kv_cache_spec` publishes MLA layers."""
    runner = MagicMock(spec=TPUModelRunner)
    runner.block_size = block_size
    runner.kv_cache_dtype = torch.float8_e4m3fn
    runner.vllm_config = MagicMock()
    runner.vllm_config.speculative_config = None
    runner.cache_config = runner.vllm_config.cache_config = CacheConfig(
        block_size=block_size, gpu_memory_utilization=0.9, cache_dtype="auto"
    )
    runner.scheduler_config = runner.vllm_config.scheduler_config = SimpleNamespace(
        disable_hybrid_kv_cache_manager=False
    )
    runner.vllm_config.attention_config = None  # no HiSparse
    runner.use_spmd = False
    runner._hybrid_uniform_page_size_bytes = None
    runner._subpage_kernel_block_size = None
    runner._unified_kv_layout = False
    runner._mamba_num_blocks = None
    runner._uniform_mamba_layout = False
    runner.shared_kv_cache_layers = {}
    runner.runner_only_attn_layers = set()
    runner.speculative_config = None
    runner.drafter = None
    runner.pcp_manager = None
    runner.kv_cache_manager = KVCacheManager(runner)
    runner.get_kv_cache_spec = TPUModelRunner.get_kv_cache_spec.__get__(runner)
    return runner


def _sparse_mla_specs(runner, layers):
    """The specs `runner.get_kv_cache_spec` publishes for `layers`."""
    with (
        patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasMLAttentionBackend
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value=layers,
        ),
    ):
        return runner.get_kv_cache_spec()


class _DeclaredSparseMLA(MLAAttention, SparseMLAKVLayout):
    """A sparse MLA layer type that declares its KV cache layout."""


def _declared_sparse_mla(**layout) -> MagicMock:
    layer = MagicMock(spec=_DeclaredSparseMLA)
    layer.num_kv_heads = 1
    layer.head_size = 576
    layer.use_sparse = True
    layer.kv_token_shards = 0
    layer.kv_shard_page_tokens = 128
    layer.kv_sliding_window = None
    for name, value in layout.items():
        setattr(layer, name, value)
    return layer


def test_sparse_page_and_block_tokens_follow_the_declared_layout():
    """A layer of the declared type whose cache 8 ranks split by token keeps
    128 tokens of a 1,024-token block a page; with a window its group's block
    is that page. A layer of any other type keeps pages of whole blocks, even
    with the attributes set."""
    split = _declared_sparse_mla(kv_token_shards=8)
    window = _declared_sparse_mla(kv_token_shards=8, kv_sliding_window=512)
    assert sparse_page_tokens(split, 1024) == 128
    assert sparse_block_tokens(split, 1024) == 1024
    assert sparse_page_tokens(window, 1024) == 128
    assert sparse_block_tokens(window, 1024) == 128

    whole = _declared_sparse_mla()
    whole_window = _declared_sparse_mla(kv_sliding_window=512)
    undeclared = SimpleNamespace(kv_token_shards=8, kv_sliding_window=512)
    for layer in (whole, whole_window, undeclared, MagicMock(spec=MLAAttention)):
        assert sparse_page_tokens(layer, 1024) == 1024
        assert sparse_block_tokens(layer, 1024) == 1024

    with pytest.raises(
        ValueError,
        match=r"8 ranks need 1024-token blocks \(128 tokens a page\), not 512",
    ):
        sparse_page_tokens(split, 512)
    with pytest.raises(ValueError, match="kv_shard_page_tokens=0"):
        sparse_page_tokens(
            _declared_sparse_mla(kv_token_shards=8, kv_shard_page_tokens=0), 1024
        )


@pytest.mark.parametrize("layout", ["sparsecore", "tensorcore"])
def test_get_kv_cache_spec_sparse_mla_split_by_token(monkeypatch, layout):
    """Sparse MLA layers whose caches 8 ranks split by token publish the
    128-token page they allocate: the layer over the whole context in its
    1,024-token blocks, the window layer in a sliding-window group of
    128-token blocks."""
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", layout)
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", layout)
    runner = _sparse_mla_spec_runner(block_size=1024)
    # Two KV groups: vLLM plans them from the resolved layout.
    runner.cache_config.kv_cache_layout = "LBNHC"
    layers = {
        "mla_0": _declared_sparse_mla(kv_token_shards=8),
        "mla_1": _declared_sparse_mla(kv_token_shards=8, kv_sliding_window=512),
    }
    specs = _sparse_mla_specs(runner, layers)

    page = (576 if layout == "sparsecore" else 640) * 128
    whole, window = specs["mla_0"], specs["mla_1"]
    assert type(whole) is MLAAttentionSpec
    assert (whole.block_size, whole.page_size_bytes) == (1024, page)
    assert whole.state_content_bytes == page // 1024
    assert type(window) is SlidingWindowMLASpec
    assert (window.block_size, window.page_size_bytes) == (128, page)
    assert window.state_content_bytes == page // 128
    assert window.sliding_window == 512
    # The runner pads every attention page to the page each layer allocates
    # (`_attention_page_sizes` counts the split layers' 128-token pages).
    assert runner.cache_config.mamba_page_size_padded == page


def test_get_kv_cache_spec_refuses_a_declared_layout_on_one_pinned_page(monkeypatch):
    """A dense MLA layer next to a split sparse one makes the runner pin one
    page size for every attention layer, which would drop the split: the
    spec pass raises instead."""
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    runner = _sparse_mla_spec_runner(block_size=1024)
    runner.cache_config.kv_cache_layout = "LBNHC"
    dense = MagicMock(spec=MLAAttention)
    dense.num_kv_heads = 1
    dense.head_size = 576
    dense.use_sparse = False
    layers = {"mla_0": _declared_sparse_mla(kv_token_shards=8), "mla_1": dense}
    with pytest.raises(NotImplementedError, match="pins one page size"):
        _sparse_mla_specs(runner, layers)


def test_a_declared_window_needs_a_common_page_beside_a_drafter():
    """vLLM groups MLA layers with a full-attention drafter layer in one
    group, so their pages need not match. A declared window layer gets a
    sliding-window group of its own, so the runner then pins a common page."""
    draft = MagicMock(spec=Attention)
    draft.sliding_window = None
    split = _declared_sparse_mla(kv_token_shards=8)
    window = _declared_sparse_mla(kv_token_shards=8, kv_sliding_window=512)
    assert _mla_with_full_attention_only({"mla_0": split, "draft": draft})
    assert not _mla_with_full_attention_only(
        {"mla_0": split, "mla_1": window, "draft": draft}
    )


def test_get_kv_cache_spec_refuses_a_window_without_the_hybrid_manager(monkeypatch):
    """A declared window needs vLLM's hybrid KV cache manager for its
    sliding-window group."""
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    runner = _sparse_mla_spec_runner(block_size=1024)
    runner.scheduler_config.disable_hybrid_kv_cache_manager = True
    layers = {"mla_0": _declared_sparse_mla(kv_sliding_window=512)}
    with pytest.raises(NotImplementedError, match="disable-hybrid-kv-cache-manager"):
        _sparse_mla_specs(runner, layers)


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
    runner._pp_is_first = True
    runner._encoder_outside_budget_graphs.return_value = "no encoder"
    runner.pcp_streaming_hbm_reserve_bytes.return_value = 0
    runner._raiden_staging_hbm_reserve_bytes.return_value = 0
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


@pytest.mark.parametrize(
    "layout,backend,block_size,full_page_bytes,sliding_heads,sliding_page_bytes,shared",
    [
        ("LBNHC", PallasAttentionBackend, 256, 524288, 4, 524288, True),
        ("LBNHC", PallasAttentionBackend, 256, 524288, 8, 1048576, True),
        ("LBNHC", PallasAttentionBackend, 256, 524288, 6, 786432, False),
        ("LBHNC", PallasBatchedRPAAttentionBackend, 128, 131072, 2, 131072, True),
        ("LBHNC", PallasBatchedRPAAttentionBackend, 128, 131072, 4, 262144, True),
        ("LBHNC", PallasBatchedRPAAttentionBackend, 128, 131072, 3, 196608, False),
    ],
)
def test_gemma_hma_native_geometries_fit_scheduler_budget(
    layout,
    backend,
    block_size,
    full_page_bytes,
    sliding_heads,
    sliding_page_bytes,
    shared,
):
    """Compatible shapes share 4D regions; other shapes retain native arrays."""
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    assert get_current_vllm_config_or_none() is None
    runner = _build_mock_cpu_runner(
        block_size=block_size,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_layout=layout,
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = False
    layers = {}
    for prefix, count, heads, head_size, window in [
        ("full", 2, 1, 512, None),
        ("swa", 6, sliding_heads, 256, 1024),
    ]:
        for index in range(count):
            layer = _attention_layer_mock()
            layer.attn_type = AttentionType.DECODER
            layer.num_kv_heads = heads
            layer.head_size = head_size
            layer.sliding_window = window
            layer.kv_sharing_target_layer_name = None
            layers[f"{prefix}.{index}"] = layer
    with (
        patch.object(TpuPlatform, "_find_non_ssm_backend", return_value=backend),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value=layers,
        ),
    ):
        specs = runner.get_kv_cache_spec()
    groups = get_kv_cache_groups(runner.vllm_config, specs)
    assert len(groups) == 4
    assert (
        sum(isinstance(group.kv_cache_spec, SlidingWindowSpec) for group in groups) == 3
    )
    num_blocks = 4
    page_bytes = (
        max(full_page_bytes, sliding_page_bytes)
        if shared
        else full_page_bytes + sliding_page_bytes
    )
    budget = num_blocks * 2 * page_bytes
    config = get_kv_cache_config_from_groups(runner.vllm_config, groups, budget)
    runner.vllm_config.compilation_config.static_forward_context = {}
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(
                max_num_blocks_per_req=4,
                get_cpu_tensor=lambda: runner.block_table_cpu,
            )
            for _ in groups
        ]
    )
    with (
        patch.object(TpuPlatform, "_find_non_ssm_backend", return_value=backend),
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        runner.initialize_kv_cache(config)
    caches = bind.call_args.args[0]
    unique = {id(cache): cache for cache in caches.values()}
    assert config.num_blocks == num_blocks
    assert len(unique) == (2 if shared else 4)
    assert sum(cache.nbytes for cache in unique.values()) == budget
    words_per_token = page_bytes // (block_size * 4)
    if shared:
        assert caches["full.0"] is caches["swa.0"]
        assert caches["full.0"].shape == (
            (num_blocks, words_per_token, 4, block_size)
            if layout == "LBHNC"
            else (num_blocks, block_size, 4, words_per_token)
        )
    else:
        assert caches["full.0"].shape == (
            (num_blocks, 2, 128, 4, block_size)
            if layout == "LBHNC"
            else (num_blocks, block_size, 1, 4, 512)
        )
        assert caches["swa.0"].shape == (
            (num_blocks, sliding_heads * 2, 64, 4, block_size)
            if layout == "LBHNC"
            else (num_blocks, block_size, sliding_heads // 2, 4, 256)
        )
        assert caches["full.0"] is not caches["swa.0"]
    assert caches["swa.0"] is caches["swa.1"] is caches["swa.2"]
    assert caches["swa.3"] is caches["swa.4"] is caches["swa.5"]
    caches["swa.0"][-1].fill_(7)
    assert torch.all(caches["swa.2"][-1].float() == 7)
    assert torch.count_nonzero(caches["swa.0"][:-1].float()) == 0
    assert torch.count_nonzero(caches["swa.3"].float()) == 0
    if not shared:
        assert torch.count_nonzero(caches["full.0"].float()) == 0


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC"])
@pytest.mark.parametrize(
    "attn_type,shared_target,refused_under_hnd",
    [
        (AttentionType.DECODER, None, True),
        (AttentionType.DECODER, "target.0", True),
        (AttentionType.ENCODER_ONLY, None, False),
    ],
)
def test_get_kv_cache_spec_refuses_hd64_decoder_layer_under_hnd(
    layout, attn_type, shared_target, refused_under_hnd
):
    """Refuse 64-dim decoder/draft layers under HND; allow encoder-only and NHD."""
    runner = _build_mock_cpu_runner(block_size=128, kv_cache_layout=layout)
    layers = {}
    if shared_target is not None:
        target = _attention_layer_mock(num_kv_heads=2, head_size=64)
        target.attn_type = AttentionType.DECODER
        target.kv_sharing_target_layer_name = None
        target.impl = SimpleNamespace(kv_cache_quantized_dtype=None)
        layers[shared_target] = target
    draft = _attention_layer_mock(num_kv_heads=2, head_size=64)
    draft.attn_type = attn_type
    draft.kv_sharing_target_layer_name = shared_target
    draft.impl = SimpleNamespace(kv_cache_quantized_dtype=None)
    layers["draft.0"] = draft
    with (
        patch.object(
            TpuPlatform,
            "_find_non_ssm_backend",
            return_value=PallasBatchedRPAAttentionBackend,
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value=layers,
        ),
    ):
        if layout == "LBHNC" and refused_under_hnd:
            with pytest.raises(NotImplementedError, match="head_dim==64"):
                runner.get_kv_cache_spec()
        else:
            runner.get_kv_cache_spec()


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC"])
def test_shared_attention_pool_rejects_mixed_hd64_under_hnd(layout):
    """Mixing head_size 64 and 128 in one shared pool raises under HND only."""
    runner = _build_mock_cpu_runner(block_size=128, kv_cache_layout=layout)
    page_b = 2 * 128 * 2 * 128 * torch.bfloat16.itemsize
    groups = [
        KVCacheGroupSpec(
            layer_names=["full.0"],
            kv_cache_spec=FullAttentionSpec(
                block_size=128,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.bfloat16,
                page_size_padded=page_b,
            ),
        ),
        KVCacheGroupSpec(
            layer_names=["swa.0"],
            kv_cache_spec=SlidingWindowSpec(
                block_size=128,
                num_kv_heads=2,
                head_size=64,
                dtype=torch.bfloat16,
                sliding_window=512,
                page_size_padded=page_b,
            ),
        ),
    ]
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * page_b,
                layers=["full.0", "swa.0"],
                layer_stride=0,
                block_stride=page_b,
            )
        ],
        kv_cache_groups=groups,
    )
    runner.vllm_config.compilation_config.static_forward_context = {}
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(
                max_num_blocks_per_req=4,
                get_cpu_tensor=lambda: runner.block_table_cpu,
            )
            for _ in groups
        ]
    )
    with (
        patch.object(
            TpuPlatform,
            "_find_non_ssm_backend",
            return_value=PallasBatchedRPAAttentionBackend,
        ),
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        if layout == "LBHNC":
            with pytest.raises(NotImplementedError, match="head_dim==64"):
                runner.initialize_kv_cache(config)
        else:
            runner.initialize_kv_cache(config)
            caches = bind.call_args.args[0]
            assert caches["full.0"] is caches["swa.0"]
            assert caches["full.0"].shape == (4, 128, 2, 256)


def test_available_kv_cache_hbm_leaves_room_for_the_megakernel(monkeypatch):
    """The megakernel compiles its steps and allocates its bind buffers at
    capture_model, after the KV cache is sized: a program that reports N
    bytes takes N bytes off the KV budget."""
    budget = utils.HbmBudget(
        total_limit=0, total_used=0, cap=0, available=7 * utils.GBYTES
    )
    monkeypatch.setattr(utils, "compute_hbm_budget", lambda *_: budget)
    runner = _build_mock_cpu_runner()
    runner.megakernel_hbm_reserve_bytes = (
        TPUModelRunner.megakernel_hbm_reserve_bytes.__get__(runner)
    )
    runner._megakernel = None
    assert runner.post_profile_hbm_reserves().megakernel == 0
    assert runner.kv_cache_manager._available_kv_cache_hbm() == 7 * utils.GBYTES
    seen = []
    runner._megakernel = SimpleNamespace(
        hbm_reserve_bytes=lambda r: seen.append(r) or utils.GBYTES
    )
    assert runner.post_profile_hbm_reserves().megakernel == utils.GBYTES
    assert runner.kv_cache_manager._available_kv_cache_hbm() == 6 * utils.GBYTES
    assert seen == [runner, runner]


def test_available_kv_cache_hbm_leaves_room_for_encoder_rows(monkeypatch):
    """Encoder outputs kept as row handles take their reserve off the KV
    budget."""
    budget = utils.HbmBudget(
        total_limit=0, total_used=0, cap=0, available=7 * utils.GBYTES
    )
    monkeypatch.setattr(utils, "compute_hbm_budget", lambda *_: budget)
    runner = _build_mock_cpu_runner()
    assert runner.kv_cache_manager._available_kv_cache_hbm() == 7 * utils.GBYTES
    monkeypatch.setattr(mm_encoder_rows, "hbm_reserve_bytes", lambda r: utils.GBYTES)
    assert runner.post_profile_hbm_reserves().encoder_rows == utils.GBYTES
    assert runner.kv_cache_manager._available_kv_cache_hbm() == 6 * utils.GBYTES


@pytest.mark.parametrize("page_runs", [False, True])
def test_unified_kv_cache_binds_page_runs_with_the_flag(monkeypatch, page_runs):
    """The shared feature batched_rpa_kv_page_runs hands the unified pool and
    each group's kernel page to `bind_kv_page_runs`; off, the pool setup never
    calls it."""
    runner = _build_mock_cpu_runner(block_size=256)
    # Set after the config is built: its platform check wants the served layout.
    if page_runs:
        turn_on(monkeypatch, batched_rpa_kv_page_runs=True)
    runner._unified_kv_layout = True
    runner._resolve_tpu_group_backend.return_value = PallasBatchedRPAAttentionBackend
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[SimpleNamespace(get_cpu_tensor=lambda: runner.block_table_cpu)]
    )
    spec = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    page = spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * page,
                layers=["attn.0"],
                layer_stride=4 * page,
                block_stride=page,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=spec)],
    )
    pool = torch.zeros((4, page), dtype=torch.uint8)
    materialized = MaterializedKVCache(kv_caches={"attn.0": pool}, raw_tensors=[pool])
    bind = MagicMock()
    manager = "vllm_torchtpu.runner.kv_cache_manager"
    # 128-token kernel pages split the group's 256-token manager blocks.
    monkeypatch.setattr(f"{manager}.prepare_kernel_block_sizes", lambda *_: [128])
    monkeypatch.setattr(
        f"{manager}.materialize_kv_cache_tensors", lambda **_: materialized
    )
    monkeypatch.setattr(f"{manager}.synchronize_tensors", lambda *_: None)
    monkeypatch.setattr(f"{manager}.has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(f"{manager}.bind_kv_page_runs", bind)
    monkeypatch.setattr(utils, "tpu_bind_kv_cache", lambda *_: None)

    runner.kv_cache_manager.initialize_kv_cache(config)

    if page_runs:
        bind.assert_called_once_with(
            runner, runner.kv_cache_config, {0: 128}, materialized
        )
    else:
        bind.assert_not_called()


@pytest.mark.tpu_test
class TestKVCacheManager:
    def setup_method(self):
        self.mock_device = torch.device("cpu")
        self.runner = _build_mock_cpu_runner()
        self._find_non_ssm_backend_patcher = patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        )
        self._find_non_ssm_backend_patcher.start()

    def teardown_method(self):
        self._find_non_ssm_backend_patcher.stop()

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_update_mamba_page_size_padded(self, mock_mem_info, mock_get_page_size):
        layers = {}
        for i in range(1):
            mock_attn = _attention_layer_mock()
            mock_attn.num_kv_heads = 2
            mock_attn.head_size = 128
            layers[f"attn_{i}"] = mock_attn

        for i in range(3):
            layers[f"mamba_{i}"] = DummyMamba()

        self.runner.kv_cache_manager._update_mamba_page_size_padded(layers)

        # Mamba unpadded size:
        # (4 * 128 * 2) + (8 * 64 * 32 * 4) = 1024 + 65536 = 66560
        # uniform size = (1 * 4096) + (3 * 66560) = 4096 + 199680 = 203776
        assert self.runner._hybrid_uniform_page_size_bytes == 203776
        assert self.runner.cache_config.mamba_page_size_padded == 203776

        # The compact-mamba layout is selected first and wins (it can read HBM
        # here). It caps mamba at max_num_reqs + 1 = 17 recurrent slots; the
        # attention block count waits for the post-profile budget, so nothing
        # is pinned yet and the worker still runs its profile run.
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override is None

        # determine_available_memory then gives the rest of the budget to the
        # attention pool:
        #   1 attn + 3 mamba layers -> group_size=min=1 (3 < 1*1.5 is False),
        #   num_attn_groups=1, num_mamba_groups=3.
        #   avail = 10GB * 0.9 = 9,663,676,416 (headroom pinned to 0)
        #   avail_per_tensor = avail // 1 = 9,663,676,416
        #   mamba_per_tensor = 3 * 17 * 66560 = 3,394,560
        #   attn_num_blocks =
        #       (9,663,676,416 - 3,394,560) // (1 * 4096) = 2,358,467
        km = self.runner.kv_cache_manager
        km.size_compact_mamba_kv_cache(km._available_kv_cache_hbm())
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override == 2358467

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=67584,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_update_mamba_page_size_padded_uses_updated_cache_config_block_size(
        self, mock_mem_info, mock_get_page_size
    ):
        # Simulate update_block_size_for_backend raising cache_config.block_size
        # after TPUModelRunner.__init__ captured self.runner.block_size = 16.
        self.runner.block_size = 16
        self.runner.vllm_config.cache_config.block_size = 264

        layers = {}
        mock_attn = _attention_layer_mock()
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        layers["attn_0"] = mock_attn
        for i in range(3):
            layers[f"mamba_{i}"] = DummyMamba()

        self.runner.kv_cache_manager._update_mamba_page_size_padded(layers)

        mock_get_page_size.assert_called_once_with(264, 2, 128, torch.bfloat16)

    def test_available_kv_cache_hbm_is_min_across_ep_dp(self, monkeypatch):
        """Pinned block counts must be sized from the DP-wide minimum budget."""
        local, peer = 7 * utils.GBYTES, 6 * utils.GBYTES
        budget = utils.HbmBudget(total_limit=0, total_used=0, cap=0, available=local)
        monkeypatch.setattr(utils, "compute_hbm_budget", lambda *_: budget)
        monkeypatch.setenv("TORCH_TPU_DP_SIZE", "2")
        self.runner.vllm_config.parallel_config.enable_expert_parallel = True
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_dp_group",
            lambda: SimpleNamespace(cpu_group=None),
        )
        monkeypatch.setattr(
            torch.distributed, "all_reduce", lambda t, **_: t.clamp_(max=peer)
        )

        assert self.runner.kv_cache_manager._available_kv_cache_hbm() == peer

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(3 * 1024 * 1024, 3 * 1024 * 1024),
    )
    def test_compact_mamba_sizing_raises_when_mamba_exceeds_budget(
        self, mock_mem_info, mock_get_page_size
    ):
        """Mamba slots alone (3 * 17 * 66560 = 3,394,560 B) exceed the 3 MiB
        KV budget, so compact sizing cannot fit. Raise instead of falling back
        to the uniform layout, which pads every block to the mamba page and
        silently shrinks the block pool ~50x, and raise in get_kv_cache_spec,
        before the profile run: the budget after it is no larger."""
        layers = {}
        mock_attn = _attention_layer_mock()
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        layers["attn_0"] = mock_attn
        for i in range(3):
            layers[f"mamba_{i}"] = DummyMamba()

        with pytest.raises(ValueError, match="does not fit"):
            self.runner.kv_cache_manager._update_mamba_page_size_padded(layers)

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    def test_compact_mamba_attention_pool_sized_after_the_profile_run(
        self, mock_get_page_size
    ):
        """get_kv_cache_spec runs before the profile run, so the HBM free then
        still includes what the profile run takes. The attention pool is sized
        from the budget the worker measures after it, so the count does not
        overshoot the gpu_memory_utilization cap by the profile residue."""
        gib = 1024**3
        layers = {"attn_0": _attention_layer_mock()}
        layers["attn_0"].num_kv_heads = 2
        layers["attn_0"].head_size = 128
        layers.update({f"mamba_{i}": DummyMamba() for i in range(3)})
        mem = "vllm_torchtpu.utils.torch.accelerator.get_memory_info"

        with patch(mem, return_value=(10 * gib, 10 * gib)):
            self.runner.kv_cache_manager._update_mamba_page_size_padded(layers)
        assert self.runner.cache_config.num_gpu_blocks_override is None

        # The profile run leaves 0.5 GiB allocated.
        post_profile_budget = int(0.9 * 10 * gib) - gib // 2
        self.runner.kv_cache_manager.size_compact_mamba_kv_cache(post_profile_budget)

        mamba = 3 * 17 * 66560
        assert (
            self.runner.cache_config.num_gpu_blocks_override
            == (post_profile_budget - mamba) // 4096
        )
        assert self.runner._mamba_num_blocks == 17

    @pytest.mark.parametrize(
        "free_gib, warns", [(10, False), (0.25, True)], ids=["fits", "over_budget"]
    )
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    def test_pinned_block_count_keeps_compact_mamba_slots(
        self, mock_get_page_size, free_gib, warns
    ):
        """--num-gpu-blocks-override pins the attention pool; the mamba slots
        stay compact instead of falling back to the uniform layout (every block
        padded to the mamba page), and nothing is resized after the profile
        run. A pin above the measured budget warns."""
        gib = 1024**3
        layers = {"attn_0": _attention_layer_mock()}
        layers["attn_0"].num_kv_heads = 2
        layers["attn_0"].head_size = 128
        layers.update({f"mamba_{i}": DummyMamba() for i in range(3)})
        self.runner.cache_config.num_gpu_blocks_override = 100_000
        mem = "vllm_torchtpu.utils.torch.accelerator.get_memory_info"
        with (
            patch(mem, return_value=(int(free_gib * gib), 10 * gib)),
            patch("vllm_torchtpu.runner.kv_cache_manager.logger") as log,
        ):
            km = self.runner.kv_cache_manager
            km._update_mamba_page_size_padded(layers)
            km.size_compact_mamba_kv_cache(km._available_kv_cache_hbm())

        assert self.runner.cache_config.num_gpu_blocks_override == 100_000
        assert self.runner._mamba_num_blocks == 17
        assert log.warning.called == warns

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_kv_connector_reserve_shrinks_num_blocks_override(
        self, mock_mem_info, mock_get_page_size
    ):
        """The KV-connector HBM reserve (e.g. the offload H2D staging pool)
        must come out of the budget the block-count overrides size against,
        or the pinned blocks fill the reserve back up and defeat the
        worker-side subtraction. End-to-end through the same
        kv_connector_extra_config spec lookup the worker uses."""
        kv_tc = MagicMock()
        kv_tc.kv_connector_extra_config = {
            "spec_name": _FakeReserveSpec.__name__,
            "spec_module_path": _FakeReserveSpec.__module__,
        }
        self.runner.vllm_config.kv_transfer_config = kv_tc

        layers = {}
        mock_attn = _attention_layer_mock()
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        layers["attn_0"] = mock_attn
        for i in range(3):
            layers[f"mamba_{i}"] = DummyMamba()

        self.runner.kv_cache_manager._update_mamba_page_size_padded(layers)
        km = self.runner.kv_cache_manager
        km.size_compact_mamba_kv_cache(km._available_kv_cache_hbm())

        # Same sizing as test_update_mamba_page_size_padded, but avail is
        # reduced by the 1 GiB reserve:
        #   avail = 10 GiB * 0.9 - 1 GiB = 8,589,934,592
        #   attn_num_blocks = (8,589,934,592 - 3 * 17 * 66560) // 4096
        #                   = 2,096,323  (vs 2,358,467 with no reserve)
        assert self.runner.cache_config.num_gpu_blocks_override == 2096323

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_lora_slot_write_shrinks_num_blocks_override(
        self, mock_mem_info, mock_get_page_size
    ):
        """The HBM an adapter swap holds while it runs must come out of the
        budget the block-count overrides size against, as the KV-connector
        reserve does, or the pinned blocks leave no room for the swap."""
        self.runner.lora_slot_write_hbm_bytes.return_value = utils.GBYTES

        layers = {}
        mock_attn = _attention_layer_mock()
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        layers["attn_0"] = mock_attn
        for i in range(3):
            layers[f"mamba_{i}"] = DummyMamba()

        self.runner.kv_cache_manager._update_mamba_page_size_padded(layers)
        km = self.runner.kv_cache_manager
        km.size_compact_mamba_kv_cache(km._available_kv_cache_hbm())

        # Same 1 GiB cut as test_kv_connector_reserve_shrinks_num_blocks_override.
        assert self.runner.cache_config.num_gpu_blocks_override == 2096323

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_shape",
        return_value=(100, 16, 2, 1, 128),
    )
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch("vllm_torchtpu.utils.tpu_bind_kv_cache")
    @patch(
        "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
        return_value=False,
    )
    @patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
    def test_initialize_kv_cache_hybrid_duplication(
        self,
        mock_input_batch,
        mock_has_kv_transfer,
        mock_bind_kv_cache,
        mock_get_page_size,
        mock_get_shape,
    ):
        num_blocks = 100
        uniform_size = 203776
        tensor_size = uniform_size * num_blocks

        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=uniform_size,
        )
        mamba_spec = MambaSpec(
            block_size=16,
            shapes=[(4, 128), (8, 64, 32)],
            dtypes=[torch.bfloat16, torch.float32],
            page_size_padded=uniform_size,
        )

        layer_names = ["attn.0", "mamba.0", "mamba.1", "mamba.2"]

        kv_cache_groups = [
            KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=attn_spec),
            KVCacheGroupSpec(layer_names=["mamba.0"], kv_cache_spec=mamba_spec),
            KVCacheGroupSpec(layer_names=["mamba.1"], kv_cache_spec=mamba_spec),
            KVCacheGroupSpec(layer_names=["mamba.2"], kv_cache_spec=mamba_spec),
        ]

        kv_cache_tensors = [
            KVCacheTensor(
                size=tensor_size,
                layers=[name],
                layer_stride=tensor_size,
                block_stride=uniform_size,
            )
            for name in layer_names
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)

        # One block table per kv_cache_group (the per-group dtype check
        # introduced with multi-group support iterates over every group).
        mock_block_tables = []
        for _ in kv_cache_groups:
            mock_bt = MagicMock()
            mock_bt.max_num_blocks_per_req = 1
            mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
            mock_block_tables.append(mock_bt)
        mock_input_batch.return_value.block_table = mock_block_tables

        self.runner.input_batch = mock_input_batch.return_value
        self.runner.kv_caches = []
        # Compact-mamba sizing not exercised here (initialize_kv_cache is
        # called directly with a fixed config): mamba shares the uniform
        # num_blocks. _mamba_num_blocks=None selects that fallback path.
        self.runner._mamba_num_blocks = None
        self.runner.initialize_kv_cache(kv_cache_config)

        mock_bind_kv_cache.assert_called_once()
        created_caches = mock_bind_kv_cache.call_args[0][0]

        assert len(created_caches) == 4

        # Mamba shares the uniform num_blocks (compact sizing not applied).
        for name in ["mamba.0", "mamba.1", "mamba.2"]:
            assert isinstance(created_caches[name], tuple)
            assert len(created_caches[name]) == 2
            assert created_caches[name][0].shape == (num_blocks, 4, 128)
            assert created_caches[name][1].shape == (num_blocks, 8, 64, 32)

        # Slot pool initialized to the (uniform) mamba block count.
        self.runner._init_mamba_slot_pool.assert_called_once_with(num_blocks)

        assert isinstance(created_caches["attn.0"], torch.Tensor)
        assert created_caches["attn.0"].shape == (100, 16, 2, 1, 128)

    @pytest.mark.parametrize(
        "mamba_spec_cls, uniform_mamba_layout",
        [(MambaSpec, False), (RunnerSlotMambaSpec, False), (RunnerSlotMambaSpec, True)],
        ids=["stock_spec", "runner_slot_spec", "runner_slot_spec_without_slot_pool"],
    )
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_shape",
        return_value=(100, 16, 2, 1, 128),
    )
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch("vllm_torchtpu.utils.tpu_bind_kv_cache")
    @patch(
        "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
        return_value=False,
    )
    @patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
    def test_initialize_kv_cache_compact_mamba(
        self,
        mock_input_batch,
        mock_has_kv_transfer,
        mock_bind_kv_cache,
        mock_get_page_size,
        mock_get_shape,
        mamba_spec_cls,
        uniform_mamba_layout,
    ):
        """Compact-mamba: when _mamba_num_blocks is set, mamba layers allocate
        exactly that many recurrent slots while attention keeps num_blocks, and
        the slot pool is initialized to _mamba_num_blocks. Every cache is
        allocated on the device (no host copy) and flushed by one sync. A
        RunnerSlotMambaSpec group (no scheduler blocks) is refused where there
        is no slot pool."""
        num_blocks = 100
        mamba_num_blocks = 17  # max_num_reqs(16) + 1
        uniform_size = 203776
        tensor_size = uniform_size * num_blocks

        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=uniform_size,
        )
        mamba_spec = mamba_spec_cls(
            block_size=16,
            shapes=[(4, 128), (8, 64, 32)],
            dtypes=[torch.bfloat16, torch.float32],
            page_size_padded=uniform_size,
        )
        layer_names = ["attn.0", "mamba.0", "mamba.1", "mamba.2"]
        kv_cache_groups = [
            KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=attn_spec),
            KVCacheGroupSpec(layer_names=["mamba.0"], kv_cache_spec=mamba_spec),
            KVCacheGroupSpec(layer_names=["mamba.1"], kv_cache_spec=mamba_spec),
            KVCacheGroupSpec(layer_names=["mamba.2"], kv_cache_spec=mamba_spec),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=tensor_size,
                    layers=[name],
                    layer_stride=tensor_size,
                    block_stride=uniform_size,
                )
                for name in layer_names
            ],
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
        mock_block_tables = []
        for _ in kv_cache_groups:
            mock_bt = MagicMock()
            mock_bt.max_num_blocks_per_req = 1
            mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
            mock_block_tables.append(mock_bt)
        mock_input_batch.return_value.block_table = mock_block_tables
        self.runner.input_batch = mock_input_batch.return_value
        self.runner.kv_caches = []
        self.runner._uniform_mamba_layout = uniform_mamba_layout
        if uniform_mamba_layout:
            # No slot pool: the group's empty block-table rows would send every
            # request's state to block 0.
            self.runner._mamba_num_blocks = None
            with (
                patch("vllm_torchtpu.runner.kv_cache_manager.synchronize_tensors"),
                pytest.raises(RuntimeError, match="take no scheduler blocks"),
            ):
                self.runner.initialize_kv_cache(kv_cache_config)
            self.runner._init_mamba_slot_pool.assert_not_called()
            return
        self.runner._mamba_num_blocks = mamba_num_blocks
        # Record the `device` each torch.zeros result was created with. On a
        # CPU runner a host tensor copied with `.to(device)` is the same object,
        # so a cache built that way records no device.
        real_zeros = torch.zeros
        zeros_device: dict[int, torch.device | None] = {}

        def recording_zeros(*args, **kwargs):
            out = real_zeros(*args, **kwargs)
            zeros_device[id(out)] = kwargs.get("device")
            return out

        with (
            patch.object(torch, "zeros", side_effect=recording_zeros),
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.synchronize_tensors"
            ) as mock_sync,
        ):
            self.runner.initialize_kv_cache(kv_cache_config)

        created_caches = mock_bind_kv_cache.call_args[0][0]
        # Mamba: only mamba_num_blocks slots; attention: full num_blocks.
        for name in ["mamba.0", "mamba.1", "mamba.2"]:
            assert created_caches[name][0].shape == (mamba_num_blocks, 4, 128)
            assert created_caches[name][1].shape == (mamba_num_blocks, 8, 64, 32)
        assert created_caches["attn.0"].shape == (100, 16, 2, 1, 128)
        # Slot pool sized to the compact mamba block count.
        self.runner._init_mamba_slot_pool.assert_called_once_with(mamba_num_blocks)
        # Each cache is allocated on the device, and one sync flushes them all.
        caches = [created_caches["attn.0"]]
        for name in ["mamba.0", "mamba.1", "mamba.2"]:
            caches.extend(created_caches[name])
        for cache in caches:
            assert zeros_device.get(id(cache)) == self.runner.device
        mock_sync.assert_called_once()
        assert {id(t) for t in mock_sync.call_args[0][0]} == {id(c) for c in caches}

    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    def test_batched_kv_spec_rpc_establishes_config_context(self, mock_get_layers):
        self.runner.cache_config.kv_cache_layout = "LBNHC"
        layer = _attention_layer_mock()
        layer.get_attn_backend.return_value = PallasBatchedRPAAttentionBackend
        layer.attn_type = AttentionType.DECODER
        layer.num_kv_heads = 2
        layer.head_size = 128
        layer.kv_sharing_target_layer_name = None
        layer.sliding_window = None
        mock_get_layers.return_value = {"attn.0": layer}
        worker = SimpleNamespace(model_runner=self.runner)

        assert get_current_vllm_config_or_none() is None
        with patch.object(
            TpuPlatform,
            "_find_non_ssm_backend",
            return_value=PallasBatchedRPAAttentionBackend,
        ):
            specs = TPUWorker.get_kv_cache_spec(worker)
        assert specs["attn.0"].page_size_bytes == 16384
        assert get_current_vllm_config_or_none() is None

    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_get_kv_cache_spec_hybrid_padded_size(
        self, mock_mem_info, mock_get_page_size, mock_get_layers
    ):
        layers = {}

        mock_attn = _attention_layer_mock()
        mock_attn.attn_type = AttentionType.DECODER
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        mock_attn.kv_sharing_target_layer_name = None
        mock_attn.sliding_window = None
        layers["attn_0"] = mock_attn

        for i in range(3):
            layers[f"mamba_{i}"] = DummyMamba()

        mock_get_layers.return_value = layers

        # Call the method
        kv_cache_specs = self.runner.get_kv_cache_spec()

        # Mamba unpadded size: (4 * 128 * 2) + (8 * 64 * 32 * 4) = 66560
        # uniform size = (1 * 4096) + (3 * 66560) = 203776
        expected_padded_size = 203776

        # Verify specs
        assert "attn_0" in kv_cache_specs
        attn_spec = kv_cache_specs["attn_0"]
        assert isinstance(attn_spec, FullAttentionSpec)
        assert attn_spec.page_size_padded == expected_padded_size

        for i in range(3):
            layer_name = f"mamba_{i}"
            assert layer_name in kv_cache_specs
            mamba_spec = kv_cache_specs[layer_name]
            assert isinstance(mamba_spec, MambaSpec)
            assert mamba_spec.page_size_padded == expected_padded_size

    @pytest.mark.parametrize(
        "env_value, uniform_mamba_layout, pinned_blocks, expect_runner_slot",
        [
            (None, False, None, True),
            (None, False, 20_000, True),
            ("0", False, None, False),
            (None, True, None, False),
        ],
        ids=["compact_default", "compact_pinned", "opt_out", "uniform_mamba_layout"],
    )
    @pytest.mark.parametrize(
        "mamba_layer_cls",
        [DummyGdn, DummyKda, DummyMamba2],
        ids=["gdn", "kda", "mamba2"],
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_get_kv_cache_spec_runner_slot_flag(
        self,
        mock_mem_info,
        mock_get_page_size,
        mock_get_layers,
        monkeypatch,
        mamba_layer_cls,
        env_value,
        uniform_mamba_layout,
        pinned_blocks,
        expect_runner_slot,
    ):
        """GDN, KDA, and Mamba-2/Mamba-3 specs reach vLLM as
        RunnerSlotMambaSpec by default when compact-mamba sizing gave the
        runner its own mamba slots, including under --num-gpu-blocks-override;
        TPU_SKIP_MAMBA_SCHEDULER_BLOCKS=0 opts out."""
        if env_value is None:
            monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        else:
            monkeypatch.setenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", env_value)
        self.runner._uniform_mamba_layout = uniform_mamba_layout
        self.runner.cache_config.num_gpu_blocks_override = pinned_blocks

        mock_attn = _attention_layer_mock()
        mock_attn.attn_type = AttentionType.DECODER
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        mock_attn.kv_sharing_target_layer_name = None
        mock_attn.sliding_window = None
        layers = {"attn_0": mock_attn}
        layers.update({f"mamba_{i}": mamba_layer_cls() for i in range(3)})
        mock_get_layers.return_value = layers

        kv_cache_specs = self.runner.get_kv_cache_spec()

        assert (self.runner._mamba_num_blocks is not None) == (not uniform_mamba_layout)
        assert type(kv_cache_specs["attn_0"]) is FullAttentionSpec
        for i in range(3):
            spec = kv_cache_specs[f"mamba_{i}"]
            expected = RunnerSlotMambaSpec if expect_runner_slot else MambaSpec
            assert type(spec) is expected
            assert spec.page_size_padded == 203776

    @pytest.mark.parametrize(
        "retention_mode, expected_spec_cls",
        [
            (OFF, MambaSpec),
            (OWN, RetainedCheckpointMambaSpec),
            (OWN_AND_HIT, RetainedCheckpointMambaSpec),
        ],
        ids=["retention_off", "retention_own", "retention_own_and_hit"],
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_get_kv_cache_spec_mamba_checkpoint_retention(
        self,
        mock_mem_info,
        mock_get_page_size,
        mock_get_layers,
        monkeypatch,
        retention_mode,
        expected_spec_cls,
    ):
        """Align-mode MambaBase layers reach vLLM as RetainedCheckpointMambaSpec
        when mamba_checkpoint_retention is turned on, and stay MambaSpec when off."""
        turn_on(monkeypatch, mamba_checkpoint_retention=retention_mode)
        self.runner.cache_config.mamba_cache_mode = "align"

        class _DummyAlignGdn(DummyGdn):
            def get_kv_cache_spec(self, vllm_config):
                return dataclasses.replace(
                    super().get_kv_cache_spec(vllm_config),
                    mamba_cache_mode="align",
                )

        mock_attn = _attention_layer_mock()
        mock_attn.attn_type = AttentionType.DECODER
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        mock_attn.kv_sharing_target_layer_name = None
        mock_attn.sliding_window = None
        layers = {"attn_0": mock_attn}
        layers.update({f"mamba_{i}": _DummyAlignGdn() for i in range(3)})
        mock_get_layers.return_value = layers

        kv_cache_specs = self.runner.get_kv_cache_spec()

        assert type(kv_cache_specs["attn_0"]) is FullAttentionSpec
        for i in range(3):
            spec = kv_cache_specs[f"mamba_{i}"]
            assert type(spec) is expected_spec_cls
            assert spec.page_size_padded == 203776

    @patch.object(
        ModelConfig, "is_attention_free", new_callable=PropertyMock, return_value=True
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_attention_free_compact_mamba_sizing_and_post_profile_override(
        self, mock_mem_info, mock_get_layers, mock_is_attn_free, monkeypatch
    ):
        """Attention-free Mamba-2/Mamba-3 caps both `_mamba_num_blocks` and
        post-profile `num_gpu_blocks_override` at `max_num_reqs * stride + 1`
        and swaps `MambaSpec` to `RunnerSlotMambaSpec`."""
        monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        mock_get_layers.return_value = {f"mamba_{i}": DummyMamba2() for i in range(4)}

        kv_cache_specs = self.runner.get_kv_cache_spec()

        # Pre-profile: compact slots selected; override stays None for profile_run.
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override is None
        for i in range(4):
            assert type(kv_cache_specs[f"mamba_{i}"]) is RunnerSlotMambaSpec

        # Post-profile: override caps vLLM's num_blocks at 17 instead of millions.
        km = self.runner.kv_cache_manager
        km.size_compact_mamba_kv_cache(8 * 1024 * 1024 * 1024)
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override == 17

    @patch.object(
        ModelConfig, "is_attention_free", new_callable=PropertyMock, return_value=True
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    def test_attention_free_compact_mamba_pinned_override_and_uniform_fallback(
        self, mock_get_layers, mock_is_attn_free, monkeypatch
    ):
        """User-pinned `num_gpu_blocks_override` raises when compact slots do not
        fit in HBM, preserves the pin when they fit, and `_uniform_mamba_layout`
        skips compact sizing."""
        monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        mock_get_layers.return_value = {f"mamba_{i}": DummyMamba2() for i in range(4)}
        mem = "vllm_torchtpu.utils.torch.accelerator.get_memory_info"

        # Case 1: User-pinned blocks + over-budget HBM -> fails loudly.
        # 4 layers * 17 slots * 66,560 B = 4,526,080 B > 1 MiB.
        self.runner.cache_config.num_gpu_blocks_override = 32
        with (
            patch(mem, return_value=(1 * 1024 * 1024, 1 * 1024 * 1024)),
            pytest.raises(ValueError, match="does not fit"),
        ):
            self.runner.get_kv_cache_spec()
        assert self.runner._mamba_num_blocks is None

        # Case 2: User-pinned blocks + sufficient HBM -> pin preserved, compact slots.
        self.runner.cache_config.num_gpu_blocks_override = 32
        with patch(mem, return_value=(10 * 1024**3, 10 * 1024**3)):
            specs_pinned = self.runner.get_kv_cache_spec()
            self.runner.kv_cache_manager.size_compact_mamba_kv_cache(10 * 1024**3)
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override == 32
        assert all(type(s) is RunnerSlotMambaSpec for s in specs_pinned.values())

        # Case 3: Uniform layout skips compact sizing and keeps stock MambaSpec.
        self.runner._mamba_num_blocks = None
        self.runner.kv_cache_manager._compact_mamba_sizing = None
        self.runner.cache_config.num_gpu_blocks_override = None
        self.runner._uniform_mamba_layout = True
        with patch(mem, return_value=(10 * 1024**3, 10 * 1024**3)):
            specs_uniform = self.runner.get_kv_cache_spec()
        assert self.runner._mamba_num_blocks is None
        assert self.runner.cache_config.num_gpu_blocks_override is None
        assert all(type(s) is MambaSpec for s in specs_uniform.values())

    @patch.object(
        ModelConfig, "is_attention_free", new_callable=PropertyMock, return_value=True
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    def test_attention_free_compact_mamba_raises_when_budget_too_small(
        self, mock_get_layers, mock_is_attn_free
    ):
        """Raise ValueError both pre-profile and post-profile when compact Mamba
        slots exceed the KV budget."""
        mock_get_layers.return_value = {f"mamba_{i}": DummyMamba2() for i in range(4)}
        mem = "vllm_torchtpu.utils.torch.accelerator.get_memory_info"
        # 4 layers * 17 slots * 66,560 B = 4,526,080 B > 2 MiB -> fails pre-profile.
        with (
            patch(mem, return_value=(2 * 1024 * 1024, 2 * 1024 * 1024)),
            pytest.raises(ValueError, match="does not fit"),
        ):
            self.runner.get_kv_cache_spec()

        # Pre-profile fits (10 GiB), but post-profile budget shrinks below 4.5 MiB.
        with patch(mem, return_value=(10 * 1024**3, 10 * 1024**3)):
            self.runner.get_kv_cache_spec()
        with pytest.raises(ValueError, match="does not fit"):
            self.runner.kv_cache_manager.size_compact_mamba_kv_cache(2 * 1024 * 1024)

    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024**3, 10 * 1024**3),
    )
    def test_hybrid_pp_stage_with_mamba_only_skips_attention_free_compact_mamba(
        self, mock_mem_info, mock_get_layers, monkeypatch
    ):
        """A hybrid model PP stage holding only Mamba layers (`is_attention_free=False`)
        must not enter the attention-free compact-mamba branch or set an override."""
        monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        assert not self.runner.model_config.is_attention_free
        mock_get_layers.return_value = {f"mamba_{i}": DummyMamba2() for i in range(4)}

        kv_cache_specs = self.runner.get_kv_cache_spec()
        self.runner.kv_cache_manager.size_compact_mamba_kv_cache(8 * 1024**3)

        assert self.runner._mamba_num_blocks is None
        assert self.runner.kv_cache_manager._compact_mamba_sizing is None
        assert self.runner.cache_config.num_gpu_blocks_override is None
        assert all(type(s) is MambaSpec for s in kv_cache_specs.values())

    @patch.object(
        ModelConfig, "is_attention_free", new_callable=PropertyMock, return_value=True
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    def test_attention_free_compact_mamba_multi_page_size_groups_and_budget(
        self, mock_get_layers, mock_is_attn_free, monkeypatch
    ):
        """Multi-page-size attention-free Mamba scales `num_gpu_blocks_override` by
        the KV-cache group count `G` (`G * max_num_reqs * stride + 1`) while summing
        exact per-layer bytes for `mamba_total_bytes`."""
        monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        mem = "vllm_torchtpu.utils.torch.accelerator.get_memory_info"
        large_shapes = ((8, 128), (16, 64, 32))  # 133,120 B (2x small)

        # 2 small + 2 large -> G = 2 groups.
        # Exact total: 17 * (2 * 66,560 + 2 * 133,120) = 6,789,120 B (~6.47 MiB).
        # Max-padded overestimate would be 17 * 4 * 133,120 = 9,052,160 B (~8.63 MiB).
        mock_get_layers.return_value = {
            "mamba_0": DummyMamba2(),
            "mamba_1": DummyMamba2(),
            "mamba_2": DummyMamba2(shapes=large_shapes),
            "mamba_3": DummyMamba2(shapes=large_shapes),
        }
        # 8 MiB fits exact total (6.47 MiB) even though max-padded (8.63 MiB) would not.
        budget_8m = 8 * 1024 * 1024
        with patch(mem, return_value=(budget_8m, budget_8m)):
            specs = self.runner.get_kv_cache_spec()
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override is None
        assert all(type(s) is RunnerSlotMambaSpec for s in specs.values())

        km = self.runner.kv_cache_manager
        km.size_compact_mamba_kv_cache(budget_8m)
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override == 2 * 16 + 1

        # 6 MiB < 6,789,120 B raises ValueError.
        with pytest.raises(ValueError, match="does not fit"):
            km.size_compact_mamba_kv_cache(6 * 1024 * 1024)

        # 3 small + 1 large -> G = 4 groups (group_size = 1).
        self.runner._mamba_num_blocks = None
        km._compact_mamba_sizing = None
        self.runner.cache_config.num_gpu_blocks_override = None
        mock_get_layers.return_value = {
            "mamba_0": DummyMamba2(),
            "mamba_1": DummyMamba2(),
            "mamba_2": DummyMamba2(),
            "mamba_3": DummyMamba2(shapes=large_shapes),
        }
        with patch(mem, return_value=(10 * 1024**3, 10 * 1024**3)):
            self.runner.get_kv_cache_spec()
        km.size_compact_mamba_kv_cache(10 * 1024**3)
        assert self.runner._mamba_num_blocks == 17
        assert self.runner.cache_config.num_gpu_blocks_override == 4 * 16 + 1

    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_get_kv_cache_spec_hybrid_mamba2_gets_runner_slot_spec(
        self, mock_mem_info, mock_get_page_size, mock_get_layers, monkeypatch
    ):
        """Hybrid Attention + MAMBA2 models swap MAMBA2 specs to RunnerSlotMambaSpec."""
        monkeypatch.delenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        mock_attn = _attention_layer_mock()
        mock_attn.attn_type = AttentionType.DECODER
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        mock_attn.kv_sharing_target_layer_name = None
        mock_attn.sliding_window = None
        layers = {"attn_0": mock_attn}
        layers.update({f"mamba_{i}": DummyMamba2() for i in range(3)})
        mock_get_layers.return_value = layers

        kv_cache_specs = self.runner.get_kv_cache_spec()
        assert self.runner._mamba_num_blocks == 17
        assert type(kv_cache_specs["attn_0"]) is FullAttentionSpec
        for i in range(3):
            assert type(kv_cache_specs[f"mamba_{i}"]) is RunnerSlotMambaSpec

    @patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasMLAttentionBackend
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.runner.kv_cache_manager.PallasMLAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=8192,
    )
    @patch(
        "vllm_torchtpu.utils.torch.accelerator.get_memory_info",
        return_value=(10 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024),
    )
    def test_get_kv_cache_spec_mla_mamba_hybrid(
        self,
        mock_mem_info,
        mock_get_page_size,
        mock_get_layers,
        mock_find_non_ssm_backend,
    ):
        mock_mla = MagicMock(spec=MLAAttention)
        mock_mla.num_kv_heads = 1
        mock_mla.head_size = 576
        layers = {"mla_0": mock_mla}
        for i in range(3):
            layers[f"mamba_{i}"] = DummyMamba()
        mock_get_layers.return_value = layers

        kv_cache_specs = self.runner.get_kv_cache_spec()

        # uniform size = one 8192-byte MLA page + three 66560-byte states
        expected_padded_size = 207872
        assert isinstance(kv_cache_specs["mla_0"], MLAAttentionSpec)
        assert kv_cache_specs["mla_0"].page_size_padded == expected_padded_size
        for i in range(3):
            assert kv_cache_specs[f"mamba_{i}"].page_size_padded == expected_padded_size
        mock_get_page_size.assert_called()

    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    def test_get_kv_cache_spec_pure_attention_no_cache_config_updates(
        self, mock_get_page_size, mock_get_layers
    ):
        mock_attn = _attention_layer_mock()
        mock_attn.attn_type = AttentionType.DECODER
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 128
        mock_attn.kv_sharing_target_layer_name = None
        mock_attn.sliding_window = None

        layers = {"layer.0": mock_attn}
        mock_get_layers.return_value = layers

        with patch.object(
            self.runner.kv_cache_manager, "_update_mamba_page_size_padded"
        ) as mock_update:
            self.runner.get_kv_cache_spec()
            mock_update.assert_not_called()

    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_page_size_bytes",
        return_value=4096,
    )
    def test_get_kv_cache_spec_records_shared_layers(
        self, mock_get_page_size, mock_get_layers
    ):
        owner = _attention_layer_mock()
        owner.attn_type = AttentionType.DECODER
        owner.num_kv_heads = 2
        owner.head_size = 128
        owner.kv_sharing_target_layer_name = None
        owner.sliding_window = None
        owner.impl = SimpleNamespace(kv_cache_quantized_dtype=None)

        shared = _attention_layer_mock()
        shared.attn_type = AttentionType.DECODER
        shared.num_kv_heads = 2
        shared.head_size = 128
        shared.kv_sharing_target_layer_name = "layer.0"
        shared.sliding_window = None
        shared.impl = SimpleNamespace(kv_cache_quantized_dtype=None)

        mock_get_layers.return_value = {
            "layer.0": owner,
            "layer.1": shared,
        }

        kv_cache_specs = self.runner.get_kv_cache_spec()

        assert set(kv_cache_specs) == {"layer.0"}
        assert self.runner.shared_kv_cache_layers == {"layer.1": "layer.0"}

    def _make_shared_pair(self, attn_window, target_window):
        attn = _attention_layer_mock()
        attn.attn_type = AttentionType.DECODER
        attn.num_kv_heads = 2
        attn.head_size = 128
        attn.sliding_window = attn_window
        attn.impl = SimpleNamespace(kv_cache_quantized_dtype=None)

        target = _attention_layer_mock()
        target.attn_type = AttentionType.DECODER
        target.num_kv_heads = 2
        target.head_size = 128
        target.sliding_window = target_window
        target.impl = SimpleNamespace(kv_cache_quantized_dtype=None)
        return attn, target

    def test_validate_shared_layout_skips_sliding_window_when_hma_disabled(self):
        # HMA disabled: specs are unified to full attention, so a window
        # mismatch is harmless and must not raise.
        attn, target = self._make_shared_pair(attn_window=512, target_window=None)
        KVCacheManager._validate_shared_kv_cache_layout(
            "layer.1", attn, "layer.0", target, hma_enabled=False
        )

    def test_validate_shared_layout_enforces_sliding_window_when_hma_enabled(self):
        # HMA enabled: sliding-window layers keep a smaller window-sized cache,
        # so a window mismatch means the layers disagree on storage -> raise.
        attn, target = self._make_shared_pair(attn_window=512, target_window=None)
        with pytest.raises(ValueError, match="sliding_window"):
            KVCacheManager._validate_shared_kv_cache_layout(
                "layer.1", attn, "layer.0", target, hma_enabled=True
            )

    def test_validate_shared_layout_matching_window_ok_when_hma_enabled(self):
        # HMA enabled but windows match: no mismatch, no raise.
        attn, target = self._make_shared_pair(attn_window=512, target_window=512)
        KVCacheManager._validate_shared_kv_cache_layout(
            "layer.1", attn, "layer.0", target, hma_enabled=True
        )

    def _make_fp8_shared_pair(
        self, attn_quant, target_quant, attn_scale=1.0, target_scale=1.0
    ):
        attn = _attention_layer_mock()
        attn.attn_type = AttentionType.DECODER
        attn.num_kv_heads = 2
        attn.head_size = 128
        attn.sliding_window = None
        attn._k_scale_float = attn_scale
        attn._v_scale_float = attn_scale
        attn.impl = MagicMock(kv_cache_quantized_dtype=attn_quant)

        target = _attention_layer_mock()
        target.attn_type = AttentionType.DECODER
        target.num_kv_heads = 2
        target.head_size = 128
        target.sliding_window = None
        target._k_scale_float = target_scale
        target._v_scale_float = target_scale
        target.impl = MagicMock(kv_cache_quantized_dtype=target_quant)
        return attn, target

    def test_validate_shared_layout_fp8_matching_ok(self):
        # Both sides fp8 with matching scales/dtype: no raise.
        attn, target = self._make_fp8_shared_pair("fp8_e4m3", "fp8_e4m3")
        KVCacheManager._validate_shared_kv_cache_layout(
            "layer.1", attn, "layer.0", target, hma_enabled=False
        )

    def test_validate_shared_layout_fp8_mismatched_scales_raises(self):
        # Both fp8 but scales differ: dequantizing with the wrong scales
        # corrupts attention -> raise.
        attn, target = self._make_fp8_shared_pair(
            "fp8_e4m3", "fp8_e4m3", attn_scale=1.0, target_scale=2.0
        )
        with pytest.raises(ValueError, match="k/v scales"):
            KVCacheManager._validate_shared_kv_cache_layout(
                "layer.1", attn, "layer.0", target, hma_enabled=False
            )

    def test_validate_shared_layout_fp8_target_only_raises(self):
        # Asymmetric: target is fp8, shared layer is not. The shared layer would
        # read the target's packed fp8 bytes as bf16 -> silent garbage. Must
        # raise instead of being skipped.
        attn, target = self._make_fp8_shared_pair(None, "fp8_e4m3")
        with pytest.raises(ValueError, match="kv cache"):
            KVCacheManager._validate_shared_kv_cache_layout(
                "layer.1", attn, "layer.0", target, hma_enabled=False
            )

    def test_validate_shared_layout_fp8_attn_only_raises(self):
        # Asymmetric the other way: shared layer is fp8, target is not.
        attn, target = self._make_fp8_shared_pair("fp8_e4m3", None)
        with pytest.raises(ValueError, match="kv cache"):
            KVCacheManager._validate_shared_kv_cache_layout(
                "layer.1", attn, "layer.0", target, hma_enabled=False
            )

    @patch(
        "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_shape",
        return_value=(100, 16, 2, 1, 128),
    )
    @patch("vllm_torchtpu.utils.tpu_bind_kv_cache")
    @patch(
        "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
        return_value=False,
    )
    @patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
    def test_initialize_kv_cache_binds_shared_layer_to_target_cache(
        self, mock_input_batch, mock_has_kv_transfer, mock_bind_kv_cache, mock_get_shape
    ):
        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=16384 * 100,
                    layers=["layer.0"],
                    layer_stride=16384 * 100,
                    block_stride=16384,
                )
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=["layer.0"], kv_cache_spec=attn_spec)
            ],
        )

        self.runner.shared_kv_cache_layers = {"layer.1": "layer.0"}
        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
        self.runner.kv_caches = []
        mock_bt = MagicMock()
        mock_bt.max_num_blocks_per_req = 1
        mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
        mock_input_batch.return_value.block_table = [mock_bt]
        self.runner.input_batch = mock_input_batch.return_value

        self.runner.initialize_kv_cache(kv_cache_config)

        created_caches = mock_bind_kv_cache.call_args[0][0]
        assert set(created_caches) == {"layer.0", "layer.1"}
        assert created_caches["layer.1"] is created_caches["layer.0"]
        group_names = self.runner.kv_cache_config.kv_cache_groups[0].layer_names
        assert group_names == ["layer.0", "layer.1"]
        assert self.runner.attn_groups[0][0].layer_names == ["layer.0", "layer.1"]
        assert kv_cache_config.kv_cache_groups[0].layer_names == ["layer.0"]

    @patch(
        "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
        return_value=False,
    )
    @patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
    def test_initialize_kv_cache_rejects_missing_shared_target(
        self, mock_input_batch, mock_has_kv_transfer
    ):
        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=16384,
                    layers=["layer.0"],
                    layer_stride=16384,
                    block_stride=16384,
                )
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=["layer.0"], kv_cache_spec=attn_spec)
            ],
        )
        self.runner.shared_kv_cache_layers = {"layer.1": "missing.layer"}

        with pytest.raises(ValueError, match="target layer is missing"):
            self.runner.initialize_kv_cache(kv_cache_config)

    @patch(
        "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
        return_value=False,
    )
    @patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
    def test_initialize_kv_cache_rejects_duplicate_shared_allocation(
        self, mock_input_batch, mock_has_kv_transfer
    ):
        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=16384,
                    layers=["layer.0"],
                    layer_stride=16384,
                    block_stride=16384,
                ),
                KVCacheTensor(
                    size=16384,
                    layers=["layer.1"],
                    layer_stride=16384,
                    block_stride=16384,
                ),
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=["layer.0"], kv_cache_spec=attn_spec),
                KVCacheGroupSpec(layer_names=["layer.1"], kv_cache_spec=attn_spec),
            ],
        )
        self.runner.shared_kv_cache_layers = {"layer.1": "layer.0"}

        with pytest.raises(ValueError, match="independent KV cache"):
            self.runner.initialize_kv_cache(kv_cache_config)

    def test_initialize_kv_cache_block_major(self):
        """Verifies that block-major initialization allocates a single shared bundle
        backing all layer views."""
        num_blocks = 4
        # Byte-consistent page size: 16*4*1*128 bf16 elements = 16384 B to ensure exact
        # uniform tiling.
        per_layer_shape = (16, 4, 1, 128)
        # FullAttentionSpec.real_page_size_bytes for (16, 2, 128, bf16) is
        # block_size * (k+v) * head_size * itemsize = 16 * 4 * 128 * 2 = 16384.
        per_layer_bytes = 16384
        per_layer_size = per_layer_bytes * num_blocks

        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=per_layer_bytes,
        )
        layer_names = ["attn.0", "attn.1", "attn.2"]
        # Uniform KV cache group representing all layers of a dense model.
        kv_cache_groups = [
            KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=attn_spec)
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=per_layer_size * len(layer_names),
                    layers=layer_names,
                    layer_stride=per_layer_bytes,
                    block_stride=per_layer_bytes * len(layer_names),
                )
            ],
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
        self.runner.kv_caches = []
        # The block-major topology gates read parallel_config (PCP/PP).
        self.runner.parallel_config = self.runner.vllm_config.parallel_config

        mock_input_batch = MagicMock()
        mock_block_tables = []
        for _ in kv_cache_groups:
            mock_bt = MagicMock()
            mock_bt.max_num_blocks_per_req = 1
            mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
            mock_block_tables.append(mock_bt)
        mock_input_batch.block_table = mock_block_tables
        self.runner.input_batch = mock_input_batch

        with (
            patch(
                "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_shape",
                return_value=(num_blocks,) + per_layer_shape,
            ),
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
            patch("vllm_torchtpu.envs.VLLM_TPU_BLOCK_MAJOR_KV", True),
        ):
            self.runner.initialize_kv_cache(kv_cache_config)

        # Verify bundle tensor shape (num_blocks, num_layers, *per_layer_shape) and
        # layer index mappings.
        assert isinstance(self.runner._kv_cache_bundle, torch.Tensor)
        expected_bundle_shape = (num_blocks, len(layer_names)) + per_layer_shape
        assert tuple(self.runner._kv_cache_bundle.shape) == expected_bundle_shape
        assert self.runner._kv_cache_bundle.dtype == torch.bfloat16
        assert self.runner._kv_cache_bundle_layer_index == {
            "attn.0": 0,
            "attn.1": 1,
            "attn.2": 2,
        }

        # Verify that bound per-layer views alias the underlying bundle storage via
        # strided slices.
        created = mock_bind.call_args[0][0]
        for idx, name in enumerate(layer_names):
            view = created[name]
            assert isinstance(view, torch.Tensor)
            assert tuple(view.shape) == (num_blocks,) + per_layer_shape
            # Storage aliasing: same underlying buffer as the bundle.
            assert (
                view.untyped_storage().data_ptr()
                == self.runner._kv_cache_bundle.untyped_storage().data_ptr()
            )

        # Verify that mutating a per-layer strided view modifies the bundle in-place
        # while isolating other layers.
        target = 1
        created[layer_names[target]].fill_(7)
        assert torch.all(self.runner._kv_cache_bundle[:, target] == 7), (
            "write through per-layer view did not mutate bundle storage"
        )
        # Other layers untouched.
        for idx, name in enumerate(layer_names):
            if idx == target:
                continue
            assert torch.all(self.runner._kv_cache_bundle[:, idx] == 0), (
                f"layer {idx} disturbed by write to layer {target}"
            )

    def test_initialize_kv_cache_block_major_rejects_mamba(self):
        """Verifies that standard dense block-major initialization fails closed on
        unsupported multi-group configurations."""
        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        mamba_spec = MambaSpec(
            block_size=16,
            shapes=[(4, 128)],
            dtypes=[torch.bfloat16],
            page_size_padded=16384,
        )
        kv_cache_groups = [
            KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=attn_spec),
            KVCacheGroupSpec(layer_names=["mamba.0"], kv_cache_spec=mamba_spec),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=16384,
                    layers=["attn.0"],
                    layer_stride=16384,
                    block_stride=16384,
                ),
                KVCacheTensor(
                    size=16384,
                    layers=["mamba.0"],
                    layer_stride=16384,
                    block_stride=16384,
                ),
            ],
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
        self.runner.kv_caches = []

        mock_input_batch = MagicMock()
        mock_block_tables = []
        for _ in kv_cache_groups:
            mock_bt = MagicMock()
            mock_bt.max_num_blocks_per_req = 1
            mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
            mock_block_tables.append(mock_bt)
        mock_input_batch.block_table = mock_block_tables
        self.runner.input_batch = mock_input_batch
        self.runner._mamba_num_blocks = None

        with (
            patch(
                "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_shape",
                return_value=(1, 16, 2, 1, 128),
            ),
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache"),
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
            patch("vllm_torchtpu.envs.VLLM_TPU_BLOCK_MAJOR_KV", True),
            pytest.raises(NotImplementedError, match="hybrid attention"),
        ):
            self.runner.initialize_kv_cache(kv_cache_config)

        assert self.runner._kv_cache_bundle is None
        assert self.runner._kv_cache_bundle_layer_index == {}

    @pytest.mark.parametrize("alias_head_size", [128, 256])
    def test_default_attention_hma_preserves_native_pool_budget(self, alias_head_size):
        """Full/SWA overlays share storage while retaining the last block ID."""
        from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
        from vllm.v1.kv_cache_interface import SlidingWindowSpec

        def spec(cls, head_size=128, **kwargs):
            return PallasAttentionBackend.customize_spec(
                cls(
                    block_size=16,
                    num_kv_heads=256 // head_size,
                    head_size=head_size,
                    dtype=torch.bfloat16,
                    **kwargs,
                )
            )

        full = spec(FullAttentionSpec)
        groups = [
            KVCacheGroupSpec(layer_names=["full.0", "full.1"], kv_cache_spec=full),
            KVCacheGroupSpec(
                layer_names=["swa.0", "swa.1"],
                kv_cache_spec=spec(
                    SlidingWindowSpec, head_size=alias_head_size, sliding_window=32
                ),
            ),
        ]
        num_blocks = 4
        budget = 2 * num_blocks * full.page_size_bytes
        config = get_kv_cache_config_from_groups(
            self.runner.vllm_config, groups, budget
        )
        assert config.num_blocks == num_blocks
        assert all(tensor.size == budget for tensor in config.kv_cache_tensors)
        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
        tables = []
        for _ in groups:
            table = MagicMock()
            table.get_cpu_tensor.return_value = self.runner.block_table_cpu
            tables.append(table)
        self.runner.input_batch = SimpleNamespace(block_table=tables)

        with (
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as bind,
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
            patch("vllm_torchtpu.runner.kv_cache_manager.synchronize_tensors") as sync,
        ):
            self.runner.initialize_kv_cache(config)
        caches = bind.call_args.args[0]
        unique = {id(cache): cache for cache in caches.values()}
        assert sum(cache.nbytes for cache in unique.values()) == budget
        assert len(unique) == 2
        # One sync flushes the shared caches, as it does the per-layer ones.
        sync.assert_called_once()
        assert {id(t) for t in sync.call_args.args[0]} == set(unique)
        for index in range(2):
            assert caches[f"full.{index}"] is caches[f"swa.{index}"]
            assert caches[f"full.{index}"].shape[0] == num_blocks
        caches["full.0"][num_blocks - 1].fill_(7)
        assert torch.all(caches["swa.0"][num_blocks - 1] == 7)
        assert torch.count_nonzero(caches["full.0"][: num_blocks - 1]) == 0
        assert torch.count_nonzero(caches["full.1"]) == 0

    @pytest.mark.usefixtures("vllm_config_context")
    @pytest.mark.parametrize(
        "full_heads,full_head_size,dtype,backend",
        [
            (2, 128, torch.bfloat16, PallasAttentionBackend),
            (1, 256, torch.bfloat16, PallasBatchedRPAAttentionBackend),
            (1, 256, torch.float8_e4m3fn, PallasBatchedRPAAttentionBackend),
        ],
    )
    def test_initialize_kv_cache_multi_group(
        self, full_heads, full_head_size, dtype, backend
    ):
        """Different attention geometries share the full scheduler block pool."""
        page_bytes = max(
            backend.get_kv_cache_page_size_bytes(16, heads, head_size, dtype)
            for heads, head_size in [(full_heads, full_head_size), (2, 128)]
        )
        full_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=full_heads,
            head_size=full_head_size,
            dtype=dtype,
            page_size_padded=page_bytes,
        )
        sliding_spec = SlidingWindowSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=dtype,
            page_size_padded=page_bytes,
            sliding_window=32,
        )
        kv_cache_groups = [
            KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=full_spec),
            KVCacheGroupSpec(layer_names=["attn.1"], kv_cache_spec=sliding_spec),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=page_bytes * 4,
                    layers=["attn.0"],
                    layer_stride=page_bytes * 4,
                    block_stride=page_bytes,
                ),
                KVCacheTensor(
                    size=page_bytes * 4,
                    layers=["attn.1"],
                    layer_stride=page_bytes * 4,
                    block_stride=page_bytes,
                ),
            ],
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 4), dtype=torch.int32)
        self.runner.kv_caches = []

        mock_input_batch = MagicMock()
        mock_block_tables = []
        for _ in kv_cache_groups:
            mock_bt = MagicMock()
            mock_bt.max_num_blocks_per_req = 4
            mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 4), dtype=torch.int32)
            mock_block_tables.append(mock_bt)
        mock_input_batch.block_table = mock_block_tables
        self.runner.input_batch = mock_input_batch

        with (
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
            patch.object(TpuPlatform, "_find_non_ssm_backend", return_value=backend),
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
        ):
            self.runner.initialize_kv_cache(kv_cache_config)

        # (1) One shared TPU builder per group, in the parent's
        # list-of-list-of-AttentionGroup layout.
        assert len(self.runner.attn_groups) == len(kv_cache_groups)
        for gid, group_list in enumerate(self.runner.attn_groups):
            assert len(group_list) == 1
            grp = group_list[0]
            assert isinstance(grp, AttentionGroup)
            assert grp.backend is None
            assert grp.kv_cache_group_id == gid
            assert len(grp.metadata_builders) == 1
            assert isinstance(grp.metadata_builders[0], AttentionMetadataBuilder)
            assert grp.metadata_builders[0].kv_cache_group_id == gid

        # (2) may_reinitialize_input_batch saw the per-group block_sizes
        # list (replacing the old explicit single-group InputBatch reinit).
        self.runner.may_reinitialize_input_batch.assert_called_once_with(
            kv_cache_config, [16, 16]
        )

        # (3) empty_slot_mappings: one zero-element tensor per kv_cache_group.
        assert set(self.runner.empty_slot_mappings.keys()) == {0, 1}
        for tensor in self.runner.empty_slot_mappings.values():
            assert tensor.numel() == 0

        caches = mock_bind.call_args.args[0]
        first, second = caches["attn.0"], caches["attn.1"]
        assert first is second
        assert first.shape[0] == kv_cache_config.num_blocks
        assert first.untyped_storage().nbytes() == page_bytes * 4
        assert first.stride(0) * dtype.itemsize == page_bytes
        caches["attn.0"][kv_cache_config.num_blocks - 1].fill_(1)
        assert torch.all(caches["attn.1"][-1] == 1)

    def _owned_mla_cache_then_drafter(self):
        """A model-owned MLA cache registers first; a drafter adds a plain
        `Attention` layer. `_find_non_ssm_backend` returns the MLA backend."""
        owned = MagicMock(spec=AttentionLayerBase)
        owned.get_attn_backend.return_value = PallasMLAttentionBackend
        drafter = _attention_layer_mock(num_kv_heads=8, head_size=128)
        drafter.impl = SimpleNamespace(kv_cache_quantized_dtype=None)
        self.runner.vllm_config.compilation_config.static_forward_context = {
            "target.cache": owned,
            "draft.attn": drafter,
        }
        return drafter

    @patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasMLAttentionBackend
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    def test_get_kv_cache_spec_sizes_drafter_with_dense_backend(
        self, mock_get_layers, _mock_first_backend
    ):
        drafter = self._owned_mla_cache_then_drafter()
        mock_get_layers.return_value = {"draft.attn": drafter}

        spec = self.runner.get_kv_cache_spec()["draft.attn"]

        dense_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
            16, 8, 128, torch.bfloat16
        )
        assert dense_page != PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            16, 8, 128, torch.bfloat16
        )
        assert type(spec) is FullAttentionSpec
        assert spec.page_size_bytes == dense_page

    @pytest.mark.parametrize(
        ("with_mamba", "hint"),
        [
            (True, "not supported with Mamba layers"),
            (
                False,
                r"per-layer KV cache layout \(TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0\)",
            ),
        ],
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    def test_get_kv_cache_spec_rejects_unified_pool_mixing_mla_and_attention(
        self, mock_get_layers, with_mamba, hint
    ):
        mla = MagicMock(spec=MLAAttention)
        mla.head_size = 576
        layers = {
            "target.mla": mla,
            "draft.attn": _attention_layer_mock(num_kv_heads=8, head_size=128),
        }
        if with_mamba:
            layers["mamba_0"] = DummyMamba()
        mock_get_layers.return_value = layers
        self.runner._unified_kv_layout = True

        with pytest.raises(NotImplementedError, match="unified KV block pool") as exc:
            self.runner.get_kv_cache_spec()
        assert re.search(hint, str(exc.value))
        assert ("per-layer" in str(exc.value)) is not with_mamba

    @pytest.mark.usefixtures("vllm_config_context")
    def test_initialize_kv_cache_allocates_drafter_with_dense_backend(self):
        self._owned_mla_cache_then_drafter()
        dtype = torch.bfloat16
        page_bytes = PallasAttentionBackend.get_kv_cache_page_size_bytes(
            16, 8, 128, dtype
        )
        spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=128,
            dtype=dtype,
            page_size_padded=page_bytes,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=page_bytes * 4,
                    layers=["draft.attn"],
                    layer_stride=page_bytes * 4,
                    block_stride=page_bytes,
                ),
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=["draft.attn"], kv_cache_spec=spec)
            ],
        )
        self.runner.block_table_cpu = torch.zeros((1, 4), dtype=torch.int32)
        self.runner.kv_caches = []
        mock_bt = MagicMock()
        mock_bt.max_num_blocks_per_req = 4
        mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 4), dtype=torch.int32)
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.block_table = [mock_bt]

        with (
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
            patch.object(
                TpuPlatform,
                "_find_non_ssm_backend",
                return_value=PallasMLAttentionBackend,
            ),
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
        ):
            self.runner.initialize_kv_cache(kv_cache_config)

        cache = mock_bind.call_args.args[0]["draft.attn"]
        assert cache.shape == PallasAttentionBackend.get_kv_cache_shape(
            4, 16, 8, 128, dtype
        )
        assert cache.dim() == 5
        assert cache.stride(0) * dtype.itemsize == page_bytes

    def _mla_target_then_drafter(self):
        """Two `MLAAttention` target layers register first; a drafter adds a
        plain `Attention` layer."""
        layers = {}
        for i in range(2):
            mla = MagicMock(spec=MLAAttention)
            mla.head_size = 576
            mla.use_sparse = False
            mla.get_attn_backend.return_value = PallasMLAttentionBackend
            layers[f"target.mla.{i}"] = mla
        drafter = _attention_layer_mock(num_kv_heads=8, head_size=128)
        drafter.impl = SimpleNamespace(kv_cache_quantized_dtype=None)
        layers["draft.attn"] = drafter
        self.runner.vllm_config.compilation_config.static_forward_context = layers
        self.runner._unified_kv_layout = False
        self.runner._uniform_mamba_layout = False
        return layers

    @patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasMLAttentionBackend
    )
    @patch("vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config")
    def test_get_kv_cache_spec_keeps_native_pages_for_mla_and_drafter(
        self, mock_get_layers, _mock_first_backend
    ):
        mock_get_layers.return_value = self._mla_target_then_drafter()

        specs = self.runner.get_kv_cache_spec()

        mla_page = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            16, 1, 576, torch.bfloat16
        )
        dense_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
            16, 8, 128, torch.bfloat16
        )
        assert mla_page != dense_page
        for i in range(2):
            assert type(specs[f"target.mla.{i}"]) is MLAAttentionSpec
            assert specs[f"target.mla.{i}"].page_size_bytes == mla_page
        assert type(specs["draft.attn"]) is FullAttentionSpec
        assert specs["draft.attn"].page_size_bytes == dense_page
        assert self.runner._hybrid_uniform_page_size_bytes is None
        # vLLM puts the layers in one group that keeps per-layer pages.
        assert UniformTypeKVCacheSpecs.is_uniform_type(specs)

    @pytest.mark.usefixtures("vllm_config_context")
    def test_initialize_kv_cache_allocates_mla_and_drafter_caches(self):
        self._mla_target_then_drafter()
        dtype = torch.bfloat16
        num_blocks = 4
        mla_page = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            16, 1, 576, dtype
        )
        dense_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
            16, 8, 128, dtype
        )
        mla_spec = MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=576,
            dtype=dtype,
            page_size_padded=mla_page,
        )
        dense_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=128,
            dtype=dtype,
            page_size_padded=dense_page,
        )
        group_spec = UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={
                "target.mla.0": mla_spec,
                "target.mla.1": mla_spec,
                "draft.attn": dense_spec,
            },
        )
        size = (2 * mla_page + dense_page) * num_blocks
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=size,
                    layers=["target.mla.0", "target.mla.1"],
                    layer_stride=mla_page * num_blocks,
                    block_stride=mla_page,
                ),
                KVCacheTensor(
                    size=size,
                    layers=["draft.attn"],
                    layer_stride=dense_page * num_blocks,
                    block_stride=dense_page,
                    offset=2 * mla_page * num_blocks,
                ),
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=["target.mla.0", "target.mla.1", "draft.attn"],
                    kv_cache_spec=group_spec,
                )
            ],
        )
        self.runner.block_table_cpu = torch.zeros((1, 4), dtype=torch.int32)
        self.runner.kv_caches = []
        mock_bt = MagicMock()
        mock_bt.max_num_blocks_per_req = 4
        mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 4), dtype=torch.int32)
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.block_table = [mock_bt]

        with (
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
            patch.object(
                TpuPlatform,
                "_find_non_ssm_backend",
                return_value=PallasMLAttentionBackend,
            ),
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
        ):
            self.runner.initialize_kv_cache(kv_cache_config)

        caches = mock_bind.call_args.args[0]
        for i in range(2):
            mla_cache = caches[f"target.mla.{i}"]
            assert mla_cache.shape == PallasMLAttentionBackend.get_kv_cache_shape(
                num_blocks, 16, 1, 576, dtype
            )
            assert mla_cache.dim() == 4
            assert mla_cache.nbytes == mla_page * num_blocks
        drafter_cache = caches["draft.attn"]
        assert drafter_cache.shape == PallasAttentionBackend.get_kv_cache_shape(
            num_blocks, 16, 8, 128, dtype
        )
        assert drafter_cache.dim() == 5
        assert drafter_cache.nbytes == dense_page * num_blocks

    def test_initialize_kv_cache_composite_specs(self):
        """Verify composite kv_cache_specs unpacking when a group's spec wraps
        a dictionary of individual per-layer specs."""
        layer_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        composite_spec = UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={"attn.0": layer_spec},
        )

        kv_cache_groups = [
            KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=composite_spec),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=16384,
                    layers=["attn.0"],
                    layer_stride=16384,
                    block_stride=16384,
                ),
            ],
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
        self.runner.kv_caches = []

        mock_input_batch = MagicMock()
        mock_bt = MagicMock()
        mock_bt.max_num_blocks_per_req = 4
        mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
        mock_input_batch.block_table = [mock_bt]
        self.runner.input_batch = mock_input_batch

        with (
            patch(
                "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_shape",
                return_value=(1, 16, 2, 1, 128),
            ),
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
        ):
            self.runner.initialize_kv_cache(kv_cache_config)

        mock_bind.assert_called_once()
        created_caches = mock_bind.call_args[0][0]
        assert "attn.0" in created_caches
        assert created_caches["attn.0"].shape == (1, 16, 2, 1, 128)

    @pytest.mark.parametrize("allocated_blocks", [9, 10, 11])
    def test_initialize_kv_cache_num_blocks_override(self, allocated_blocks):
        """Validate the scheduler's explicit block count before binding."""
        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        kv_cache_groups = [
            KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=attn_spec),
        ]

        # num_blocks explicitly provided on kv_cache_config
        kv_cache_config_explicit = KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=16384 * 10 + 123,
                    layers=["attn.0"],
                    layer_stride=16384 * 10 + 123,
                    block_stride=16384,
                ),
            ],
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
        self.runner.kv_caches = []

        mock_input_batch = MagicMock()
        mock_bt = MagicMock()
        mock_bt.max_num_blocks_per_req = 4
        mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
        mock_input_batch.block_table = [mock_bt]
        self.runner.input_batch = mock_input_batch

        with (
            patch(
                "vllm_torchtpu.runner.tpu_runner.PallasAttentionBackend.get_kv_cache_shape",
                return_value=(allocated_blocks, 16, 2, 1, 128),
            ) as mock_get_shape,
            patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
                return_value=False,
            ),
        ):
            if allocated_blocks < kv_cache_config_explicit.num_blocks:
                with pytest.raises(ValueError, match="scheduler can issue block IDs"):
                    self.runner.initialize_kv_cache(kv_cache_config_explicit)
                mock_bind.assert_not_called()
                return
            self.runner.initialize_kv_cache(kv_cache_config_explicit)
            mock_bind.assert_called_once()
            mock_get_shape.assert_called_once_with(
                10,
                attn_spec.block_size,
                attn_spec.num_kv_heads,
                attn_spec.head_size,
                attn_spec.dtype,
            )

    def test_initialize_kv_cache_rejects_unresolved_num_blocks(self):
        # num_blocks is resolved by the scheduler before reaching the runner;
        # an unresolved config must fail loudly instead of being recomputed.
        attn_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=None,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=16384 * 5,
                    layers=["attn.0"],
                    layer_stride=16384 * 5,
                    block_stride=16384,
                ),
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=attn_spec),
            ],
        )

        with pytest.raises(AssertionError, match="num_blocks"):
            self.runner.initialize_kv_cache(kv_cache_config)


def test_dsv4_layer_classification():
    """Every DSv4 layer is sorted by the kernel that reads its array.

    Mirrors the reference (`tpu_inference/runner/kv_cache_manager.py`):
    MLAAttentionSpec layers anchor the overlays, `*.compressor.state_cache`
    layers are placed afterwards, and SWA layers stay grouped because layers
    of one cache group share a block table. A layer matching none of the
    three is a layout change the overlay plan cannot absorb, so it raises
    rather than being silently left without an array.
    """
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    def mla(compress_ratio, head_size=640):
        return MLAAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=head_size,
            dtype=torch.uint8,
            tokens_per_state=compress_ratio,
            alignment=None,
        )

    def swa():
        return SlidingWindowMLASpec(
            block_size=128,
            num_kv_heads=1,
            head_size=640,
            dtype=torch.uint8,
            sliding_window=128,
            alignment=None,
        )

    specs = {
        "m.layers.0.attn": mla(4),
        "m.layers.1.attn": mla(128),
        "m.layers.0.attn.indexer.k_cache": mla(4, head_size=256),
        "m.layers.0.attn.compressor.state_cache": swa(),
        "m.layers.0.attn.swa_cache": swa(),
        "m.layers.1.attn.swa_cache": swa(),
    }
    groups = [
        SimpleNamespace(
            layer_names=[
                "m.layers.0.attn",
                "m.layers.1.attn",
                "m.layers.0.attn.indexer.k_cache",
                "m.layers.0.attn.compressor.state_cache",
            ]
        ),
        SimpleNamespace(
            layer_names=["m.layers.0.attn.swa_cache", "m.layers.1.attn.swa_cache"]
        ),
    ]

    runner = MagicMock()
    runner.shared_kv_cache_layers = {}

    mla_names, swa_groups, state_names = DsV4KVCacheAllocator(
        runner
    )._classify_ds_v4_layers(SimpleNamespace(kv_cache_groups=groups), specs.__getitem__)

    assert mla_names == [
        "m.layers.0.attn",
        "m.layers.1.attn",
        "m.layers.0.attn.indexer.k_cache",
    ]
    assert state_names == ["m.layers.0.attn.compressor.state_cache"]
    # Grouped, not flattened: position within the group picks the host array.
    assert swa_groups == [["m.layers.0.attn.swa_cache", "m.layers.1.attn.swa_cache"]]

    stray = SimpleNamespace(layer_names=["m.layers.0.mystery"])
    with pytest.raises(ValueError, match="no known role"):
        DsV4KVCacheAllocator(runner)._classify_ds_v4_layers(
            SimpleNamespace(kv_cache_groups=groups + [stray]),
            {**specs, "m.layers.0.mystery": swa()}.__getitem__,
        )


def test_dsv4_classification_refuses_a_group_mixing_run_local_state():
    """vLLM can group the run-local HCA state with a cacheable SWA cache of the
    same window and block size; the group would then be cached wrongly."""
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    def window(cls):
        return cls(
            block_size=128,
            num_kv_heads=1,
            head_size=640,
            dtype=torch.uint8,
            sliding_window=128,
            alignment=None,
        )

    specs = {
        "m.layers.0.attn": MLAAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=640,
            dtype=torch.uint8,
            tokens_per_state=4,
            alignment=None,
        ),
        "m.layers.1.attn.compressor.state_cache": window(RunLocalStateSpec),
        "m.layers.0.attn.swa_cache": window(SlidingWindowMLASpec),
    }
    runner = MagicMock()
    runner.shared_kv_cache_layers = {}
    mla = SimpleNamespace(layer_names=["m.layers.0.attn"])
    mixed = SimpleNamespace(
        layer_names=[
            "m.layers.0.attn.swa_cache",
            "m.layers.1.attn.compressor.state_cache",
        ]
    )

    with pytest.raises(ValueError, match="mixes RunLocalStateSpec layers"):
        DsV4KVCacheAllocator(runner)._classify_ds_v4_layers(
            SimpleNamespace(kv_cache_groups=[mla, mixed]), specs.__getitem__
        )

    separate = [mla] + [SimpleNamespace(layer_names=[n]) for n in mixed.layer_names]
    _, swa_groups, state_names = DsV4KVCacheAllocator(runner)._classify_ds_v4_layers(
        SimpleNamespace(kv_cache_groups=separate), specs.__getitem__
    )
    assert swa_groups == [["m.layers.0.attn.swa_cache"]]
    assert state_names == ["m.layers.1.attn.compressor.state_cache"]

    # A shared layer has no spec of its own, so the check must skip it too.
    shared = "m.layers.2.attn.compressor.state_cache"
    runner.shared_kv_cache_layers = {shared: "m.layers.1.attn.compressor.state_cache"}
    separate[-1].layer_names.append(shared)
    _, _, state_names = DsV4KVCacheAllocator(runner)._classify_ds_v4_layers(
        SimpleNamespace(kv_cache_groups=separate), specs.__getitem__
    )
    assert state_names == ["m.layers.1.attn.compressor.state_cache"]


def test_dsv4_swa_overlay_shares_hosts_across_groups():
    """SWA caches take a host by position *within* their own cache group.

    Mirrors the reference: `swa_host_indices[position]` with `position`
    restarting at 0 for every group, so the one-SWA-layer-per-group layout
    vLLM actually produces puts every SWA cache on the *same* CSA NoPE array.
    That is safe -- distinct cache groups never own the same block ID at the
    same time -- and it is why `_validate_ds_v4_overlay` checks for collisions
    within a group only. An earlier design forced globally distinct hosts,
    which allocated arrays the reference does not.
    """
    csa_a = torch.zeros(4, 8, 4, 128, dtype=torch.uint8)
    csa_b = torch.zeros(4, 8, 4, 128, dtype=torch.uint8)

    # The MLA layers form one cache group; each SWA cache is its own group,
    # which is the shape vLLM actually produces here. A CSA layer and the SWA
    # cache overlaying its NoPE array therefore never share a block table.
    groups = [
        SimpleNamespace(layer_names=[f"m.layers.{i}.attn" for i in range(3)]),
    ] + [
        SimpleNamespace(layer_names=[f"m.layers.{i}.attn.swa_cache"]) for i in range(3)
    ]
    # Positional-within-group assignment: every group's sole SWA layer is at
    # position 0, so all three share the first CSA NoPE array.
    kv_caches = {
        "m.layers.0.attn": (csa_a, torch.zeros(4, 2, 4, 128, dtype=torch.uint8)),
        "m.layers.1.attn": (csa_b, torch.zeros(4, 2, 4, 128, dtype=torch.uint8)),
        "m.layers.2.attn": torch.zeros(4, 16, 4, 128, dtype=torch.uint8),
        "m.layers.0.attn.swa_cache": csa_a,
        "m.layers.1.attn.swa_cache": csa_a,
        "m.layers.2.attn.swa_cache": csa_a,
    }
    DsV4KVCacheAllocator._validate_ds_v4_overlay(
        SimpleNamespace(kv_cache_groups=groups), kv_caches
    )

    # Two layers of ONE group on one array is the case that does corrupt:
    # they share a block table, so they would write each other's pages.
    one_group = [
        SimpleNamespace(
            layer_names=["m.layers.0.attn.swa_cache", "m.layers.1.attn.swa_cache"]
        )
    ]
    with pytest.raises(ValueError, match="same array"):
        DsV4KVCacheAllocator._validate_ds_v4_overlay(
            SimpleNamespace(kv_cache_groups=one_group), kv_caches
        )


def test_dsv4_specs_are_exempt_from_tpu_normalization():
    """DSv4 specs must reach vLLM verbatim.

    Without the exemption these specs get a `page_size_padded` derived from the
    logical 1024-token `block_size` rather than `storage_block_size`. (The
    packed `uint8` dtype is separately preserved by `_normalize_one_spec`'s
    integer-MLA carve-out, so dtype alone does not distinguish the two paths.)
    """
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    from vllm_torchtpu.kv_cache_spec_normalizer import normalize_kv_cache_specs_for_tpu

    # A DSv4-shaped compressed main-latent spec: 1024-token logical block
    # compressed 4:1, packed as uint8.
    ds_v4_spec = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        tokens_per_state=4,
        alignment=None,
    )
    ds_v4_swa_spec = SlidingWindowMLASpec(
        block_size=256,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        sliding_window=128,
        alignment=None,
    )
    specs = {
        "model.layers.0.attn": ds_v4_spec,
        "model.layers.0.attn.swa_cache": ds_v4_swa_spec,
    }

    out = normalize_kv_cache_specs_for_tpu(
        specs,
        torch.float8_e4m3fn,
        attention_backend=PallasAttentionBackend,
        exempt_layers=set(specs),
    )

    for name, original in specs.items():
        assert out[name] is original, f"{name} was normalized"
        assert out[name].dtype == torch.uint8
        assert out[name].page_size_padded is None

    # Without the exemption the same specs are rewritten -- guards against the
    # exemption silently becoming a no-op.
    unexempt = normalize_kv_cache_specs_for_tpu(
        specs, torch.float8_e4m3fn, attention_backend=PallasAttentionBackend
    )
    assert unexempt["model.layers.0.attn"] is not ds_v4_spec
    assert unexempt["model.layers.0.attn"].page_size_padded is not None
    # A page sized from the logical block, not from the compressed rows: this
    # is exactly the over-allocation the exemption avoids.
    assert (
        unexempt["model.layers.0.attn"].page_size_padded
        > ds_v4_spec.block_size // ds_v4_spec.tokens_per_state * 640
    )


def test_dsv4_groups_are_uniform_type_with_mixed_block_sizes():
    """vLLM hands DSv4 its groups wrapped in `UniformTypeKVCacheSpecs`.

    Two consequences for `initialize_kv_cache`, both exercised here: the group
    spec must be unwrapped before any `isinstance` type test, and block size is
    not uniform across groups, so it cannot be asserted equal.
    """
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        MambaSpec,
        SlidingWindowMLASpec,
        UniformTypeKVCacheSpecs,
    )

    # DSv4's real shape: a 1024-token main latent block compressed 4:1, and
    # SWA caches whose block size is that compressed row count (256), capped
    # by the window. Two window sizes give two distinct SWA groups.
    specs: dict = {}
    for i in range(2):
        specs[f"m.layers.{i}.attn"] = MLAAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=640,
            dtype=torch.uint8,
            tokens_per_state=4,
            cache_dtype_str="fp8_ds_mla",
            model_version="deepseek_v4",
            alignment=None,
        )
        for window, block in ((256, 256), (128, 128)):
            specs[f"m.layers.{i}.attn.swa_cache_w{window}"] = SlidingWindowMLASpec(
                block_size=block,
                num_kv_heads=1,
                head_size=640,
                dtype=torch.uint8,
                sliding_window=window,
                cache_dtype_str="fp8_ds_mla",
                model_version="deepseek_v4",
                alignment=None,
            )

    config = SimpleNamespace(
        cache_config=CacheConfig(),
        speculative_config=None,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    grouped = [group.kv_cache_spec for group in get_kv_cache_groups(config, specs)]
    assert grouped is not None, (
        "vLLM did not take its DeepseekV4 grouping path for DSv4-shaped specs"
    )
    assert all(isinstance(g, UniformTypeKVCacheSpecs) for g in grouped), (
        f"expected UniformTypeKVCacheSpecs groups, got "
        f"{[type(g).__name__ for g in grouped]}"
    )

    # A bare isinstance test against the group spec sees neither AttentionSpec
    # nor MambaSpec, which is why the representative spec is peeked at.
    assert not any(isinstance(g, (AttentionSpec, MambaSpec)) for g in grouped)

    block_sizes = {g.block_size for g in grouped}
    assert len(block_sizes) > 1, (
        f"expected mixed block sizes across DSv4 groups, got {block_sizes}"
    )


def test_dsv4_is_cache_for_ds_v4_predicate():
    """The exemption must cover all four DSv4 cache-owning module types."""
    from vllm.models.deepseek_v4.attention import (
        DeepseekV4Attention,
        DeepseekV4IndexerCache,
    )
    from vllm.models.deepseek_v4.compressor import CompressorStateCache
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

    from vllm_torchtpu.runner.kv_cache_manager import is_cache_for_ds_v4

    for cls in (
        DeepseekV4Attention,
        DeepseekV4SWACache,
        DeepseekV4IndexerCache,
        CompressorStateCache,
    ):
        assert is_cache_for_ds_v4(MagicMock(spec=cls)), cls.__name__

    assert not is_cache_for_ds_v4(MagicMock(spec=Attention))
    assert not is_cache_for_ds_v4(MagicMock(spec=MLAAttention))


def test_dsv4_compressor_state_cache_overlay_target():
    """A compressor state cache is named after the layer whose records it joins.

    Mirrors how vLLM wires `DeepseekCompressor.k_cache_prefix`: the main
    compressor's state rides on its own attention layer's array, the indexer
    compressor's on the indexer's `k_cache`. The mapping is derived from the
    layer NAME before anything is allocated -- an overlaid cache that gets its
    own array still costs its HBM at peak, even if aliased away afterwards.
    """
    assert (
        DsV4KVCacheAllocator._ds_v4_compressed_kv_layer_name(
            "model.layers.0.self_attn.compressor.state_cache"
        )
        == "model.layers.0.self_attn"
    )

    assert (
        DsV4KVCacheAllocator._ds_v4_compressed_kv_layer_name(
            "model.layers.0.attn.indexer.compressor.state_cache"
        )
        == "model.layers.0.attn.indexer.k_cache"
    )

    # A renamed state cache would otherwise derive a host that does not exist
    # and overlay onto whatever happened to be there.
    with pytest.raises(ValueError, match="unexpected layer"):
        DsV4KVCacheAllocator._ds_v4_compressed_kv_layer_name(
            "model.layers.0.self_attn.compressor.state"
        )


def test_dsv4_state_cache_overlays_its_own_compressed_kv_array():
    """CSA / indexer states share their own layer's array; HCA states do not.

    An HCA page holds two token states, far too small to host the f32 state
    rows, so those overlay a CSA NoPE array instead. Both cases must survive
    the group collision check: the state cache and its compressed-KV layer are
    in *different* cache groups, which is what makes sharing one array safe.
    """
    csa_nope = torch.zeros(4, 8, 4, 128, dtype=torch.uint8)
    csa_rope = torch.zeros(4, 2, 4, 128, dtype=torch.uint8)
    indexer = torch.zeros(4, 2, 4, 256, dtype=torch.uint8)
    hca = torch.zeros(4, 16, 4, 128, dtype=torch.uint8)

    kv_caches = {
        "m.layers.0.attn": (csa_nope, csa_rope),
        "m.layers.0.attn.indexer.k_cache": indexer,
        "m.layers.1.attn": hca,
        # CSA and indexer states: their own layer's array.
        "m.layers.0.attn.compressor.state_cache": csa_nope,
        "m.layers.0.attn.indexer.compressor.state_cache": indexer,
        # HCA state: a CSA NoPE array, its own page being too small.
        "m.layers.1.attn.compressor.state_cache": csa_nope,
    }
    groups = [
        SimpleNamespace(
            layer_names=[
                "m.layers.0.attn",
                "m.layers.0.attn.indexer.k_cache",
                "m.layers.1.attn",
            ]
        ),
        SimpleNamespace(
            layer_names=[
                "m.layers.0.attn.compressor.state_cache",
                "m.layers.0.attn.indexer.compressor.state_cache",
            ]
        ),
        SimpleNamespace(layer_names=["m.layers.1.attn.compressor.state_cache"]),
    ]
    DsV4KVCacheAllocator._validate_ds_v4_overlay(
        SimpleNamespace(kv_cache_groups=groups), kv_caches
    )

    # The CSA layer is matched on its NoPE array, not its RoPE companion, so a
    # same-group layer landing on that NoPE array is still caught.
    clash = [
        SimpleNamespace(layer_names=["m.layers.0.attn", "m.layers.0.attn.swa_cache"])
    ]
    with pytest.raises(ValueError, match="same array"):
        DsV4KVCacheAllocator._validate_ds_v4_overlay(
            SimpleNamespace(kv_cache_groups=clash),
            {**kv_caches, "m.layers.0.attn.swa_cache": csa_nope},
        )


def test_dsv4_csa_allocates_int32_nope_and_rope_arrays():
    """A CSA layer gets int32 NoPE and RoPE arrays (see `csa_cache_layout`).

    NoPE keeps one 128-word row per token, RoPE packs four tokens' 32 words
    per row, so the sparse gather can fetch a token's own 128 RoPE bytes. The
    bytes are the uint8 pair's; overflow overlay hosts copy the NoPE host.
    """
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    def mla(compress_ratio, head_size=640):
        return MLAAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=head_size,
            dtype=torch.uint8,
            tokens_per_state=compress_ratio,
            alignment=None,
        )

    def swa():
        return SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=640,
            dtype=torch.uint8,
            sliding_window=128,
            alignment=None,
        )

    specs = {
        "m.layers.0.attn": mla(4),
        "m.layers.0.attn.indexer.k_cache": mla(4, head_size=132),
        "m.layers.1.attn": mla(128),
        "m.layers.0.attn.compressor.state_cache": swa(),
        "m.layers.1.attn.compressor.state_cache": swa(),
        "m.layers.0.attn.swa_cache": swa(),
        "m.layers.1.attn.swa_cache": swa(),
    }
    groups = [
        SimpleNamespace(
            layer_names=[
                "m.layers.0.attn",
                "m.layers.0.attn.indexer.k_cache",
                "m.layers.1.attn",
            ]
        ),
        SimpleNamespace(layer_names=["m.layers.0.attn.compressor.state_cache"]),
        SimpleNamespace(layer_names=["m.layers.1.attn.compressor.state_cache"]),
        SimpleNamespace(
            layer_names=["m.layers.0.attn.swa_cache", "m.layers.1.attn.swa_cache"]
        ),
    ]
    for group in groups:
        group.kv_cache_spec = specs[group.layer_names[0]]
    runner = MagicMock()
    runner.shared_kv_cache_layers = {}
    runner.device = "cpu"
    runner.max_num_reqs = 256
    runner.max_num_tokens = 1024
    runner.most_model_len = None
    runner.input_batch.block_table = [
        SimpleNamespace(max_num_blocks_per_req=pages)
        for pages in (1024, 65536, 32768, 8192)
    ]
    kv_caches: dict = {}
    num_blocks = 3

    DsV4KVCacheAllocator(runner)._initialize_ds_v4_kv_cache(
        SimpleNamespace(kv_cache_groups=groups),
        specs.__getitem__,
        kv_caches,
        num_blocks,
    )

    # Only the compressed-KV group (1,024 pages) bounds the requests per
    # forward; the compressor-state and SWA groups do not.
    assert runner.num_reqs_max_model_len == 128
    runner._attention_capacity.clear.assert_called_once()

    # T = 1024 / 4 = 256 compressed tokens per page.
    nope, rope = kv_caches["m.layers.0.attn"]
    assert nope.dtype == rope.dtype == torch.int32
    assert tuple(nope.shape) == (num_blocks, 256, 128)
    assert tuple(rope.shape) == (num_blocks, 64, 128)
    assert nope.numel() * nope.element_size() == num_blocks * 256 * 512
    assert rope.numel() * rope.element_size() == num_blocks * 256 * 128
    # The indexer (SEQ_ALONG_LANE layout): 32 fp8 groups + 1 scale group
    # over 256 token lanes (132 B/token).
    assert tuple(kv_caches["m.layers.0.attn.indexer.k_cache"].shape) == (
        num_blocks,
        33,
        4,
        256,
    )
    # The CSA state rides its own layer's entry; the HCA state overlays the
    # CSA NoPE array.
    assert (
        kv_caches["m.layers.0.attn.compressor.state_cache"]
        is (kv_caches["m.layers.0.attn"])
    )
    assert kv_caches["m.layers.1.attn.compressor.state_cache"] is nope
    # Two SWA layers of one group: the first overlays the CSA NoPE array, the
    # second gets a standalone host of the same shape and dtype.
    assert kv_caches["m.layers.0.attn.swa_cache"] is nope
    overflow = kv_caches["m.layers.1.attn.swa_cache"]
    assert overflow is not nope
    assert overflow.dtype == torch.int32
    assert tuple(overflow.shape) == tuple(nope.shape)


@pytest.mark.parametrize(
    "block_size, expected",
    [
        # T = 1024 / 4 = 256 compressed tokens per page: 32 fp8 groups + 1
        # scale group over 256 token lanes.
        (1024, (3, 33, 4, 256)),
        # T = 64: the state could no longer address the page as 256-byte rows.
        (256, None),
    ],
)
def test_dsv4_indexer_seq_along_lane_cache(block_size, expected):
    """The SEQ_ALONG_LANE indexer spec and allocation agree on 33,792 B/page.

    Its compressor state still fits inside and rides the same array, and the
    smaller spec page size increases `num_blocks` for a fixed HBM budget.
    """
    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4 import (
        deepseek_v4_compressor,
        deepseek_v4_indexer,
    )

    idx_cls = deepseek_v4_indexer.VllmDeepseekV4IndexerCache
    idx_cache = idx_cls.__new__(idx_cls)
    idx_cache.cache_config = SimpleNamespace(block_size=block_size)
    idx_cache.compress_ratio = 4
    idx_spec = idx_cache.get_kv_cache_spec(SimpleNamespace())

    csa_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        tokens_per_state=4,
        alignment=None,
    )
    state_cls = deepseek_v4_compressor.VllmCompressorStateCache
    state_cache = state_cls.__new__(state_cls)
    state_cache.prefix = "m.layers.0.attn.indexer.compressor.state_cache"
    state_cache.compress_ratio = 4
    state_cache.head_dim = 128
    state_cache.state_dim = 512
    state_cache.sliding_window = 8
    state_cache.block_size = 16
    state_spec = state_cache.get_kv_cache_spec(
        SimpleNamespace(cache_config=SimpleNamespace(block_size=1024))
    )
    specs = {
        "m.layers.0.attn": csa_spec,
        "m.layers.0.attn.indexer.k_cache": idx_spec,
        "m.layers.0.attn.indexer.compressor.state_cache": state_spec,
    }
    groups = [
        SimpleNamespace(
            layer_names=["m.layers.0.attn", "m.layers.0.attn.indexer.k_cache"]
        ),
        SimpleNamespace(layer_names=["m.layers.0.attn.indexer.compressor.state_cache"]),
    ]
    for group in groups:
        group.kv_cache_spec = specs[group.layer_names[0]]
    runner = MagicMock()
    runner.shared_kv_cache_layers = {}
    runner.device = "cpu"
    runner.max_num_reqs = 256
    runner.max_num_tokens = 1024
    runner.most_model_len = None
    runner.input_batch.block_table = [
        SimpleNamespace(max_num_blocks_per_req=pages) for pages in (1024, 1024)
    ]
    kv_caches: dict = {}
    num_blocks = 3

    def allocate():
        DsV4KVCacheAllocator(runner)._initialize_ds_v4_kv_cache(
            SimpleNamespace(kv_cache_groups=groups),
            specs.__getitem__,
            kv_caches,
            num_blocks,
        )

    if expected is None:
        with pytest.raises(ValueError, match="256 compressed tokens per page"):
            allocate()
        return
    allocate()
    indexer = kv_caches["m.layers.0.attn.indexer.k_cache"]
    assert indexer.dtype == torch.uint8
    assert tuple(indexer.shape) == expected
    assert kv_caches["m.layers.0.attn.indexer.compressor.state_cache"] is indexer
    # Spec and allocated tensor agree on 33,792 B/page (down from 65,536 B in
    # the 256B-record HAS layout), and the 16-state compressor state (32,768 B)
    # fits inside that page budget, yielding more blocks for a fixed HBM budget.
    page_bytes = indexer.numel() * indexer.element_size() // num_blocks
    assert idx_spec.page_size_bytes == page_bytes == 33792
    assert state_spec.page_size_bytes == 32768 <= idx_spec.page_size_bytes
    old_has_idx_bytes = 256 * 256
    hbm_budget = 100 * (csa_spec.page_size_bytes + old_has_idx_bytes)
    assert hbm_budget // (csa_spec.page_size_bytes + idx_spec.page_size_bytes) > 100


def test_dsv4_request_caps_match_runner_refresh():
    """DSv4's caps equal the runner's own refresh over its counted groups.

    `_refresh_ds_v4_request_caps` repeats `_refresh_smem_request_caps` with
    the SWA and compressor-state groups left out, so the two must agree when
    the runner's refresh is given only the compressed-KV group.
    """
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    mla = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=640,
        dtype=torch.uint8,
        tokens_per_state=4,
        alignment=None,
    )

    def swa(block_size):
        return SlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=640,
            dtype=torch.uint8,
            sliding_window=128,
            alignment=None,
        )

    groups = [
        SimpleNamespace(layer_names=["m.layers.0.attn"], kv_cache_spec=mla),
        SimpleNamespace(
            layer_names=["m.layers.0.attn.compressor.state_cache"],
            kv_cache_spec=swa(16),
        ),
        SimpleNamespace(
            layer_names=["m.layers.0.attn.swa_cache"], kv_cache_spec=swa(128)
        ),
    ]
    tables = [
        SimpleNamespace(max_num_blocks_per_req=pages, blocks_per_kv_block=1)
        for pages in (1024, 65536, 8192)
    ]

    def make_runner(kv_cache_groups, block_tables):
        runner = SimpleNamespace(
            max_model_len=1048576,
            most_model_len=65536,
            max_num_reqs=64,
            max_num_local_reqs=64,
            max_num_tokens=1024,
            block_size=1024,
            max_num_blocks_per_req=1024,
            shared_kv_cache_layers={},
            input_batch=SimpleNamespace(block_table=block_tables),
            kv_cache_config=SimpleNamespace(kv_cache_groups=kv_cache_groups),
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(decode_context_parallel_size=1),
                compilation_config=SimpleNamespace(static_forward_context={}),
            ),
            _attention_capacity={"stale": object()},
            _decode_device_cache_key=("stale",),
        )
        return runner

    dsv4_runner = make_runner(groups, tables)
    DsV4KVCacheAllocator(dsv4_runner)._refresh_ds_v4_request_caps(
        dsv4_runner.kv_cache_config,
        [["m.layers.0.attn.swa_cache"]],
        ["m.layers.0.attn.compressor.state_cache"],
    )
    reference = make_runner(groups[:1], tables[:1])
    TPUModelRunner._refresh_smem_request_caps(reference)

    for name in (
        "num_reqs_max_model_len",
        "num_reqs_most_model_len",
        "num_blocks_per_most_len_req",
        "_attention_capacity",
        "_decode_device_cache_key",
    ):
        assert getattr(dsv4_runner, name) == getattr(reference, name), name
    assert dsv4_runner.num_reqs_max_model_len == 64


class TestUpdateAttentionPageSizePadded:
    """_update_attention_page_size_padded must size pages with the caller's
    block_size instead of self.block_size, which is initialized at __init__
    time. This is because for hybrid models the update is skipped during that
    time. It only gets updated after the model is loaded, so using
    self.block_size will cause the unify_kv_cache_spec_page_size
    `page_size_padded >= real_page_size_bytes` assertion.
    """

    @pytest.fixture(autouse=True)
    def mock_non_ssm_backend(self):
        with patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        ):
            yield

    @staticmethod
    def _attn(num_kv_heads, head_size):
        layer = MagicMock(spec=Attention)
        layer.num_kv_heads = num_kv_heads
        layer.head_size = head_size
        return layer

    @staticmethod
    def _stub(stale_block_size=16):
        return SimpleNamespace(
            block_size=stale_block_size,
            kv_cache_dtype=torch.bfloat16,
            cache_config=SimpleNamespace(mamba_page_size_padded=None),
            _hybrid_uniform_page_size_bytes=None,
            vllm_config=MagicMock(),
        )

    def test_uses_caller_block_size_not_stale_snapshot(self):
        # gemma-4 E4B geometry: sliding head_dim 256 vs global head_dim 512.
        layers = {
            "sliding": self._attn(num_kv_heads=2, head_size=256),
            "full": self._attn(num_kv_heads=2, head_size=512),
        }
        stub = self._stub(stale_block_size=16)

        KVCacheManager(stub)._update_attention_page_size_padded(layers, 256)

        expected = PallasAttentionBackend.get_kv_cache_page_size_bytes(
            256, 2, 512, torch.bfloat16
        )
        stale = PallasAttentionBackend.get_kv_cache_page_size_bytes(
            16, 2, 512, torch.bfloat16
        )
        assert stub._hybrid_uniform_page_size_bytes == expected
        assert stub._hybrid_uniform_page_size_bytes != stale
        assert stub.cache_config.mamba_page_size_padded == expected

    def test_uniform_layers_leave_pinning_unset(self):
        layers = {
            "a": self._attn(num_kv_heads=2, head_size=256),
            "b": self._attn(num_kv_heads=2, head_size=256),
        }
        stub = self._stub()

        KVCacheManager(stub)._update_attention_page_size_padded(layers, 256)

        assert stub._hybrid_uniform_page_size_bytes is None
        assert (
            stub.cache_config.mamba_page_size_padded
            == PallasAttentionBackend.get_kv_cache_page_size_bytes(
                256, 2, 256, torch.bfloat16
            )
        )


class _DsV4SWABackend(PallasMLAttentionBackend):
    """Stands in for `VllmDeepseekSparseSWABackend`."""


class _DsV4AttentionBackend(PallasAttentionBackend):
    """Stands in for `DeepseekV4TPUAttentionBackend`, a
    `PallasAttentionBackend` subclass."""


class TestDenseAttentionBackend:
    """Plain `Attention` caches take the backend of the plain layers, also
    behind an MLA-family first backend (model-owned caches, a drafter)."""

    _attn = staticmethod(TestUpdateAttentionPageSizePadded._attn)

    @staticmethod
    def _layer(spec, backend):
        layer = MagicMock(spec=spec)
        layer.get_attn_backend.return_value = backend
        return layer

    @staticmethod
    def _config(layers):
        return SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=layers)
        )

    def _stub(self, layers):
        stub = TestUpdateAttentionPageSizePadded._stub(stale_block_size=128)
        stub._mamba_num_blocks = None
        stub.vllm_config.cache_config = stub.cache_config
        stub.vllm_config.compilation_config.static_forward_context = layers
        return stub

    def test_helper_skips_dsv4_cache_backends(self):
        """DSv4 registers its SWA cache before its attention layer; neither is
        a plain `Attention`, so a plain drafter keeps its own backend."""
        from vllm.models.deepseek_v4.attention import DeepseekV4Attention
        from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

        layers = {
            "layers.0.swa_cache": self._layer(DeepseekV4SWACache, _DsV4SWABackend),
            "layers.0.attn": self._layer(DeepseekV4Attention, _DsV4AttentionBackend),
            "draft.attn": self._layer(Attention, PallasBatchedRPAAttentionBackend),
        }
        assert (
            TpuPlatform._find_dense_attention_backend(self._config(layers))
            is PallasBatchedRPAAttentionBackend
        )

    def test_helper_keeps_first_backend_without_plain_attention(self):
        layers = {"mla": self._layer(MLAAttention, PallasMLAttentionBackend)}
        with patch.object(
            TpuPlatform,
            "_find_non_ssm_backends",
            return_value=[PallasMLAttentionBackend],
        ):
            assert (
                TpuPlatform._find_dense_attention_backend(self._config(layers))
                is PallasMLAttentionBackend
            )

    def test_mamba_padding_sizes_plain_first_layer_with_dense_backend(self):
        """A plain first layer behind an MLA-first backend list takes the
        dense page, not the MLA formula."""
        drafter = self._attn(num_kv_heads=8, head_size=128)
        drafter.get_attn_backend.return_value = PallasAttentionBackend
        owned = self._layer(AttentionLayerBase, PallasMLAttentionBackend)
        layers = {"draft.attn": drafter, **{f"m{i}": DummyMamba() for i in range(3)}}
        stub = self._stub({"target.cache": owned, "draft.attn": drafter})
        manager = KVCacheManager(stub)

        with (
            patch.object(
                TpuPlatform,
                "_find_non_ssm_backend",
                return_value=PallasMLAttentionBackend,
            ),
            patch.object(manager, "_maybe_select_compact_mamba_layout") as compact,
            patch.object(manager, "_maybe_set_num_blocks_override"),
        ):
            manager._update_mamba_page_size_padded(layers, 128)

        dense_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
            128, 8, 128, torch.bfloat16
        )
        assert dense_page != PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            128, 8, 128, torch.bfloat16
        )
        assert compact.call_args.args[0] == dense_page
        # 1 attention + 3 mamba layers: 1 attention group, 3 mamba groups of
        # (4 * 128 * 2) + (8 * 64 * 32 * 4) = 66560 bytes.
        assert stub._hybrid_uniform_page_size_bytes == dense_page + 3 * 66560

    def test_mamba_padding_sizes_first_mla_layer_with_mla_backend(self):
        """An indexer cache registers before its MLA sibling; the MLA page
        still takes `PallasMLAttentionBackend`."""
        mla = MagicMock(spec=MLAAttention)
        mla.head_size = 576
        mla.use_sparse = False
        layers = {"mla": mla, **{f"m{i}": DummyMamba() for i in range(3)}}
        stub = self._stub({})
        manager = KVCacheManager(stub)

        with (
            patch.object(
                TpuPlatform,
                "_find_non_ssm_backend",
                return_value=VllmTPUDeepseekV32IndexerBackend,
            ),
            patch.object(manager, "_maybe_select_compact_mamba_layout") as compact,
            patch.object(manager, "_maybe_set_num_blocks_override"),
        ):
            manager._update_mamba_page_size_padded(layers, 128)

        assert compact.call_args.args[
            0
        ] == PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
            128, 1, 576, torch.bfloat16
        )

    def test_mamba_padding_rejects_mla_with_plain_attention(self):
        mla = MagicMock(spec=MLAAttention)
        mla.head_size = 576
        mla.use_sparse = False
        drafter = self._attn(num_kv_heads=8, head_size=128)
        drafter.get_attn_backend.return_value = PallasAttentionBackend
        layers = {
            "target.mla": mla,
            "draft.attn": drafter,
            **{f"m{i}": DummyMamba() for i in range(3)},
        }
        manager = KVCacheManager(self._stub(layers))

        with pytest.raises(NotImplementedError, match="MLA and plain"):
            manager._update_mamba_page_size_padded(layers, 128)

    def test_mamba_padding_rejects_different_attention_pages(self):
        layers = {
            "a": self._attn(num_kv_heads=2, head_size=256),
            "b": self._attn(num_kv_heads=2, head_size=512),
            **{f"m{i}": DummyMamba() for i in range(3)},
        }
        for name in ("a", "b"):
            layers[name].get_attn_backend.return_value = PallasAttentionBackend
        manager = KVCacheManager(self._stub(layers))

        with pytest.raises(NotImplementedError, match="one attention page size"):
            manager._update_mamba_page_size_padded(layers, 128)


def test_get_kv_cache_spec_propagates_is_draft_layer_cpu(monkeypatch):
    monkeypatch.setattr(
        TpuPlatform, "_find_non_ssm_backend", lambda *_: PallasAttentionBackend
    )
    monkeypatch.setattr(
        PallasAttentionBackend,
        "get_kv_cache_page_size_bytes",
        lambda *_: 4096,
    )

    target = _attention_layer_mock()
    target.attn_type = AttentionType.DECODER
    target.num_kv_heads = 2
    target.head_size = 128
    target.kv_sharing_target_layer_name = None
    target.sliding_window = None
    target.is_draft_layer = False
    target.impl = SimpleNamespace(kv_cache_quantized_dtype=None)

    draft = _attention_layer_mock()
    draft.attn_type = AttentionType.DECODER
    draft.num_kv_heads = 2
    draft.head_size = 128
    draft.kv_sharing_target_layer_name = None
    draft.sliding_window = None
    draft.is_draft_layer = True
    draft.impl = SimpleNamespace(kv_cache_quantized_dtype=None)

    layers = {"target.0": target, "draft.0": draft}
    monkeypatch.setattr(
        "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
        lambda *_: layers,
    )

    cache_config = SimpleNamespace(
        block_size=16,
        cache_dtype="auto",
        enable_prefix_caching=False,
        mamba_page_size_padded=None,
    )
    stub = SimpleNamespace(
        block_size=16,
        kv_cache_dtype=torch.bfloat16,
        cache_config=cache_config,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        model_config=SimpleNamespace(
            use_mla=False,
            is_hybrid=False,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        vllm_config=SimpleNamespace(
            cache_config=cache_config,
            compilation_config=SimpleNamespace(static_forward_context=layers),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        shared_kv_cache_layers={},
        runner_only_attn_layers=set(),
        _hybrid_uniform_page_size_bytes=None,
        _subpage_kernel_block_size=None,
        _unified_kv_layout=False,
        _uniform_mamba_layout=False,
        _mamba_num_blocks=None,
        _is_async_drafter=False,
        drafter=None,
    )

    kv_cache_specs = KVCacheManager(stub).get_kv_cache_spec()
    assert kv_cache_specs["target.0"].is_draft is False
    assert kv_cache_specs["draft.0"].is_draft is True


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


@patch(_GET_LAYERS)
def test_get_kv_cache_spec_takes_owned_cache_spec(mock_get_layers, owned_runner):
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    mock_get_layers.return_value = {"layer.0.index_cache": _owned_cache(spec)}

    out = owned_runner.get_kv_cache_spec()["layer.0.index_cache"]

    assert isinstance(out, MLAAttentionSpec)
    assert (out.block_size, out.head_size) == (16, 128)
    assert out.dtype == torch.bfloat16


@patch(_GET_LAYERS)
def test_owned_cache_shape_keeps_its_exact_spec(mock_get_layers, owned_runner):
    # float32 on a bf16 runner: normalization would retype it.
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float32
    )
    mock_get_layers.return_value = {
        "layer.0.index_cache": _owned_cache(spec, (1, 16, 128))
    }

    out = owned_runner.get_kv_cache_spec()["layer.0.index_cache"]

    # Exempt from normalization: the spec comes back exactly as declared.
    assert out == spec


@pytest.mark.parametrize(
    ("spec_cls", "shape", "match"),
    [
        (MLAAttentionSpec, (1, 32, 128), "bytes"),
        (FullAttentionSpec, (1, 16, 128), "MLAAttentionSpec"),
        (MLAAttentionSpec, (16 * 128,), "block axis first"),
        (MLAAttentionSpec, (2, 8, 128), "block axis first"),
    ],
)
@patch(_GET_LAYERS)
def test_owned_cache_shape_is_validated(
    mock_get_layers, owned_runner, spec_cls, shape, match
):
    spec = spec_cls(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    owned = _owned_cache(spec)
    # Return the shape as is, to test a wrong leading dimension.
    owned.kv_cache_shape = lambda num_blocks: shape
    mock_get_layers.return_value = {"layer.0.index_cache": owned}

    with pytest.raises(ValueError, match=match):
        owned_runner.get_kv_cache_spec()


@patch(_GET_LAYERS)
def test_owned_integer_mla_spec_needs_a_shape(mock_get_layers, owned_runner):
    """An owned uint8 MLA spec without kv_cache_shape() is rejected: the
    normalizer would budget it with the DSA indexer backend while the
    allocator uses the MLA backend."""
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    mock_get_layers.return_value = {"layer.0.index_cache": _owned_cache(spec)}

    with pytest.raises(ValueError, match="needs kv_cache_shape"):
        owned_runner.get_kv_cache_spec()


@patch(_GET_LAYERS)
def test_owned_cache_rejects_mamba_layers(mock_get_layers, owned_runner):
    """Mamba page padding and the attention budget check count only vLLM
    attention pages, so an owned cache next to Mamba layers is rejected."""
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    mamba = MagicMock(spec=DummyMamba)
    mock_get_layers.return_value = {
        "layer.0.index_cache": _owned_cache(spec, (1, 16, 128)),
        "layer.1.mamba": mamba,
    }

    with pytest.raises(NotImplementedError, match="Mamba layers"):
        owned_runner.get_kv_cache_spec()


@patch(_GET_LAYERS)
def test_owned_groups_are_checked_on_normalized_specs(mock_get_layers, owned_runner):
    """A layer without a shape whose spec becomes equal to an owned spec only
    after normalization (float32 retyped to the bf16 runner dtype) would
    share the owned layer's group with another shape."""
    declared = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float32
    )
    # The owned spec declares the values normalization gives `declared`.
    owned = dataclasses.replace(
        declared,
        dtype=torch.bfloat16,
        page_size_padded=16 * 128 * 2,
        num_head_slots=1,
        state_content_bytes=128 * 2,
    )
    mock_get_layers.return_value = {
        "layer.0.index_cache": _owned_cache(owned, (1, 16, 128)),
        "layer.1.index_cache": _owned_cache(declared),
    }

    with pytest.raises(ValueError, match="same shape"):
        owned_runner.get_kv_cache_spec()


@patch("vllm_torchtpu.utils.tpu_bind_kv_cache")
@patch(
    "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
    return_value=False,
)
@patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
def test_initialize_kv_cache_allocates_owned_shape(
    mock_input_batch, mock_has_kv_transfer, mock_bind_kv_cache, owned_runner
):
    """The owned layer's cache tensor has kv_cache_shape(num_blocks), not
    the MLA backend's shape for its spec."""
    runner = owned_runner
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    page = spec.page_size_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page * 100,
                layers=["layer.0.index_cache"],
                layer_stride=page * 100,
                block_stride=page,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["layer.0.index_cache"], kv_cache_spec=spec)
        ],
    )
    runner.vllm_config.compilation_config.static_forward_context = {
        "layer.0.index_cache": _owned_cache(spec, (1, 16, 64))
    }
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.kv_caches = []
    mock_bt = MagicMock()
    mock_bt.max_num_blocks_per_req = 1
    mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
    mock_input_batch.return_value.block_table = [mock_bt]
    runner.input_batch = mock_input_batch.return_value

    runner.initialize_kv_cache(kv_cache_config)

    cache = mock_bind_kv_cache.call_args[0][0]["layer.0.index_cache"]
    assert tuple(cache.shape) == (100, 16, 64)
    assert cache.dtype == torch.uint8


@patch("vllm_torchtpu.utils.tpu_bind_kv_cache")
@patch(
    "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
    return_value=False,
)
@patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
@pytest.mark.parametrize("engine_block_size", [1024, 128])
def test_initialize_kv_cache_allocates_split_sparse_mla_pages(
    mock_input_batch,
    mock_has_kv_transfer,
    mock_bind_kv_cache,
    monkeypatch,
    engine_block_size,
):
    """Sparse MLA layers whose caches 8 ranks split by token, one over the
    whole context and one in a 512-token window group, share one KV cache
    tensor: each gets (nope, rope) arrays of 128-token pages, within the
    region's budget. Also when the engine core has lowered
    `cache_config.block_size` to the window group's 128-token block before
    the allocation."""
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    with patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasMLAttentionBackend
    ):
        runner = _build_mock_cpu_runner(
            block_size=1024, kv_cache_dtype=torch.float8_e4m3fn
        )
    page, blocks = 128 * 640, 6
    dsa = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        page_size_padded=page,
        num_head_slots=1,
        state_content_bytes=page // 1024,
    )
    window = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        page_size_padded=page,
        num_head_slots=1,
        state_content_bytes=page // 128,
        sliding_window=512,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page * blocks,
                layers=["layer.0.attn", "layer.1.attn"],
                layer_stride=page * blocks,
                block_stride=page,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["layer.0.attn"], kv_cache_spec=dsa),
            KVCacheGroupSpec(layer_names=["layer.1.attn"], kv_cache_spec=window),
        ],
    )
    runner.vllm_config.compilation_config.static_forward_context = {
        "layer.0.attn": _declared_sparse_mla(kv_token_shards=8),
        "layer.1.attn": _declared_sparse_mla(kv_token_shards=8, kv_sliding_window=512),
    }
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.kv_caches = []
    mock_bt = MagicMock()
    mock_bt.max_num_blocks_per_req = 1
    mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
    mock_input_batch.return_value.block_table = [mock_bt, mock_bt]
    runner.input_batch = mock_input_batch.return_value
    runner.vllm_config.cache_config.block_size = engine_block_size

    runner.initialize_kv_cache(kv_cache_config)

    caches = mock_bind_kv_cache.call_args[0][0]
    want = [(blocks, 128, 4, 128), (blocks, 32, 4, 128)]
    for name in ("layer.0.attn", "layer.1.attn"):
        nope, rope = caches[name]
        assert [tuple(nope.shape), tuple(rope.shape)] == want, name


@patch("vllm_torchtpu.utils.tpu_bind_kv_cache")
@patch(
    "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
    return_value=False,
)
@patch("vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch.InputBatch")
@patch(
    "vllm_torchtpu.runner.kv_cache_manager.can_share_attention_cache",
    return_value=True,
)
def test_initialize_kv_cache_keeps_a_window_layer_out_of_a_shared_region(
    mock_can_share,
    mock_input_batch,
    mock_has_kv_transfer,
    mock_bind_kv_cache,
    monkeypatch,
):
    """A sparse MLA window layer and a plain-attention drafter layer share one
    region (two descriptors at offset 0). The window layer keeps its own
    (nope, rope) arrays, so the region isn't also packed as one shared
    attention cache: the two layers' arrays fit the region's budget, even
    with a backend that could pack the region."""
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    with patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasMLAttentionBackend
    ):
        runner = _build_mock_cpu_runner(
            block_size=1024, kv_cache_dtype=torch.float8_e4m3fn
        )
    page, blocks = 128 * 640, 6
    draft_page = math.prod(
        PallasAttentionBackend.get_kv_cache_shape(1, 128, 1, 128, torch.float8_e4m3fn)
    )
    region = page + draft_page  # each region holds both layers' pages
    window = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        page_size_padded=region,
        num_head_slots=1,
        state_content_bytes=page // 128,
        sliding_window=512,
    )
    draft = FullAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        page_size_padded=region,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=region * blocks,
                layers=[name],
                layer_stride=region * blocks,
                block_stride=region,
            )
            for name in ("layer.1.attn", "draft.attn")
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["layer.1.attn"], kv_cache_spec=window),
            KVCacheGroupSpec(layer_names=["draft.attn"], kv_cache_spec=draft),
        ],
    )
    runner.vllm_config.compilation_config.static_forward_context = {
        "layer.1.attn": _declared_sparse_mla(kv_token_shards=8, kv_sliding_window=512),
    }
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.kv_caches = []
    mock_bt = MagicMock()
    mock_bt.max_num_blocks_per_req = 1
    mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 1), dtype=torch.int32)
    mock_input_batch.return_value.block_table = [mock_bt, mock_bt]
    runner.input_batch = mock_input_batch.return_value

    # The drafter's plain-attention arrays come from the dense backend.
    with patch.object(
        TpuPlatform,
        "_find_dense_attention_backend",
        return_value=PallasAttentionBackend,
    ):
        runner.initialize_kv_cache(kv_cache_config)

    caches = mock_bind_kv_cache.call_args[0][0]
    nope, rope = caches["layer.1.attn"]
    assert [tuple(nope.shape), tuple(rope.shape)] == [
        (blocks, 128, 4, 128),
        (blocks, 32, 4, 128),
    ]
    arrays = [nope, rope, caches["draft.attn"]]
    assert sum(a.nbytes for a in arrays) <= region * blocks


def _pad_owned_regions(groups, owned_block_shapes, sparse_mla_layers=None):
    """`_pad_native_attention_regions` on `groups` ((layer names, spec) pairs)
    with the pool unshareable, so every group's native geometry is budgeted."""
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

    manager = object.__new__(KVCacheManager)
    manager.runner = SimpleNamespace(vllm_config=None)
    # A uniform-type group holds each layer's own spec.
    specs = {
        name: (
            spec.kv_cache_specs[name]
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else spec
        )
        for names, spec in groups
        for name in names
    }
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
            specs, PallasAttentionBackend, owned_block_shapes, sparse_mla_layers
        )


def test_sparse_mla_groups_budget_their_published_page():
    """Sparse MLA layers whose caches the ranks split by token (1,024-token
    DSA blocks, 128-token window blocks, one 81,920-byte page each) share one
    page per block, not a native page per group block size (the backend's
    1,024-token MLA page alone is 9x larger)."""
    page = 128 * 640
    # Published as the manager does: one head slot, the page's bytes over
    # the block's tokens a cell.
    dsa = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        page_size_padded=page,
        num_head_slots=1,
        state_content_bytes=page // 1024,
    )
    window = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        page_size_padded=page,
        num_head_slots=1,
        state_content_bytes=page // 128,
        sliding_window=512,
    )
    groups = [(["layer.0.attn", "layer.1.attn"], dsa), (["layer.2.attn"], window)]
    names = {"layer.0.attn", "layer.1.attn", "layer.2.attn"}

    out = _pad_owned_regions(groups, {}, names)
    assert {spec.page_size_padded for spec in out.values()} == {page}
    # Without the layers named, each group's block size is budgeted through
    # the MLA backend's shape: the test discriminates.
    unnamed = _pad_owned_regions(groups, {})
    assert min(spec.page_size_padded for spec in unnamed.values()) > 8 * page

    # A third group outside the sparse layers (a dense bf16 MLA layer) adds
    # its native page to the shared one: every region holds both.
    dense = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    native = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        16, 1, 576, torch.bfloat16
    )
    out = _pad_owned_regions(groups + [(["layer.3.attn"], dense)], {}, names)
    assert {spec.page_size_padded for spec in out.values()} == {page + native}


def test_sparse_mla_layer_beside_a_drafter_in_one_group_budgets_its_page():
    """A sparse MLA layer whose caches the ranks split by token can share a
    group with a plain-attention drafter layer of the same 1,024-token block.
    The region then budgets the sparse layer's published page plus the
    drafter's native page, not the MLA backend's 1,024-token page. No other
    group holds a sparse layer, so only the mixed group budgets that page."""
    page = 128 * 640
    dsa = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        page_size_padded=page,
        num_head_slots=1,
        state_content_bytes=page // 1024,
    )
    draft = FullAttentionSpec(
        block_size=1024, num_kv_heads=1, head_size=128, dtype=torch.uint8
    )
    mixed = UniformTypeKVCacheSpecs(
        block_size=1024,
        kv_cache_specs={"layer.0.attn": dsa, "draft.attn": draft},
    )
    dense = MLAAttentionSpec(
        block_size=1024, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    groups = [(["layer.0.attn", "draft.attn"], mixed), (["layer.1.attn"], dense)]
    draft_page = math.prod(
        PallasAttentionBackend.get_kv_cache_shape(1, 1024, 1, 128, torch.uint8)
    )
    dense_page = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        1024, 1, 576, torch.bfloat16
    )

    out = _pad_owned_regions(groups, {}, {"layer.0.attn"})
    assert {spec.page_size_padded for spec in out.values()} == {
        page + draft_page + dense_page
    }


def test_an_all_sparse_uniform_group_budgets_each_layer_page():
    """vLLM wraps a group of sparse MLA layers in `UniformTypeKVCacheSpecs`
    when their specs differ; its region budgets each published page once,
    not the sum over the group's layers."""
    page = 128 * 640
    dsa = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        page_size_padded=page,
        num_head_slots=1,
        state_content_bytes=page // 1024,
    )
    sparse = UniformTypeKVCacheSpecs(
        block_size=1024,
        kv_cache_specs={"layer.0.attn": dsa, "layer.1.attn": dsa},
    )
    dense = MLAAttentionSpec(
        block_size=1024, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    groups = [(["layer.0.attn", "layer.1.attn"], sparse), (["layer.2.attn"], dense)]
    dense_page = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        1024, 1, 576, torch.bfloat16
    )

    out = _pad_owned_regions(groups, {}, {"layer.0.attn", "layer.1.attn"})
    assert {spec.page_size_padded for spec in out.values()} == {page + dense_page}


def test_owned_cache_shape_is_budgeted_as_allocated():
    """A model-owned cache's region is budgeted from its own shape, not from
    the MLA backend's shape for its spec (which pads a 64-wide uint8 row to
    128 lanes, twice the bytes the owned cache allocates)."""
    owned = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    mla = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    owned_shape = (1, 16, 64)  # one block = the spec's page, 1024 bytes
    groups = [(["layer.0.index_cache"], owned), (["layer.0.attn"], mla)]
    mla_shape = PallasMLAttentionBackend.get_kv_cache_shape(
        1, mla.block_size, mla.num_kv_heads, mla.head_size, mla.dtype
    )
    mla_bytes = math.prod(mla_shape) * mla.dtype.itemsize
    backend_owned_bytes = math.prod(
        PallasMLAttentionBackend.get_kv_cache_shape(1, 16, 1, 64, torch.uint8)
    )
    assert backend_owned_bytes != owned.page_size_bytes  # the test discriminates

    out = _pad_owned_regions(groups, {"layer.0.index_cache": owned_shape})
    assert {spec.page_size_padded for spec in out.values()} == {
        owned.page_size_bytes + mla_bytes
    }
    unowned = _pad_owned_regions(groups, {})
    assert {spec.page_size_padded for spec in unowned.values()} == {
        backend_owned_bytes + mla_bytes
    }


@pytest.mark.parametrize(
    "owned_block_shapes",
    [
        {"layer.0.index_cache": (1, 16, 128)},  # one layer of the group not owned
        {"layer.0.index_cache": (1, 16, 128), "layer.1.index_cache": (1, 8, 256)},
    ],
)
def test_owned_cache_shapes_must_be_uniform_per_group(owned_block_shapes):
    owned = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    mla = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="same shape"):
        _pad_owned_regions(
            [
                (["layer.0.index_cache", "layer.1.index_cache"], owned),
                (["layer.0.attn"], mla),
            ],
            owned_block_shapes,
        )


def test_owned_cache_shape_rejects_the_unified_pool():
    manager = object.__new__(KVCacheManager)
    manager.runner = SimpleNamespace(_unified_kv_layout=True)
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="unified KV block pool"):
        manager._checked_owned_shape("layer.0.index_cache", spec, (1, 16, 128))


def test_pad_native_attention_regions_budgets_every_leaf_in_mixed_group():
    """When one group holds two attention geometries, `_pad_native_attention_regions`
    must budget every leaf's native page rather than only the first leaf."""
    mla = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    draft_fa = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    swa = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    specs = {
        "layer.0.mla": mla,
        "layer.1.draft": draft_fa,
        "layer.2.swa": swa,
    }
    kv_groups = [
        KVCacheGroupSpec(
            layer_names=["layer.0.mla", "layer.1.draft"],
            kv_cache_spec=UniformTypeKVCacheSpecs(
                block_size=16,
                kv_cache_specs={"layer.0.mla": mla, "layer.1.draft": draft_fa},
            ),
        ),
        KVCacheGroupSpec(layer_names=["layer.2.swa"], kv_cache_spec=swa),
    ]
    manager = object.__new__(KVCacheManager)
    manager.runner = SimpleNamespace(vllm_config=None)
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
        out = manager._pad_native_attention_regions(specs, PallasAttentionBackend, {})

    def _page_bytes(spec):
        backend = (
            PallasMLAttentionBackend
            if isinstance(spec, MLAAttentionSpec)
            else PallasAttentionBackend
        )
        shape = backend.get_kv_cache_shape(
            1, spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype
        )
        return math.prod(shape) * spec.dtype.itemsize

    expected = _page_bytes(mla) + _page_bytes(draft_fa) + _page_bytes(swa)
    assert {spec.page_size_padded for spec in out.values()} == {expected}


@pytest.mark.parametrize(
    ("owned", "ok"),
    [
        ({"a": (1, 16, 64), "b": (1, 16, 64)}, True),
        ({"a": (1, 16, 64)}, False),  # b has a's spec but owns nothing
        ({"a": (1, 16, 64), "b": (1, 8, 128)}, False),
    ],
)
def test_owned_shapes_are_uniform_across_equal_specs(owned, ok):
    """Checked when specs are collected, on every path: layers with equal
    specs share a group, so they must own the same shape."""
    spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    other = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    specs = {"a": spec, "b": spec, "attn": other}
    if ok:
        KVCacheManager._check_owned_groups(specs, owned)
    else:
        with pytest.raises(ValueError, match="same shape"):
            KVCacheManager._check_owned_groups(specs, owned)


@patch(_GET_LAYERS)
def test_owned_only_groups_get_their_native_regions_padded(
    mock_get_layers, owned_runner
):
    """A model whose only caches are model-owned counts as an attention model:
    two owned groups of different shapes (from the real `get_kv_cache_groups`)
    are padded to one page that holds both native regions."""
    small = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    large = MLAAttentionSpec(
        block_size=32, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    mock_get_layers.return_value = {
        "layer.0.index_cache": _owned_cache(small, (1, 16, 64)),
        "layer.0.attn_cache": _owned_cache(large, (1, 32, 128)),
    }
    owned_runner.scheduler_config.disable_hybrid_kv_cache_manager = False

    out = owned_runner.get_kv_cache_spec()

    assert {spec.page_size_bytes for spec in out.values()} == {
        small.page_size_bytes + large.page_size_bytes
    }


def _draft_dcp_impl(
    *, sharded: bool, kv_head_replicas: int = 1
) -> PallasAttentionBackendImpl:
    """A drafter layer's impl under DCP 2: KV whole on every rank, or sharded
    over the DCP group through the drafter hook (`enable_sharded_draft_dcp`)."""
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
    if sharded:
        layer = torch.nn.Module()
        layer.register_buffer("_k_scale", torch.ones(()))
        impl.enable_sharded_draft_dcp(
            layer,
            impl=MagicMock(),
            dcp=2,
            dcp_rank=1,
            kv_head_replicas=kv_head_replicas,
        )
    return impl


def _draft_dcp_runner(*, sharded: bool = False, kv_head_replicas: int = 1):
    """CPU runner under DCP 2 with one drafter attention layer `draft.0`."""
    runner = _build_mock_cpu_runner(block_size=16)
    runner.vllm_config.parallel_config.decode_context_parallel_size = 2
    runner.scheduler_config.disable_hybrid_kv_cache_manager = True
    with set_current_vllm_config(runner.vllm_config):
        impl = _draft_dcp_impl(sharded=sharded, kv_head_replicas=kv_head_replicas)
    layer = _attention_layer_mock(num_kv_heads=1, head_size=128)
    layer.impl = impl
    layers = {"draft.0": layer}
    runner.vllm_config.compilation_config.static_forward_context = layers
    return runner, layers


@pytest.mark.parametrize(
    ("sharded", "kv_head_replicas", "kv_heads", "page_tokens", "page_bytes"),
    [
        # Whole on every rank: the spec keeps block_size 16 (so it groups
        # with the DCP-sharded target) and budgets a 16 * 2-token page.
        (False, 1, 1, 32, 16384),
        # Sharded over DCP 2 (one KV head per rank, kv_head_replicas=1):
        # 16-token pages whose rows hold both ranks' KV heads.
        (True, 1, 2, 16, 16384),
        # kv_head_replicas=4: both DCP ranks hold the same KV head, so the
        # row clamps to max(1, 2 // 4) = 1 KV head and the page is half the
        # whole page.
        (True, 4, 1, 16, 8192),
    ],
)
def test_get_kv_cache_spec_and_allocation_draft_kv_under_dcp(
    sharded, kv_head_replicas, kv_heads, page_tokens, page_bytes
):
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    runner, layers = _draft_dcp_runner(
        sharded=sharded, kv_head_replicas=kv_head_replicas
    )
    assert page_bytes == PallasAttentionBackend.get_kv_cache_page_size_bytes(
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


@pytest.mark.parametrize("kv_head_replicas", [1, 4])
@pytest.mark.parametrize("sliding_window", [None, 128])
def test_sharded_draft_dcp_spec_normalized_like_the_exact_spec(
    kv_head_replicas, sliding_window
):
    """The normalized spec of a DCP-sharded drafter layer, as served (MiniMax
    M3 DSpark under DCP 2: sliding-window draft layers next to the target's
    model-owned MLA-spec caches, hybrid manager off), against the exact spec
    built before normalization ran on it: same page bytes, same vLLM grouping
    and allocation, same fields the Raiden offload connector reads. The only
    difference is the packed geometry `customize_spec` publishes for every
    normalized Pallas layer (`num_head_slots=1`, `state_content_bytes`)."""
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    runner, layers = _draft_dcp_runner(sharded=True, kv_head_replicas=kv_head_replicas)
    draft = layers["draft.0"]
    draft.sliding_window = sliding_window
    draft.is_draft_layer = True
    with patch(
        "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
        return_value=layers,
    ):
        new = runner.get_kv_cache_spec()["draft.0"]

    kv_heads = draft.impl.sharded_draft_dcp_kv_heads
    page_bytes = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        16, kv_heads, 128, torch.bfloat16
    )
    exact = FullAttentionSpec(
        block_size=16,
        num_kv_heads=kv_heads,
        head_size=128,
        dtype=runner.kv_cache_dtype,
        page_size_padded=page_bytes,
        sliding_window=sliding_window,
        is_draft=True,
    )
    assert type(new) is FullAttentionSpec
    assert (
        dataclasses.replace(new, num_head_slots=None, state_content_bytes=None) == exact
    )
    assert (new.num_head_slots, new.state_content_bytes) == (1, page_bytes // 16)
    assert new.page_size_bytes == new.real_page_size_bytes == exact.page_size_bytes

    # The fields the Raiden offload connector reads (its geometry key, its
    # draft-KV filter and the page bytes).
    def offload_fields(spec):
        return (
            spec.block_size,
            spec.num_kv_heads,
            spec.head_size,
            spec.dtype,
            spec.page_size_bytes,
            spec.is_draft,
            spec.sliding_window,
        )

    assert offload_fields(new) == offload_fields(exact)

    # vLLM grouping and allocation: the target's model-owned 4-bit MSA caches
    # and their f32 scale pages (MLA specs, as `MiniMaxM3Cache` publishes
    # them) next to two draft layers with the spec under test.
    target = {
        "target.0.kv": MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=128, dtype=torch.uint8
        ),
        "target.0.scale": MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float32
        ),
    }
    budget = 4 * (page_bytes * 2 + sum(s.page_size_bytes for s in target.values()))

    def plan(draft_spec):
        specs = {**target, "draft.0": draft_spec, "draft.1": draft_spec}
        groups = get_kv_cache_groups(runner.vllm_config, specs)
        config = get_kv_cache_config_from_groups(runner.vllm_config, groups, budget)
        return (
            [(sorted(g.layer_names), type(g.kv_cache_spec).__name__) for g in groups],
            config.num_blocks,
            [dataclasses.asdict(t) for t in config.kv_cache_tensors],
        )

    assert plan(new) == plan(exact)


@pytest.mark.parametrize(
    ("sharded", "cause", "match"),
    [
        (False, "hma", "needs --disable-hybrid-kv-cache-manager"),
        (True, "hma", "needs --disable-hybrid-kv-cache-manager"),
        (False, "unified", "no unified KV layout"),
        (True, "unified", "no unified KV layout"),
        (False, "hybrid_uniform_page", "keeps its KV whole under DCP"),
    ],
)
def test_get_kv_cache_spec_rejects_draft_kv_under_dcp_layouts(sharded, cause, match):
    runner, layers = _draft_dcp_runner(sharded=sharded)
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
    # Both paths check and warm the side-buffer copy (the adapter path:
    # tests/runner/test_model_adapters.py).
    side_check = runner._precompile_side_buffer_block_copies
    side_check.assert_called_once()
    assert side_check.call_args.args[0].num_blocks == num_blocks
    assert all(cfg is runner.vllm_config for _, _, cfg in calls)
    runner._update_num_xla_graphs.assert_called_once_with(
        "register_kv_connector_caches"
    )


def test_register_kv_connector_adds_the_model_hooks_side_buffers():
    """The connector registers the KV caches together with the per-block side
    buffers the model's hooks name (`ModelHooks.connector_kv_caches`); the
    default hooks add none."""
    side = torch.zeros(4, 2)

    class Hooks(ModelHooks):
        def connector_kv_caches(self, runner):
            return {"side.state": side}

    caches = {"attn.0": torch.zeros(4, 16)}
    registered = []
    connector = MagicMock(spec=TPURaidenOffloadingConnector)
    connector.register_kv_caches.side_effect = registered.append
    with (
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_kv_transfer_group",
            return_value=connector,
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.connector_side_bytes_per_block",
            side_effect=[0, 8],
        ),
    ):
        for hooks in (ModelHooks(), Hooks()):
            manager = KVCacheManager.__new__(KVCacheManager)
            manager.runner = _side_buffer_runner(hooks)
            assert manager._register_kv_connector(caches) is True

    assert registered[0] is caches
    assert list(registered[1]) == ["attn.0", "side.state"]
    assert registered[1]["attn.0"] is caches["attn.0"]
    assert registered[1]["side.state"] is side
    assert list(caches) == ["attn.0"]


def _side_buffer_runner(hooks, num_blocks=4):
    return SimpleNamespace(
        model_hooks=hooks,
        vllm_config=SimpleNamespace(),
        kv_cache_config=SimpleNamespace(num_blocks=num_blocks),
    )


def _register_side_buffers(connector, caches, side, planned=8):
    class Hooks(ModelHooks):
        def connector_kv_caches(self, runner):
            return side

    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = _side_buffer_runner(Hooks())
    with (
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_kv_transfer_group",
            return_value=connector,
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.connector_side_bytes_per_block",
            return_value=planned,
        ),
    ):
        return manager._register_kv_connector(caches)


def test_side_buffers_need_the_host_kv_offload_connector():
    """Only the host KV offload moves side buffers: a P/D connector would hand
    over blocks without them, so registration raises."""
    connector = SimpleNamespace(register_kv_caches=MagicMock())
    with pytest.raises(NotImplementedError, match=r"side buffers \['side.state'\]"):
        _register_side_buffers(
            connector, {"attn.0": torch.zeros(4, 16)}, {"side.state": torch.zeros(4, 2)}
        )
    connector.register_kv_caches.assert_not_called()


def test_side_buffers_may_not_reuse_a_kv_cache_layer_name():
    connector = MagicMock(spec=TPURaidenOffloadingConnector)
    with pytest.raises(ValueError, match=r"\['attn.0'\] reuse KV cache layer names"):
        _register_side_buffers(
            connector, {"attn.0": torch.zeros(4, 16)}, {"attn.0": torch.zeros(4, 2)}
        )
    connector.register_kv_caches.assert_not_called()


@pytest.mark.parametrize(
    ("side", "planned", "match"),
    [
        ({"side.state": torch.zeros(4, 2)}, 4, "take 8 bytes per block"),
        ({"side.state": torch.zeros(4, 2)}, 0, "gives 0"),
        ({"side.state": torch.zeros(3, 2)}, 8, "one row per KV block"),
        ({}, 8, "returned no buffers"),
    ],
)
def test_side_buffers_must_match_the_bytes_the_host_store_planned(side, planned, match):
    """The host KV store sized its blocks from `connector_side_bytes_per_block`
    before the buffers existed, so buffers of other bytes per block, with
    another row count than the KV cache, or none when it planned some, raise."""
    connector = MagicMock(spec=TPURaidenOffloadingConnector)
    with pytest.raises(ValueError, match=match):
        _register_side_buffers(connector, {"attn.0": torch.zeros(4, 16)}, side, planned)
    connector.register_kv_caches.assert_not_called()


def test_side_bytes_without_buffers_raise_behind_a_multi_connector():
    """A MultiConnector that wraps the host KV offload built its host store
    with the planned side bytes too."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    connector = MagicMock(spec=MultiConnector)
    connector._connectors = [
        MagicMock(),
        MagicMock(spec=TPURaidenOffloadingConnector),
    ]
    with pytest.raises(ValueError, match="returned no buffers"):
        _register_side_buffers(connector, {"attn.0": torch.zeros(4, 16)}, {}, 8)
    connector.register_kv_caches.assert_not_called()


def test_override_budget_applies_the_kv_cache_budget_hook():
    """The block-count override paths size from the budget the hook leaves,
    as `TPUWorker.determine_available_memory` does."""

    class Hooks(ModelHooks):
        def kv_cache_budget(self, runner, available):
            # The post-profile reserves come out before the hook runs.
            assert available == 10_000 - 500
            return available - 1000

    runner = SimpleNamespace(
        model_hooks=Hooks(),
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None, resolved_gpu_memory_utilization=0.9
        ),
        device=None,
        vllm_config=SimpleNamespace(parallel_config=None),
        post_profile_hbm_reserves=lambda: [200, 300],
    )
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = runner
    with (
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.utils.compute_hbm_budget",
            return_value=SimpleNamespace(available=10_000),
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.utils.min_across_ep_dp",
            side_effect=lambda parallel_config, value: value,
        ),
    ):
        assert manager._available_kv_cache_hbm() == 10_000 - 500 - 1000


def test_override_budget_skips_the_hook_without_a_budget():
    """With the reserves above the budget the hook doesn't run, so the
    override paths see the real deficit, as the worker does."""
    seen = []

    class Hooks(ModelHooks):
        def kv_cache_budget(self, runner, available):
            seen.append(available)
            return max(available, 0)

    runner = SimpleNamespace(
        model_hooks=Hooks(),
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None, resolved_gpu_memory_utilization=0.9
        ),
        device=None,
        vllm_config=SimpleNamespace(parallel_config=None),
        post_profile_hbm_reserves=lambda: [600, 500],
    )
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.runner = runner
    with (
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.utils.compute_hbm_budget",
            return_value=SimpleNamespace(available=1_000),
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.utils.min_across_ep_dp",
            side_effect=lambda parallel_config, value: value,
        ),
    ):
        assert manager._available_kv_cache_hbm() == -100
    assert seen == []
