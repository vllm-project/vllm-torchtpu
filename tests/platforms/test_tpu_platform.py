# Copyright 2025 Google LLC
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

import copy
import dataclasses
import math
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    KVTransferConfig,
    LoadConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    PassConfig,
    VllmConfig,
)
from vllm.config.aux_output import AuxOutputConfig
from vllm.config.compilation import DynamicShapesType
from vllm.model_executor.layers.attention import Attention
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.input_processor import InputProcessor

import vllm_torchtpu as plugin
import vllm_torchtpu.platforms.tpu_platform as tpu_platform
from vllm_torchtpu import patch_registry
from vllm_torchtpu.additional_config_flags import MOE_ROUTING_COUNTS_DIR_KEY
from vllm_torchtpu.distributed.pp_slices import PipelineSlices
from vllm_torchtpu.executors import ray_rendezvous
from vllm_torchtpu.gqa_head_padding import update_gqa_head_padding_config
from vllm_torchtpu.model_loader_patches import TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY
from vllm_torchtpu.platforms.tpu_platform import (
    TPU_2D_TORUS_MULTIHOST_TOPOLOGY_MAP,
    TPU_3D_TORUS_DUAL_DEVICE_TOPOLOGY_MAP,
    TPU_3D_TORUS_MULTIHOST_TOPOLOGY_MAP,
    TPU_8I_MULTIHOST_TOPOLOGY_MAP,
    TpuPlatform,
    _validate_artifact_store_config,
    _validate_executable_reload_config,
    _validate_lora_config,
    _validate_peer_replay_config,
    _validate_phased_profiling_config,
    _validate_routed_experts_config,
    _validate_routing_counts_config,
    get_tpu_multihost_topology,
)
from vllm_torchtpu.tpu_info import get_chip_version


@pytest.fixture(autouse=True)
def _uncached_chip_version():
    """The layout checks size SEQ_ALONG_LANE pages through the cached
    get_chip_version. A test that patches get_tpu_type must not leave its
    chip cached for the next one."""
    get_chip_version.cache_clear()
    yield
    get_chip_version.cache_clear()


@pytest.mark.parametrize(
    "hybrid,attention_free,unified,resumable,blocked",
    [
        (True, False, False, True, True),
        (True, False, False, False, False),
        (True, False, True, True, False),
        (False, True, False, True, True),
        (False, True, False, False, False),
        (False, True, True, True, False),
        (False, False, False, True, False),
    ],
)
@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("connector", [None, "DecodeBenchConnector", "RaidenConnector"])
def test_compact_mamba_rejects_resumable_input_before_admission(
    monkeypatch,
    hybrid,
    attention_free,
    unified,
    resumable,
    blocked,
    positional,
    connector,
):
    calls = []

    def process_inputs(self, request_id, resumable=False):
        calls.append(request_id)
        return request_id

    monkeypatch.setattr(InputProcessor, "process_inputs", process_inputs)
    monkeypatch.setattr(
        "vllm_torchtpu.platforms.tpu_block_size_utils.unified_kv_layout_enabled",
        lambda config: unified,
    )
    plugin._patch_vllm_compact_mamba_streaming_input()
    wrapped = InputProcessor.process_inputs
    plugin._patch_vllm_compact_mamba_streaming_input()
    assert InputProcessor.process_inputs is wrapped
    processor = object.__new__(InputProcessor)
    processor.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            is_hybrid=hybrid, is_attention_free=attention_free
        ),
        kv_transfer_config=(
            SimpleNamespace(kv_connector=connector) if connector is not None else None
        ),
    )
    args = ("request", resumable) if positional else ("request",)
    kwargs = {} if positional else {"resumable": resumable}
    if blocked and connector != "RaidenConnector":
        with pytest.raises(ValueError, match="resumable.*compact Mamba"):
            processor.process_inputs(*args, **kwargs)
        assert calls == []
    else:
        assert processor.process_inputs(*args, **kwargs) == "request"
        assert calls == ["request"]


def test_grouped_topk_dynamic_compile_wrapper_is_unwrapped(monkeypatch):
    target = "vllm.model_executor.layers.fused_moe.router.grouped_topk_router"

    def original_grouped_topk():
        pass

    def compiled_grouped_topk():
        pass

    compiled_grouped_topk.__wrapped__ = original_grouped_topk
    grouped_topk_module = SimpleNamespace(grouped_topk=compiled_grouped_topk)

    def fake_import_module(module_path):
        if module_path == target:
            return grouped_topk_module
        return SimpleNamespace()

    monkeypatch.setattr("importlib.import_module", fake_import_module)
    monkeypatch.setattr(tpu_platform, "_dynamic_compile_unwrapped", False)

    tpu_platform._unwrap_dynamic_compile_fns()

    assert grouped_topk_module.grouped_topk is original_grouped_topk


def test_scheduler_mamba_split_accepts_external_kv_tokens():
    # TPU PD decode feeds producer-restored KV in as external computed tokens.
    # Upstream vLLM must count them in the block-aligned split boundary.
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        block_size=16,
        use_eagle=False,
        use_eagle_block_drop=False,
        num_hash_lookahead_tokens=0,
        mamba_partial_cache_hit=False,
        mamba_has_prefill_checkpoint_blocks=False,
        mamba_shared_prefix_checkpoint=False,
        max_num_scheduled_tokens=16384,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        hash_block_size=16,
    )
    request = SimpleNamespace(
        num_computed_tokens=0,
        num_prompt_tokens=33,
        num_tokens=33,
        shared_prefix_boundary=0,
    )

    num_new_tokens = Scheduler._mamba_block_aligned_split(
        scheduler,
        request,
        num_new_tokens=20,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=16,
    )

    assert num_new_tokens == 16


def test_debug_tpu_local_rank_offset_env(monkeypatch):
    """0 when unset, an int otherwise, and an error that names the variable
    when the value does not parse."""
    from vllm_torchtpu import envs

    monkeypatch.delenv("DEBUG_TPU_LOCAL_RANK_OFFSET", raising=False)
    assert envs.DEBUG_TPU_LOCAL_RANK_OFFSET == 0

    monkeypatch.setenv("DEBUG_TPU_LOCAL_RANK_OFFSET", "4")
    assert envs.DEBUG_TPU_LOCAL_RANK_OFFSET == 4

    monkeypatch.setenv("DEBUG_TPU_LOCAL_RANK_OFFSET", "not-an-int")
    with pytest.raises(ValueError, match="DEBUG_TPU_LOCAL_RANK_OFFSET"):
        _ = envs.DEBUG_TPU_LOCAL_RANK_OFFSET


def test_prepare_singlehost_tpu_env_skips_distributed_bootstrap_for_tp1(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")

    TpuPlatform._prepare_singlehost_tpu_env(1)

    assert "WORLD_SIZE" not in os.environ


def test_prepare_singlehost_tpu_env_keeps_inherited_slice_bootstrap(monkeypatch):
    """A DP engine must not clear the slice env it inherited from the parent."""
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv(
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        ",".join(f"localhost:{p}" for p in range(1000, 1008)),
    )
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "2,2,1,2")

    with patch.object(TpuPlatform, "_get_tpu_topology", return_value="2,2,1,2"):
        TpuPlatform._prepare_singlehost_tpu_env(8)

    assert os.environ["WORLD_SIZE"] == "8"
    assert len(os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")) == 8
    assert os.environ["TORCH_TPU_TOPOLOGY"] == "2,2,1,2"


@pytest.mark.parametrize("inherited_endpoint", [False, True])
def test_singlehost_workers_share_native_endpoint_with_filestore(
    monkeypatch, tmp_path, inherited_endpoint
):
    """Native bootstrap needs one shared endpoint even with a c10d FileStore."""
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    if inherited_endpoint:
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", "29457")
    monkeypatch.setenv(
        "TORCH_TPU_SLICEBUILDER_ADDRESSES", "localhost:10001,localhost:10002"
    )
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "1,1,1,2")
    with patch.object(
        tpu_platform.portpicker,
        "pick_unused_port",
        wraps=tpu_platform.portpicker.pick_unused_port,
    ) as pick:
        TpuPlatform._prepare_singlehost_tpu_env(2)
        # Config copies re-enter preparation before worker initialization.
        TpuPlatform._prepare_singlehost_tpu_env(2)
    assert pick.call_count == (0 if inherited_endpoint else 1)
    endpoint = (os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"])
    if inherited_endpoint:
        assert endpoint == ("127.0.0.1", "29457")

    script = """
import os
import sys
from datetime import timedelta
import torch.distributed as dist
endpoint = (os.environ['MASTER_ADDR'], os.environ['MASTER_PORT'])
assert 0 < int(endpoint[1]) < 65536
dist.init_process_group('gloo', init_method=sys.argv[1], rank=int(sys.argv[2]),
                        world_size=2, timeout=timedelta(seconds=30))
peers = [None, None]
dist.all_gather_object(peers, endpoint)
assert peers == [endpoint, endpoint], peers
dist.destroy_process_group()
"""
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                script,
                (tmp_path / "rendezvous").as_uri(),
                str(rank),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=45)
            assert process.returncode == 0, (stdout, stderr)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def set_mock_attn_to_vllm_config(vllm_config, page_size, min_page_size):
    new_vllm_config = copy.copy(vllm_config)

    mock_impl = MagicMock()
    mock_impl.get_page_size.return_value = page_size
    mock_impl.get_min_page_size.return_value = min_page_size
    mock_impl.is_ssm.return_value = False
    mock_attn = MagicMock(spec=Attention)
    mock_attn.get_attn_backend.return_value = mock_impl
    new_vllm_config.compilation_config.static_forward_context = {"layer": mock_attn}
    return new_vllm_config, mock_impl


class TestTpuPlatform:
    @pytest.fixture
    def vllm_config(self):
        vllm_config = MagicMock(spec=VllmConfig)
        vllm_config.model_config = MagicMock(spec=ModelConfig)
        vllm_config.model_config.dtype = torch.bfloat16
        # 1 KV head/rank on a BF16 cache (packing 2) never pads: a neutral
        # default so a test that doesn't care about KV cache layout padding
        # doesn't trip the padded-pool check in check_and_update_config.
        vllm_config.model_config.get_num_kv_heads = (
            lambda parallel_config, arch_config=None: 1
        )
        vllm_config.model_config.is_hybrid = False
        vllm_config.model_config.is_attention_free = False
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.is_multimodal_model = False
        vllm_config.model_config.hf_config = None
        # Set in ModelConfig.__post_init__, so the spec has no such attribute.
        vllm_config.model_config.runner_type = "generate"
        arch_config = MagicMock(total_num_hidden_layers=1)
        arch_config.__getitem__.return_value.head_size = 128
        vllm_config.model_config.model_arch_config = arch_config
        vllm_config.cache_config = CacheConfig()
        vllm_config.cache_config.block_size = None
        vllm_config.cache_config.enable_prefix_caching = False
        vllm_config.cache_config.mamba_cache_mode = None
        vllm_config.compilation_config = MagicMock()
        vllm_config.compilation_config.mode = MagicMock()
        vllm_config.compilation_config.compile_sizes = [16, 32]
        vllm_config.scheduler_config = MagicMock()
        # Within the largest compile size, which the platform requires.
        vllm_config.scheduler_config.max_num_batched_tokens = 32
        vllm_config.scheduler_config.max_num_seqs = 16
        vllm_config.scheduler_config.max_num_scheduled_tokens = None
        vllm_config.scheduler_config.enable_chunked_prefill = True
        vllm_config.scheduler_config.is_multimodal_model = False
        vllm_config.scheduler_config.async_scheduling = False
        # vLLM resolves it after the platform hook.
        vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = None
        vllm_config.speculative_config = None
        vllm_config.lora_config = None
        vllm_config.aux_output_config = AuxOutputConfig()
        vllm_config.parallel_config = MagicMock()
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.is_moe_model = False
        vllm_config.parallel_config.nnodes = 1
        vllm_config.parallel_config.node_rank = 0
        vllm_config.parallel_config.world_size = 1
        vllm_config.parallel_config.world_size_across_dp = 1
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.parallel_config.data_parallel_size_local = 1
        vllm_config.parallel_config.enable_expert_parallel = False
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.kv_transfer_config = None
        vllm_config.additional_config = {}
        return vllm_config

    @patch("vllm_torchtpu.patch_registry.apply")
    # The engine patches a pipeline installs for the whole process.
    @patch("vllm_torchtpu.core.pp_chunk_scheduler.patch_engine_core_for_pp_chunks")
    @patch("vllm_torchtpu.distributed.pp_engine.patch_executor_for_pp_buffered")
    @patch("vllm_torchtpu.distributed.tpu_mp_multihost.prepare_mp_multihost_env")
    def test_check_and_update_config_prepares_each_host_for_its_slice(
        self,
        mock_prepare_mp_env,
        mock_patch_executor,
        mock_patch_engine_core,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
    ):
        # PP4 over two hosts as two slices of one host each.
        monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
        parallel_config = vllm_config.parallel_config
        parallel_config.pipeline_parallel_size = 4
        parallel_config.nnodes = 2
        parallel_config.world_size = 4
        parallel_config.world_size_across_dp = 4
        vllm_config.additional_config = {"pp_slices": 2}
        # What the pipeline checks read; set in ModelConfig.__post_init__.
        vllm_config.model_config.hf_text_config = SimpleNamespace(
            layer_types=None, index_topk=None
        )

        TpuPlatform.check_and_update_config(vllm_config)

        mock_prepare_mp_env.assert_called_once_with(
            parallel_config, PipelineSlices(ranks=(2, 2), stages=4, nnodes=2)
        )

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_hybrid_block_size(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        vllm_config.model_config.is_hybrid = True
        # A hybrid architecture with no pooled state path runs the split
        # layout, kv-transfer or not.
        vllm_config.kv_transfer_config = MagicMock()
        vllm_config.kv_transfer_config.kv_connector = "TPUConnector"
        vllm_config.cache_config.block_size = 123  # already set

        vllm_config, mock_pallas = set_mock_attn_to_vllm_config(vllm_config, 999, 16)

        with patch(
            "vllm_torchtpu.platforms.tpu_platform.update_tpu_block_size_and_slot_config"
        ) as mock_update:
            TpuPlatform.update_block_size_for_backend(vllm_config)

        # The split-layout path must not run the block-size derivation
        # helper.
        mock_update.assert_not_called()
        # Verify block_size wasn't overridden by get_page_size
        assert vllm_config.cache_config.block_size == 123
        # And get_page_size shouldn't even be called because is_hybrid is True
        mock_pallas.get_page_size.assert_not_called()

    @patch.dict("os.environ", {"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "1"})
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_hybrid_derives_block_size_with_env(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        vllm_config.model_config.is_hybrid = True
        vllm_config.cache_config.block_size = 123  # already set

        vllm_config, mock_pallas = set_mock_attn_to_vllm_config(vllm_config, 999, 16)

        with patch(
            "vllm_torchtpu.platforms.tpu_platform.update_tpu_block_size_and_slot_config"
        ) as mock_update:
            TpuPlatform.update_block_size_for_backend(vllm_config)

        # The env opts into the unified layout family: block size and slot
        # sizing are owned by the derivation helper (its math is covered by
        # test_tpu_block_size_utils.py).
        mock_update.assert_called_once_with(vllm_config, mock_pallas)

    def test_unified_kv_layout_enablement_contract(self, vllm_config, monkeypatch):
        from vllm_torchtpu.platforms.tpu_block_size_utils import (
            unified_kv_layout_enabled,
        )

        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        pooled_arch = "Qwen3_5ForConditionalGeneration"
        unpooled_arch = "BambaForCausalLM"
        vllm_config.model_config.is_hybrid = True
        vllm_config.kv_transfer_config = None

        # A hybrid architecture without a pooled state path keeps the
        # per-layer caches: its layers unpack a separate conv/ssm pair.
        vllm_config.model_config.architecture = unpooled_arch
        assert not unified_kv_layout_enabled(vllm_config)

        # Both direct text-only and multimodal-wrapper Qwen3.5 classes use
        # the same pooled GDN layer implementation.
        for pooled_arch in (
            "Qwen3_5ForCausalLM",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
        ):
            vllm_config.model_config.architecture = pooled_arch
            assert unified_kv_layout_enabled(vllm_config)

        # An explicit setting wins in either direction.
        vllm_config.model_config.architecture = "Qwen3_5ForConditionalGeneration"
        with patch.dict("os.environ", {"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "0"}):
            assert not unified_kv_layout_enabled(vllm_config)

        vllm_config.model_config.architecture = unpooled_arch
        with patch.dict("os.environ", {"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "1"}):
            assert unified_kv_layout_enabled(vllm_config)

            # The pooled layout is selected for local and transfer
            # deployments alike.
            vllm_config.kv_transfer_config = MagicMock()
            assert unified_kv_layout_enabled(vllm_config)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_disables_cuda_pass_config_attrs(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        all_pass_attrs = tuple(
            f.name for f in dataclasses.fields(PassConfig) if f.type is bool
        )
        assert all_pass_attrs

        pass_config = PassConfig()
        for attr in all_pass_attrs:
            setattr(pass_config, attr, True)
            assert getattr(pass_config, attr) is True
        vllm_config.compilation_config.pass_config = pass_config
        TpuPlatform.check_and_update_config(vllm_config)
        for attr in all_pass_attrs:
            assert getattr(vllm_config.compilation_config.pass_config, attr) is False

    @pytest.mark.parametrize("method", ["block", "fly"])
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_unsupported_rejection_sampling(
        self, mock_prepare_env, mock_apply_patches, vllm_config, method
    ):
        vllm_config.speculative_config = MagicMock(rejection_sample_method=method)
        with pytest.raises(NotImplementedError, match="rejection_sample_method"):
            TpuPlatform.check_and_update_config(vllm_config)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_checks_routing_counts(
        self, mock_prepare_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        """Startup runs the routing counts check on the config."""

        class _Checked(Exception):
            pass

        def check(config):
            assert config is vllm_config
            raise _Checked

        monkeypatch.setattr(tpu_platform, "_validate_routing_counts_config", check)
        with pytest.raises(_Checked):
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        "uri", ["gs://bucket/counts", "s3://bucket/counts", "file:///tmp/counts"]
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_a_uri_routing_counts_dir(
        self, mock_prepare_env, mock_apply_patches, vllm_config, uri
    ):
        """The counts files are written to a local directory only: a URI for
        the routing counts directory fails startup, before any model loads."""
        vllm_config.additional_config = {MOE_ROUTING_COUNTS_DIR_KEY: uri}
        with pytest.raises(ValueError, match="must be a local directory path"):
            TpuPlatform.check_and_update_config(vllm_config)
        mock_apply_patches.assert_not_called()

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_async_scheduling_with_ngram(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        # The message names what _tpu_async_scheduling_incompatibility reports.
        vllm_config.speculative_config = MagicMock(
            rejection_sample_method="standard", method="ngram"
        )
        vllm_config.speculative_config.use_eagle.return_value = False
        vllm_config.scheduler_config.async_scheduling = True
        with pytest.raises(
            NotImplementedError,
            match="Async scheduling with ngram-based speculative decoding",
        ):
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("mamba_cache_mode", "speculative_config", "async_scheduling", "message"),
        [
            ("all", None, False, "mamba_cache_mode='align'"),
            ("align", None, True, None),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_validates_mamba_apc_modes(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        mamba_cache_mode,
        speculative_config,
        async_scheduling,
        message,
    ):
        vllm_config.model_config.is_hybrid = True
        # A pooled GDN architecture: hybrid prefix caching needs the pool.
        vllm_config.model_config.architecture = "Qwen3_5ForConditionalGeneration"
        vllm_config.cache_config.block_size = 256
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.cache_config.mamba_cache_mode = mamba_cache_mode
        vllm_config.speculative_config = speculative_config
        vllm_config.scheduler_config.async_scheduling = async_scheduling
        # Attention-DP runs the split layout; async+APC is only rejected
        # there (the pool's seed copies support async scheduling).
        vllm_config.parallel_config.data_parallel_size = 8
        # Single-host DP: every replica is local, so this reaches
        # _prepare_singlehost_tpu_env rather than the multi-host DP
        # rendezvous (which needs data_parallel_size_local < data_parallel_size).
        vllm_config.parallel_config.data_parallel_size_local = 8
        # The non-raising row reaches the single-host DP env setup; a falsy
        # master ip takes the code's "localhost" fallback.
        vllm_config.parallel_config.data_parallel_master_ip = ""

        if message is None:
            TpuPlatform.check_and_update_config(vllm_config)
        else:
            with pytest.raises(NotImplementedError, match=message):
                TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        "section,match",
        [
            ({"fast_compiled_call": 1}, "must be a bool"),
            ({"fast_call": True}, "unknown keys"),
            ("on", "must be a JSON object"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    def test_malformed_tpu_compile_is_refused_at_startup(
        self, mock_apply_patches, vllm_config, section, match
    ):
        """Before any worker arms the options: under a multiprocess executor
        the workers are spawned only after this check."""
        vllm_config.additional_config = {"tpu_compile": section}
        with pytest.raises(ValueError, match=match):
            TpuPlatform.check_and_update_config(vllm_config)
        mock_apply_patches.assert_not_called()

    @pytest.mark.parametrize("bad_value", ["four", True, 0, -1])
    @patch("vllm_torchtpu.patch_registry.apply")
    def test_malformed_tpu_num_chips_is_refused_at_startup(
        self, mock_apply_patches, vllm_config, bad_value
    ):
        vllm_config.additional_config = {"tpu_num_chips": bad_value}
        with pytest.raises(ValueError, match="tpu_num_chips"):
            TpuPlatform.check_and_update_config(vllm_config)
        mock_apply_patches.assert_not_called()

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_valid_tpu_num_chips_configures_device_count(
        self, _mock_prepare_env, _mock_apply_patches, monkeypatch, vllm_config
    ):
        from vllm_torchtpu import tpu_info

        monkeypatch.setattr(tpu_info, "_accel_device_files", lambda: [])
        monkeypatch.setattr(tpu_info, "count_vfio_tpu_chips", lambda: 1)
        vllm_config.additional_config = {"tpu_num_chips": 4}
        TpuPlatform.check_and_update_config(vllm_config)
        assert TpuPlatform.device_count() == 4

    @pytest.mark.parametrize(
        "backend,section,dp_size,match",
        [
            ("ray", "10.0.0.9", 1, "must be a JSON object"),
            ("ray", {"unknown": 1}, 1, "unknown keys"),
            ("ray", {"master_addr": 123}, 1, "must be a str"),
            ("ray", {"master_addr": "   "}, 1, "must not be blank"),
            ("ray", {"master_port": True}, 1, "must be a int"),
            ("ray", {"master_port": "12345"}, 1, "must be a int"),
            ("ray", {"master_port": -1}, 1, "1..65535"),
            ("ray", {"master_port": 70000}, 1, "1..65535"),
            ("", {"master_addr": "10.0.0.9"}, 1, "TPU_MULTIHOST_BACKEND=ray"),
            ("mp", {"master_port": 12345}, 1, "TPU_MULTIHOST_BACKEND=ray"),
            ("mp", {"master_addr": "10.0.0.9"}, 2, "TPU_MULTIHOST_BACKEND=ray"),
            ("ray", {"master_addr": "10.0.0.9"}, 2, "data_parallel_size=2"),
            ("ray", {"master_port": 12345}, 2, "data_parallel_size=2"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    def test_malformed_tpu_ray_rendezvous_is_refused_at_startup(
        self,
        mock_apply_patches,
        monkeypatch,
        vllm_config,
        backend,
        section,
        dp_size,
        match,
    ):
        monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
        if backend:
            monkeypatch.setenv("TPU_MULTIHOST_BACKEND", backend)
        else:
            monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
        vllm_config.parallel_config.data_parallel_size = dp_size
        vllm_config.additional_config = {ray_rendezvous.SECTION: section}
        with pytest.raises(ValueError, match=match):
            TpuPlatform.check_and_update_config(vllm_config)
        mock_apply_patches.assert_not_called()

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_valid_tpu_ray_rendezvous_passes_startup(
        self, _mock_prepare_env, _mock_apply_patches, monkeypatch, vllm_config
    ):
        monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
        monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.additional_config = {ray_rendezvous.SECTION: {}}
        TpuPlatform.check_and_update_config(vllm_config)

        monkeypatch.setenv("TPU_MULTIHOST_BACKEND", "ray")
        vllm_config.additional_config = {
            ray_rendezvous.SECTION: {"master_addr": " 10.0.0.9 ", "master_port": 12345}
        }
        TpuPlatform.check_and_update_config(vllm_config)
        assert ray_rendezvous.get(vllm_config) == ray_rendezvous.RayRendezvousOptions(
            master_addr="10.0.0.9", master_port=12345
        )

    def test_ray_noset_device_env_vars(self):
        assert TpuPlatform.ray_noset_device_env_vars == [
            "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"
        ]

    @pytest.mark.parametrize(
        "section,match",
        [
            ({}, "needs a speculative config"),
            ("on", "must be a dict"),
            ({"unknown": 1}, "Unknown additional_config"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    def test_malformed_gaad_config_is_refused_at_startup(
        self, _mock_apply_patches, vllm_config, section, match
    ):
        """GaaD config validation runs in check_and_update_config at startup."""
        vllm_config.speculative_config = None
        vllm_config.additional_config = {"gaad": section}
        with pytest.raises(ValueError, match=match):
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize("multiport", [True, False])
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch("vllm_torchtpu.distributed.tpu_mp_multihost.prepare_mp_multihost_dp_env")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_multiport_dp_child_bootstraps_the_whole_host_slice(
        self,
        mock_prepare_env,
        mock_multihost_dp,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        multiport,
    ):
        """A --data-parallel-multi-port-external-lb child (DP4 x TP2, rank 3)
        looks like one host of a four-host DP deployment. With
        additional_config["tpu_multiport_dp"] it skips the cross-host rendezvous, sizes
        the single-host bootstrap for the whole 8-device slice, and uses the
        deterministic DP master port every sibling derives."""
        for key in (
            "TORCH_TPU_DP_SIZE",
            "TORCH_TPU_DP_MASTER_ADDR",
            "TORCH_TPU_DP_MASTER_PORT",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES",
            "TORCH_TPU_BASE_PORT",
            "TORCH_TPU_MP_RENDEZVOUS_PORT",
        ):
            monkeypatch.setenv(key, os.environ.get(key, ""))
            monkeypatch.delenv(key)
        monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
        vllm_config.additional_config = (
            {"tpu_multiport_dp": {"enabled": True}} if multiport else {}
        )
        mock_multihost_dp.return_value = True
        pc = vllm_config.parallel_config
        pc.data_parallel_size = 4
        pc.data_parallel_size_local = 1
        pc.data_parallel_rank = 3
        pc.data_parallel_external_lb = True
        pc.data_parallel_rpc_port = 29550
        pc.data_parallel_master_ip = ""
        pc.tensor_parallel_size = 2
        pc.world_size = 2
        pc.world_size_across_dp = 8

        TpuPlatform.check_and_update_config(vllm_config)

        if multiport:
            mock_multihost_dp.assert_not_called()
            mock_prepare_env.assert_called_once_with(8)
            assert os.environ["TORCH_TPU_DP_MASTER_PORT"] == "29551"
            assert os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(
                f"localhost:{8070 + i}" for i in range(8)
            )
            assert pc._data_parallel_master_port_list == [
                29650,
                29651,
                29652,
                29653,
                29654,
            ]
        else:
            # Unchanged path: the multi-host DP bootstrap decides.
            mock_multihost_dp.assert_called_once_with(pc, 8)
            mock_prepare_env.assert_not_called()
            assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ

    @pytest.mark.parametrize(
        "nnodes,backend,external_lb,error,match",
        [
            (2, "", True, NotImplementedError, "nnodes > 1"),
            (2, "mp", True, NotImplementedError, "nnodes > 1"),
            (1, "ray", True, NotImplementedError, "TPU_MULTIHOST_BACKEND=ray"),
            (2, "ray", True, NotImplementedError, "nnodes > 1"),
            (1, "", False, ValueError, "not a rank of"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch("vllm_torchtpu.distributed.tpu_mp_multihost.prepare_mp_multihost_env")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_multiport_dp_outside_one_host_is_refused_at_startup(
        self,
        mock_prepare_env,
        mock_multihost_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        nnodes,
        backend,
        external_lb,
        error,
        match,
    ):
        """The --nnodes and Ray branches never reach the multi-port bootstrap,
        so the platform refuses the option before it picks a branch."""
        if backend:
            monkeypatch.setenv("TPU_MULTIHOST_BACKEND", backend)
        else:
            monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
        vllm_config.additional_config = {"tpu_multiport_dp": {"enabled": True}}
        pc = vllm_config.parallel_config
        pc.nnodes = nnodes
        pc.data_parallel_size = 4
        pc.data_parallel_external_lb = external_lb
        with pytest.raises(error, match=match):
            TpuPlatform.check_and_update_config(vllm_config)
        mock_multihost_env.assert_not_called()
        mock_prepare_env.assert_not_called()

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch("vllm_torchtpu.distributed.tpu_mp_multihost.prepare_mp_multihost_env")
    def test_multi_node_without_multiport_dp_is_unchanged(
        self, mock_multihost_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        monkeypatch.delenv("TPU_MULTIHOST_BACKEND", raising=False)
        vllm_config.additional_config = {}
        vllm_config.parallel_config.nnodes = 2
        TpuPlatform.check_and_update_config(vllm_config)
        mock_multihost_env.assert_called_once_with(vllm_config.parallel_config, None)

    @pytest.mark.parametrize("layout", ["HND", "NHD"])
    @pytest.mark.parametrize(
        "swa_head_dim,global_head_dim,refused_under_hnd",
        [(64, None, True), (128, None, False), (256, 64, True), (256, 512, False)],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_hnd_refuses_head_dim_64(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        layout,
        swa_head_dim,
        global_head_dim,
        refused_under_hnd,
    ):
        """The hd64 kernel allocates HEAD_ALONG_SUBLANE pages even under HND,
        including heterogeneous models whose `ModelArchitectureConfig[i]` mixes
        a 64-dim layer with wider layers."""
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from vllm.transformers_utils.model_arch_config_convertor import (
            ModelArchConfigConvertorBase,
        )
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        glob_hd = global_head_dim or swa_head_dim
        cfg = Gemma4TextConfig(
            head_dim=swa_head_dim, global_head_dim=glob_hd, num_hidden_layers=6
        )
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout)
        vllm_config.attention_config.backend = AttentionBackendEnum.CUSTOM
        vllm_config.model_config.get_head_size = lambda: max(swa_head_dim, glob_hd)
        vllm_config.model_config.model_arch_config = ModelArchConfigConvertorBase(
            cfg, cfg
        ).convert()

        if layout == "HND" and refused_under_hnd:
            with pytest.raises(NotImplementedError, match="head_dim==64"):
                TpuPlatform.check_and_update_config(vllm_config)
        else:
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        "custom,layout,refused",
        [
            (True, "HND", set()),
            (True, "NHD", {"HND KV cache pages"}),
            (False, "NHD", {"the batched RPA attention backend", "HND KV cache pages"}),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_page_runs_check_the_resolved_backend_and_layout(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        custom,
        layout,
        refused,
    ):
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        # A stub provider: a model directory that turns the feature on.
        features = tpu_platform.model_features.SharedFeatures(
            batched_rpa_kv_page_runs=True
        )
        monkeypatch.setattr(tpu_platform.model_features, "current", lambda: features)
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout)
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        if custom:
            vllm_config.attention_config.backend = AttentionBackendEnum.CUSTOM
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.architecture = "LlamaForCausalLM"

        with pytest.raises(NotImplementedError, match="kv_page_runs shared") as err:
            TpuPlatform.check_and_update_config(vllm_config)
        # An attention-only model keeps per-layer KV caches, so the unified
        # layout is always among the refusals; the others follow the resolved
        # backend and layout.
        message = str(err.value)
        assert "the unified KV layout" in message
        for need in ("the batched RPA attention backend", "HND KV cache pages"):
            assert (need in message) is (need in refused)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_page_runs_are_not_checked_without_the_feature(
        self, mock_prepare_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        """With the shared features at their defaults, a layout the page runs
        refuse (NHD pages, the plain RPA backend, no unified pool) starts."""
        features = tpu_platform.model_features.SharedFeatures()
        monkeypatch.setattr(tpu_platform.model_features, "current", lambda: features)
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "NHD")
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.architecture = "LlamaForCausalLM"

        TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize("batched_rpa", [True, False])
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_registered_attention_backend_class_sets_the_kv_cache_layout(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        batched_rpa,
    ):
        from vllm_torchtpu.layers.adapter import attention_backend
        from vllm_torchtpu.layers.adapter.attention import (
            PallasBatchedRPAAttentionBackend,
            PallasMLAttentionBackend,
        )

        # Only batched RPA lays out HND, so passing shows its layouts were used.
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
        monkeypatch.setattr(attention_backend, "_REGISTERED_BACKENDS", {"tpu_test"})
        backend = (
            PallasBatchedRPAAttentionBackend
            if batched_rpa
            else PallasMLAttentionBackend
        )
        vllm_config.attention_config.backend = SimpleNamespace(
            name="TPU_TEST", get_class=lambda: backend
        )
        vllm_config.model_config.get_head_size = lambda: 128

        if batched_rpa:
            TpuPlatform.check_and_update_config(vllm_config)
        else:
            with pytest.raises(TypeError, match="not a PallasAttentionBackend"):
                TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        "backend_name,method,env_layout,preset,expected",
        [
            ("CUSTOM", "mtp", None, None, "LBHNC"),
            # An explicit env layout and a layout already on CacheConfig win,
            # and an explicit LBHNC does not log the preference.
            ("CUSTOM", "mtp", "NHD", None, "LBNHC"),
            ("CUSTOM", "mtp", None, "LBNHC", "LBNHC"),
            ("CUSTOM", "mtp", "HND", None, "LBHNC"),
            ("CUSTOM", "mtp", None, "LBHNC", "LBHNC"),
            ("CUSTOM", "ngram", None, None, "LBNHC"),
            ("CUSTOM", "ngram", "HND", None, "LBHNC"),
            # FLASH_ATTN allocates only HEAD_ALONG_SUBLANE pages.
            ("FLASH_ATTN", "mtp", None, None, "LBNHC"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_layout_follows_spec_preference(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        backend_name,
        method,
        env_layout,
        preset,
        expected,
    ):
        """CUSTOM puts SEQ_ALONG_LANE first for a qualifying speculative
        config; an explicit layout and other backends are left alone."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if env_layout is None:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        else:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", env_layout)
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        logged = []
        # Format like the logger does, so a placeholder mismatch fails here.
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a if a else msg),
        )
        vllm_config.attention_config.backend = AttentionBackendEnum[backend_name]
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.use_mla = False
        # FP8 pads one KV head per rank on HEAD_ALONG_SUBLANE pages.
        vllm_config.model_config.get_num_kv_heads = lambda *args: 1
        vllm_config.cache_config.cache_dtype = "fp8"
        vllm_config.parallel_config.tensor_parallel_size = 8
        vllm_config.speculative_config = SimpleNamespace(
            method=method,
            num_speculative_tokens=3,
            draft_tensor_parallel_size=8,
            draft_model_config=None,
            rejection_sample_method="standard",
            enable_adaptive_verification=False,
            draft_lm_head_quantization=None,
            use_eagle=lambda: method == "mtp",
        )
        vllm_config.cache_config.kv_cache_layout = preset

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == expected
        # It logs only when the preference, not the env or a preset, decided.
        decided = backend_name == "CUSTOM" and method == "mtp" and not env_layout
        decided = decided and preset is None
        assert (
            any(
                "(mtp) on PallasBatchedRPAAttentionBackend" in m and "verify step" in m
                for m in logged
            )
            is decided
        )

    @pytest.mark.parametrize(
        "backend_name,cache_dtype,kv_heads_per_rank,user_block_size,env_layout,"
        "expected,log_substring",
        [
            # FP8 packs 4 values per lane; 1 KV head/rank pads on
            # HEAD_ALONG_SUBLANE, and CUSTOM can switch away from it.
            ("CUSTOM", "fp8", 1, None, None, "LBHNC", "would be padded"),
            # 2 KV heads/rank already divides FP8's packing: not padded.
            ("CUSTOM", "fp8", 2, None, None, "LBNHC", None),
            # BF16's packing of 2 never pads on an odd head count either.
            ("CUSTOM", "bfloat16", 1, None, None, "LBNHC", None),
            # FLASH_ATTN only ever allocates HEAD_ALONG_SUBLANE pages, so
            # padded FP8 pages stay padded; on TPU7x the log points to CUSTOM.
            (
                "FLASH_ATTN",
                "fp8",
                1,
                None,
                None,
                "LBNHC",
                "are padded on HEAD_ALONG_SUBLANE (NHD) pages. Use "
                "--attention-backend CUSTOM",
            ),
            # An explicit user layout wins outright, with no log either way.
            ("CUSTOM", "fp8", 1, None, "NHD", "LBNHC", None),
            # The Beam nightly config: CUSTOM, FP8, TP8, 1 KV head/rank,
            # block 256, no speculation.
            ("CUSTOM", "fp8", 1, 256, None, "LBHNC", "would be padded"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_layout_follows_unpadded_fp8_preference(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        backend_name,
        cache_dtype,
        kv_heads_per_rank,
        user_block_size,
        env_layout,
        expected,
        log_substring,
    ):
        """With no speculation, CUSTOM puts SEQ_ALONG_LANE first when FP8 KV
        pages would otherwise be padded; a backend that cannot switch (or an
        explicit user layout) is left alone, logging only when useful."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if env_layout is None:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        else:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", env_layout)
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        logged = []
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a),
        )
        vllm_config.attention_config.backend = AttentionBackendEnum[backend_name]
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.get_num_kv_heads = (
            lambda parallel_config, arch_config=None: kv_heads_per_rank
        )
        vllm_config.cache_config.cache_dtype = cache_dtype
        vllm_config.parallel_config.tensor_parallel_size = 8
        if user_block_size is not None:
            vllm_config.cache_config.user_specified_block_size = True
            vllm_config.cache_config.block_size = user_block_size

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == expected
        if log_substring is None:
            assert not logged
        else:
            assert any(log_substring in m for m in logged)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_padded_pages_log_covers_flash_attn_block_major(
        self, mock_prepare_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        """FLASH_ATTN resolves BLNHC under VLLM_TPU_BLOCK_MAJOR_KV=1. Its pages
        pad on heads as LBNHC pages do, so the padded-pages log still fires,
        and it names block-major KV."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        logged = []
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a if a else msg),
        )
        vllm_config.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.get_num_kv_heads = (
            lambda parallel_config, arch_config=None: 1
        )
        vllm_config.cache_config.cache_dtype = "fp8"
        vllm_config.parallel_config.tensor_parallel_size = 8

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == "BLNHC"
        assert any(
            "padded on HEAD_ALONG_SUBLANE" in m and "VLLM_TPU_BLOCK_MAJOR_KV=1" in m
            for m in logged
        )

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_layout_mtp_verify_reason_wins_over_padded_fp8(
        self, mock_prepare_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        """When FP8 pages pad under MTP, both reasons hold, and the verify
        message is the one logged, not the unpadded one."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        logged = []
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a),
        )
        vllm_config.attention_config.backend = AttentionBackendEnum.CUSTOM
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.get_num_kv_heads = (
            lambda parallel_config, arch_config=None: 1
        )
        vllm_config.cache_config.cache_dtype = "fp8"
        vllm_config.parallel_config.tensor_parallel_size = 8
        vllm_config.speculative_config = SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            draft_tensor_parallel_size=8,
            draft_model_config=None,
            rejection_sample_method="standard",
            enable_adaptive_verification=False,
            draft_lm_head_quantization=None,
            use_eagle=lambda: True,
        )

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == "LBHNC"
        assert any("verify step" in m for m in logged)
        assert not any("would be padded" in m for m in logged)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_layout_eagle3_with_padded_fp8_stays_padded(
        self, mock_prepare_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        """An unmeasured spec method (EAGLE3) must not flip just because its
        pages happen to be padded FP8 too. The log does not tell a CUSTOM
        user to switch to CUSTOM."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        logged = []
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a),
        )
        vllm_config.attention_config.backend = AttentionBackendEnum.CUSTOM
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.get_num_kv_heads = (
            lambda parallel_config, arch_config=None: 1
        )
        vllm_config.cache_config.cache_dtype = "fp8"
        vllm_config.parallel_config.tensor_parallel_size = 8
        vllm_config.speculative_config = SimpleNamespace(
            method="eagle3",
            num_speculative_tokens=3,
            draft_tensor_parallel_size=8,
            draft_model_config=None,
            rejection_sample_method="standard",
            enable_adaptive_verification=False,
            draft_lm_head_quantization=None,
            use_eagle=lambda: False,
        )

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == "LBNHC"
        (padded,) = [m for m in logged if "are padded" in m]
        assert "VLLM_KV_CACHE_LAYOUT=HND" in padded
        assert "Use --attention-backend CUSTOM" not in padded
        assert not any("verify step" in m for m in logged)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_layout_padded_log_off_tpu7x_does_not_suggest_custom(
        self, mock_prepare_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        """Off TPU7x, CUSTOM does not pick SEQ_ALONG_LANE pages on its own,
        so the FLASH_ATTN log says so instead of pointing to CUSTOM."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "v6e-8")
        logged = []
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a),
        )
        vllm_config.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.use_mla = False
        # One KV head per rank, so FP8 HEAD_ALONG_SUBLANE pages pad.
        vllm_config.model_config.get_num_kv_heads = (
            lambda parallel_config, arch_config=None: 1
        )
        vllm_config.cache_config.cache_dtype = "fp8"
        vllm_config.parallel_config.tensor_parallel_size = 8

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == "LBNHC"
        (padded,) = [m for m in logged if "are padded" in m]
        assert "only with --attention-backend CUSTOM on TPU7x" in padded
        assert "Use --attention-backend CUSTOM" not in padded

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_layout_padded_log_with_blocker_does_not_suggest_custom(
        self, mock_prepare_env, mock_apply_patches, vllm_config, monkeypatch
    ):
        """On TPU7x with a hard blocker (a --block-size of 64), CUSTOM would
        keep HEAD_ALONG_SUBLANE pages too, so the FLASH_ATTN log does not
        point to it."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        logged = []
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a),
        )
        vllm_config.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
        vllm_config.model_config.get_head_size = lambda: 128
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.get_num_kv_heads = (
            lambda parallel_config, arch_config=None: 1
        )
        vllm_config.cache_config.cache_dtype = "fp8"
        vllm_config.cache_config.user_specified_block_size = True
        vllm_config.cache_config.block_size = 64
        vllm_config.parallel_config.tensor_parallel_size = 8

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == "LBNHC"
        (padded,) = [m for m in logged if "are padded" in m]
        assert "would not choose SEQ_ALONG_LANE pages on its own" in padded
        assert "Use --attention-backend CUSTOM" not in padded

    @pytest.mark.parametrize(
        "head_sizes,layer_kv_heads,disable_hma,expected,log_substring",
        [
            # Gemma-4-26B at TP2: only the global pages pad, and they match
            # the sliding pages at 2048 bytes per token, so SEQ_ALONG_LANE
            # pages would not grow the KV cache. No switch, no log.
            ((256, 512), (4, 1), None, "LBNHC", None),
            # Gemma-4-26B at TP8: packing would pool the 1024 and 2048 byte
            # pages, but the padded 1024-byte SEQ_ALONG_LANE pages are no
            # larger than either packed page, so CUSTOM switches.
            ((256, 512), (1, 1), None, "LBHNC", "would be padded"),
            # The same model with the hybrid KV cache manager off: the runner
            # does not pack, so unpadded pages halve the largest page.
            ((256, 512), (1, 1), True, "LBHNC", "would be padded"),
            # Packed pages of 512 and 2048 bytes per token: the 512 stays
            # below the 1024 that SEQ_ALONG_LANE pads to, so CUSTOM keeps
            # them for packing and says why.
            ((128, 512), (1, 1), None, "LBNHC", "sub-page packing"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_kv_layout_with_sliding_and_global_page_geometries(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        head_sizes,
        layer_kv_heads,
        disable_hma,
        expected,
        log_substring,
    ):
        """FP8 CUSTOM with a sliding and a global layer of differing geometry,
        as in Gemma 4."""
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_torchtpu.layers.adapter.attention import (
            PallasBatchedRPAAttentionBackend,
        )

        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        monkeypatch.setattr(
            PallasBatchedRPAAttentionBackend,
            "supports_subpage_packing",
            classmethod(lambda cls: True),
        )
        logged = []
        monkeypatch.setattr(
            tpu_platform.logger,
            "info_once",
            lambda msg, *a, **k: logged.append(msg % a),
        )
        arch_config = MagicMock(total_num_hidden_layers=2)
        arch_config.__getitem__.side_effect = lambda i: SimpleNamespace(
            head_size=head_sizes[i], kv_heads=layer_kv_heads[i]
        )
        model_config = vllm_config.model_config
        model_config.model_arch_config = arch_config
        model_config.architecture = "Gemma4ForConditionalGeneration"
        model_config.get_head_size = lambda: max(head_sizes)
        model_config.get_num_kv_heads = lambda parallel_config, arch_config=None: (
            max(layer_kv_heads) if arch_config is None else arch_config.kv_heads
        )
        model_config.use_mla = False
        vllm_config.attention_config.backend = AttentionBackendEnum.CUSTOM
        vllm_config.cache_config.cache_dtype = "fp8"
        vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = disable_hma

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.kv_cache_layout == expected
        if log_substring is None:
            assert not any("padded" in m for m in logged)
        else:
            assert any(log_substring in m for m in logged)

    @staticmethod
    def _spec_layout_config(**overrides):
        """MTP K=3 at TP8 on a dense (non-hybrid) BF16 model with hd256
        attention. `no_spec=True` drops speculation, for the unpadded-only
        reason."""

        def model(
            layer_head_sizes,
            use_mla=False,
            is_hybrid=False,
            arch=None,
            kv_heads_per_rank=4,
            dtype=torch.bfloat16,
            layer_kv_heads=None,
            is_attention_free=False,
        ):
            # KV heads per rank for each layer; one count for all by default.
            kv_heads = layer_kv_heads or (kv_heads_per_rank,) * len(layer_head_sizes)
            arch_config = MagicMock(total_num_hidden_layers=len(layer_head_sizes))
            arch_config.__getitem__.side_effect = lambda i: SimpleNamespace(
                head_size=layer_head_sizes[i], kv_heads=kv_heads[i]
            )
            return SimpleNamespace(
                use_mla=use_mla,
                is_hybrid=is_hybrid,
                is_attention_free=is_attention_free,
                architecture=arch,
                model_arch_config=arch_config,
                dtype=dtype,
                # ModelConfig collapses differing layers with max().
                get_head_size=lambda: max(layer_head_sizes),
                get_num_kv_heads=lambda parallel_config, arch_config=None: (
                    max(kv_heads) if arch_config is None else arch_config.kv_heads
                ),
            )

        fields = dict(
            method="mtp",
            tp=8,
            draft_tp=8,
            pcp=1,
            dcp=1,
            kv_transfer_config=None,
            kv_offloading_size=None,
            use_mla=False,
            head_sizes=(256, 256),
            draft_head_sizes=(256, 256),
            user_block_size=None,
            is_hybrid=False,
            arch="Qwen3MoeForCausalLM",
            no_spec=False,
            cache_dtype="auto",
            kv_heads_per_rank=4,
            layer_kv_heads=None,
            is_attention_free=False,
            # Still None when the platform asks; vLLM resolves it later.
            disable_hma=None,
        )
        fields.update(overrides)
        return SimpleNamespace(
            model_config=model(
                fields["head_sizes"],
                fields["use_mla"],
                fields["is_hybrid"],
                fields["arch"],
                fields["kv_heads_per_rank"],
                layer_kv_heads=fields["layer_kv_heads"],
                is_attention_free=fields["is_attention_free"],
            ),
            speculative_config=(
                None
                if fields["no_spec"]
                else SimpleNamespace(
                    method=fields["method"],
                    draft_tensor_parallel_size=fields["draft_tp"],
                    draft_model_config=(
                        model(fields["draft_head_sizes"])
                        if fields["draft_head_sizes"] is not None
                        else None
                    ),
                )
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=fields["tp"],
                prefill_context_parallel_size=fields["pcp"],
                decode_context_parallel_size=fields["dcp"],
            ),
            kv_transfer_config=fields["kv_transfer_config"],
            scheduler_config=SimpleNamespace(
                disable_hybrid_kv_cache_manager=fields["disable_hma"]
            ),
            cache_config=SimpleNamespace(
                user_specified_block_size=fields["user_block_size"] is not None,
                block_size=fields["user_block_size"],
                cache_dtype=fields["cache_dtype"],
                kv_offloading_size=fields["kv_offloading_size"],
            ),
        )

    @pytest.mark.parametrize(
        "overrides,tpu_type,prefers",
        [
            ({}, "tpu7x-8", True),
            ({"user_block_size": 256}, "tpu7x-8", True),
            # Measured on v7x only, and an unidentified host is not assumed v7x.
            ({}, "v6e-8", False),
            ({}, None, False),
            ({}, "unknown-8", False),
            # Unmeasured chain drafters stay on HEAD_ALONG_SUBLANE.
            ({"method": "eagle3"}, "tpu7x-8", False),
            ({"method": "eagle"}, "tpu7x-8", False),
            # Block drafters attend non-causally inside the draft block.
            ({"method": "dflash"}, "tpu7x-8", False),
            ({"method": "dspark"}, "tpu7x-8", False),
            ({"method": "ngram"}, "tpu7x-8", False),
            ({"use_mla": True}, "tpu7x-8", False),
            # A tp=1 draft runs the local kernel, which takes no kv_layout.
            ({"tp": 8, "draft_tp": 1}, "tpu7x-8", False),
            ({"tp": 1, "draft_tp": 1}, "tpu7x-8", False),
            ({"pcp": 2}, "tpu7x-8", False),
            ({"dcp": 2}, "tpu7x-8", False),
            ({"kv_transfer_config": object()}, "tpu7x-8", False),
            # vLLM builds kv_transfer_config from this after the platform hook.
            ({"kv_offloading_size": 4.0}, "tpu7x-8", False),
            ({"head_sizes": (64, 64)}, "tpu7x-8", False),
            ({"draft_head_sizes": (64, 64)}, "tpu7x-8", False),
            # get_head_size() reports 256 here; one hd64 draft layer still counts.
            ({"draft_head_sizes": (256, 64)}, "tpu7x-8", False),
            # A dense model's page size is a user --block-size as given.
            ({"user_block_size": 64}, "tpu7x-8", False),
            # The unified pool sizes a hybrid model's blocks in multiples of 128.
            # Off it, vLLM's default block size (64) stands.
            (
                {"is_hybrid": True, "arch": "Qwen3_5MoeForConditionalGeneration"},
                "tpu7x-8",
                True,
            ),
            ({"is_hybrid": True, "arch": "NemotronHForCausalLM"}, "tpu7x-8", False),
            (
                {
                    "is_hybrid": True,
                    "arch": "NemotronHForCausalLM",
                    "user_block_size": 256,
                },
                "tpu7x-8",
                True,
            ),
            # On the unified pool, an FP8 LBHNC page at hd128 and one KV head
            # per rank holds 256 bytes per token, not whole 512-byte granules.
            (
                {
                    "is_hybrid": True,
                    "arch": "Qwen3_5MoeForConditionalGeneration",
                    "head_sizes": (128, 128),
                },
                "tpu7x-8",
                False,
            ),
            # Only pages HEAD_ALONG_SUBLANE pads on heads qualify. FP8 packs 4
            # values per lane, so an odd count per rank pads; BF16, which
            # "auto" resolves to for this model, packs 2.
            ({"kv_heads_per_rank": 3}, "tpu7x-8", True),
            ({"kv_heads_per_rank": 2}, "tpu7x-8", False),
            ({"cache_dtype": "bfloat16"}, "tpu7x-8", False),
            ({"cache_dtype": "auto"}, "tpu7x-8", False),
            # Every layer's page pads to the largest. One padded layer is
            # enough when its page is the largest (3 heads: 2048 bytes per
            # token, 1536 on SEQ_ALONG_LANE pages), but not when an unpadded
            # one is (2 heads: 1024 bytes either way).
            ({"layer_kv_heads": (3, 1)}, "tpu7x-8", True),
            ({"layer_kv_heads": (2, 1)}, "tpu7x-8", False),
            # Pages that do not divide the largest are budgeted as their sum:
            # 3 and 2 heads take 1536 + 1024 bytes per token on SEQ_ALONG_LANE
            # pages, against 2048 (1024 divides it) on HEAD_ALONG_SUBLANE ones.
            ({"layer_kv_heads": (3, 2)}, "tpu7x-8", False),
            # The same holds on HEAD_ALONG_SUBLANE pages: 3072 + 2048 there,
            # against 2304 + 1024 on SEQ_ALONG_LANE pages.
            ({"head_sizes": (384, 512), "layer_kv_heads": (3, 1)}, "tpu7x-8", True),
            # Equal sizes from different shapes are summed twice: 1 head at
            # hd256 and 2 at hd128 give two 512-byte SEQ_ALONG_LANE pages
            # beside a 2304-byte one, 3328 bytes per token in all, against
            # 3072 on HEAD_ALONG_SUBLANE pages, where both small pages divide.
            (
                {"head_sizes": (384, 256, 128), "layer_kv_heads": (3, 1, 2)},
                "tpu7x-8",
                False,
            ),
            # Equal shapes from different head counts count once: 1 and 2 heads
            # at hd384 both pad to one 1536-byte HEAD_ALONG_SUBLANE page, which
            # beside the 1024-byte hd256 page sums to 2560 bytes per token,
            # against 768 + 1536 + 1024 on SEQ_ALONG_LANE pages.
            (
                {"head_sizes": (384, 384, 256), "layer_kv_heads": (1, 2, 2)},
                "tpu7x-8",
                False,
            ),
            # Gemma-like: the padded 1-head hd512 layer holds the largest page
            # (2048 bytes per token, 1024 on SEQ_ALONG_LANE pages), though the
            # whole-model head count (2) does not pad.
            ({"head_sizes": (256, 512), "layer_kv_heads": (2, 1)}, "tpu7x-8", True),
        ],
    )
    def test_seq_along_lane_reason_for_spec(
        self, monkeypatch, overrides, tpu_type, prefers
    ):
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasBatchedRPAAttentionBackend,
            SeqAlongLaneReason,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: tpu_type)
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        # FP8 pages with one KV head per rank pad unless a row overrides them.
        fields = {"cache_dtype": "fp8", "kv_heads_per_rank": 1, **overrides}
        config = self._spec_layout_config(**fields)
        expected = SeqAlongLaneReason.VERIFY if prefers else None
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is (
            expected
        )
        # FLASH_ATTN allocates only HEAD_ALONG_SUBLANE pages.
        assert PallasAttentionBackend.seq_along_lane_reason(config) is None

    def test_seq_along_lane_reason_none_without_spec_or_padding(self, monkeypatch):
        from vllm_torchtpu.layers.adapter.attention import (
            PallasBatchedRPAAttentionBackend,
        )

        # On TPU7x, so the check reaches the no-speculation branch: BF16 pages
        # do not pad, so neither reason applies.
        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        config = self._spec_layout_config(no_spec=True)
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is None

    @pytest.mark.parametrize(
        "overrides,tpu_type,expected",
        [
            # FP8 packs 4 values per lane; an odd per-rank head count pads.
            ({}, "tpu7x-8", "unpadded"),
            ({"kv_heads_per_rank": 3}, "tpu7x-8", "unpadded"),
            # An even per-rank count already divides FP8's packing.
            ({"kv_heads_per_rank": 2}, "tpu7x-8", None),
            # BF16 packs 2 values per lane, so 2 * any head count is even.
            ({"cache_dtype": "bfloat16"}, "tpu7x-8", None),
            # The Beam nightly config: FP8, TP8, 1 KV head per rank, block 256.
            ({"user_block_size": 256}, "tpu7x-8", "unpadded"),
            # The hd64 kernel cannot use SEQ_ALONG_LANE pages.
            ({"head_sizes": (64, 64)}, "tpu7x-8", None),
            # An attention-free model has no KV pages to pad.
            ({"is_attention_free": True}, "tpu7x-8", None),
            # The hard blockers stop the no-speculation path too.
            ({}, "v6e-8", None),
            ({}, None, None),
            ({"pcp": 2}, "tpu7x-8", None),
            ({"dcp": 2}, "tpu7x-8", None),
            ({"kv_transfer_config": object()}, "tpu7x-8", None),
            # vLLM builds kv_transfer_config from this after the platform hook.
            ({"kv_offloading_size": 4.0}, "tpu7x-8", None),
            ({"user_block_size": 64}, "tpu7x-8", None),
            ({"use_mla": True}, "tpu7x-8", None),
            (
                {"is_hybrid": True, "arch": "NemotronHForCausalLM"},
                "tpu7x-8",
                None,
            ),
            (
                {"is_hybrid": True, "arch": "Qwen3_5MoeForConditionalGeneration"},
                "tpu7x-8",
                "unpadded",
            ),
            # The same model at hd128: 256-byte LBHNC pages per token do not
            # fill the unified pool's 512-byte granules.
            (
                {
                    "is_hybrid": True,
                    "arch": "Qwen3_5MoeForConditionalGeneration",
                    "head_sizes": (128, 128),
                },
                "tpu7x-8",
                None,
            ),
        ],
    )
    def test_seq_along_lane_reason_unpadded_without_spec(
        self, monkeypatch, overrides, tpu_type, expected
    ):
        from vllm_torchtpu.layers.adapter.attention import (
            PallasBatchedRPAAttentionBackend,
            SeqAlongLaneReason,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: tpu_type)
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        fields = {"cache_dtype": "fp8", "kv_heads_per_rank": 1, **overrides}
        config = self._spec_layout_config(no_spec=True, **fields)
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is (
            None if expected is None else SeqAlongLaneReason(expected)
        )

    @pytest.mark.parametrize("no_spec", [False, True], ids=["verify", "unpadded"])
    def test_seq_along_lane_reason_none_under_block_major_kv(
        self, monkeypatch, no_spec
    ):
        """The block-major KV bundle allocates HEAD_ALONG_SUBLANE pages, so
        neither reason applies under VLLM_TPU_BLOCK_MAJOR_KV=1."""
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasBatchedRPAAttentionBackend,
            SeqAlongLaneReason,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        monkeypatch.delenv("VLLM_TPU_BLOCK_MAJOR_KV", raising=False)
        config = self._spec_layout_config(
            no_spec=no_spec, cache_dtype="fp8", kv_heads_per_rank=1
        )
        expected = SeqAlongLaneReason.UNPADDED if no_spec else SeqAlongLaneReason.VERIFY
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is (
            expected
        )
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is None
        # The padded-pages log names block-major KV, not an HND layout that
        # the bundle would not allocate, whichever backend keeps the pages.
        for backend in (PallasBatchedRPAAttentionBackend, PallasAttentionBackend):
            remedy = tpu_platform._padded_pages_remedy(config, backend)
            assert "VLLM_TPU_BLOCK_MAJOR_KV" in remedy
            assert "HND" not in remedy

    def test_padded_pages_remedy_names_the_unified_pool_granule(self, monkeypatch):
        """Where the unified pool rejects SEQ_ALONG_LANE pages, the log says
        so instead of suggesting an HND layout that would fail at startup."""
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasBatchedRPAAttentionBackend,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        monkeypatch.delenv("VLLM_TPU_BLOCK_MAJOR_KV", raising=False)
        config = self._spec_layout_config(
            no_spec=True,
            cache_dtype="fp8",
            kv_heads_per_rank=1,
            is_hybrid=True,
            arch="Qwen3_5MoeForConditionalGeneration",
            head_sizes=(128, 128),
        )
        for backend in (PallasBatchedRPAAttentionBackend, PallasAttentionBackend):
            remedy = tpu_platform._padded_pages_remedy(config, backend)
            assert "512-byte granules" in remedy
            assert "HND" not in remedy

    @pytest.mark.parametrize(
        "overrides,named",
        [
            ({"no_spec": True, "user_block_size": 64}, "not --block-size 64"),
            ({"draft_tp": 1}, "tp=1 draft under a tensor parallel size 8 target"),
            ({"draft_head_sizes": (256, 64)}, "draft's head_size 64 kernel"),
        ],
    )
    def test_padded_pages_remedy_names_the_config_gate(
        self, monkeypatch, overrides, named
    ):
        """Where a config gate keeps HEAD_ALONG_SUBLANE pages, the log names
        it instead of an HND layout that config would not run."""
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasBatchedRPAAttentionBackend,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        monkeypatch.delenv("VLLM_TPU_BLOCK_MAJOR_KV", raising=False)
        config = self._spec_layout_config(
            cache_dtype="fp8", kv_heads_per_rank=1, **overrides
        )
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is None
        for backend in (PallasBatchedRPAAttentionBackend, PallasAttentionBackend):
            remedy = tpu_platform._padded_pages_remedy(config, backend)
            assert named in remedy
            assert "HND" not in remedy

    @pytest.mark.parametrize(
        "overrides",
        [
            # A tp=1 target keeps its own kernel for the draft on HND pages.
            {"tp": 1, "draft_tp": 1},
            # Draft-free methods have no draft model and leave
            # draft_tensor_parallel_size unset.
            {"method": "ngram", "draft_tp": None, "draft_head_sizes": None},
        ],
        ids=["tp1_target", "ngram"],
    )
    def test_padded_pages_remedy_keeps_hnd_without_a_config_gate(
        self, monkeypatch, overrides
    ):
        """Speculation that CUSTOM does not switch on its own, but that runs on
        SEQ_ALONG_LANE pages, still gets the HND advice."""
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasBatchedRPAAttentionBackend,
            _seq_along_lane_config_blocker,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        monkeypatch.delenv("VLLM_TPU_BLOCK_MAJOR_KV", raising=False)
        config = self._spec_layout_config(
            cache_dtype="fp8", kv_heads_per_rank=1, **overrides
        )
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is None
        assert _seq_along_lane_config_blocker(config) is None
        for backend in (PallasBatchedRPAAttentionBackend, PallasAttentionBackend):
            remedy = tpu_platform._padded_pages_remedy(config, backend)
            assert "VLLM_KV_CACHE_LAYOUT=HND" in remedy
            assert "local RPA kernel" not in remedy

    def test_kv_offloading_size_blocks_subpage_packing(self, monkeypatch):
        """--kv-offloading-size has no kv_transfer_config yet when the
        platform asks, and the runner will not pack under it."""
        from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

        from vllm_torchtpu.kv_cache_spec_normalizer import _subpage_packing_blocker
        from vllm_torchtpu.layers.adapter import attention
        from vllm_torchtpu.layers.adapter.attention import (
            PallasBatchedRPAAttentionBackend,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        monkeypatch.setattr(
            PallasBatchedRPAAttentionBackend,
            "supports_subpage_packing",
            classmethod(lambda cls: True),
        )
        config = self._spec_layout_config(
            no_spec=True,
            cache_dtype="fp8",
            head_sizes=(128, 512),
            layer_kv_heads=(1, 1),
            kv_offloading_size=4.0,
        )
        assert config.kv_transfer_config is None
        assert (
            _subpage_packing_blocker(
                config, PallasBatchedRPAAttentionBackend, layout=VllmKVCacheLayout.LBNHC
            )
            == "--kv-offloading-size"
        )
        assert attention._subpage_packing_beats_seq_along_lane(config) is False

    def test_subpage_packing_blocker_names_the_layout(self, monkeypatch):
        """The log names the layout, not the enum's dimension order."""
        from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

        from vllm_torchtpu.kv_cache_spec_normalizer import _subpage_packing_blocker
        from vllm_torchtpu.layers.adapter.attention import (
            PallasBatchedRPAAttentionBackend,
        )

        monkeypatch.setattr(
            PallasBatchedRPAAttentionBackend,
            "supports_subpage_packing",
            classmethod(lambda cls: True),
        )
        config = self._spec_layout_config(no_spec=True)
        assert (
            _subpage_packing_blocker(
                config, PallasBatchedRPAAttentionBackend, layout=VllmKVCacheLayout.LBHNC
            )
            == "the LBHNC KV cache layout"
        )

    @pytest.mark.parametrize("subpage_packing", [True, False])
    @pytest.mark.parametrize("gate", ["open", "hma_disabled", "unified_pool"])
    @pytest.mark.parametrize(
        "head_sizes,layer_kv_heads,padded_heads,packing_wins,shrinks",
        [
            # FP8 pages of 512 and 2048 bytes per token: packing pools them.
            # SEQ_ALONG_LANE pages of 256 and 1024 pad both layers to 1024,
            # more than the packed 512.
            ((128, 512), (1, 1), 1, True, True),
            # FP8 pages of 1024 and 2048 bytes per token: packing pools them.
            # SEQ_ALONG_LANE pages of 768 and 1024 do not divide, so each
            # region takes their sum, 1792, more than the packed 1024.
            ((128, 512), (3, 1), 1, True, True),
            # Gemma-4-26B at TP8. FP8 pages of 1024 and 2048 bytes per token:
            # packing would pool them, but SEQ_ALONG_LANE pages of 512 and
            # 1024 pad both layers to 1024, no larger than either packed page.
            ((256, 512), (1, 1), 1, False, True),
            # Only the global layer pads: the whole-model count, max(4, 1),
            # is even (Gemma-4-26B at TP2). Both pages come out at 2048
            # bytes per token, so packing has nothing to pool, and
            # SEQ_ALONG_LANE pages would shrink only the global ones.
            ((256, 512), (4, 1), 1, False, False),
            # Pages of 3072 and 2048 bytes per token: 3:2, so they do not
            # pool. SEQ_ALONG_LANE pages would be 2304 and 1024. Neither
            # layout's pages divide, so each region takes their sum: 3328
            # bytes per token on SEQ_ALONG_LANE pages, against 5120.
            ((384, 512), (3, 1), 1, False, True),
        ],
    )
    def test_seq_along_lane_reason_keeps_subpage_packing(
        self,
        monkeypatch,
        subpage_packing,
        gate,
        head_sizes,
        layer_kv_heads,
        padded_heads,
        packing_wins,
        shrinks,
    ):
        """SEQ_ALONG_LANE pages turn sub-page packing off, so "unpadded"
        applies only where packing would not run or would leave no layer's
        page below what a layer region takes on SEQ_ALONG_LANE pages."""
        from vllm_torchtpu.layers.adapter import attention
        from vllm_torchtpu.layers.adapter.attention import (
            PallasBatchedRPAAttentionBackend,
            SeqAlongLaneReason,
        )

        monkeypatch.setattr("vllm_torchtpu.tpu_info.get_tpu_type", lambda: "tpu7x-8")
        monkeypatch.setattr(
            PallasBatchedRPAAttentionBackend,
            "supports_subpage_packing",
            classmethod(lambda cls: subpage_packing),
        )
        if gate == "unified_pool":
            monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
        else:
            monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        config = self._spec_layout_config(
            no_spec=True,
            cache_dtype="fp8",
            head_sizes=head_sizes,
            layer_kv_heads=layer_kv_heads,
            disable_hma=True if gate == "hma_disabled" else None,
        )
        assert attention._padded_kv_heads_per_rank(config) == padded_heads
        assert attention._padded_kv_heads_costing_capacity(config) == (
            padded_heads if shrinks else None
        )
        kept = subpage_packing and packing_wins and gate == "open"
        assert attention._subpage_packing_beats_seq_along_lane(config) is kept
        expected = SeqAlongLaneReason.UNPADDED if shrinks and not kept else None
        assert PallasBatchedRPAAttentionBackend.seq_along_lane_reason(config) is (
            expected
        )
        # What the padded-pages log says when CUSTOM keeps those pages.
        remedy = tpu_platform._padded_pages_remedy(
            config, PallasBatchedRPAAttentionBackend
        )
        assert ("sub-page packing" in remedy) is kept

    @pytest.mark.parametrize(
        "model,tp,padded_heads,page_sizes,seq_page_sizes,costly",
        [
            # Every layer has one KV head per rank at hd128: 2 -> 4 heads.
            ("Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", 8, 1, [512], [256], True),
            ("Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", 2, None, [512], [512], False),
            # Hybrid: the GDN layers carry no per-layer attention overrides,
            # so every layer reads the attention layers' heads.
            ("Qwen/Qwen3.5-35B-A3B-FP8", 8, 1, [1024], [512], True),
            # Sliding layers 4 heads per rank at hd256, global layers 1 at
            # hd512: only the global pages pad, and both come to 2048 bytes
            # (two shapes, so two pages), so SEQ_ALONG_LANE pages leave the
            # largest page at 2048.
            (
                "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic",
                2,
                1,
                [2048, 2048],
                [1024, 2048],
                False,
            ),
            (
                "RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic",
                8,
                1,
                [1024, 2048],
                [512, 1024],
                True,
            ),
        ],
    )
    def test_padded_heads_and_page_sizes_on_real_configs(
        self, model, tp, padded_heads, page_sizes, seq_page_sizes, costly
    ):
        """The per-layer reads go through vLLM's own ModelConfig and its
        per-layer arch configs, not a stub."""
        from vllm.config import ModelConfig
        from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

        from vllm_torchtpu.layers.adapter import attention

        config = SimpleNamespace(
            model_config=ModelConfig(model=model, skip_tokenizer_init=True),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
            cache_config=SimpleNamespace(cache_dtype="fp8"),
        )
        assert attention._padded_kv_heads_per_rank(config) == padded_heads
        # One entry per distinct page shape, in no particular order.
        assert (
            sorted(attention._attention_page_sizes(config, VllmKVCacheLayout.LBNHC))
            == page_sizes
        )
        assert (
            sorted(attention._attention_page_sizes(config, VllmKVCacheLayout.LBHNC))
            == seq_page_sizes
        )
        assert attention._padded_kv_heads_costing_capacity(config) == (
            padded_heads if costly else None
        )

    def test_move_seq_along_lane_first_reorders_stably(self):
        assert tpu_platform._move_seq_along_lane_first(["LBNHC", "LBHNC"]) == [
            "LBHNC",
            "LBNHC",
        ]
        # Each group keeps its own order, which an alphabetical sort would not.
        assert tpu_platform._move_seq_along_lane_first(
            ["LBNHC", "BLNHC", "LBHNC", "BLHNC"]
        ) == ["LBHNC", "BLHNC", "LBNHC", "BLNHC"]

    def test_move_seq_along_lane_first_adds_nothing(self):
        # A backend whose own `supported_kv_cache_layouts()` offers no LBHNC
        # (FLASH_ATTN's offers LBNHC, or BLNHC under block-major KV) must not
        # get it.
        assert tpu_platform._move_seq_along_lane_first(["LBNHC"]) == ["LBNHC"]

    @patch.dict("os.environ", {"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "0"})
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_hybrid_apc_without_pool(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        # Opting out of the pool leaves align mode with no seed copies, so a
        # prefix-cache hit would restore no Mamba state at all.
        vllm_config.model_config.is_hybrid = True
        vllm_config.model_config.architecture = "Qwen3_5ForConditionalGeneration"
        vllm_config.cache_config.block_size = 256
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.cache_config.mamba_cache_mode = "align"

        with pytest.raises(NotImplementedError, match="unified KV pool"):
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("enable_prefix_caching", "connector", "should_raise"),
        [
            (True, None, True),
            (False, None, False),
            (True, "DecodeBenchConnector", False),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_attention_free_apc(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        enable_prefix_caching,
        connector,
        should_raise,
    ):
        vllm_config.model_config.is_attention_free = True
        vllm_config.cache_config.block_size = 16
        vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
        if connector is not None:
            vllm_config.kv_transfer_config = KVTransferConfig(
                kv_connector=connector, kv_role="kv_both"
            )

        if should_raise:
            with pytest.raises(
                NotImplementedError,
                match=(
                    "Prefix caching on attention-free models is not yet "
                    "supported on TPU; run with --no-enable-prefix-caching"
                ),
            ):
                TpuPlatform.check_and_update_config(vllm_config)
        else:
            TpuPlatform.check_and_update_config(vllm_config)

    @patch.dict("os.environ", {"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "0"})
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_decode_bench_allows_hybrid_apc_without_pool(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        vllm_config.model_config.is_hybrid = True
        vllm_config.model_config.architecture = "KimiK3ForConditionalGeneration"
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="DecodeBenchConnector", kv_role="kv_both"
        )

        TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        "connector_name",
        [
            "DecodeBenchConnector",
            "TPUConnector",
            "TPURaidenConnector",
            "TPUMultiConnector",
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_accepts_tpu_disagg_connectors(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        connector_name,
        raiden_pd_env,
    ):
        if connector_name in ("TPUConnector", "TPURaidenConnector"):
            raiden_pd_env(TPU_RAIDEN_QWEN35_ADMISSION="1")
            vllm_config.parallel_config.prefill_context_parallel_size = 4
            vllm_config.compilation_config.compile_sizes = [512]
            kv_role = "kv_producer"
        else:
            raiden_pd_env(TPU_USE_RAIDEN_KV_CACHE_MANAGER=None)
            kv_role = "kv_both"
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector=connector_name, kv_role=kv_role
        )
        if connector_name == "TPUMultiConnector":
            vllm_config.kv_transfer_config.kv_connector_extra_config = {
                "connectors": [
                    {
                        "kv_connector": "DecodeBenchConnector",
                        "kv_role": "kv_both",
                    }
                ]
            }
        vllm_config.cache_config.block_size = 16

        TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        (
            "connector_name",
            "extra_config",
            "env",
            "architecture",
            "pcp_size",
            "match",
        ),
        [
            pytest.param(
                "TPURaidenConnector",
                {"use_raiden_connector": True},
                {"TPU_RAIDEN_QWEN35_ADMISSION": "1"},
                None,
                4,
                r"kv_connector_extra_config\['use_raiden_connector'\] has been "
                r"removed",
                id="use_raiden_connector",
            ),
            pytest.param(
                "TPUConnector",
                {"use_raiden_connector": False},
                {"TPU_RAIDEN_QWEN35_ADMISSION": "1"},
                None,
                4,
                r"kv_connector_extra_config\['use_raiden_connector'\] has been "
                r"removed",
                id="use_raiden_connector_alias",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {
                    "TPU_USE_RAIDEN_CONNECTOR": "0",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                },
                None,
                4,
                r"TPU_USE_RAIDEN_CONNECTOR has been removed",
                id="removed_use_raiden_connector_env",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {
                    "TPU_SIDE_CHANNEL_PORT": "9600",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                },
                None,
                4,
                r"TPU_SIDE_CHANNEL_PORT has been removed",
                id="removed_side_channel_port_env",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {
                    "TPU_KV_SHM_POOL_GB": "128",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                },
                None,
                4,
                r"TPU_KV_SHM_POOL_GB has been removed",
                id="removed_shm_pool_gb_env",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {
                    "TPU_KV_RESHARD_TRANSPORT": "zmq",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                },
                None,
                4,
                r"Valid options: \['raiden'\]",
                id="zmq_transport",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {
                    "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "0",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                },
                None,
                4,
                r"requires TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 and one of",
                id="cache_manager_disabled",
            ),
            pytest.param(
                "TPUConnector",
                {},
                {},
                None,
                4,
                r"requires TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 and one of",
                id="no_admission_flag",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                    "TPU_RAIDEN_GLM_ADMISSION": "1",
                },
                None,
                4,
                r"mutually exclusive",
                id="multiple_admission_flags",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {"TPU_RAIDEN_QWEN35_ADMISSION": "1"},
                None,
                1,
                r"Raiden Qwen3\.5 admission topology",
                id="qwen35_invalid_tp1_pcp1_topology",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {"TPU_RAIDEN_KIMIK3_ADMISSION": "1"},
                "Qwen3_5MoeForConditionalGeneration",
                1,
                r"TPU_RAIDEN_KIMIK3_ADMISSION requires "
                r"KimiK3ForConditionalGeneration or KimiLinearForCausalLM",
                id="kimi_flag_on_non_kimi_model",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {"TPU_RAIDEN_QWEN35_ADMISSION": "1"},
                "KimiK3ForConditionalGeneration",
                4,
                r"Kimi K3 requires TPU_RAIDEN_KIMIK3_ADMISSION=1",
                id="non_kimi_flag_on_kimi_model",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {
                    "TPU_RAIDEN_DSV4_ADMISSION": "1",
                    "TPU_RAIDEN_TRANSFER_PARALLELISM": "1",
                },
                None,
                4,
                r"Raiden DSv4 admission supports DP attention only",
                id="dsv4_with_context_parallel_prefill",
            ),
            pytest.param(
                "TPURaidenConnector",
                {},
                {"TPU_RAIDEN_DSV4_ADMISSION": "1"},
                None,
                1,
                r"TPU_RAIDEN_TRANSFER_PARALLELISM=1",
                id="dsv4_with_default_transfer_parallelism",
            ),
            pytest.param(
                "TPUMultiConnector",
                {
                    "connectors": [
                        {
                            "kv_connector": "TPURaidenConnector",
                            "kv_role": "kv_producer",
                            "kv_connector_extra_config": {
                                "use_raiden_connector": True,
                            },
                        }
                    ]
                },
                {"TPU_RAIDEN_QWEN35_ADMISSION": "1"},
                None,
                4,
                r"kv_connector_extra_config\['use_raiden_connector'\] has been "
                r"removed",
                id="multi_child_use_raiden_connector",
            ),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_invalid_raiden_pd_config(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        raiden_pd_env,
        connector_name,
        extra_config,
        env,
        architecture,
        pcp_size,
        match,
    ):
        """Stale ZMQ-era or incomplete Raiden P/D settings fail in the platform
        config hook, before the executor spends minutes loading weights."""
        raiden_pd_env(**env)
        vllm_config.parallel_config.prefill_context_parallel_size = pcp_size
        if pcp_size > 1:
            vllm_config.compilation_config.compile_sizes = [512]
        if architecture is not None:
            vllm_config.model_config.architecture = architecture
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector=connector_name,
            kv_role="kv_producer",
            kv_connector_extra_config=extra_config,
        )
        vllm_config.cache_config.block_size = 16

        with pytest.raises(ValueError, match=match):
            TpuPlatform.check_and_update_config(vllm_config)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_validates_raiden_child_of_multi_connector(
        self, mock_prepare_env, mock_apply_patches, vllm_config, raiden_pd_env
    ):
        """A Raiden P/D child inside TPUMultiConnector is validated too."""
        raiden_pd_env(TPU_USE_RAIDEN_KV_CACHE_MANAGER="0")
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="TPUMultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "TPUConnector", "kv_role": "kv_producer"}
                ]
            },
        )
        vllm_config.cache_config.block_size = 16

        with pytest.raises(
            ValueError, match=r"requires TPU_USE_RAIDEN_KV_CACHE_MANAGER=1"
        ):
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("compile_sizes", "shapes_type", "expected_type"),
        [
            # Size 1 under backed shapes would crash in PiecewiseBackend.
            (
                [1, 16],
                DynamicShapesType.BACKED,
                DynamicShapesType.BACKED_SIZE_OBLIVIOUS,
            ),
            ([16, 32], DynamicShapesType.BACKED, DynamicShapesType.BACKED),
            # A user-chosen non-backed type is never overridden.
            ([1, 16], DynamicShapesType.UNBACKED, DynamicShapesType.UNBACKED),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_dynamic_shapes_for_compile_size_1(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        compile_sizes,
        shapes_type,
        expected_type,
    ):
        vllm_config.compilation_config.compile_sizes = compile_sizes
        vllm_config.scheduler_config.max_num_batched_tokens = max(compile_sizes)
        vllm_config.compilation_config.dynamic_shapes_config.type = shapes_type

        TpuPlatform.check_and_update_config(vllm_config)

        assert (
            vllm_config.compilation_config.dynamic_shapes_config.type == expected_type
        )

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_budget_above_compile_sizes(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        # A step of up to 2048 tokens would have no compile size to pad to.
        vllm_config.scheduler_config.max_num_batched_tokens = 2048

        with pytest.raises(ValueError, match=r"--max-num-batched-tokens \(2048\)"):
            TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.scheduler_config.max_num_batched_tokens == 2048
        assert vllm_config.scheduler_config.max_num_scheduled_tokens is None

    @pytest.mark.parametrize(
        "compile_sizes",
        [["cudagraph_capture_sizes"], [16, "cudagraph_capture_sizes"]],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_string_compile_sizes(
        self, mock_prepare_env, mock_apply_patches, vllm_config, compile_sizes
    ):
        # TPU never expands vLLM's "cudagraph_capture_sizes" placeholder.
        vllm_config.compilation_config.compile_sizes = compile_sizes

        with pytest.raises(ValueError, match="compile_sizes entries must be integers"):
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("linear", "max_model_len", "added"),
        [
            (False, 32768, []),
            # budget/32 = 64 rows would be 23 buckets above budget/4; the
            # step widens to 4 * 64 to stay within seven.
            (True, 32768, [768, 1280, 1536, 1792]),
            # Up to the longest prompt pass, 1000 + 8 rounded up to 1024:
            # eight 64-row buckets, so 128 rows.
            (True, 1000, [640, 768, 896]),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_linear_token_buckets(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        linear,
        max_model_len,
        added,
    ):
        monkeypatch.setenv("TPU_TOKEN_BUCKET_LINEAR", "1" if linear else "0")
        vllm_config.compilation_config.compile_sizes = None
        vllm_config.model_config.max_model_len = max_model_len
        vllm_config.scheduler_config.max_num_batched_tokens = 2048
        vllm_config.scheduler_config.max_num_seqs = 8

        TpuPlatform.check_and_update_config(vllm_config)

        ladder = [16, 32, 64, 128, 256, 512, 1024, 2048]
        assert vllm_config.compilation_config.compile_sizes == sorted(ladder + added)

    def test_linear_token_step_at_the_served_budget(self):
        paddings = tpu_platform._get_linear_token_paddings(16384, 262144 + 8)

        assert paddings == list(range(6144, 16385, 2048))

    def test_linear_token_buckets_for_tp8_qwen35_mtp(self):
        # The TP8 Qwen3.5 recipe: 16384-token budget, max_model_len 10240,
        # 64 seqs. 512-row buckets were 13 (4608..10752) and OOMed the
        # 512 GiB pod precompiling under MTP; 1024 rows keep it to seven,
        # six of them new beside the power-of-two 8192.
        paddings = tpu_platform._get_linear_token_paddings(16384, 10240 + 64)

        assert paddings == list(range(5120, 11265, 1024))

    @pytest.mark.parametrize("budget", [256, 2048, 8192, 16384, 65536])
    def test_linear_token_buckets_are_capped(self, budget):
        for longest_pass in range(16, 4 * budget, max(1, budget // 61)):
            paddings = tpu_platform._get_linear_token_paddings(budget, longest_pass)

            assert len(paddings) <= tpu_platform._MAX_LINEAR_BUCKETS
            assert all(budget // 4 < p <= budget for p in paddings)

    @pytest.mark.parametrize(
        ("is_hybrid", "pool_env", "expect_error"),
        [
            # Hybrid CPU offloading transfers whole pool rows; without the
            # unified block pool there is no uniform per-block row to copy.
            (True, False, True),
            (True, True, False),
            # Dense offloading works on either layout.
            (False, True, False),
            (False, False, False),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_gates_hybrid_offloading_on_pool(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        is_hybrid,
        pool_env,
        expect_error,
    ):
        vllm_config.model_config.is_hybrid = is_hybrid
        vllm_config.cache_config.block_size = 256
        vllm_config.cache_config.cache_dtype = "auto"
        if is_hybrid:
            # Prefix caching stays off: hybrid APC without the pool is
            # rejected earlier, by its own gate, and would mask this one.
            vllm_config.cache_config.mamba_cache_mode = "align"
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="TPURaidenOffloadingConnector", kv_role="kv_both"
        )

        if pool_env:
            monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
        else:
            monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)

        with patch(
            "vllm_torchtpu.platforms.tpu_platform.update_tpu_block_size_and_slot_config"
        ):
            if expect_error:
                with pytest.raises(ValueError, match="unified block\\s+pool"):
                    TpuPlatform.check_and_update_config(vllm_config)
            else:
                TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("model_dtype", "lora_dtype"),
        [
            # vLLM resolves lora_dtype "auto" to the model dtype.
            (torch.float16, torch.float16),
            (torch.float32, torch.float32),
            # Set by hand to a dtype other than the model dtype.
            (torch.float32, torch.float16),
            # Set by hand to the dtype the model runs in on TPU.
            (torch.float16, torch.bfloat16),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_runs_lora_in_bfloat16(
        self, mock_prepare_env, mock_apply_patches, vllm_config, model_dtype, lora_dtype
    ):
        """The TPU runs a float16 or float32 model in bfloat16; its LoRA weights
        must follow, or the first forward fails on the LoRA dtype check."""
        vllm_config.model_config.dtype = model_dtype
        vllm_config.model_config.is_moe = False
        vllm_config.lora_config = LoRAConfig(lora_dtype=lora_dtype)

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.model_config.dtype == torch.bfloat16
        assert vllm_config.lora_config.lora_dtype == torch.bfloat16

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_rejects_unsupported_lora(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        vllm_config.model_config.is_moe = False
        vllm_config.lora_config = LoRAConfig(
            lora_dtype=torch.bfloat16, fully_sharded_loras=True
        )

        with pytest.raises(ValueError, match="LoRA on TPU"):
            TpuPlatform.check_and_update_config(vllm_config)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_language_model_only_multimodal_keeps_chunked_mm_input(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        vllm_config.model_config.multimodal_config = SimpleNamespace(
            language_model_only=True, limit_per_prompt={"image": 1}
        )
        vllm_config.cache_config.block_size = 16
        vllm_config.scheduler_config.is_multimodal_model = True
        vllm_config.scheduler_config.disable_chunked_mm_input = False

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.scheduler_config.disable_chunked_mm_input is False

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_multimodal_keeps_chunked_mm_input(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        vllm_config.model_config.multimodal_config = SimpleNamespace(
            language_model_only=False, limit_per_prompt={"image": 1}
        )
        vllm_config.cache_config.block_size = 16
        vllm_config.scheduler_config.is_multimodal_model = True
        vllm_config.scheduler_config.disable_chunked_mm_input = False

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.scheduler_config.disable_chunked_mm_input is False

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_validates_pooled_qwen_gdn_pcp_interleave(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
    ):
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
        vllm_config.model_config.architecture = "Qwen3_5ForConditionalGeneration"
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.is_multimodal_model = True
        vllm_config.model_config.multimodal_config = SimpleNamespace(
            language_model_only=True
        )
        vllm_config.model_config.runner_type = "generate"
        vllm_config.model_config.get_head_size.return_value = 128
        vllm_config.cache_config.block_size = 256
        vllm_config.compilation_config.compile_sizes = [16, 32, 512]
        vllm_config.parallel_config.prefill_context_parallel_size = 4
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.parallel_config.is_moe_model = False
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.speculative_config = None
        vllm_config.lora_config = None
        vllm_config.kv_transfer_config = None

        with pytest.raises(ValueError, match="multiple of 16"):
            TpuPlatform.check_and_update_config(vllm_config)

        vllm_config.parallel_config.cp_kv_cache_interleave_size = 128
        TpuPlatform.check_and_update_config(vllm_config)

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_default_compile_sizes_cover_512_interleaved_pcp(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
    ):
        vllm_config.model_config.architecture = "LlamaForCausalLM"
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.is_multimodal_model = False
        vllm_config.model_config.multimodal_config = None
        vllm_config.model_config.runner_type = "generate"
        vllm_config.model_config.get_head_size.return_value = 128
        vllm_config.cache_config.block_size = 256
        vllm_config.compilation_config.compile_sizes = None
        vllm_config.scheduler_config.max_num_batched_tokens = 256
        vllm_config.scheduler_config.max_num_scheduled_tokens = None
        vllm_config.parallel_config.prefill_context_parallel_size = 4
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.parallel_config.is_moe_model = False
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 128
        vllm_config.speculative_config = None
        vllm_config.lora_config = None
        vllm_config.kv_transfer_config = None

        TpuPlatform.check_and_update_config(vllm_config)
        assert 512 in vllm_config.compilation_config.compile_sizes

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_default_compile_sizes_mla_pcp_large_seqs(
        self, mock_prepare_env, mock_apply_patches, vllm_config
    ):
        vllm_config.model_config.use_mla = True
        vllm_config.model_config.hf_text_config = SimpleNamespace(index_topk=2048)
        vllm_config.model_config.max_model_len = 8192
        vllm_config.compilation_config.compile_sizes = None
        vllm_config.scheduler_config.max_num_batched_tokens = 2048
        vllm_config.scheduler_config.max_num_seqs = 1024
        vllm_config.parallel_config.prefill_context_parallel_size = 4
        vllm_config.parallel_config.decode_context_parallel_size = 4
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 4

        TpuPlatform.check_and_update_config(vllm_config)
        assert 2048 in vllm_config.compilation_config.compile_sizes

    @pytest.mark.parametrize(
        ("initial_cls", "expected_cls"),
        [
            ("auto", "vllm_torchtpu.worker.tpu_worker.TPUWorker"),
            # A caller's choice (--worker-cls, or the stage worker vllm-omni
            # resolves before this hook runs) is kept.
            ("pkg.custom_worker.CustomWorker", "pkg.custom_worker.CustomWorker"),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_resolves_only_auto_worker_cls(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        initial_cls,
        expected_cls,
    ):
        vllm_config.cache_config.block_size = 16
        vllm_config.parallel_config.worker_cls = initial_cls

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.parallel_config.worker_cls == expected_cls

    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_check_and_update_config_disables_nccl_for_dp_sync(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
    ):
        for var in (
            "TORCH_TPU_DP_SIZE",
            "TORCH_TPU_DP_MASTER_ADDR",
            "TORCH_TPU_DP_MASTER_PORT",
        ):
            # Set before deleting so monkeypatch also removes vars that started unset.
            monkeypatch.setenv(var, "")
            monkeypatch.delenv(var)
        vllm_config.cache_config.block_size = 16
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.parallel_config.data_parallel_size = 2
        vllm_config.parallel_config.data_parallel_size_local = 2
        vllm_config.parallel_config.data_parallel_master_ip = ""
        vllm_config.parallel_config.enable_expert_parallel = False
        vllm_config.parallel_config.disable_nccl_for_dp_synchronization = False

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.parallel_config.disable_nccl_for_dp_synchronization is True

    @pytest.mark.parametrize(
        ("initial_cls", "expected_cls"),
        [
            (None, "vllm_torchtpu.core.tpu_scheduler.TpuDpScheduler"),
            (
                "vllm_torchtpu.core.experimental.srpt_prefill_scheduler.SrptPrefillScheduler",
                "vllm_torchtpu.core.experimental.srpt_prefill_scheduler.SrptPrefillScheduler",
            ),
        ],
    )
    @patch("vllm_torchtpu.patch_registry.apply")
    @patch(
        "vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env"
    )
    def test_dp_sched_respects_custom_scheduler_cls(
        self,
        mock_prepare_env,
        mock_apply_patches,
        vllm_config,
        monkeypatch,
        initial_cls,
        expected_cls,
    ):
        monkeypatch.setattr(tpu_platform.envs, "DP_SCHED_ENABLED", True)
        vllm_config.cache_config.block_size = 16
        vllm_config.parallel_config.data_parallel_size = 2
        vllm_config.parallel_config.data_parallel_size_local = 2
        vllm_config.parallel_config.data_parallel_master_ip = ""
        vllm_config.scheduler_config.scheduler_cls = initial_cls

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.scheduler_config.scheduler_cls == expected_cls

    def test_get_tpu_multihost_topology(self, monkeypatch):
        # Test env override via TORCH_TPU_TOPOLOGY
        monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "4,4,1")
        assert get_tpu_multihost_topology(16) == "4,4,1"
        monkeypatch.delenv("TORCH_TPU_TOPOLOGY", raising=False)

        # Test syntax normalization ('AxBxC' -> 'A,B,C')
        monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "4x4x1")
        assert get_tpu_multihost_topology(16) == "4,4,1"
        monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "8x16x1")
        assert get_tpu_multihost_topology(128) == "8,16,1"
        monkeypatch.delenv("TORCH_TPU_TOPOLOGY", raising=False)

        # Test 2D torus fallback map lookup (v6e / v5e)
        assert get_tpu_multihost_topology(16, device_name="TPU v6e") == "4,4,1"
        assert get_tpu_multihost_topology(32, device_name="TPU v5e") == "4,8,1"
        assert get_tpu_multihost_topology(64, device_name="TPU v6e") == "8,8,1"

        # Test 3D torus fallback map lookup (v4 / v5p), where megacore
        # presents both cores of a chip as one device.
        assert get_tpu_multihost_topology(16, device_name="TPU v4") == "2,2,4,2"
        assert get_tpu_multihost_topology(32, device_name="TPU v5p") == "2,4,4,2"
        assert get_tpu_multihost_topology(64, device_name="TPU v4") == "4,4,4,2"
        assert get_tpu_multihost_topology(128, device_name="TPU v5p") == "4,4,8,2"
        assert get_tpu_multihost_topology(256, device_name="TPU v4") == "4,8,8,2"

        # Test dual-device 3D torus lookup (v7x / Ironwood): single-host 2x2x1
        # (8 devices) plus the v4 / v5p meshes at twice the world size (two
        # devices per chip). Both spellings of the device name and the default
        # TpuPlatform.get_device_name() fallback have to select this map.
        assert get_tpu_multihost_topology(8, device_name="TPU v7x") == "2,2,1,2"
        assert get_tpu_multihost_topology(8, device_name="TPU7x") == "2,2,1,2"
        monkeypatch.setattr(TpuPlatform, "get_device_name", lambda: "TPU v7")
        assert get_tpu_multihost_topology(8) == "2,2,1,2"
        assert get_tpu_multihost_topology(16, device_name="TPU v7") == "2,2,2,2"
        assert get_tpu_multihost_topology(32, device_name="TPU7x") == "2,2,4,2"
        assert get_tpu_multihost_topology(64, device_name="TPU v7x") == "2,4,4,2"
        assert get_tpu_multihost_topology(512, device_name="TPU v7") == "4,8,8,2"

        # Test TPU v8i lookup.
        assert get_tpu_multihost_topology(4, device_name="TPU v8i") == "4,1,1"
        assert get_tpu_multihost_topology(8, device_name="TPU8i") == "4,2,1"
        assert get_tpu_multihost_topology(16, device_name="TPU v8i") == "4,4,1"
        assert get_tpu_multihost_topology(32, device_name="TPU v8i") == "4,8,1"
        assert get_tpu_multihost_topology(64, device_name="TPU8i") == "4,8,2"
        assert get_tpu_multihost_topology(1024, device_name="TPU v8i") == "4,8,32"

        # A mesh must describe exactly as many devices as were asked for,
        # otherwise the slice builder sizes its worker address list against a
        # world that does not exist. Devices per chip is what separates the
        # maps, so it is what the invariant is parameterized on.
        for topo_map, devices_per_chip in (
            (TPU_2D_TORUS_MULTIHOST_TOPOLOGY_MAP, 1),
            (TPU_3D_TORUS_MULTIHOST_TOPOLOGY_MAP, 1),
            (TPU_3D_TORUS_DUAL_DEVICE_TOPOLOGY_MAP, 2),
            (TPU_8I_MULTIHOST_TOPOLOGY_MAP, 1),
        ):
            for world_size, topo in topo_map.items():
                dims = [int(d) for d in topo.split(",")]
                # For 4D torus topologies, the trailing T dimension is cores per chip,
                # never devices. For 3-tuple topologies (2D Torus X,Y,T and TPU v8i),
                # total chips is the full product.
                chips = math.prod(dims[:-1]) if len(dims) == 4 else math.prod(dims)
                assert chips * devices_per_chip == world_size

        # Test ValueError on unsupported device counts
        with pytest.raises(ValueError, match="Cannot find topology for 10 devices"):
            get_tpu_multihost_topology(10, device_name="TPU v6e")

    @pytest.mark.parametrize(
        "raw_kind,expected_name",
        [
            ("TPU v5p", "TPU v5p"),
            ("TPU v5e", "TPU v5e"),
            ("TPU v6e", "TPU v6e"),
            ("TPU7x", "TPU v7"),
            ("TPU8i", "TPU v8i"),
            ("TPU v8i", "TPU v8i"),
        ],
    )
    @patch("jax.local_devices")
    def test_get_device_name(self, mock_devices, raw_kind, expected_name):
        """Tests get_device_name across TPU generations."""
        mock_dev = MagicMock()
        mock_dev.device_kind = raw_kind
        mock_devices.return_value = [mock_dev]

        from vllm_torchtpu.utils import get_device_name

        assert get_device_name() == expected_name


class TestPhasedProfilingConfigValidation:
    """Both mistakes here yield a run that looks healthy and writes no
    traces, so they are rejected at startup rather than ignored."""

    @staticmethod
    def _config(additional_config=None, torch_profiler_dir=""):
        vllm_config = MagicMock()
        vllm_config.additional_config = additional_config or {}
        vllm_config.profiler_config.torch_profiler_dir = torch_profiler_dir
        return vllm_config

    def test_legacy_additional_config_key_is_rejected(self):
        with pytest.raises(AssertionError, match="USE_PHASED_PROFILER"):
            _validate_phased_profiling_config(
                self._config({"phased_profiling_dir": "/tmp/phased"})
            )

    def test_phased_without_a_trace_dir_is_rejected(self, monkeypatch):
        monkeypatch.setenv("USE_PHASED_PROFILER", "true")

        with pytest.raises(AssertionError, match="nowhere to write traces"):
            _validate_phased_profiling_config(self._config())

    def test_phased_with_a_trace_dir_passes(self, monkeypatch):
        monkeypatch.setenv("USE_PHASED_PROFILER", "true")

        _validate_phased_profiling_config(
            self._config(torch_profiler_dir="/tmp/phased")
        )

    def test_unprofiled_run_passes(self, monkeypatch):
        monkeypatch.delenv("USE_PHASED_PROFILER", raising=False)

        _validate_phased_profiling_config(self._config())


class TestLoRAConfigValidation:
    """LoRA runs on a dense generative model with no speculative decoding, on
    one chip or with tensor parallelism; any other setting is rejected at
    startup, by name."""

    @staticmethod
    def _config(
        *,
        is_moe=False,
        is_hybrid=False,
        runner_type="generate",
        speculative_config=None,
        lora=None,
        model=None,
        **parallel,
    ):
        # By the time the platform hook runs, verify_with_model_config has
        # resolved lora_dtype "auto" to the model dtype.
        lora = {"lora_dtype": torch.bfloat16, **(lora or {})}
        return SimpleNamespace(
            lora_config=LoRAConfig(**lora),
            model_config=SimpleNamespace(
                is_moe=is_moe,
                is_hybrid=is_hybrid,
                runner_type=runner_type,
                dtype=torch.bfloat16,
                **(model or {}),
            ),
            parallel_config=ParallelConfig(**parallel),
            speculative_config=speculative_config,
        )

    @pytest.mark.parametrize(
        "lora", [{}, {"default_mm_loras": {"image": "/adapters/image"}}]
    )
    def test_single_chip_dense_model_passes(self, lora):
        _validate_lora_config(self._config(lora=lora))

    def test_tensor_parallel_dense_model_passes(self):
        _validate_lora_config(self._config(tensor_parallel_size=4))

    @pytest.mark.parametrize(("tp_size", "padded"), [(1, False), (4, False), (8, True)])
    def test_padded_query_heads_are_rejected(self, tp_size, padded):
        """Qwen2.5-7B has 28 query heads and 4 KV heads, which the model's
        config hook pads at TP=8."""
        config = self._config(
            tensor_parallel_size=tp_size,
            model={
                "model_arch_config": SimpleNamespace(total_num_attention_heads=28),
                "get_total_num_kv_heads": lambda: 4,
            },
        )
        update_gqa_head_padding_config(config.model_config, config.parallel_config)

        if not padded:
            _validate_lora_config(config)
            return
        with pytest.raises(
            ValueError, match="tensor_parallel_size that pads the query heads"
        ):
            _validate_lora_config(config)

    def test_single_chip_hybrid_model_passes(self):
        _validate_lora_config(self._config(is_hybrid=True))

    def test_without_lora_nothing_is_checked(self):
        config = self._config(tensor_parallel_size=2)
        config.lora_config = None

        _validate_lora_config(config)

    @pytest.mark.parametrize(
        "kwargs,setting",
        [
            ({"data_parallel_size": 2}, "data_parallel_size > 1"),
            ({"pipeline_parallel_size": 2}, "pipeline_parallel_size > 1"),
            (
                {"prefill_context_parallel_size": 2},
                "prefill_context_parallel_size > 1",
            ),
            # DCP has to divide TP.
            (
                {"tensor_parallel_size": 2, "decode_context_parallel_size": 2},
                "decode_context_parallel_size > 1",
            ),
            ({"speculative_config": object()}, "speculative decoding"),
            (
                {"tensor_parallel_size": 2, "is_hybrid": True},
                "tensor_parallel_size > 1 on a hybrid model",
            ),
            ({"is_moe": True}, "MoE models"),
            ({"runner_type": "pooling"}, "pooling models"),
            ({"lora": {"fully_sharded_loras": True}}, "fully_sharded_loras"),
            (
                {"lora": {"enable_tower_connector_lora": True}},
                "enable_tower_connector_lora",
            ),
            (
                {"lora": {"lora_dtype": torch.float16}},
                "lora_dtype torch.float16 differing from the model dtype "
                "torch.bfloat16",
            ),
        ],
    )
    def test_unsupported_setting_is_named(self, kwargs, setting):
        with pytest.raises(ValueError, match=setting):
            _validate_lora_config(self._config(**kwargs))

    def test_every_unsupported_setting_is_listed(self):
        config = self._config(data_parallel_size=2, lora={"lora_dtype": torch.float16})

        with pytest.raises(ValueError) as excinfo:
            _validate_lora_config(config)

        assert "data_parallel_size > 1" in str(excinfo.value)
        assert "lora_dtype torch.float16" in str(excinfo.value)


class TestRoutedExpertsConfigValidation:
    """Startup rejects each setting that routed-experts capture does not
    support yet, and names it in the error."""

    @staticmethod
    def _config(
        *,
        enabled=True,
        data_parallel_size=1,
        use_sequence_parallel_moe=False,
        speculative_config=None,
        kv_transfer_config=None,
        kv_offloading_size=None,
    ):
        return SimpleNamespace(
            aux_output_config=AuxOutputConfig(enable_return_routed_experts=enabled),
            parallel_config=SimpleNamespace(
                data_parallel_size=data_parallel_size,
                use_sequence_parallel_moe=use_sequence_parallel_moe,
            ),
            speculative_config=speculative_config,
            kv_transfer_config=kv_transfer_config,
            cache_config=SimpleNamespace(kv_offloading_size=kv_offloading_size),
        )

    def test_a_supported_config_passes(self):
        _validate_routed_experts_config(self._config())

    def test_without_capture_nothing_is_checked(self):
        _validate_routed_experts_config(
            self._config(enabled=False, use_sequence_parallel_moe=True)
        )

    @pytest.mark.parametrize(
        "kwargs,env,setting",
        [
            (
                {"use_sequence_parallel_moe": True},
                {},
                "MoE sequence parallelism",
            ),
            ({}, {"TPU_K3_SP_PREFILL": "1"}, "TPU_K3_SP_PREFILL"),
            (
                {},
                {"MOE_FUSED_EP_KERNEL_IMPL": "adaptive"},
                "MOE_FUSED_EP_KERNEL_IMPL=adaptive",
            ),
            ({}, {"TPU_EXPERT_PLACEMENT": "/tmp/p.json"}, "TPU_EXPERT_PLACEMENT"),
            (
                {
                    "speculative_config": SimpleNamespace(
                        method="dspark", enable_adaptive_verification=True
                    )
                },
                {},
                "enable_adaptive_verification",
            ),
            ({"kv_transfer_config": object()}, {}, "kv_transfer_config"),
            ({"kv_offloading_size": 4.0}, {}, "--kv-offloading-size"),
        ],
    )
    def test_unsupported_setting_is_named(self, monkeypatch, kwargs, env, setting):
        for name, value in env.items():
            monkeypatch.setenv(name, value)

        with pytest.raises(NotImplementedError, match=setting):
            _validate_routed_experts_config(self._config(**kwargs))

    def test_speculative_decoding_passes(self):
        """The runner drops each request's rows of rejected drafts."""
        _validate_routed_experts_config(
            self._config(
                speculative_config=SimpleNamespace(
                    method="mtp", enable_adaptive_verification=False
                )
            )
        )

    def test_data_parallel_passes(self):
        """Each DP rank returns its own rows."""
        _validate_routed_experts_config(self._config(data_parallel_size=2))

    def test_fused_ep_v2_is_left_to_the_loaded_layers(self, monkeypatch):
        """Setting MOE_FUSED_EP_KERNEL_IMPL=v2 alone does not fail startup: it
        only allows the fused EP kernel, and each MoE layer decides when its
        weights load whether to use it. A layer that does not use the kernel
        still picks its experts in `route()`. Layers that use it are rejected
        after the model loads."""
        monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "v2")

        _validate_routed_experts_config(self._config())


class TestRoutingCountsConfigValidation:
    """Startup rejects each setting under which routing counts would not see
    exactly each engine's tokens, and names it in the error."""

    # Each rejected setting's name in the error.
    SETTINGS = (
        "PCP",
        "MoE sequence parallelism",
        "TPU_K3_SP_PREFILL",
        "MOE_FUSED_EP_KERNEL_IMPL=adaptive",
        "Qwen4Exp",
    )

    @staticmethod
    def _config(
        *,
        data_parallel_size=1,
        pcp_size=1,
        use_sequence_parallel_moe=False,
        model_type="qwen3_5_moe_text",
        counts_dir="/tmp/counts",
    ):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=data_parallel_size,
                prefill_context_parallel_size=pcp_size,
                use_sequence_parallel_moe=use_sequence_parallel_moe,
            ),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model_type)
            ),
            additional_config={MOE_ROUTING_COUNTS_DIR_KEY: counts_dir},
        )

    def test_data_parallel_passes(self):
        """Each DP engine counts its own block of the gathered rows."""
        _validate_routing_counts_config(self._config(data_parallel_size=8))

    def test_without_counting_nothing_is_checked(self):
        _validate_routing_counts_config(self._config(pcp_size=2, counts_dir=None))

    @pytest.mark.parametrize(
        "kwargs,env,setting",
        [
            ({"pcp_size": 2}, {}, "PCP"),
            (
                {"use_sequence_parallel_moe": True},
                {},
                "MoE sequence parallelism",
            ),
            ({}, {"TPU_K3_SP_PREFILL": "1"}, "TPU_K3_SP_PREFILL"),
            (
                {},
                {"MOE_FUSED_EP_KERNEL_IMPL": "adaptive"},
                "MOE_FUSED_EP_KERNEL_IMPL=adaptive",
            ),
            # Its MoE block picks the experts without `route()`.
            ({"model_type": "qwen4_exp_text"}, {}, "Qwen4Exp"),
            ({"model_type": "qwen4_moe_text"}, {}, "Qwen4Exp"),
        ],
    )
    def test_unsupported_setting_is_named(self, monkeypatch, kwargs, env, setting):
        for name, value in env.items():
            monkeypatch.setenv(name, value)

        with pytest.raises(NotImplementedError, match=setting) as error:
            _validate_routing_counts_config(self._config(**kwargs))
        # The settings that are off are not named.
        named = [s for s in self.SETTINGS if s != setting and s in str(error.value)]
        assert not named


def test_config_hook_registers_tpu_kv_connectors_by_name():
    """Verify TPU KV connectors are registered in the factory by name idempotently.

    When loaded dynamically via module paths, connectors are not registered by name
    in KVConnectorFactory. However, the API server's multi-connector metrics path
    resolves child connectors via get_connector_class_by_name().

    This test verifies that _register_tpu_kv_connectors() populates the name registry
    safely across repeated invocations without raising duplicate-registration errors.
    """
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    from vllm_torchtpu.platforms.tpu_platform import _register_tpu_kv_connectors

    _register_tpu_kv_connectors()
    _register_tpu_kv_connectors()  # Idempotent: repeated registrations must succeed.

    for name in (
        "TPURaidenConnector",
        "TPUMultiConnector",
        "TPURaidenOffloadingConnector",
    ):
        cls = KVConnectorFactory.get_connector_class_by_name(name)
        assert cls.__name__ == name

    # `TPUConnector` is registered as an alias of the same class, so the
    # multi-connector metrics path resolves it like `TPURaidenConnector`.
    assert KVConnectorFactory.get_connector_class_by_name(
        "TPUConnector"
    ) is KVConnectorFactory.get_connector_class_by_name("TPURaidenConnector")


def test_register_tpu_weight_transfer_engines_is_idempotent():
    """Verify _register_tpu_weight_transfer_engines registers 'raiden' safely."""
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

    from vllm_torchtpu.platforms.tpu_platform import (
        _register_tpu_weight_transfer_engines,
    )
    from vllm_torchtpu.weight_sync.raiden_worker_sync import (
        RaidenWeightTransferEngine,
    )

    _register_tpu_weight_transfer_engines()
    _register_tpu_weight_transfer_engines()

    assert "raiden" in WeightTransferEngineFactory._registry
    assert WeightTransferEngineFactory._registry["raiden"]() is (
        RaidenWeightTransferEngine
    )


def test_check_and_update_config_rejects_invalid_raiden_sync_config():
    """Bad tpu_raiden_rl_* values fail fast at startup before workers spawn."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
    from vllm_torchtpu.weight_sync.raiden_worker_sync import (
        RAIDEN_RL_PARALLELISM_KEY,
    )

    vllm_config = MagicMock()
    vllm_config.additional_config = {RAIDEN_RL_PARALLELISM_KEY: 0}
    with pytest.raises(ValueError, match=RAIDEN_RL_PARALLELISM_KEY):
        TpuPlatform.check_and_update_config(vllm_config)


def _device_left_unset():
    """Stop ``DeviceConfig`` building ``torch.device("tpu")`` off a TPU."""
    return patch.object(TpuPlatform, "uses_host_device_handling", return_value=True)


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_accepts_a_config_without_a_model(
    mock_prepare_env, mock_apply_patches
):
    with _device_left_unset():
        vllm_config = VllmConfig()

    assert vllm_config.model_config is None
    assert vllm_config.parallel_config.is_moe_model is None
    # The hook reached its end rather than short-circuiting.
    assert vllm_config.compilation_config.splitting_ops == []


@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_configures_features_before_activation(
    mock_prepare_env, monkeypatch
):
    """model_features.configure gets this config before the activation
    patches, so patches gated on a shared feature see it."""
    calls = []
    monkeypatch.setattr(
        tpu_platform.model_features,
        "configure",
        lambda cfg: calls.append(("configure", cfg)),
    )
    monkeypatch.setattr(
        patch_registry, "apply", lambda stage, **kw: calls.append(("apply", stage))
    )
    with _device_left_unset():
        vllm_config = VllmConfig()
    calls.clear()
    TpuPlatform.check_and_update_config(vllm_config)
    assert calls[:2] == [("configure", vllm_config), ("apply", "platform_activation")]


@pytest.mark.parametrize("splitting_ops", [None, [], ["test::host_boundary"]])
@pytest.mark.parametrize("kernel_iteration", [False, True])
@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_keeps_declared_splitting_ops(
    mock_prepare_env, mock_apply_patches, monkeypatch, splitting_ops, kernel_iteration
):
    """Boundaries a model config hook (or the caller) declared survive the
    platform hook; kernel-iteration mode adds its RPA boundaries once."""
    monkeypatch.setenv("TPU_KERNEL_ITER_MODE", str(int(kernel_iteration)))
    expected = list(splitting_ops or [])
    if kernel_iteration:
        expected.extend(
            f"pallas::{prefix}_{i}"
            for prefix in ("rpa_kernel", "rpa_kernel_batched")
            for i in range(64)
        )
    with _device_left_unset():
        vllm_config = VllmConfig(
            compilation_config=CompilationConfig(splitting_ops=splitting_ops)
        )

    assert vllm_config.compilation_config.splitting_ops == expected
    assert vllm_config.compilation_config.pass_config.fuse_rope_kvcache_cat_mla is False
    # Running the hook again neither drops nor duplicates a boundary.
    TpuPlatform.check_and_update_config(vllm_config)
    assert vllm_config.compilation_config.splitting_ops == expected


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_rejects_rpa_boundaries_without_kernel_iteration(
    mock_prepare_env, mock_apply_patches, monkeypatch
):
    """The RPA ops donate kv_cache unless TPU_KERNEL_ITER_MODE is set, so a
    declared RPA boundary without it is rejected at startup."""
    monkeypatch.setenv("TPU_KERNEL_ITER_MODE", "0")
    with _device_left_unset(), pytest.raises(ValueError, match="RPA kernels"):
        VllmConfig(
            compilation_config=CompilationConfig(splitting_ops=["pallas::rpa_kernel_0"])
        )


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_rejects_pcp_moe_without_expert_parallel(
    mock_prepare_env, mock_apply_patches
):
    with (
        _device_left_unset(),
        pytest.raises(NotImplementedError, match="requires --enable-expert-parallel"),
    ):
        VllmConfig(
            parallel_config=ParallelConfig(
                prefill_context_parallel_size=2, is_moe_model=True
            )
        )


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.setattr(patch_registry, "_applied", set())
    monkeypatch.setattr(patch_registry, "_applying", set())
    monkeypatch.setattr(patch_registry, "_active_stages", set())
    return patch_registry


def test_qwen_wrappers_are_installed_once_across_model_loads(
    isolated_registry, monkeypatch
):
    import transformers.models.qwen3_vl.modeling_qwen3_vl as modeling

    reg = isolated_registry
    monkeypatch.setattr(reg, "PATCHES", tuple(p for p in reg.PATCHES if p.model_config))
    targets = [
        (modeling.Qwen3VLModel, "get_rope_index"),
        (modeling.Qwen3VLVisionAttention, "forward"),
    ]
    for name in (
        "Qwen3VLVisionModel",
        "Qwen3VisionTransformerPretrainedModel",
        "Qwen3_VisionTransformerPretrainedModel",
        "Qwen3_VisionTransformer",
        "Qwen3VisionTransformer",
    ):
        cls = getattr(modeling, name, None)
        if cls is not None and (cls, "forward") not in targets:
            targets.append((cls, "forward"))
    originals = [getattr(target, name) for target, name in targets]
    for (target, name), original in zip(targets, originals):
        monkeypatch.setattr(target, name, original)
    other_model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="llama"),
        model="llama",
        architecture="LlamaForCausalLM",
    )
    qwen_model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_vl"),
        model="Qwen/Qwen3-VL-4B",
        architecture="Qwen3VLForConditionalGeneration",
    )
    reg.apply("platform_activation", model_config=other_model)
    assert [getattr(target, name) for target, name in targets] == originals
    reg.apply("platform_activation", model_config=qwen_model)
    wrappers = [getattr(target, name) for target, name in targets]
    assert all(
        wrapper is not original for wrapper, original in zip(wrappers, originals)
    )
    for _ in range(3):
        reg.apply("model_load", model_config=qwen_model)
        reg.apply("platform_activation", model_config=qwen_model)
    assert [getattr(target, name) for target, name in targets] == wrappers


def test_engine_core_stage_precedes_original_entrypoint(monkeypatch):
    events = []
    monkeypatch.setattr(
        patch_registry, "apply", lambda stage, **kwargs: events.append((stage, kwargs))
    )
    run = Mock(side_effect=lambda *args, **kwargs: events.append((args, kwargs)))
    monkeypatch.setattr(
        EngineCoreProc, "_tpu_original_run_engine_core", run, raising=False
    )
    cfg = SimpleNamespace(
        model_config=None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, data_parallel_external_lb=False
        ),
        additional_config={},
    )
    plugin._run_engine_core_with_tpu_patches("engine", rank=2, vllm_config=cfg)
    assert events == [
        ("engine_core", {"vllm_config": cfg}),
        (("engine",), {"rank": 2, "vllm_config": cfg}),
    ]


def test_multimodal_stage_refreshes_direct_imports(isolated_registry, monkeypatch):
    import sys
    from types import ModuleType

    import vllm.model_executor.models.utils as utils

    from vllm_torchtpu.layers.adapter.multimodal_utils import (
        merge_multimodal_embeddings,
    )

    reg = isolated_registry
    monkeypatch.setattr(
        reg,
        "PATCHES",
        tuple(
            p
            for p in reg.PATCHES
            if p.refresh == "vllm_torchtpu:_patch_vllm_merge_multimodal_embeddings"
        ),
    )
    monkeypatch.setattr(
        utils, "_merge_multimodal_embeddings", utils._merge_multimodal_embeddings
    )
    monkeypatch.setattr(utils, "_tpu_static_merge_mm_patch", False, raising=False)
    reg.apply("platform_activation")
    wrapper = utils._merge_multimodal_embeddings
    assert wrapper is merge_multimodal_embeddings
    late_model = ModuleType("vllm.model_executor.models.test_late_model")
    late_model._merge_multimodal_embeddings = object()
    monkeypatch.setitem(sys.modules, late_model.__name__, late_model)
    reg.apply("engine_core")
    assert late_model._merge_multimodal_embeddings is wrapper
    assert utils._merge_multimodal_embeddings is wrapper


def test_qwen_import_failure_leaves_targets_unchanged(monkeypatch):
    import builtins

    from vllm_torchtpu.models.vllm import qwen3_vl_patch

    original_import = builtins.__import__
    original_cumsum = torch.cumsum

    def unavailable(name, *args, **kwargs):
        if name == "transformers.models.qwen3_vl.modeling_qwen3_vl":
            raise ImportError("optional module unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    config = SimpleNamespace(hf_config=None, model="Qwen/Qwen3-VL-4B")
    assert qwen3_vl_patch.maybe_patch_qwen3_vl(config) is None
    assert torch.cumsum is original_cumsum


@pytest.mark.tpu_test
class TestQwen3VLModelPatches:
    """Tests for Qwen3-VL platform and model-level patches."""

    def test_is_qwen3_vl_model(self):
        from vllm_torchtpu.models.vllm.qwen3_vl_patch import _is_qwen3_vl_model

        # None config
        assert not _is_qwen3_vl_model(None)

        # Matched by model_type
        cfg1 = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_vl", architectures=[]),
            model="some-model",
        )
        assert _is_qwen3_vl_model(cfg1)

        # Matched by architectures
        cfg2 = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="custom", architectures=["Qwen3VLForConditionalGeneration"]
            ),
            model="some-model",
        )
        assert _is_qwen3_vl_model(cfg2)

        # Matched by model name
        cfg3 = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="other", architectures=[]),
            model="Qwen/Qwen3-VL-Embedding-8B",
        )
        assert _is_qwen3_vl_model(cfg3)

        # Unrelated model
        cfg4 = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="llama", architectures=["LlamaForCausalLM"]
            ),
            model="meta-llama/Llama-3-8B",
        )
        assert not _is_qwen3_vl_model(cfg4)

    def test_qwen3_vl_get_rope_index_signature_binding_and_grid_fixing(self):
        from vllm_torchtpu.models.vllm.qwen3_vl_patch import (
            _patch_qwen3_vl_get_rope_index,
        )

        called_kwargs = {}

        class FakeQwen3VLModel:
            def get_rope_index(
                self,
                input_ids=None,
                image_grid_thw=None,
                video_grid_thw=None,
                attention_mask=None,
            ):
                called_kwargs["input_ids"] = input_ids
                called_kwargs["image_grid_thw"] = image_grid_thw
                called_kwargs["video_grid_thw"] = video_grid_thw
                called_kwargs["attention_mask"] = attention_mask
                return torch.tensor([1, 2, 3])

        fake_modeling = SimpleNamespace(Qwen3VLModel=FakeQwen3VLModel)
        _patch_qwen3_vl_get_rope_index(fake_modeling)

        # Idempotence: second call should be a no-op
        _patch_qwen3_vl_get_rope_index(fake_modeling)

        inst = FakeQwen3VLModel()

        # Test 1D image_grid_thw is unsqueezed to 2D
        grid_1d = torch.tensor([1, 28, 28])
        res = inst.get_rope_index(image_grid_thw=grid_1d)
        assert called_kwargs["image_grid_thw"].shape == (1, 3)
        assert called_kwargs["input_ids"] is None  # Not fabricated
        assert torch.equal(res, torch.tensor([1, 2, 3]))

        # Test 2D image_grid_thw is preserved
        grid_2d = torch.tensor([[1, 28, 28], [1, 14, 14]])
        inst.get_rope_index(image_grid_thw=grid_2d)
        assert called_kwargs["image_grid_thw"].shape == (2, 3)

        # Test positional args binding
        inst.get_rope_index(None, grid_1d, None)
        assert called_kwargs["image_grid_thw"].shape == (1, 3)

    def test_qwen3_vl_vision_attention_cu_seqlens_cpu_transfer(self):
        from vllm_torchtpu.models.vllm.qwen3_vl_patch import (
            _patch_qwen3_vl_vision_attention,
        )

        called = {}

        class FakeVisionAttention:
            def forward(self, hidden_states, cu_seqlens=None, rotary_pos_emb=None):
                called["cu_seqlens"] = cu_seqlens
                return hidden_states

        fake_modeling = SimpleNamespace(Qwen3VLVisionAttention=FakeVisionAttention)
        _patch_qwen3_vl_vision_attention(fake_modeling)

        # Idempotence
        _patch_qwen3_vl_vision_attention(fake_modeling)

        inst = FakeVisionAttention()
        cu_seqlens = torch.tensor([0, 10, 20])
        inst.forward(torch.randn(20, 16), cu_seqlens=cu_seqlens)
        assert called["cu_seqlens"].device.type == "cpu"
        assert torch.equal(called["cu_seqlens"], torch.tensor([0, 10, 20]))

    def test_qwen3_vl_scoped_torch_ops_context_manager(self):
        from vllm_torchtpu.models.vllm.qwen3_vl_patch import (
            _patched_masked_scatter,
            _scoped_qwen3_vl_torch_ops,
        )

        orig_cumsum = torch.cumsum
        orig_repeat_interleave = torch.repeat_interleave
        orig_masked_scatter = torch.masked_scatter

        with _scoped_qwen3_vl_torch_ops():
            # Scoped overrides are active
            assert torch.cumsum != orig_cumsum
            assert torch.repeat_interleave != orig_repeat_interleave
            assert torch.masked_scatter != orig_masked_scatter

            # Nested scope
            with _scoped_qwen3_vl_torch_ops():
                pass

            assert torch.cumsum != orig_cumsum

        # Restored after context exit
        assert torch.cumsum == orig_cumsum
        assert torch.repeat_interleave == orig_repeat_interleave
        assert torch.masked_scatter == orig_masked_scatter

        # Test masked_scatter size mismatch error
        class MockTPUTensor(torch.Tensor):
            @property
            def device(self):
                return torch.device("tpu")

        inp = torch.zeros(4).as_subclass(MockTPUTensor)
        mask = torch.tensor([True, True, True, False])
        short_source = torch.tensor([1.0, 2.0])

        with pytest.raises(RuntimeError, match="Number of source elements"):
            _patched_masked_scatter(inp, mask, short_source)

    def test_qwen3_vl_vision_transformer_candidate_class_names(self):
        from vllm_torchtpu.models.vllm.qwen3_vl_patch import (
            _patch_qwen3_vl_vision_transformer,
        )

        class FakeQwen3VLVisionModel:
            def forward(self, hidden_states):
                # Verify that scoped ops are active inside vision encoder forward
                assert torch.cumsum != torch._orig_cumsum_ref
                return hidden_states

        orig_cumsum = torch.cumsum
        torch._orig_cumsum_ref = orig_cumsum
        try:
            fake_modeling = SimpleNamespace(Qwen3VLVisionModel=FakeQwen3VLVisionModel)
            _patch_qwen3_vl_vision_transformer(fake_modeling)

            # Idempotence: calling again is a no-op
            _patch_qwen3_vl_vision_transformer(fake_modeling)

            inst = FakeQwen3VLVisionModel()
            out = inst.forward(torch.tensor([1, 2, 3]))
            assert torch.equal(out, torch.tensor([1, 2, 3]))
            # Outside vision forward, torch ops are restored
            assert torch.cumsum == orig_cumsum
        finally:
            if hasattr(torch, "_orig_cumsum_ref"):
                delattr(torch, "_orig_cumsum_ref")


def test_tpu_platform_accelerator_methods(monkeypatch):
    calls = []

    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.accelerator,
        "set_device_index",
        lambda dev: calls.append(("set_device_index", dev)),
    )
    monkeypatch.setattr(
        torch.accelerator,
        "synchronize",
        lambda dev=None: calls.append(("synchronize", dev)),
    )
    fake_stream = object()
    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda dev=None: fake_stream
    )
    monkeypatch.setattr(
        torch.accelerator,
        "set_stream",
        lambda s: calls.append(("set_stream", s)),
    )

    assert TpuPlatform.is_available() is True
    assert TpuPlatform.current_device() == 0
    assert TpuPlatform.current_device_index() == 0

    TpuPlatform.set_device(0)
    assert calls[-1] == ("set_device_index", 0)

    TpuPlatform.set_device_index(1)
    assert calls[-1] == ("set_device_index", 1)

    TpuPlatform.synchronize()
    assert calls[-1] == ("synchronize", None)

    TpuPlatform.synchronize(0)
    assert calls[-1] == ("synchronize", 0)

    assert TpuPlatform.current_stream() is fake_stream

    TpuPlatform.set_stream(fake_stream)
    assert calls[-1] == ("set_stream", fake_stream)


def test_dp_metadata_reaches_device_without_blocking():
    """The runner's per-forward DP token counts, which it keeps alive and never
    rewrites, reach the device without blocking, so the host does not wait for
    the device's queued work before each forward. Other host counts are copied
    blocking."""
    from vllm_torchtpu.layers.core.attention_metadata import persistent_h2d_source

    calls = []

    class _HostCounts:
        device = torch.device("cpu")

        def to(self, *args, **kwargs):
            calls.append((args, kwargs))
            return "device counts"

    for counts in (persistent_h2d_source(_HostCounts()), _HostCounts()):
        dp_metadata = SimpleNamespace(num_tokens_across_dp_cpu=counts)
        assert TpuPlatform.set_additional_forward_context(dp_metadata=dp_metadata) == {}
        assert dp_metadata.num_tokens_across_dp_cpu == "device counts"
    assert calls == [
        (("tpu",), {"non_blocking": True}),
        (("tpu",), {"non_blocking": False}),
    ]


@pytest.mark.parametrize(
    "parallel, peer_replay, disable_cache, raises",
    [
        ("1", "1", "1", True),
        ("1", "1", "0", False),
        ("1", "0", "1", False),
        ("0", "1", "1", False),  # peer replay only acts under parallel precompile
    ],
)
def test_peer_replay_requires_the_compile_cache(
    monkeypatch, parallel, peer_replay, disable_cache, raises
):
    """TPU_PRECOMPILE_PEER_REPLAY hands ranges over through vLLM's compile
    cache, so turning it on with VLLM_DISABLE_COMPILE_CACHE=1 fails at startup
    instead of doing nothing."""
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", parallel)
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", peer_replay)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", disable_cache)
    if raises:
        with pytest.raises(ValueError, match="VLLM_DISABLE_COMPILE_CACHE"):
            _validate_peer_replay_config()
    else:
        _validate_peer_replay_config()


@pytest.mark.parametrize(
    "parallel, peer_replay, mega_aot, raises",
    [
        ("1", "1", "1", True),
        ("1", "1", "0", False),
        ("1", "0", "1", False),
        ("0", "1", "1", False),
    ],
)
def test_peer_replay_rejects_the_mega_aot_artifact(
    monkeypatch, parallel, peer_replay, mega_aot, raises
):
    """A rank warm-started from the mega AOT artifact builds its piecewise
    backends without compile_all_ranges, so it would never join the
    agreement a peer compiling a rank-dependent graph waits in: peer replay
    with VLLM_USE_MEGA_AOT_ARTIFACT=1 fails at startup instead of hanging."""
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", parallel)
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", peer_replay)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    monkeypatch.setenv("VLLM_USE_MEGA_AOT_ARTIFACT", mega_aot)
    if raises:
        with pytest.raises(ValueError, match="VLLM_USE_MEGA_AOT_ARTIFACT"):
            _validate_peer_replay_config()
    else:
        _validate_peer_replay_config()


@pytest.mark.parametrize(
    "additional_config, disable_cache, raises",
    [
        ({"tpu_artifact_store": True}, "1", "VLLM_DISABLE_COMPILE_CACHE"),
        ({"tpu_artifact_store": True}, "0", None),
        ({"tpu_artifact_store": False}, "1", None),
        ({}, "1", None),
        ({"tpu_artifact_store": "yes"}, "0", "must be a bool"),
    ],
)
def test_artifact_store_requires_the_compile_cache(
    monkeypatch, additional_config, disable_cache, raises
):
    """The store keeps and replays vLLM's compile-cache artifacts, so turning
    it on with VLLM_DISABLE_COMPILE_CACHE=1 fails at startup, as for peer
    replay; a non-bool value fails too. Off by default."""
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", disable_cache)
    config = SimpleNamespace(additional_config=additional_config)
    if raises:
        with pytest.raises(ValueError, match=raises):
            _validate_artifact_store_config(config)
    else:
        _validate_artifact_store_config(config)


@pytest.mark.parametrize("wait", ["-1", "nan", "soon"])
def test_a_bad_peer_wait_fails_at_startup(monkeypatch, wait):
    """TPU_PRECOMPILE_PEER_WAIT_S is first read by the precompile, after the
    model has loaded; the startup check parses it so a typo fails the launch."""
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_WAIT_S", wait)
    with pytest.raises(ValueError, match="TPU_PRECOMPILE_PEER_WAIT_S"):
        _validate_peer_replay_config()


def test_peer_replay_scheduler_validation(monkeypatch):
    """additional_config.peer_replay_scheduler rejects unknown values, rejects
    being set when peer replay is off, and populates a persistent run token."""
    from types import SimpleNamespace

    from vllm_torchtpu.runner.utils import PEER_REPLAY_RUN_ID_KEY

    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")

    bad_cfg = SimpleNamespace(additional_config={"peer_replay_scheduler": "bogus"})
    with pytest.raises(ValueError, match="peer_replay_scheduler"):
        _validate_peer_replay_config(bad_cfg)

    for mode in ("static", "claims"):
        cfg = SimpleNamespace(additional_config={"peer_replay_scheduler": mode})
        with pytest.raises(ValueError, match="TPU_PRECOMPILE_PEER_REPLAY=1"):
            _validate_peer_replay_config(cfg)

    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
    for extra in (
        {"peer_replay_scheduler": "claims"},
        {"peer_replay_scheduler": "static"},
        {},
    ):
        cfg = SimpleNamespace(additional_config=dict(extra))
        _validate_peer_replay_config(cfg)
        token = cfg.additional_config.get(PEER_REPLAY_RUN_ID_KEY)
        assert isinstance(token, str) and len(token) == 12
        _validate_peer_replay_config(cfg)
        assert cfg.additional_config[PEER_REPLAY_RUN_ID_KEY] == token


def _make_ep_filter_vllm_config(
    *,
    is_moe: bool = True,
    enable_expert_parallel: bool = True,
    enable_ep_weight_filter: bool = False,
) -> VllmConfig:
    parallel_config = ParallelConfig(
        tensor_parallel_size=8 if enable_expert_parallel else 1,
        enable_expert_parallel=enable_expert_parallel,
        enable_ep_weight_filter=enable_ep_weight_filter,
    )
    with _device_left_unset():
        vllm_config = VllmConfig(parallel_config=parallel_config)
    model_config = MagicMock(spec=ModelConfig)
    model_config.is_moe = is_moe
    model_config.dtype = torch.bfloat16
    model_config.is_hybrid = False
    model_config.is_attention_free = False
    model_config.is_mla = False
    model_config.hf_config = None
    model_config.architectures = []
    model_config.runner_type = "generate"
    model_config.get_head_size.return_value = 128
    model_config.multimodal_config = None
    vllm_config.model_config = model_config
    return vllm_config


@pytest.mark.parametrize(
    "cli_args, expected",
    [
        ([], True),
        (["--disable-ep-weight-filter"], False),
        (["--no-enable-ep-weight-filter"], False),
        (["--disable_ep_weight_filter"], False),
        (["--no_enable_ep_weight_filter"], False),
        (["--disable-ep-weight-filter", "--enable-ep-weight-filter"], True),
        (["--no-enable-ep-weight-filter", "--enable-ep-weight-filter"], True),
        (["--enable-ep-weight-filter", "--disable-ep-weight-filter"], False),
        (["--enable-ep-weight-filter", "--no-enable-ep-weight-filter"], False),
    ],
)
@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_pre_register_and_update_defaults_ep_weight_filter_and_honors_cli_opt_out(
    mock_prepare_env, mock_apply_patches, monkeypatch, cli_args, expected
):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    with _device_left_unset():
        parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed = parser.parse_args(cli_args)
    engine_args = AsyncEngineArgs.from_cli_args(parsed)
    assert engine_args.enable_ep_weight_filter is expected

    # Re-entering check_and_update_config in a spawned EngineCore/worker child
    # (with no CLI args in sys.argv) must preserve the parsed opt-out.
    monkeypatch.setattr(sys, "argv", ["python"])
    vllm_config = _make_ep_filter_vllm_config(
        enable_ep_weight_filter=engine_args.enable_ep_weight_filter,
    )
    TpuPlatform.check_and_update_config(vllm_config)
    TpuPlatform.check_and_update_config(vllm_config)
    assert vllm_config.parallel_config.enable_ep_weight_filter is expected


@pytest.mark.parametrize(
    "yaml_body, expected",
    [
        ("enable-ep-weight-filter: false\n", False),
        ("disable-ep-weight-filter: true\n", False),
        ("enable-ep-weight-filter: true\n", True),
        ("tensor-parallel-size: 8\n", True),
    ],
)
@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_pre_register_and_update_respects_config_yaml_opt_out(
    mock_prepare_env, mock_apply_patches, monkeypatch, tmp_path, yaml_body, expected
):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cfg_path = tmp_path / "serve.yaml"
    cfg_path.write_text(yaml_body, encoding="utf-8")
    with _device_left_unset():
        parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed = parser.parse_args(["--config", str(cfg_path)])
    engine_args = AsyncEngineArgs.from_cli_args(parsed)
    assert engine_args.enable_ep_weight_filter is expected

    # Spawned children re-run check_and_update_config without re-parsing YAML.
    monkeypatch.setattr(sys, "argv", ["python"])
    vllm_config = _make_ep_filter_vllm_config(
        enable_ep_weight_filter=engine_args.enable_ep_weight_filter,
    )
    TpuPlatform.check_and_update_config(vllm_config)
    assert vllm_config.parallel_config.enable_ep_weight_filter is expected


@pytest.mark.parametrize("initial_filter", [False, True])
@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_preserves_programmatic_ep_weight_filter(
    mock_prepare_env, mock_apply_patches, initial_filter
):
    """Programmatic configs (e.g. LLM(...)) keep upstream's explicit setting."""
    TpuPlatform.pre_register_and_update(None)
    vllm_config = _make_ep_filter_vllm_config(enable_ep_weight_filter=initial_filter)
    TpuPlatform.check_and_update_config(vllm_config)
    assert vllm_config.parallel_config.enable_ep_weight_filter is initial_filter


@pytest.mark.parametrize(
    (
        "reload_env",
        "check_recomp",
        "tier2",
        "tier3",
        "world_size",
        "expect_recomp_warn",
        "expect_tier_warn",
    ),
    [
        pytest.param("0", "1", "", "", 1, False, False, id="reload-off"),
        pytest.param("1", "1", "shm", "", 1, True, False, id="check-recompilation-on"),
        pytest.param(
            "1", "0", "", "", 1, False, True, id="single-rank-default-no-cache"
        ),
        pytest.param(
            "1", "0", "disabled", "/tmp/t3", 8, False, True, id="tier2-disabled"
        ),
        pytest.param("1", "0", "", "", 8, False, False, id="multi-rank-default-tier2"),
        pytest.param(
            "1", "0", "", "/tmp/t3", 1, False, False, id="single-rank-tier3-set"
        ),
        pytest.param("1", "0", "shm", "", 1, False, False, id="single-rank-tier2-set"),
    ],
)
def test_validate_executable_reload_config(
    monkeypatch,
    reload_env,
    check_recomp,
    tier2,
    tier3,
    world_size,
    expect_recomp_warn,
    expect_tier_warn,
):
    from types import SimpleNamespace

    from vllm_torchtpu import envs

    for name, val in (
        ("VLLM_TPU_RELOAD_COMPILED_EXECUTABLE", reload_env),
        ("VLLM_XLA_CHECK_RECOMPILATION", check_recomp),
        ("TORCH_TPU_TIER2_COMPILATION_CACHE", tier2),
        ("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", tier3),
    ):
        monkeypatch.delitem(vars(envs), name, raising=False)
        if val:
            monkeypatch.setenv(name, val)
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)

    fake_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            world_size_across_dp=world_size,
            prefill_context_parallel_size=1,
            nnodes=1,
        )
    )
    with patch.object(tpu_platform.logger, "warning_once") as warn_once:
        _validate_executable_reload_config(fake_cfg)

    joined = "\n".join(call.args[0] for call in warn_once.call_args_list)
    assert ("VLLM_XLA_CHECK_RECOMPILATION" in joined) == expect_recomp_warn
    assert ("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT" in joined) == expect_tier_warn


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_check_and_update_config_warns_for_single_rank_reload_without_caches(
    mock_prepare_env, mock_apply_patches, monkeypatch
):
    from vllm_torchtpu import envs

    for name in (
        "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE",
        "VLLM_XLA_CHECK_RECOMPILATION",
        "TORCH_TPU_TIER2_COMPILATION_CACHE",
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
    ):
        monkeypatch.delitem(vars(envs), name, raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_TPU_RELOAD_COMPILED_EXECUTABLE", "1")

    with (
        _device_left_unset(),
        patch.object(tpu_platform.logger, "warning_once") as warn,
    ):
        VllmConfig()

    joined = "\n".join(call.args[0] for call in warn.call_args_list)
    assert "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT" in joined


@pytest.fixture
def runai_default_env(monkeypatch):
    """Unset every env var the Run:AI ``memory_limit`` default depends on.

    Each name is set before it is deleted so that monkeypatch also restores
    the ``TORCH_TPU_DP_*`` values ``check_and_update_config`` writes for DP > 1.
    """
    for name in (
        "RUNAI_STREAMER_MEMORY_LIMIT",
        "TPU_MULTIHOST_BACKEND",
        "TORCH_TPU_DP_SIZE",
        "TORCH_TPU_DP_MASTER_ADDR",
        "TORCH_TPU_DP_MASTER_PORT",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def _runai_vllm_config(
    load_format: str, pc_kwargs: dict, extra_config: dict
) -> VllmConfig:
    with _device_left_unset():
        return VllmConfig(
            load_config=LoadConfig(
                load_format=load_format,
                model_loader_extra_config=dict(extra_config),
            ),
            parallel_config=ParallelConfig(**pc_kwargs),
        )


@pytest.mark.parametrize(
    "load_format, pc_kwargs, extra_config, expected_limit",
    [
        # 16 ranks share the 40 GiB budget: there is no per-rank minimum.
        (
            "runai_streamer",
            {"tensor_parallel_size": 16},
            {"concurrency": 8},
            (40 << 30) // 16,
        ),
        (
            "runai_streamer_sharded",
            {"tensor_parallel_size": 8},
            {"pattern": "shard-{rank}.safetensors"},
            5 << 30,
        ),
        # distributed=True still streams once per rank on TPU.
        ("runai_streamer", {"tensor_parallel_size": 8}, {"distributed": True}, 5 << 30),
        # vLLM sets distributed_executor_backend="ray" inside a Ray placement
        # group. Without TPU_MULTIHOST_BACKEND=ray the platform runs
        # TpuMultiprocExecutor, so the mp default applies.
        (
            "runai_streamer",
            {"tensor_parallel_size": 8, "distributed_executor_backend": "ray"},
            {},
            5 << 30,
        ),
    ],
)
@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_default_runai_streamer_memory_limit_splits_the_host_budget(
    mock_prepare_env,
    mock_apply_patches,
    runai_default_env,
    load_format,
    pc_kwargs,
    extra_config,
    expected_limit,
):
    vllm_config = _runai_vllm_config(load_format, pc_kwargs, extra_config)

    assert vllm_config.additional_config == {
        TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY: expected_limit
    }
    # The default stays out of the loader config and the env: either would
    # apply it without the load-time floor at the largest tensor.
    assert vllm_config.load_config.model_loader_extra_config == extra_config
    assert "RUNAI_STREAMER_MEMORY_LIMIT" not in os.environ


@pytest.mark.parametrize(
    "load_format, pc_kwargs, extra_config, env_limit, multihost_backend",
    [
        ("runai_streamer", {"tensor_parallel_size": 1}, {}, None, None),
        # A node without a local engine has no rank to cap.
        (
            "runai_streamer",
            {
                "tensor_parallel_size": 8,
                "data_parallel_size": 8,
                "data_parallel_size_local": 0,
            },
            {},
            None,
            None,
        ),
        ("safetensors", {"tensor_parallel_size": 8}, {}, None, None),
        # Any memory_limit counts as set, including 0 (the largest range).
        (
            "runai_streamer",
            {"tensor_parallel_size": 8},
            {"memory_limit": 0},
            None,
            None,
        ),
        ("runai_streamer", {"tensor_parallel_size": 8}, {}, "8589934592", None),
        # Under Ray each worker derives the cap at load time instead.
        ("runai_streamer", {"tensor_parallel_size": 8}, {}, None, "ray"),
    ],
)
@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_default_runai_streamer_memory_limit_skips_when_unneeded_or_overridden(
    mock_prepare_env,
    mock_apply_patches,
    runai_default_env,
    monkeypatch,
    load_format,
    pc_kwargs,
    extra_config,
    env_limit,
    multihost_backend,
):
    if env_limit is not None:
        monkeypatch.setenv("RUNAI_STREAMER_MEMORY_LIMIT", env_limit)
    if multihost_backend is not None:
        monkeypatch.setenv("TPU_MULTIHOST_BACKEND", multihost_backend)

    vllm_config = _runai_vllm_config(load_format, pc_kwargs, extra_config)

    assert TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY not in vllm_config.additional_config
    assert vllm_config.load_config.model_loader_extra_config == extra_config
    assert os.environ.get("RUNAI_STREAMER_MEMORY_LIMIT") == env_limit


@pytest.mark.parametrize(
    "multiport, tp_size, expected_limit",
    [
        # The four TP2 ranks of the server run 8 workers on this host.
        (True, 2, 5 << 30),
        # Four TP1 ranks: 4 workers, where one rank alone would count 1.
        (True, 1, 10 << 30),
        # Without the option the child is one host of a four-host DP
        # deployment, and its own two workers are the host's only ones.
        (False, 2, 20 << 30),
    ],
)
@patch(
    "vllm_torchtpu.distributed.tpu_mp_multihost.prepare_mp_multihost_dp_env",
    return_value=True,
)
@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_default_runai_streamer_memory_limit_counts_every_multiport_dp_rank(
    mock_prepare_env,
    mock_apply_patches,
    mock_multihost_dp,
    runai_default_env,
    monkeypatch,
    multiport,
    tp_size,
    expected_limit,
):
    """Rank 3 of a --data-parallel-multi-port-external-lb server with
    --data-parallel-size 4: its API server still has data_parallel_size_local
    1 when the platform sets the default, but with
    additional_config["tpu_multiport_dp"] the workers of all four ranks share
    this host's 40 GiB budget."""
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "")
    monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES")
    with _device_left_unset():
        vllm_config = VllmConfig(
            load_config=LoadConfig(load_format="runai_streamer"),
            parallel_config=ParallelConfig(
                tensor_parallel_size=tp_size,
                data_parallel_size=4,
                data_parallel_size_local=1,
                data_parallel_rank=3,
                data_parallel_external_lb=True,
            ),
            additional_config=(
                {"tpu_multiport_dp": {"enabled": True}} if multiport else {}
            ),
        )

    assert vllm_config.parallel_config.data_parallel_size_local == 1
    assert (
        vllm_config.additional_config[TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY] == expected_limit
    )


@patch("vllm_torchtpu.patch_registry.apply")
@patch("vllm_torchtpu.platforms.tpu_platform.TpuPlatform._prepare_singlehost_tpu_env")
def test_default_runai_streamer_memory_limit_survives_dp_collapse_reentry(
    mock_prepare_env, mock_apply_patches, runai_default_env
):
    """EngineCore re-runs check_and_update_config after collapsing non-MoE DP
    to 1; the front-end cap must not grow from 5 GiB to 20 GiB."""
    vllm_config = _runai_vllm_config(
        "runai_streamer",
        {
            "tensor_parallel_size": 2,
            "data_parallel_size": 4,
            "data_parallel_size_local": 4,
        },
        {},
    )
    assert vllm_config.additional_config == {TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY: 5 << 30}
    vllm_config.parallel_config.reconfigure_for_independent_dp_rank()
    assert vllm_config.parallel_config.data_parallel_size == 1
    assert vllm_config.parallel_config.data_parallel_size_local == 1
    with _device_left_unset():
        TpuPlatform.check_and_update_config(vllm_config)
    assert vllm_config.additional_config == {TPU_AUTO_RUNAI_MEMORY_LIMIT_KEY: 5 << 30}


def test_get_device_name_returns_empty_string_when_torchtpu_returns_none(
    monkeypatch: pytest.MonkeyPatch,
):
    """CPU-only runs may see torch.tpu.get_device_name() return None."""
    import sys
    import types

    fake_tpu = types.ModuleType("torch.tpu")
    fake_tpu.get_device_name = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu)
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)

    assert TpuPlatform.get_device_name() == ""
    assert TpuPlatform.fp8_dtype() == torch.float8_e4m3fn


def _assert_hardware_queries_keep_runtime_uninitialized() -> None:
    import torch
    from torch.tpu import is_initialized

    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    name = TpuPlatform.get_device_name()
    assert isinstance(name, str) and name.lower().startswith("tpu"), name
    assert torch.accelerator.device_count() > 0
    assert is_initialized() is False


@pytest.mark.tpu_test
def test_hardware_queries_do_not_initialize_tpu_runtime():
    """Unmocked hardware queries must return valid TPU info without starting PJRT."""
    from tests.distributed.tpu_test_utils import run_in_isolated_process

    run_in_isolated_process(_assert_hardware_queries_keep_runtime_uninitialized)
