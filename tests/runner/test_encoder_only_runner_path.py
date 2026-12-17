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
"""Unit tests for 0-KV-cache ENCODER_ONLY runner and KV cache manager path."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.kv_cache_interface import KVCacheConfig

import vllm_torchtpu.runner.kv_cache_manager as kcm_mod
import vllm_torchtpu.runner.tpu_runner as runner_mod
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadataBuilderContext
from vllm_torchtpu.layers.core.sequence_layout import DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager


def test_initialize_kv_cache_empty_groups_for_encoder_only():
    """0-KV-cache models initialize cleanly even with unified/block-major enabled."""
    runner = SimpleNamespace(
        model_adapter=None,
        kv_cache_config=None,
        shared_kv_cache_layers={},
        _unified_kv_layout=True,
        attn_groups=["stale"],
        kv_caches=["stale"],
        _kv_cache_bundle="stale",
        _kv_cache_bundle_layer_index={"stale": 0},
        enforce_eager=False,
        may_reinitialize_input_batch=MagicMock(),
        _initialize_attention_kernels=MagicMock(),
        _precompile_substitute_placeholder_token=MagicMock(),
    )
    mgr = KVCacheManager(runner)
    kv_cfg = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    mgr.initialize_kv_cache(kv_cfg)

    assert runner.attn_groups == []
    assert runner.kv_caches == []
    assert runner._kv_cache_bundle is None
    assert runner._kv_cache_bundle_layer_index == {}
    runner.may_reinitialize_input_batch.assert_called_once_with(
        runner.kv_cache_config, []
    )
    runner._initialize_attention_kernels.assert_called_once_with(force=True)
    runner._precompile_substitute_placeholder_token.assert_called_once_with()


def test_attention_page_sizes_skips_encoder_only_layers(monkeypatch):
    """_attention_page_sizes ignores ENCODER_ONLY layers (no KV cache pages)."""
    monkeypatch.setattr(
        kcm_mod.TpuPlatform, "_find_dense_attention_backend", lambda cfg: MagicMock()
    )
    runner = SimpleNamespace(vllm_config=MagicMock(), kv_cache_dtype=torch.bfloat16)
    mgr = KVCacheManager(runner)
    enc_sliding = MagicMock(spec=Attention)
    enc_sliding.attn_type = AttentionType.ENCODER_ONLY
    enc_full = MagicMock(spec=Attention)
    enc_full.attn_type = AttentionType.ENCODER_ONLY
    assert mgr._attention_page_sizes({"l0": enc_sliding, "l5": enc_full}, 128) == []


def test_build_attention_metadata_populates_encoder_only_layers(monkeypatch):
    """_build_attention_metadata emits query_start_loc metadata for ENCODER_ONLY."""
    l0 = MagicMock(spec=Attention)
    l0.attn_type = AttentionType.ENCODER_ONLY
    l1 = MagicMock(spec=Attention)
    l1.attn_type = AttentionType.ENCODER_ONLY
    layers = {
        "model.layers.0.self_attn.attn": l0,
        "model.layers.1.self_attn.attn": l1,
    }
    monkeypatch.setattr(
        runner_mod, "get_layers_from_vllm_config", lambda cfg, cls: layers
    )

    q_start = torch.tensor([0, 4, 9, 9], dtype=torch.int32)
    seq_lens = torch.tensor([4, 5, 0], dtype=torch.int32)
    req_dist = torch.tensor([0, 0, 2], dtype=torch.int32)
    ctx = AttentionMetadataBuilderContext(
        num_reqs=2,
        start_index=0,
        use_max_model_len=False,
        seq_lens=seq_lens,
        query_start_loc=q_start,
        request_distribution=req_dist,
        sequence_layout_descriptor=DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    )

    runner = object.__new__(runner_mod.TPUModelRunner)
    runner.vllm_config = MagicMock()
    runner.model_adapter = None
    runner.attn_groups = []
    runner._encoder_only_attn_layer_names = None
    runner._attn_metadata_builder_ctx = ctx

    per_layer, spec_meta = runner._build_attention_metadata(
        num_tokens=9,
        num_reqs=2,
        max_query_len=5,
        num_tokens_padded=12,
        num_reqs_padded=3,
    )
    assert spec_meta is None
    assert set(per_layer.keys()) == set(layers.keys())
    m0 = per_layer["model.layers.0.self_attn.attn"]
    assert m0 is per_layer["model.layers.1.self_attn.attn"]
    assert m0.query_start_loc is q_start
    assert m0.seq_lens is seq_lens
    assert m0.block_tables is None


def test_may_reinitialize_input_batch_with_empty_kv_cache_groups(monkeypatch):
    """Empty kv_cache_groups must not index into an empty MultiGroupBlockTable."""
    monkeypatch.setattr(
        runner_mod.GPUModelRunner,
        "may_reinitialize_input_batch",
        lambda self, cfg: None,
    )
    monkeypatch.setattr(
        runner_mod, "install_kernel_block_tables", lambda bt, sizes: None
    )

    class _TruthyEmptyBlockTable:
        def __getitem__(self, idx):
            raise IndexError("empty MultiGroupBlockTable")

    runner = object.__new__(runner_mod.TPUModelRunner)
    runner.input_batch = SimpleNamespace(block_table=_TruthyEmptyBlockTable())
    runner._refresh_smem_request_caps = MagicMock()

    kv_cfg = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    runner.may_reinitialize_input_batch(kv_cfg, [])
    runner._refresh_smem_request_caps.assert_called_once_with(kv_cfg)
