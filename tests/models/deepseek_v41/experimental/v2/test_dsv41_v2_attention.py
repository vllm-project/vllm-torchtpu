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
"""CPU checks for `DeepseekV41Attention`: CSA2 selection for FP8 KV at every
TP size (fused preprocessing only at TP1), refusals of unsupported heads and
dtypes, attention buffers, the encoder global-KV write and the indexer
adapter."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import attention as v2_attn


def _make_dummy_vllm_config(max_num_seqs=4, max_model_len=4096):
    """Builds a minimal mock vllm_config for DeepseekV41Attention."""
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(to_dict=lambda: {"model_type": "deepseek_v41"}),
            max_model_len=max_model_len,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        speculative_config=None,
    )


@pytest.mark.parametrize(
    "tp,heads,fused", [(1, 64, True), (2, 32, False), (8, 8, False)]
)
def test_dsv41_attention_init_fp8_selects_csa2_at_every_tp(
    monkeypatch, tp, heads, fused
):
    """FP8 KV always uses CSA2 records; only TP1 64-head layers fuse preprocessing."""

    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.float8_e4m3fn
        self.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.zeros(128, 64, dtype=torch.float32)
        )
        self.attn_sink = torch.zeros(heads, dtype=torch.float32)
        self.swa_cache_layer = SimpleNamespace()
        self.indexer = None
        self.compress_ratio = 0
        self.head_dim = 512
        self.window_size = 128
        self.n_local_heads = heads

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_rank", lambda: tp - 1)
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_world_size", lambda: tp)

    attn = v2_attn.DeepseekV41Attention(_make_dummy_vllm_config(max_num_seqs=4))
    assert attn._fp8_kv is True
    assert attn._csa2 is True
    assert attn.swa_cache_layer._tpu_swa_words is True
    assert attn._fused_preprocess is fused
    assert attn._tp_rank.item() == tp - 1


def test_dsv41_attention_init_fp8_rejects_unsupported_heads(monkeypatch):
    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.float8_e4m3fn
        self.swa_cache_layer = SimpleNamespace()
        self.head_dim = 512
        self.window_size = 128
        self.n_local_heads = 4

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_world_size", lambda: 16)
    with pytest.raises(NotImplementedError, match="CSA2"):
        v2_attn.DeepseekV41Attention(_make_dummy_vllm_config())


@pytest.mark.parametrize("speculative_tokens", [None, 0, 3, 5])
def test_dsv41_attention_init_buffers_and_flags_bfloat16(
    monkeypatch, speculative_tokens
):
    """Test __init__ buffer registration and flag setting when BF16 KV cache is used."""

    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.bfloat16
        self.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.zeros(64, 64, dtype=torch.float32)
        )
        self.attn_sink = torch.tensor([0.5, 1.5], dtype=torch.float32)
        self.swa_cache_layer = SimpleNamespace()
        self.indexer = None
        self.compress_ratio = 0

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_world_size", lambda: 1)

    cfg = _make_dummy_vllm_config(max_num_seqs=8)
    if speculative_tokens is not None:
        cfg.speculative_config = SimpleNamespace(
            num_speculative_tokens=speculative_tokens
        )
    attn = v2_attn.DeepseekV41Attention(cfg)
    assert attn._swa_query_group_size == (speculative_tokens or 0) + 1

    # BF16 KV keeps the plain paged path.
    assert attn._fp8_kv is False
    assert attn._csa2 is False
    assert attn._fused_preprocess is False


def test_dsv41_attention_init_unsupported_dtype(monkeypatch):
    """Test __init__ rejects unsupported KV cache data types."""

    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.float32

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )

    cfg = _make_dummy_vllm_config()
    with pytest.raises(
        NotImplementedError,
        match="TPU V4.1 supports --kv-cache-dtype auto, bfloat16 or fp8",
    ):
        v2_attn.DeepseekV41Attention(cfg)


def test_write_encoder_global_kv_empty_metadata(monkeypatch):
    """Test write_encoder_global_kv early return when kv_cache is empty."""
    attn = object.__new__(v2_attn.DeepseekV41Attention)
    attn.kv_cache = torch.empty(0)
    monkeypatch.setattr(
        v2_attn, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )

    # With empty kv_cache or None metadata, does nothing
    attn.write_encoder_global_kv(torch.randn(2, 10), torch.tensor([0, 1]))


def test_indexer_adapter_maps_upstream_attn_cls_arguments(monkeypatch):
    """Upstream builds the scorer through `attn_cls` with its own argument order."""
    config = SimpleNamespace(candidate_source_layer_id=3)
    monkeypatch.setattr(
        v2_attn,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(hf_config=config)),
    )
    k_cache = SimpleNamespace(prefix="model.layers.3.self_attn.indexer.k_cache")
    blocks = torch.zeros(4, 8, dtype=torch.int32)

    def build(candidate_blocks, candidate_write):
        # As upstream `DeepseekV4Indexer.__init__` calls `self.attn_cls`.
        return v2_attn.DeepseekV41Indexer.attn_cls(
            k_cache,
            128,
            "ue8m0",
            512,
            128,
            4096,
            8192,
            None,
            skip_k_cache_insert=True,
            use_fp4_cache=False,
            compress_ratio=4,
            candidate_blocks=candidate_blocks,
            candidate_block_size=64,
            candidate_write=candidate_write,
        )

    source = build(blocks, True)
    assert source.topk_tokens == 512
    assert source.candidate_blocks is blocks
    assert source.candidate_block_size == 64
    assert source.candidate_write
    assert source.candidate_source_layer == 3
    dense = build(None, False)
    assert dense.candidate_source_layer is None
    assert not dense.candidate_write


def test_indexer_forward_q_projects_then_runs_the_query_op(monkeypatch):
    indexer = v2_attn.DeepseekV41Indexer.__new__(v2_attn.DeepseekV41Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.n_head, indexer.head_dim = 2, 4
    indexer.wq_b = lambda qr: (qr.repeat(1, 2), None)
    calls = []

    def query_op(q, positions, table, weights):
        calls.append((q.shape, positions, table, weights))
        return q + 1, weights * 2

    monkeypatch.setattr(v2_attn.indexer_fp8, "_query_op", query_op)
    qr = torch.arange(12.0).reshape(3, 4)
    positions = torch.tensor([0, 1, 2])
    table = torch.ones(8, 4)
    weights = torch.ones(3, 2)
    q, scale, out = indexer.forward_q(qr, None, weights, positions, table)
    assert calls[0][0] == (3, 2, 4) and calls[0][2] is table
    torch.testing.assert_close(q, qr.repeat(1, 2).reshape(3, 2, 4) + 1)
    assert scale is None
    torch.testing.assert_close(out, weights * 2)


def test_flip_compressor_weight_owns_a_buffer_of_its_shape():
    """The (k, n) compressor weight gets a buffer of its own shape instead of
    being copied back into the loaded (n, k) one: on torch_tpu a parameter on
    a buffer of another shape is re-materialized by a standalone as_strided
    program before every compiled forward."""
    linear = torch.nn.Module()
    linear.weight = torch.nn.Parameter(
        torch.arange(12.0).reshape(3, 4), requires_grad=False
    )
    loaded = linear.weight.untyped_storage().data_ptr()
    attn = SimpleNamespace(compressor=SimpleNamespace(fused_wkv_wgate=linear))

    v2_attn.DeepseekV41Attention._flip_compressor_weight(attn)

    weight = linear.weight
    assert weight.shape == (4, 3)
    assert torch.equal(weight, torch.arange(12.0).reshape(3, 4).t())
    assert weight.untyped_storage().data_ptr() != loaded
    assert weight.is_contiguous()
    assert weight.untyped_storage().nbytes() == weight.numel() * weight.element_size()
    assert getattr(linear, v2_attn.WEIGHT_FLIPPED_ATTR)
