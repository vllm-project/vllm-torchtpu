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

import logging
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.model_executor.layers.linear import DCPGroupColumnParallelLinear
from vllm.model_executor.layers.mla import MLAModules

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants, tpu_compiler
from vllm_torchtpu.kernels.mla.v2.tuned_params import TunableParams, TuningKey
from vllm_torchtpu.layers.adapter import attention as attention_adapter
from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla
from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.attention import (
    PallasMLAttentionBackend,
    PallasMLAttentionBackendImpl,
)
from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmMLAAttention,
    VllmMultiHeadLatentAttentionWrapper,
    _dcp_indexer_a2a_for_bucket,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    DCP_ROWS_ATTR,
    DCP_ROWS_SKIPPED_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform


def test_mla_attention_interface_mixed_q_split(monkeypatch):
    """Verify mla_attention passes MIXED_Q_SPLIT and MIXED_NUM_QUERIES_PER_BLOCK to
    mla_ragged_paged_attention."""
    from vllm_torchtpu.layers.core import attention_interface

    assert "MIXED_Q_SPLIT" in TpuPlatform.additional_env_vars
    assert "MIXED_NUM_QUERIES_PER_BLOCK" in TpuPlatform.additional_env_vars
    assert "MIXED_NUM_KV_PAGES_PER_BLOCK" in TpuPlatform.additional_env_vars

    num_tokens = 10
    num_heads = 64
    lkv_dim = 512
    r_dim = 64
    num_blocks = 16
    page_size_per_packing = 256
    kv_packing = 4

    q = jnp.ones((num_tokens, num_heads, lkv_dim), dtype=jnp.bfloat16)
    q_rope = jnp.ones((num_tokens, num_heads, r_dim), dtype=jnp.bfloat16)
    k = jnp.ones((num_tokens, lkv_dim), dtype=jnp.bfloat16)
    k_rope = jnp.ones((num_tokens, r_dim), dtype=jnp.bfloat16)
    cache = jnp.zeros(
        (num_blocks, page_size_per_packing, kv_packing, lkv_dim + 128),
        dtype=jnp.float8_e4m3fn,
    )

    md = SimpleNamespace(
        seq_lens=jnp.array([5, 5], dtype=jnp.int32),
        block_tables=jnp.zeros((18,), dtype=jnp.int32),
        query_start_loc=jnp.array([0, 5, 10], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, 2], dtype=jnp.int32),
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))

    expected_kernel_out = jnp.full(
        (num_heads, num_tokens, lkv_dim), 0.5, dtype=jnp.bfloat16
    )
    expected_new_cache = cache

    mock_mla_kernel = MagicMock(return_value=(expected_kernel_out, expected_new_cache))
    monkeypatch.setattr(
        attention_interface, "mla_ragged_paged_attention", mock_mla_kernel
    )

    # 1. Unset env vars (None): falls back to mixed_tuned from get_tuned_params
    monkeypatch.setattr(envs, "MIXED_Q_SPLIT", None)
    monkeypatch.setattr(envs, "MIXED_NUM_QUERIES_PER_BLOCK", None)
    monkeypatch.setattr(envs, "MIXED_NUM_KV_PAGES_PER_BLOCK", None)
    decode_tuned = MagicMock(
        return_value=TunableParams(
            decode_batch_size=2,
            num_kv_pages_per_block=7,
            num_queries_per_block=3,
            vmem_limit_bytes=50 * 1024 * 1024,
        )
    )
    monkeypatch.setattr(attention_interface, "get_decode_tuned_params", decode_tuned)
    new_cache, out = attention_interface.mla_attention(
        q_TNA=q,
        q_rope_TNH=q_rope,
        k_SA=k,
        k_rope_SH=k_rope,
        kv_cache=cache,
        md=md,
        mesh=mesh,
        num_attention_heads=num_heads,
        qk_nope_head_dim=128,
        sm_scale=0.1,
    )
    live_key, config_key = decode_tuned.call_args.args
    assert live_key == TuningKey(
        case="batched_decode",
        max_num_tokens=num_tokens,
        actual_num_q_heads=num_heads,
        actual_lkv_dim=lkv_dim,
        actual_r_dim=r_dim,
        q_dtype="bfloat16",
        page_size_per_kv_packing=page_size_per_packing,
        kv_packing=kv_packing,
        max_num_seqs=2,
        pages_per_seq=9,
    )
    assert config_key == TuningKey(
        case="batched_decode",
        max_num_tokens=num_tokens,
        actual_num_q_heads=num_heads,
        actual_lkv_dim=128,
        actual_r_dim=r_dim,
    )
    mock_mla_kernel.assert_called_once()
    args, kwargs = mock_mla_kernel.call_args
    assert args[0].shape == (num_heads, num_tokens, lkv_dim)
    assert out.shape == (num_tokens, num_heads, lkv_dim)
    assert kwargs["num_kv_pages_per_block"] == (7, 1, 1)
    assert kwargs["num_queries_per_block"] == (3, 16, 16)
    assert kwargs["decode_batch_size"] == 2
    assert kwargs["vmem_limit_bytes"] == 50 * 1024 * 1024
    assert kwargs["mixed_q_split"] == 1
    assert kwargs["sm_scale"] == 0.1

    # 2. Overridden env vars (MIXED_Q_SPLIT=16, MIXED_NUM_QUERIES_PER_BLOCK=64,
    #    MIXED_NUM_KV_PAGES_PER_BLOCK=4): overrides mixed_tuned
    mock_mla_kernel.reset_mock()
    monkeypatch.setattr(envs, "MIXED_Q_SPLIT", 16)
    monkeypatch.setattr(envs, "MIXED_NUM_QUERIES_PER_BLOCK", 64)
    monkeypatch.setattr(envs, "MIXED_NUM_KV_PAGES_PER_BLOCK", 4)
    attention_interface.mla_attention(
        q_TNA=q,
        q_rope_TNH=q_rope,
        k_SA=k,
        k_rope_SH=k_rope,
        kv_cache=cache,
        md=md,
        mesh=mesh,
        num_attention_heads=num_heads,
        qk_nope_head_dim=128,
        sm_scale=0.1,
    )
    mock_mla_kernel.assert_called_once()
    _, kwargs = mock_mla_kernel.call_args
    assert kwargs["num_kv_pages_per_block"][1:] == (1, 4)
    assert kwargs["num_queries_per_block"][1:] == (16, 64)
    assert kwargs["mixed_q_split"] == 16


def test_pallas_mla_attention_backend():
    assert PallasMLAttentionBackend.get_name() == "FLASH_ATTN_MLA"
    assert PallasMLAttentionBackend.is_mla() is True
    assert PallasMLAttentionBackend.get_impl_cls() == PallasMLAttentionBackendImpl

    # Test get_kv_cache_shape with auto
    shape_auto = PallasMLAttentionBackend.get_kv_cache_shape(
        num_blocks=10,
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        cache_dtype_str="auto",
    )
    assert shape_auto == (10, 16, 1, 640)

    # Test get_kv_cache_shape with fp8
    shape_fp8 = PallasMLAttentionBackend.get_kv_cache_shape(
        num_blocks=10,
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        cache_dtype_str="fp8",
    )
    assert shape_fp8 == (10, 4, 4, 640)

    # Test page size bytes
    page_size = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        block_size=16, num_kv_heads=1, head_size=576, cache_dtype_str="fp8"
    )
    assert page_size == 10240


def test_pallas_mla_attention_backend_fp8_ds_mla():
    """Verify DeepSeek-V4 packed MLA KV-cache format shape computation."""
    assert "fp8_ds_mla" in PallasMLAttentionBackend.supported_kv_cache_dtypes

    # Called directly with raw cache-dtype string "fp8_ds_mla".
    shape_str = PallasMLAttentionBackend.get_kv_cache_shape(
        num_blocks=10,
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        cache_dtype_str="fp8_ds_mla",
    )
    assert shape_str == (10, 64, 4, 640)

    # Called with the already-resolved torch.uint8 dtype, matching how
    # get_kv_cache_page_size_bytes below delegates internally.
    shape_dtype = PallasMLAttentionBackend.get_kv_cache_shape(
        num_blocks=10,
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        cache_dtype_str=torch.uint8,
    )
    assert shape_dtype == shape_str

    page_size = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        cache_dtype_str="fp8_ds_mla",
    )
    # 640 packed bytes/token * 256 tokens/block.
    assert page_size == 640 * 256


def test_tpu_platform_mla_backend():
    TpuPlatform.pre_register_and_update()
    attn_selector_config = MagicMock()
    attn_selector_config.use_mla = True
    cls_name = TpuPlatform.get_attn_backend_cls(
        selected_backend=MagicMock(), attn_selector_config=attn_selector_config
    )
    assert cls_name == "vllm_torchtpu.layers.adapter.attention.PallasMLAttentionBackend"


def test_vllm_fp8_linear_method_tpu():
    quant_config = MagicMock()
    quant_config.is_scale_e8m0 = False
    method = VllmFp8LinearMethodTPU(quant_config)
    assert method.use_deep_gemm is False

    layer = MagicMock()
    layer.weight = torch.ones(128, 128)
    with (
        patch("vllm_torchtpu.layers.adapter.quantization.fp8.replace_parameter"),
        patch("vllm_torchtpu.layers.adapter.quantization.fp8.synchronize_tensors"),
        patch(
            "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        patch(
            "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
    ):
        method.create_weights(
            layer,
            input_size=128,
            output_size=128,
            params_dtype=torch.float32,
            weight_loader=MagicMock(),
            input_size_per_partition=128,
            output_partition_sizes=[128],
        )
    assert hasattr(layer, "weight_block_size")


def test_vllm_mla_attention_init():
    kv_b_proj = MagicMock()

    def mock_mla_init(self, *args, **kwargs):
        self.kv_cache_dtype = "fp8"
        self.layer_name = "model.layers.0.attn"

    with patch(
        "vllm.model_executor.layers.attention.mla_attention.MLAAttention.__init__",
        mock_mla_init,
    ):
        attn = VllmMLAAttention(
            num_heads=16,
            scale=1.0,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            q_lora_rank=None,
            kv_lora_rank=512,
            kv_b_proj=kv_b_proj,
        )
        assert attn.kv_sharing_target_layer_name is None
        assert attn.sliding_window is None
        assert attn.kv_cache_quantized_dtype is not None


def test_vllm_multi_head_latent_attention_wrapper():
    mla_modules = MagicMock()
    mla_modules.fused_qkv_a_proj = MagicMock()
    mla_modules.kv_a_proj_with_mqa = MagicMock()
    mla_modules.q_a_layernorm = MagicMock()
    mla_modules.q_b_proj = MagicMock()
    mla_modules.q_proj = MagicMock()
    mla_modules.kv_a_layernorm = MagicMock()
    mla_modules.kv_b_proj = MagicMock()
    mla_modules.rotary_emb = MagicMock()
    mla_modules.o_proj = MagicMock()
    mla_modules.indexer = None
    mla_modules.indexer_rotary_emb = None
    mla_modules.is_sparse = False

    with patch(
        "vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op.VllmMLAAttention.__init__",
        return_value=None,
    ) as mock_mla_init:
        wrapper = VllmMultiHeadLatentAttentionWrapper(
            hidden_size=1024,
            num_heads=16,
            scale=1.0,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            q_lora_rank=None,
            kv_lora_rank=512,
            mla_modules=mla_modules,
            non_causal_multi_token_decode=True,
            allow_short_prefill_indexer_scoring_skip=True,
        )
        assert wrapper.hidden_size == 1024
        assert wrapper.num_heads == 16
        assert mock_mla_init.call_args.kwargs["non_causal_multi_token_decode"] is True


def test_mla_wrapper_rope_preserves_activation_dtype():
    wrapper = VllmMultiHeadLatentAttentionWrapper.__new__(
        VllmMultiHeadLatentAttentionWrapper
    )
    torch.nn.Module.__init__(wrapper)
    wrapper.kimi_preprocess = None
    wrapper.q_lora_rank = None
    wrapper.kv_lora_rank = 4
    wrapper.qk_nope_head_dim = 3
    wrapper.qk_rope_head_dim = 2
    wrapper.qk_head_dim = 5
    wrapper.num_heads = 2
    wrapper.v_head_dim = 2
    wrapper.kv_a_proj_with_mqa = lambda hidden: (
        torch.ones((hidden.shape[0], 6), dtype=hidden.dtype),
        None,
    )
    wrapper.q_proj = lambda hidden: (
        torch.ones((hidden.shape[0], 10), dtype=hidden.dtype),
        None,
    )
    wrapper.kv_a_layernorm = lambda value: value
    wrapper.rotary_emb = lambda _positions, q_pe, k_pe: (q_pe.float(), k_pe.float())
    wrapper.is_sparse = False
    wrapper.dcp_q_replicate = False
    wrapper.dcp_group_size = 1
    wrapper.g_proj = None
    wrapper.gate_is_fused = False
    wrapper.mla_attn = MagicMock(return_value=torch.ones((3, 4), dtype=torch.bfloat16))
    wrapper.o_proj = lambda value: (value, None)

    hidden_states = torch.ones((3, 8), dtype=torch.bfloat16)
    output = VllmMultiHeadLatentAttentionWrapper.forward(
        wrapper,
        positions=torch.tensor([0, 1, 2]),
        hidden_states=hidden_states,
    )

    (q_nope, q_pe), kv_c, k_pe = wrapper.mla_attn.call_args.args[:3]
    assert q_nope.dtype == hidden_states.dtype
    assert q_pe.dtype == hidden_states.dtype
    assert kv_c.dtype == hidden_states.dtype
    assert k_pe.dtype == hidden_states.dtype
    assert output.dtype == hidden_states.dtype


def test_pallas_mla_backend_impl():
    impl = PallasMLAttentionBackendImpl(
        num_heads=16,
        head_size=576,
        scale=0.125,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
        attn_type="DECODER",
        kv_sharing_target_layer_name=None,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
    )
    assert impl.num_heads == 16
    assert impl.kv_lora_rank == 512

    # Test _get_kv_scales
    layer = MagicMock()
    layer._q_scale_float = None
    layer._k_scale_float = None
    layer._v_scale_float = None
    layer._q_scale = torch.tensor(1.5)
    layer._k_scale = torch.tensor(2.0)
    layer._v_scale = torch.tensor(2.5)
    q_scale, k_scale, v_scale = impl._get_kv_scales(layer)
    assert q_scale == 1.5
    assert k_scale == 2.0
    assert v_scale == 2.5

    # Test forward with empty kv_cache (probe check)
    layer.num_heads = 16
    layer.v_head_dim = 128
    q_nope = torch.ones((4, 16 * 128))
    q_pe = torch.ones((4, 16 * 64))
    empty_kv_cache = torch.empty((0,))
    out = impl.forward(
        layer=layer,
        q=(q_nope, q_pe),
        kv_c_normed=torch.ones((4, 512)),
        k_pe=torch.ones((4, 64)),
        kv_cache=empty_kv_cache,
        attn_metadata=MagicMock(),
    )
    assert out.shape == (4, 16 * 128)


def _make_impl_and_layer(k_scale=2.0, num_tokens=4):
    """Real-tensor layer for exercising the forward body up to the op call.

    SimpleNamespace (not MagicMock) so `hasattr(layer, "W_UK_T_scale")` /
    `"W_UV_scale"` are genuinely False; the ops are mocks that capture the
    tensors forward hands them.
    """
    from types import SimpleNamespace

    impl = PallasMLAttentionBackendImpl(
        num_heads=16,
        head_size=576,
        scale=0.125,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
        logits_soft_cap=None,
        attn_type="DECODER",
        kv_sharing_target_layer_name=None,
        q_lora_rank=None,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
    )
    torch.manual_seed(0)
    op_out = torch.randn(num_tokens, 16, 512)
    layer = SimpleNamespace(
        num_heads=16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kv_cache_quantized_dtype=torch.float8_e4m3fn,
        _q_scale_float=None,
        _k_scale_float=k_scale,
        _v_scale_float=None,
        W_UK_T=torch.randn(16, 128, 512) * 0.05,
        W_UV=torch.randn(16, 512, 128) * 0.05,
        sparse_mla_op=MagicMock(return_value=op_out),
        mla_op=MagicMock(return_value=op_out),
    )
    inputs = dict(
        q=(torch.randn(num_tokens, 16, 128), torch.randn(num_tokens, 16, 64)),
        kv_c_normed=torch.randn(num_tokens, 512) * 0.5,
        k_pe=torch.randn(num_tokens, 64) * 0.5,
        kv_cache=torch.zeros((2, 8, 4, 640), dtype=torch.float8_e4m3fn),
        attn_metadata=MagicMock(),
    )
    return impl, layer, inputs, op_out


def test_mla_forward_sparse_dispatch_and_quantization():
    """topk_indices present: the sparse op is called with absorbed queries and
    fp8 latents quantized with the layer's k_scale."""
    k_scale = 2.0
    impl, layer, inputs, op_out = _make_impl_and_layer(k_scale)
    topk_indices = torch.zeros((4, 8), dtype=torch.int32)
    # Sparse layers hold a native (nope, rope) split cache.
    inputs["kv_cache"] = tuple(
        torch.zeros(spec.shape, dtype=spec.torch_dtype)
        for spec in PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            2, 8, 576, torch.float8_e4m3fn
        )
    )

    out = impl.forward(layer=layer, **inputs, topk_indices=topk_indices)

    layer.sparse_mla_op.assert_called_once()
    layer.mla_op.assert_not_called()
    (
        kv_cache,
        ql_nope,
        q_pe,
        kv_c,
        k_pe,
        topk,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    ) = layer.sparse_mla_op.call_args.args

    assert kv_cache is inputs["kv_cache"]
    assert topk is topk_indices
    assert seq_lens is inputs["attn_metadata"].seq_lens
    assert block_tables is inputs["attn_metadata"].block_tables
    assert query_start_loc is inputs["attn_metadata"].query_start_loc
    assert request_distribution is inputs["attn_metadata"].request_distribution

    # Absorbed query: ql_nope = q_nope @ W_UK_T (per head), q_pe untouched.
    q_nope_in, q_pe_in = inputs["q"]
    expected_ql = torch.bmm(q_nope_in.transpose(0, 1), layer.W_UK_T).transpose(0, 1)
    torch.testing.assert_close(ql_nope, expected_ql)
    torch.testing.assert_close(q_pe, q_pe_in)

    # Latents quantized to fp8 with the layer's k_scale (dequant recovers
    # the originals up to fp8 rounding).
    assert kv_c.dtype == torch.float8_e4m3fn
    assert k_pe.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(
        kv_c.float() * k_scale, inputs["kv_c_normed"], rtol=0.1, atol=0.05
    )
    torch.testing.assert_close(
        k_pe.float() * k_scale, inputs["k_pe"], rtol=0.1, atol=0.05
    )

    # Output = op result through W_UV, flattened to (T, heads * v_head_dim).
    expected_out = (
        torch.bmm(op_out.transpose(0, 1), layer.W_UV).transpose(0, 1).reshape(4, -1)
    )
    torch.testing.assert_close(out, expected_out)


def test_mla_forward_dense_dispatch_without_topk():
    """No topk_indices: the dense op is called, the sparse op is not."""
    k_scale = 2.0
    impl, layer, inputs, op_out = _make_impl_and_layer(k_scale)

    out = impl.forward(layer=layer, **inputs)

    layer.mla_op.assert_called_once()
    layer.sparse_mla_op.assert_not_called()
    (
        kv_cache,
        ql_nope,
        q_pe,
        kv_c,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    ) = layer.mla_op.call_args.args

    assert kv_cache is inputs["kv_cache"]
    assert seq_lens is inputs["attn_metadata"].seq_lens
    assert kv_c.dtype == torch.float8_e4m3fn
    assert k_pe.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(
        kv_c.float() * k_scale, inputs["kv_c_normed"], rtol=0.1, atol=0.05
    )
    expected_out = (
        torch.bmm(op_out.transpose(0, 1), layer.W_UV).transpose(0, 1).reshape(4, -1)
    )
    torch.testing.assert_close(out, expected_out)


class _ConstantProjection(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)

    def forward(self, inputs):
        return self.values.expand(inputs.shape[0], -1), None


class _IdentityProjection(torch.nn.Module):
    def forward(self, inputs):
        return inputs, None


def _gate_modules(gate_mode, q_lora_rank):
    gate = [0.0, 2.0]
    modules = MLAModules(
        kv_a_layernorm=torch.nn.Identity(),
        kv_b_proj=torch.nn.Identity(),
        rotary_emb=None,
        o_proj=_IdentityProjection(),
        fused_qkv_a_proj=_ConstantProjection(
            [1.0] * 5 + (gate if gate_mode == "fused" else [])
        ),
        kv_a_proj_with_mqa=_ConstantProjection([1.0] * 3),
        q_a_layernorm=torch.nn.Identity(),
        q_b_proj=_ConstantProjection([1.0] * 3),
        q_proj=_ConstantProjection([1.0] * 3),
        indexer=None,
        is_sparse=False,
        topk_indices_buffer=None,
        g_proj=_ConstantProjection(gate) if gate_mode == "separate" else None,
    )
    if q_lora_rank is None:
        modules.fused_qkv_a_proj = None
    return modules


def _gate_wrapper(modules, q_lora_rank, **kwargs):
    class Attention(torch.nn.Module):
        def forward(self, q, kv_c_normed, k_pe, **kwargs):
            return torch.ones(kv_c_normed.shape[0], 2)

    with patch(
        "vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op.VllmTPUMLAAttention",
        return_value=Attention(),
    ):
        return VllmMultiHeadLatentAttentionWrapper(
            hidden_size=4,
            num_heads=1,
            scale=1.0,
            qk_nope_head_dim=2,
            qk_rope_head_dim=1,
            v_head_dim=2,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=2,
            mla_modules=modules,
            **kwargs,
        )


def test_mla_wrapper_forwards_the_shared_topk_buffer():
    """A layer that reuses an earlier layer's indices has no indexer, so the
    shared buffer is what states its top-k width to masked-dense admission."""
    modules = _gate_modules("none", 2)
    modules.topk_indices_buffer = torch.full((4, 2048), -1, dtype=torch.int32)
    with patch(
        "vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op.VllmTPUMLAAttention"
    ) as attention:
        VllmMultiHeadLatentAttentionWrapper(
            hidden_size=4,
            num_heads=1,
            scale=1.0,
            qk_nope_head_dim=2,
            qk_rope_head_dim=1,
            v_head_dim=2,
            q_lora_rank=2,
            kv_lora_rank=2,
            mla_modules=modules,
        )
    kwargs = attention.call_args.kwargs
    assert kwargs["topk_indices_buffer"] is modules.topk_indices_buffer


@pytest.mark.parametrize("allowed", [None, False, True])
def test_sparse_mla_op_reads_admission_when_traced(allowed):
    """The op is built before the KV cache is allocated, so it reads the
    layer's admission when traced; an unadmitted layer passes False."""
    impl, layer, _, _ = _make_impl_and_layer()
    layer.layer_name = "model.layers.0.self_attn.attn"
    layer.scale = 0.125
    layer.kv_cache_quantized_dtype = None
    captured = {}

    def jax_op(name, fn, **kwargs):
        captured["core"] = fn
        return MagicMock()

    with (
        patch.object(attention_adapter.pallas, "jax_op", side_effect=jax_op),
        patch.object(
            attention_adapter,
            "get_vllm_model_wrapper_context",
            return_value=SimpleNamespace(mesh="mesh", vllm_config=None),
        ),
        patch(
            "vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention"
        ) as core,
    ):
        impl._build_sparse_mla_op(layer)
        layer.mla_kv_spec = ("nope_spec", "rope_spec")
        if allowed is not None:
            layer.allow_masked_dense = allowed
        captured["core"](*range(11))
    assert core.call_args.kwargs["allow_masked_dense"] is bool(allowed)


@pytest.mark.parametrize(
    "additional_config, expected",
    [({}, True), ({"tpu_sparse_mla_sc_gather_ring": False}, False)],
)
def test_sparse_mla_op_passes_the_gather_ring_setting(additional_config, expected):
    """`tpu_sparse_mla_sc_gather_ring` in `--additional-config` reaches the
    interface as `sparsecore_gather_ring`; unset keeps the ring."""
    impl, layer, _, _ = _make_impl_and_layer()
    layer.layer_name = "model.layers.0.self_attn.attn"
    layer.scale = 0.125
    layer.kv_cache_quantized_dtype = None
    captured = {}

    def jax_op(name, fn, **kwargs):
        captured["core"] = fn
        return MagicMock()

    vllm_config = SimpleNamespace(additional_config=additional_config)
    with (
        patch.object(attention_adapter.pallas, "jax_op", side_effect=jax_op),
        patch.object(
            attention_adapter,
            "get_vllm_model_wrapper_context",
            return_value=SimpleNamespace(mesh="mesh", vllm_config=vllm_config),
        ),
        patch(
            "vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention"
        ) as core,
    ):
        impl._build_sparse_mla_op(layer)
        layer.mla_kv_spec = ("nope_spec", "rope_spec")
        captured["core"](*range(11))
    assert core.call_args.kwargs["sparsecore_gather_ring"] is expected


def test_gather_ring_setting_defaults_on_and_rejects_non_bool():
    assert attention_adapter.sparse_mla_sc_gather_ring(None) is True
    with pytest.raises(ValueError, match="tpu_sparse_mla_sc_gather_ring"):
        attention_adapter.sparse_mla_sc_gather_ring(
            SimpleNamespace(additional_config={"tpu_sparse_mla_sc_gather_ring": "0"})
        )


@pytest.mark.parametrize(
    "gate_mode,q_lora_rank",
    [("none", None), ("none", 2), ("separate", None), ("separate", 2), ("fused", 2)],
)
def test_mla_output_gate_numerics(gate_mode, q_lora_rank):
    wrapper = _gate_wrapper(
        _gate_modules(gate_mode, q_lora_rank),
        q_lora_rank,
        gate_is_fused=gate_mode == "fused",
    )
    result = wrapper(torch.arange(3), torch.ones(3, 4))
    expected = (
        torch.ones(2) if gate_mode == "none" else torch.tensor([0.0, 2.0]).sigmoid()
    )
    torch.testing.assert_close(result, expected.expand(3, -1))


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("fused_qkv_a_proj", None, "requires fused_qkv_a_proj"),
        ("g_proj", torch.nn.Identity(), "cannot also use g_proj"),
    ],
)
def test_mla_rejects_invalid_fused_gate_modules(field, value, message):
    modules = _gate_modules("fused", 2)
    setattr(modules, field, value)
    with pytest.raises(AssertionError, match=message):
        _gate_wrapper(modules, 2, gate_is_fused=True)


def test_mla_fused_gate_requires_q_lora_rank():
    with pytest.raises(AssertionError, match="requires q_lora_rank"):
        _gate_wrapper(_gate_modules("fused", 2), None, gate_is_fused=True)


def test_mla_requires_declared_g_proj():
    gate_modules = _gate_modules("none", 2)
    modules = SimpleNamespace(
        **{f.name: getattr(gate_modules, f.name) for f in fields(gate_modules)}
    )
    del modules.g_proj
    with pytest.raises(AttributeError, match="g_proj"):
        _gate_wrapper(modules, 2)


@pytest.mark.parametrize("layout", ["flipped", "unflipped", "packed"])
def test_mla_weight_layout_is_restored_on_error(layout):
    attention = VllmMLAAttention.__new__(VllmMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.dcp_q_replicate = False
    attention.kv_b_proj = torch.nn.Module()
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    parameter_name = "weight_packed" if layout == "packed" else "weight"
    attention.kv_b_proj.register_parameter(
        parameter_name, torch.nn.Parameter(weight.clone())
    )
    if layout == "flipped":
        setattr(attention.kv_b_proj, WEIGHT_FLIPPED_ATTR, True)

    def upstream_process():
        observed = getattr(attention.kv_b_proj, parameter_name)
        expected = weight.T if layout == "flipped" else weight
        torch.testing.assert_close(observed, expected)
        raise RuntimeError("upstream weight processing failed")

    with (
        patch(
            "vllm.model_executor.layers.attention.mla_attention.MLAAttention.process_weights_after_loading",
            side_effect=upstream_process,
        ),
        pytest.raises(RuntimeError, match="upstream weight processing failed"),
    ):
        attention.process_weights_after_loading()
    torch.testing.assert_close(getattr(attention.kv_b_proj, parameter_name), weight)


@pytest.mark.parametrize("with_scale", [False, True])
def test_qrep_gather_replaces_the_parameter_upstream_registers(with_scale):
    """Under qrep, upstream MLAAttention.process_weights_after_loading leaves
    W_UK_T_dcp_qrep registered as a Parameter; the TPU gather must replace it
    with one, since a module refuses a plain tensor under that name."""
    attention = VllmMLAAttention.__new__(VllmMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.dcp_q_replicate = True
    w_uk_t = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    attention.W_UK_T = torch.nn.Parameter(w_uk_t, requires_grad=False)
    if with_scale:
        attention.W_UK_T_scale = torch.nn.Parameter(
            torch.ones(2, 1, 4), requires_grad=False
        )
    # What upstream's replace_parameter leaves behind.
    attention.W_UK_T_dcp_qrep = torch.nn.Parameter(
        torch.zeros(4, 3, 4), requires_grad=False
    )
    group = SimpleNamespace(
        world_size=2, all_gather=lambda t, dim: torch.cat([t, t + 100], dim=dim)
    )
    with patch(
        "vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op.get_dcp_group",
        return_value=group,
    ):
        attention._gather_dcp_qrep_weights()
    assert isinstance(attention.W_UK_T_dcp_qrep, torch.nn.Parameter)
    torch.testing.assert_close(
        attention.W_UK_T_dcp_qrep, torch.cat([w_uk_t, w_uk_t + 100])
    )
    if with_scale:
        assert isinstance(attention.W_UK_T_dcp_qrep_scale, torch.nn.Parameter)
        assert attention.W_UK_T_dcp_qrep_scale.shape == (4, 1, 4)
    else:
        assert attention.W_UK_T_dcp_qrep_scale is None


def test_no_qrep_leaves_no_replicated_weights():
    attention = VllmMLAAttention.__new__(VllmMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.dcp_q_replicate = False
    attention._gather_dcp_qrep_weights()
    assert attention.W_UK_T_dcp_qrep is None
    assert attention.W_UK_T_dcp_qrep_scale is None


def test_upstream_weight_processing_runs_without_qrep():
    """Upstream would gather W_UK_T across DCP as well; it must see the flag
    off, and the flag must come back whether or not upstream raises."""
    attention = VllmMLAAttention.__new__(VllmMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.kv_b_proj = torch.nn.Module()
    attention.kv_b_proj.register_parameter(
        "weight", torch.nn.Parameter(torch.zeros(2, 3))
    )
    attention.dcp_q_replicate = True
    seen = []

    def upstream_process():
        seen.append(attention.dcp_q_replicate)
        raise RuntimeError("stop after upstream")

    with (
        patch(
            "vllm.model_executor.layers.attention.mla_attention.MLAAttention.process_weights_after_loading",
            side_effect=upstream_process,
        ),
        pytest.raises(RuntimeError, match="stop after upstream"),
    ):
        attention.process_weights_after_loading()
    assert seen == [False]
    assert attention.dcp_q_replicate is True


def test_mla_flipped_projection_requires_weight():
    attention = VllmMLAAttention.__new__(VllmMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.kv_b_proj = torch.nn.Module()
    setattr(attention.kv_b_proj, WEIGHT_FLIPPED_ATTR, True)
    with pytest.raises(AttributeError, match="weight"):
        attention.process_weights_after_loading()


@pytest.mark.parametrize(
    "selected,expected", [("FLASH_ATTN", "FLASH_ATTN"), ("FLASHINFER", "FLASH_ATTN")]
)
def test_tpu_platform_keeps_the_selected_backend_without_mla(selected, expected):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    TpuPlatform.pre_register_and_update()
    attn_selector_config = MagicMock()
    attn_selector_config.use_mla = False
    cls_name = TpuPlatform.get_attn_backend_cls(
        selected_backend=AttentionBackendEnum[selected],
        attn_selector_config=attn_selector_config,
    )
    assert cls_name == AttentionBackendEnum[expected].get_path()
    assert cls_name != AttentionBackendEnum.FLASH_ATTN_MLA.get_path()


class _FakeQProj:
    """A `DCPGroupColumnParallelLinear` stand-in carrying upstream's own
    `_local_view`, so the slicing under test is the real one."""

    qrep_active = True
    _local_view = DCPGroupColumnParallelLinear._local_view

    def __init__(self, group_size: int, rank_in_group: int, out=None):
        self.group_size = group_size
        self.rank_in_group = rank_in_group
        self._out = out

    def __call__(self, _hidden):
        return self._out, None


class _FakeHeadGatherGroup:
    """Serves `all_gather(dim=1)` from a known per-rank stack."""

    def __init__(self, per_rank, rank):
        self.world_size = len(per_rank)
        self.rank_in_group = rank
        self._per_rank = per_rank

    def all_gather(self, tensor, dim=0):
        assert dim == 1
        torch.testing.assert_close(tensor, self._per_rank[self.rank_in_group])
        return torch.cat(self._per_rank, dim=1)


def test_qrep_local_view_matches_the_head_all_gather_order(monkeypatch):
    """qrep replaces the head all-gather with a local slice, so the two must
    agree on where in the group's head axis a rank's own block sits. If they
    disagree the heads are silently permuted and nothing raises."""
    group_size, heads, dim = 4, 3, 5
    torch.manual_seed(0)
    per_rank = [torch.randn(2, heads, dim) for _ in range(group_size)]
    grouped = torch.cat(per_rank, dim=1)

    for rank in range(group_size):
        group = _FakeHeadGatherGroup(per_rank, rank)
        monkeypatch.setattr(cp_mla, "get_dcp_group", lambda g=group: g)
        torch.testing.assert_close(cp_mla.all_gather_heads(per_rank[rank]), grouped)
        nope_dcp, pe_dcp = cp_mla.all_gather_q_nope_pe_heads(
            per_rank[rank][..., :3], per_rank[rank][..., 3:], 3
        )
        torch.testing.assert_close(nope_dcp, grouped[..., :3])
        torch.testing.assert_close(pe_dcp, grouped[..., 3:])
        torch.testing.assert_close(
            _FakeQProj(group_size, rank)._local_view(grouped), per_rank[rank]
        )


def _run_qrep_wrapper(rank_in_group, is_sparse=True, run_forward=True):
    """Build (and optionally run) the MLA wrapper under query replication."""
    group_size, local_heads, num_tokens = 4, 2, 3
    wrapper = VllmMultiHeadLatentAttentionWrapper.__new__(
        VllmMultiHeadLatentAttentionWrapper
    )
    torch.nn.Module.__init__(wrapper)
    wrapper.kimi_preprocess = None
    wrapper.q_lora_rank = None
    wrapper.kv_lora_rank = 4
    wrapper.qk_nope_head_dim = 3
    wrapper.qk_rope_head_dim = 2
    wrapper.qk_head_dim = 5
    wrapper.num_heads = local_heads
    wrapper.v_head_dim = 2
    wrapper.dcp_q_replicate = True
    wrapper.dcp_group_size = group_size
    wrapper.is_sparse = is_sparse
    wrapper.indexer = None
    wrapper.skip_topk = True
    wrapper.topk_indices_buffer = torch.zeros((num_tokens, 8), dtype=torch.int32)
    group_width = local_heads * group_size * wrapper.qk_head_dim
    wrapper.kv_a_proj_with_mqa = lambda hidden: (
        torch.ones((hidden.shape[0], 6), dtype=hidden.dtype),
        None,
    )
    q_values = torch.arange(num_tokens * group_width, dtype=torch.bfloat16).view(
        num_tokens, group_width
    )
    wrapper.q_proj = _FakeQProj(group_size, rank_in_group=rank_in_group, out=q_values)
    wrapper.kv_a_layernorm = lambda value: value
    wrapper.rotary_emb = None
    wrapper.g_proj = None
    wrapper.gate_is_fused = False
    wrapper.mla_attn = MagicMock(
        return_value=torch.ones((num_tokens, 4), dtype=torch.bfloat16)
    )
    wrapper.o_proj = lambda value: (value, None)

    if run_forward:
        VllmMultiHeadLatentAttentionWrapper.forward(
            wrapper,
            positions=torch.arange(num_tokens),
            hidden_states=torch.ones((num_tokens, 8), dtype=torch.bfloat16),
        )

    return wrapper


def test_mla_wrapper_qrep_reshapes_group_heads_and_passes_both_views():
    """With query replication the projection returns the group's heads. Viewing
    them as `num_heads` would fold the extra heads into the token axis, which is
    the `dcp_size * num_tokens` shape mismatch qrep used to crash on."""
    local_heads, group_size, num_tokens = 2, 4, 3
    wrapper = _run_qrep_wrapper(rank_in_group=2)
    (q_nope, q_pe) = wrapper.mla_attn.call_args.args[0]
    rep_nope, rep_pe = wrapper.mla_attn.call_args.kwargs["q_dcp_replicated"]
    # The token axis survives; only the head axis carries the group.
    assert q_nope.shape == (num_tokens, local_heads, wrapper.qk_nope_head_dim)
    assert rep_nope.shape == (
        num_tokens,
        local_heads * group_size,
        wrapper.qk_nope_head_dim,
    )
    assert rep_pe.shape == (
        num_tokens,
        local_heads * group_size,
        wrapper.qk_rope_head_dim,
    )
    # The sparse DCP path reads only the replicated heads, so the per-rank
    # tensor is dead: it is the group's first `local_heads` on every rank.
    torch.testing.assert_close(q_nope, rep_nope[:, :local_heads])
    torch.testing.assert_close(q_pe, rep_pe[:, :local_heads])


def test_mla_wrapper_qrep_dead_shard_is_rank_independent():
    """A rank-dependent slice of the dead shard bakes the rank into the traced
    graph, so every rank traces a different program and precompile peer replay
    refuses every peer artifact."""
    from vllm_torchtpu.compilation.tpu_compiler import _graph_fingerprint

    passed = []
    for rank in (0, 2):
        wrapper = _run_qrep_wrapper(rank_in_group=rank)
        passed.append(wrapper.mla_attn.call_args.args[0])
    for got, want in zip(passed[1], passed[0]):
        torch.testing.assert_close(got, want)

    def _trace_fingerprint(rank: int, *, is_sparse: bool) -> str | None:
        torch._dynamo.reset()
        wrapper = _run_qrep_wrapper(
            rank_in_group=rank, is_sparse=is_sparse, run_forward=False
        )
        if is_sparse:
            wrapper.mla_attn = lambda _q, kv_c, k_pe, **kw: (
                kw["q_dcp_replicated"][0].sum(dim=(-1, -2), keepdim=False).unsqueeze(-1)
                + kv_c[:, :1]
                + k_pe[:, 0, :1]
            )
        else:
            wrapper.mla_attn = lambda q, kv_c, k_pe, **_kw: (
                q[0].sum(dim=(-1, -2), keepdim=False).unsqueeze(-1)
                + kv_c[:, :1]
                + k_pe[:, 0, :1]
            )
        captured = []

        def _capture(gm, _example_inputs):
            captured.append(_graph_fingerprint(gm))
            return gm.forward

        compiled = torch.compile(wrapper.forward, backend=_capture, fullgraph=True)
        compiled(
            positions=torch.arange(3),
            hidden_states=torch.ones((3, 8), dtype=torch.bfloat16),
        )
        assert len(captured) == 1 and captured[0] is not None
        return captured[0]

    assert _trace_fingerprint(0, is_sparse=True) == _trace_fingerprint(
        2, is_sparse=True
    )
    # Negative control: when the per-rank slice is live (dense layer), ranks 0
    # and 2 bake different slice offsets into the FX graph.
    assert _trace_fingerprint(0, is_sparse=False) != _trace_fingerprint(
        2, is_sparse=False
    )


def test_mla_wrapper_qrep_dense_layer_keeps_its_rank_block():
    """Without the sparse DCP path nothing replaces the per-rank q, so it stays
    this rank's block of the group's heads."""
    local_heads = 2
    wrapper = _run_qrep_wrapper(rank_in_group=2, is_sparse=False)
    (q_nope, _) = wrapper.mla_attn.call_args.args[0]
    assert wrapper.mla_attn.call_args.kwargs["q_dcp_replicated"] is None
    full = wrapper.q_proj._out.view(q_nope.shape[0], -1, wrapper.qk_head_dim)
    start = 2 * local_heads
    torch.testing.assert_close(
        q_nope, full[:, start : start + local_heads, : wrapper.qk_nope_head_dim]
    )


def test_mla_forward_qrep_skips_the_gather_and_absorbs_group_heads(monkeypatch):
    """On the sparse DCP path a replicated q is consumed directly, against the
    group-wide `W_UK_T`, and the per-step head all-gather is not run."""
    dcp_size, local_heads, num_tokens = 2, 16, 4
    impl, layer, inputs, _ = _make_impl_and_layer()
    impl.dcp_size = dcp_size
    group_heads = local_heads * dcp_size

    torch.manual_seed(1)
    layer.W_UK_T_dcp_qrep = torch.randn(group_heads, 128, 512) * 0.05
    layer.W_UK_T_dcp_qrep_scale = None
    partial = torch.randn(num_tokens, group_heads, 512)
    lse = torch.zeros(num_tokens, group_heads)
    layer.sparse_mla_dcp_op = MagicMock(return_value=(partial, lse))
    inputs["kv_cache"] = tuple(
        torch.zeros(spec.shape, dtype=spec.torch_dtype)
        for spec in PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            2, 8, 576, torch.float8_e4m3fn
        )
    )

    def _explode(*_args, **_kw):
        raise AssertionError("qrep must not all-gather the query heads")

    monkeypatch.setattr(attention_adapter, "all_gather_heads", _explode)
    monkeypatch.setattr(attention_adapter, "all_gather_q_nope_pe_heads", _explode)
    monkeypatch.setattr(
        attention_adapter,
        "merge_lse_partials_scatter_heads",
        lambda out, _lse, **_kw: out[:, :local_heads, :],
    )

    q_nope_rep = torch.randn(num_tokens, group_heads, 128)
    q_pe_rep = torch.randn(num_tokens, group_heads, 64)
    impl.forward(
        layer=layer,
        **inputs,
        topk_indices=torch.zeros((num_tokens, 8), dtype=torch.int32),
        q_dcp_replicated=(q_nope_rep, q_pe_rep),
    )

    layer.sparse_mla_dcp_op.assert_called_once()
    _cache, ql_nope, q_pe, *_ = layer.sparse_mla_dcp_op.call_args.args
    expected_ql = torch.bmm(
        q_nope_rep.transpose(0, 1), layer.W_UK_T_dcp_qrep
    ).transpose(0, 1)
    torch.testing.assert_close(ql_nope, expected_ql)
    torch.testing.assert_close(q_pe, q_pe_rep)


def _setup_qrep_dcp_layer(partial_dtype=torch.bfloat16):
    impl, layer, inputs, _ = _make_impl_and_layer()
    impl.dcp_size = 2
    torch.manual_seed(2)
    layer.W_UK_T_dcp_qrep = torch.randn(32, 128, 512) * 0.05
    layer.W_UK_T_dcp_qrep_scale = layer.W_UV_dcp_qrep_scale = layer.W_UV = None
    layer.W_UV_dcp_qrep = (torch.randn(32, 512, 128) * 0.05).to(partial_dtype)
    inputs["kv_cache"] = tuple(
        torch.zeros(spec.shape, dtype=spec.torch_dtype)
        for spec in PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            2, 8, 576, torch.float8_e4m3fn
        )
    )
    return impl, layer, inputs


@pytest.mark.parametrize(
    "model_tag,rs_bf16,partial_dtype,w_uv_scale,want_dtype",
    [
        ("backbone", True, torch.bfloat16, False, torch.bfloat16),
        ("backbone", True, torch.bfloat16, True, torch.bfloat16),
        ("backbone", False, torch.bfloat16, False, torch.float32),
        ("backbone", False, torch.float32, True, torch.float32),
        ("eagle_head", True, torch.bfloat16, False, torch.float32),
    ],
)
def test_mla_forward_qrep_applies_w_uv_before_the_merge(
    model_tag, rs_bf16, partial_dtype, w_uv_scale, want_dtype, monkeypatch
):
    impl, layer, inputs = _setup_qrep_dcp_layer(partial_dtype)
    if w_uv_scale:
        layer.W_UV_dcp_qrep_scale = torch.linspace(
            0.25, 2.5, 32 * 128, dtype=torch.float32
        ).reshape(32, 1, 128)
    partial = torch.randn(4, 32, 512).to(partial_dtype)
    layer.sparse_mla_dcp_op = MagicMock(return_value=(partial, torch.zeros(4, 32)))
    monkeypatch.setattr(attention_adapter.envs, "TPU_DCP_RS_OUT_PRECISION", rs_bf16)
    monkeypatch.setattr(
        attention_adapter.vllm_compilation_backends, "model_tag", model_tag
    )
    seen = []
    monkeypatch.setattr(
        attention_adapter,
        "merge_lse_partials_scatter_heads",
        lambda out, _lse, **kw: seen.append((out, kw)) or out[:, :16, :],
    )

    got = impl.forward(
        layer=layer,
        **inputs,
        topk_indices=torch.zeros((4, 8), dtype=torch.int32),
        q_dcp_replicated=(torch.randn(4, 32, 128), torch.randn(4, 32, 64)),
    )
    ((seen_out, kw),) = seen
    assert seen_out.dtype == want_dtype and kw["is_backbone"] == (
        model_tag == "backbone"
    )
    assert kw["use_head_major_rescale"] is True
    if w_uv_scale:
        projected = (
            (
                torch.bmm(
                    partial.to(torch.float32).transpose(0, 1),
                    layer.W_UV_dcp_qrep.to(torch.float32),
                )
                * layer.W_UV_dcp_qrep_scale
            )
            .transpose(0, 1)
            .to(want_dtype)
        )
    else:
        projected = torch.bmm(
            partial.to(want_dtype).transpose(0, 1), layer.W_UV_dcp_qrep.to(want_dtype)
        ).transpose(0, 1)
    torch.testing.assert_close(seen_out, projected)
    torch.testing.assert_close(got, projected[:, :16].to(got.dtype).reshape(4, -1))


def test_mla_forward_oproj_all_reduce_returns_quantized_chunks(monkeypatch):
    impl, layer, inputs = _setup_qrep_dcp_layer()
    layer.W_O_dcp_qrep = torch.zeros((32 * 128, 64), dtype=torch.float8_e4m3fn)
    layer.W_O_dcp_qrep_scale = torch.ones((64,), dtype=torch.float32)
    monkeypatch.setattr(attention_adapter.envs, "TPU_DCP_LSE_MERGE_A2A", False)
    monkeypatch.setattr(attention_adapter, "_MLA_DUPLICATE_O_PROJ_MIN_TOKENS", 256)
    monkeypatch.setattr(attention_adapter, "_MLA_DUPLICATE_O_PROJ_CHUNK_TOKENS", 128)
    weight_calls, merge_calls = [], []
    monkeypatch.setattr(
        attention_adapter,
        "weight_lse_partials",
        lambda out, _lse, dt, chunk: weight_calls.append((out.shape[0], dt, chunk))
        or [(torch.zeros((out.shape[0], 32 * 128)), torch.ones((out.shape[0], 1)))],
    )
    monkeypatch.setattr(
        attention_adapter,
        "merge_lse_partials_scatter_heads",
        lambda out, _lse, **kw: merge_calls.append(out.shape[0]) or out[:, :16, :],
    )

    for tag, n_tok, want_list in (
        ("backbone", 256, True),
        ("backbone", 512, True),
        ("backbone", 16, False),
        ("backbone", 128, False),
        ("eagle_head", 256, False),
    ):
        monkeypatch.setattr(
            attention_adapter.vllm_compilation_backends, "model_tag", tag
        )
        layer.sparse_mla_dcp_op = MagicMock(
            return_value=(
                torch.randn(n_tok, 32, 512, dtype=torch.bfloat16),
                torch.zeros(n_tok, 32),
            )
        )
        got = impl.forward(
            layer=layer,
            **inputs,
            topk_indices=torch.zeros((n_tok, 8), dtype=torch.int32),
            q_dcp_replicated=(torch.randn(n_tok, 32, 128), torch.randn(n_tok, 32, 64)),
        )
        assert isinstance(got, list if want_list else torch.Tensor)
    assert weight_calls == [
        (256, torch.float8_e4m3fn, 128),
        (512, torch.float8_e4m3fn, 128),
    ]
    assert merge_calls == [16, 128, 256]

    # When TPU_DCP_LSE_MERGE_A2A=True, buckets up to A2A_MAX_TOKENS stay on
    # the A2A merge instead of chunked o_proj.
    weight_calls.clear()
    merge_calls.clear()
    monkeypatch.setattr(attention_adapter.envs, "TPU_DCP_LSE_MERGE_A2A", True)
    monkeypatch.setattr(attention_adapter.envs, "TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS", 256)
    monkeypatch.setattr(
        attention_adapter.vllm_compilation_backends, "model_tag", "backbone"
    )
    for n_tok, want_list in ((256, False), (512, True)):
        layer.sparse_mla_dcp_op = MagicMock(
            return_value=(
                torch.randn(n_tok, 32, 512, dtype=torch.bfloat16),
                torch.zeros(n_tok, 32),
            )
        )
        got = impl.forward(
            layer=layer,
            **inputs,
            topk_indices=torch.zeros((n_tok, 8), dtype=torch.int32),
            q_dcp_replicated=(torch.randn(n_tok, 32, 128), torch.randn(n_tok, 32, 64)),
        )
        assert isinstance(got, list if want_list else torch.Tensor)
    assert weight_calls == [(512, torch.float8_e4m3fn, 128)]
    assert merge_calls == [256]


def test_mla_after_jax_and_fake_after():
    x = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.bfloat16)
    dep = jnp.array([[9.0, 8.0], [7.0, 6.0]], dtype=jnp.bfloat16)
    out = mla_attention_op._after_jax(x, dep)  # noqa: SLF001
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    np.testing.assert_array_equal(
        np.asarray(out, np.float32), np.asarray(x, np.float32)
    )

    fake_x = torch.empty((4, 8), dtype=torch.bfloat16)
    fake_dep = torch.empty((2, 3), dtype=torch.float32)
    fake_out = mla_attention_op._fake_after(fake_x, fake_dep)  # noqa: SLF001
    assert fake_out.shape == fake_x.shape
    assert fake_out.dtype == fake_x.dtype


def test_fp8_weight_dcp_requires_per_channel_e4m3fn(monkeypatch, caplog):
    gather_calls = []
    fake_group = SimpleNamespace(
        world_size=2,
        all_gather=lambda t, dim=0: gather_calls.append((t.shape, dim))
        or torch.cat([t, t], dim=dim),
    )
    monkeypatch.setattr(fp8_mod, "get_dcp_group", lambda: fake_group)

    caplog.set_level(logging.WARNING)
    for quant_cfg in (
        ("float8_e4m3fn", torch.float8_e4m3fn, 128, True),
        ("float8_e4m3fn", torch.float8_e4m3fn, None, True),
        ("float8_e5m2", torch.float8_e5m2, None, False),
    ):
        layer = torch.nn.Module()
        layer.logical_widths = [128]
        setattr(layer, DCP_ROWS_ATTR, True)
        w = torch.randn((128, 256)).to(torch.float8_e4m3fn)
        s = torch.full((1, 2), 0.25)
        layer.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
        layer.register_parameter(
            "weight_scale_inv", torch.nn.Parameter(s, requires_grad=False)
        )
        fp8_mod._process_fp8_linear_weights(  # noqa: SLF001
            layer,
            block_quant=True,
            weight_block_size=(128, 128),
            linear_config=None,
            linear_quant_config=quant_cfg,
        )
        assert not hasattr(layer, "weight_dcp")
        assert not hasattr(layer, "weight_scale_dcp")
        assert getattr(layer, DCP_ROWS_SKIPPED_ATTR, False) is True
    assert gather_calls == []
    assert any(
        "Skipping TPU_DCP_DUPLICATE_O_PROJ replicated FP8 weight" in r.message
        for r in caplog.records
    )

    # A subsequent eligible per-channel e4m3fn load clears the skip marker.
    fp8_mod._process_fp8_linear_weights(  # noqa: SLF001
        layer,
        block_quant=True,
        weight_block_size=(128, 128),
        linear_config=None,
        linear_quant_config=("float8_e4m3fn", torch.float8_e4m3fn, None, False),
    )
    assert hasattr(layer, "weight_dcp")
    assert not hasattr(layer, DCP_ROWS_SKIPPED_ATTR)


def test_mla_uv_and_oproj_gates_preserve_bucket_graph_signature(monkeypatch):
    for val, edge in ((0, 0), (1, 0), (64, 32), (256, 128), (100, 99)):
        assert attention_adapter._bucket_gate_edge(val) == edge

    dcp_size, local_heads, hidden_size, kv_lora, qk_nope, qk_rope, v_dim = (
        2,
        2,
        8,
        4,
        3,
        2,
        2,
    )
    group_heads = local_heads * dcp_size
    wrapper = _run_qrep_wrapper(rank_in_group=0, is_sparse=True, run_forward=False)
    wrapper.dcp_group_size = dcp_size
    wrapper.topk_indices_buffer = torch.zeros((512, 8), dtype=torch.int32)
    wrapper.kv_a_proj_with_mqa = torch.nn.Linear(
        hidden_size, kv_lora + qk_rope, bias=False, dtype=torch.bfloat16
    )

    class _LinearQProj(torch.nn.Module):
        qrep_active = True
        _local_view = DCPGroupColumnParallelLinear._local_view
        group_size, rank_in_group = dcp_size, 0

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(
                hidden_size,
                group_heads * (qk_nope + qk_rope),
                bias=False,
                dtype=torch.bfloat16,
            )

        def forward(self, x):
            return self.proj(x), None

    class _FakeFP8OProj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros((local_heads * v_dim, hidden_size), dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.weight_scale = torch.nn.Parameter(
                torch.ones((hidden_size,), dtype=torch.float32), requires_grad=False
            )
            self.bias = None

        def forward(self, x):
            return (x @ self.weight) * self.weight_scale.to(x.dtype), None

    wrapper.q_proj, wrapper.kv_a_layernorm, wrapper.o_proj = (
        _LinearQProj(),
        torch.nn.Identity(),
        _FakeFP8OProj(),
    )

    impl = attention_adapter.PallasMLAttentionBackendImpl.__new__(
        attention_adapter.PallasMLAttentionBackendImpl
    )
    impl.dcp_size, impl.pcp_kv_gather, impl._get_kv_scales = (
        dcp_size,
        False,
        lambda _layer: (None, None, None),
    )

    mla_attn = torch.nn.Module()
    (
        mla_attn.num_heads,
        mla_attn.kv_lora_rank,
        mla_attn.qk_rope_head_dim,
        mla_attn.v_head_dim,
    ) = (local_heads, kv_lora, qk_rope, v_dim)
    mla_attn.kv_cache_quantized_dtype = None
    for name, shape, dt in (
        ("W_UK_T_dcp_qrep", (group_heads, qk_nope, kv_lora), torch.bfloat16),
        ("W_UK_T_dcp_qrep_scale", (group_heads, 1, kv_lora), torch.bfloat16),
        ("W_UV", (local_heads, kv_lora, v_dim), torch.bfloat16),
        ("W_UV_scale", (local_heads, 1, v_dim), torch.bfloat16),
        ("W_UV_dcp_qrep", (group_heads, kv_lora, v_dim), torch.bfloat16),
        ("W_UV_dcp_qrep_scale", (group_heads, 1, v_dim), torch.bfloat16),
        ("W_O_dcp_qrep", (group_heads * v_dim, hidden_size), torch.float8_e4m3fn),
        ("W_O_dcp_qrep_scale", (hidden_size,), torch.float32),
    ):
        setattr(
            mla_attn,
            name,
            torch.nn.Parameter(torch.ones(shape, dtype=dt), requires_grad=False),
        )
    kv_cache = (torch.zeros((2, 8, kv_lora)), torch.zeros((2, 8, qk_rope)))
    attn_meta = SimpleNamespace(
        seq_lens=torch.ones((1,), dtype=torch.int32),
        block_tables=torch.zeros((1, 2), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    mla_attn.sparse_mla_dcp_op = lambda _c, q_n, *_a: (
        q_n,
        torch.zeros((q_n.shape[0], group_heads), dtype=torch.float32),
    )
    mla_attn.forward = lambda q, kv_c, k_pe, **kw: impl.forward(
        mla_attn, q, kv_c, k_pe, kv_cache, attn_meta, **kw
    )
    wrapper.mla_attn = mla_attn

    monkeypatch.setattr(attention_adapter.envs, "TPU_DCP_LSE_MERGE_A2A", False)
    monkeypatch.setattr(attention_adapter, "_MLA_DUPLICATE_O_PROJ_MIN_TOKENS", 256)
    monkeypatch.setattr(attention_adapter, "_MLA_DUPLICATE_O_PROJ_CHUNK_TOKENS", 128)
    monkeypatch.setattr(
        attention_adapter.vllm_compilation_backends, "model_tag", "backbone"
    )
    monkeypatch.setattr(
        attention_adapter,
        "merge_lse_partials_scatter_heads",
        lambda out, _l, **_k: out[:, :local_heads, :],
    )
    monkeypatch.setattr(
        attention_adapter,
        "weight_lse_partials",
        lambda out, _l, dt, chunk: [
            (
                c.reshape(c.shape[0], -1).to(dt),
                torch.ones((c.shape[0], 1), dtype=torch.float32),
            )
            for c in out.split(chunk, dim=0)
        ],
    )
    monkeypatch.setattr(
        mla_attention_op,
        "prequantized_matmul",
        lambda x, x_s, w, w_s: (x.float() * x_s @ w.float() * w_s).to(torch.bfloat16),
    )
    monkeypatch.setattr(mla_attention_op, "_after", lambda y, _dep: y)
    monkeypatch.setattr(
        mla_attention_op, "tensor_model_parallel_all_reduce", lambda y: y
    )

    signatures = []
    with shape_variants.warmup() as executables:
        for idx, n_tok in enumerate((16, 64, 256)):
            torch._dynamo.reset()
            captured = []
            compiled = torch.compile(
                wrapper.forward,
                backend=lambda gm, _ex, _c=captured: _c.append(gm) or gm.forward,
                fullgraph=True,
                dynamic=True,
            )
            pos, hid = (
                torch.arange(n_tok),
                torch.ones((n_tok, hidden_size), dtype=torch.bfloat16),
            )
            torch._dynamo.mark_dynamic(pos, 0)
            torch._dynamo.mark_dynamic(hid, 0)
            assert compiled(positions=pos, hidden_states=hid).shape == (
                n_tok,
                hidden_size,
            )
            gm = captured[0]
            signatures.append(shape_variants._signature(gm))
            if idx == 0:
                executables.put("cache", "sub0", gm, gm.forward)
            else:
                assert executables.get("cache", "sub0", gm) is not None
    assert signatures[0] == signatures[1] == signatures[2]


def test_mla_oproj_all_reduce_guards_and_weight_reload(monkeypatch, caplog):
    assert "TPU_DCP_DUPLICATE_O_PROJ" in TpuPlatform.additional_env_vars
    assert (
        attention_adapter._MLA_DUPLICATE_O_PROJ_MIN_TOKENS,
        attention_adapter._MLA_DUPLICATE_O_PROJ_CHUNK_TOKENS,
    ) == (256, 512)
    monkeypatch.setenv("TPU_DCP_DUPLICATE_O_PROJ", "1")
    assert tpu_compiler._tpu_compile_env_factors()["TPU_DCP_DUPLICATE_O_PROJ"] is True
    monkeypatch.setattr(envs, "TPU_DCP_DUPLICATE_O_PROJ", True)

    for with_bias, reduce_results, pcp_size in (
        (False, True, 1),
        (True, True, 1),
        (False, False, 1),
        (False, True, 2),
    ):
        modules = _gate_modules("none", 2)
        modules.is_sparse = True
        modules.q_b_proj.qrep_active, modules.q_b_proj.group_size = True, 2
        modules.o_proj.bias = torch.nn.Parameter(torch.ones(2)) if with_bias else None
        modules.o_proj.reduce_results = reduce_results
        fake_attn = torch.nn.Module()
        fake_attn.dcp_q_replicate = True
        pcp_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size)
        )
        caplog.clear()
        caplog.set_level(logging.WARNING)
        with (
            patch.object(
                mla_attention_op,
                "get_current_vllm_config_or_none",
                return_value=pcp_cfg,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op.VllmTPUMLAAttention",
                return_value=fake_attn,
            ),
        ):
            w = VllmMultiHeadLatentAttentionWrapper(
                hidden_size=4,
                num_heads=1,
                scale=1.0,
                qk_nope_head_dim=2,
                qk_rope_head_dim=1,
                v_head_dim=2,
                q_lora_rank=2,
                kv_lora_rank=2,
                mla_modules=modules,
            )
        expect_enabled = (not with_bias) and reduce_results and pcp_size == 1
        assert getattr(modules.o_proj, DCP_ROWS_ATTR, False) is expect_enabled
        assert (getattr(w.mla_attn, "o_proj", None) is modules.o_proj) is expect_enabled
        if pcp_size > 1:
            assert any(
                "prefill_context_parallel_size > 1" in r.message for r in caplog.records
            )

    fake_group = SimpleNamespace(
        world_size=2, all_gather=lambda t, dim=0: torch.cat([t, t * 2.0], dim=dim)
    )
    monkeypatch.setattr(fp8_mod, "get_dcp_group", lambda: fake_group)
    monkeypatch.setattr(mla_attention_op, "get_dcp_group", lambda: fake_group)
    monkeypatch.setattr(mla_attention_op, "get_prequantized_matmul_op", lambda: None)

    method = fp8_mod.VllmFp8LinearMethodTPU.__new__(fp8_mod.VllmFp8LinearMethodTPU)
    method.online_fp8, method.online_fp8_policy, method.linear_config = (
        False,
        None,
        None,
    )
    method.quant_config = SimpleNamespace(is_checkpoint_fp8_serialized=True)
    method.block_quant, method.weight_block_size = True, (128, 128)
    method._linear_quant_config = ("float8_e4m3fn", torch.float8_e4m3fn, None, False)

    n_out, k_local = 128, 256
    o_proj = torch.nn.Module()
    o_proj.logical_widths = [n_out]
    setattr(o_proj, DCP_ROWS_ATTR, True)
    torch.manual_seed(17)
    w1, s1 = (
        torch.randn((n_out, k_local)).to(torch.float8_e4m3fn),
        torch.full((1, 2), 0.25),
    )
    for k, v in (
        ("weight", w1),
        ("weight_scale_inv", s1),
        ("weight_scale", s1.clone()),
    ):
        o_proj.register_parameter(k, torch.nn.Parameter(v, requires_grad=False))

    mla = mla_attention_op.VllmTPUMLAAttention.__new__(
        mla_attention_op.VllmTPUMLAAttention
    )
    torch.nn.Module.__init__(mla)
    mla.prefix = mla.layer_name = "model.layers.0.self_attn.attn"
    mla.act_dtype = torch.bfloat16
    mla.dcp_q_replicate = True
    mla.dcp_manager = None
    mla.is_amx_bmm_enabled = mla.is_aiter_triton_fp4_bmm_enabled = (
        mla.is_aiter_triton_fp8_bmm_enabled
    ) = False
    mla.q_pad_num_heads = mla.quant_config = None
    mla.kv_lora_rank, mla.num_heads, mla.qk_nope_head_dim, mla.v_head_dim = 8, 2, 4, 4
    kv_b_proj = torch.nn.Module()
    kv_b_proj.register_parameter(
        "weight", torch.nn.Parameter(torch.ones((16, 8)), requires_grad=False)
    )
    setattr(kv_b_proj, WEIGHT_FLIPPED_ATTR, True)
    mla.kv_b_proj, mla.o_proj = kv_b_proj, o_proj
    mla.impl = MagicMock(
        _get_kv_scales=MagicMock(return_value=(None, None, None)),
        dcp_size=1,
        pcp_kv_gather=False,
    )

    orig_to, orig_dev = torch.Tensor.to, torch.device

    def cpu_to(self, *a, **kw):
        return orig_to(
            self,
            *("cpu" if str(x).startswith("tpu") else x for x in a),
            **(
                {**kw, "device": "cpu"}
                if str(kw.get("device", "")).startswith("tpu")
                else kw
            ),
        )

    caplog.set_level(logging.WARNING)
    with (
        patch.object(mla_attention_op, "should_quantize_on_load", return_value=False),
        patch.object(mla_attention_op, "synchronize_tensors"),
        patch(
            "vllm.model_executor.layers.attention.mla_attention.split_kv_b_proj",
            side_effect=lambda proj, *a, **k: (
                torch.ones((8, 2, 4)),
                torch.ones((8, 2, 4)),
            ),
        ),
        patch(
            "vllm.model_executor.layers.attention.mla_attention.set_default_quant_scales"
        ),
        patch(
            "vllm.model_executor.layers.attention.mla_attention.get_dcp_group",
            return_value=fake_group,
        ),
        patch.object(
            torch,
            "device",
            lambda d, *a, **k: orig_dev(
                "cpu" if str(d).startswith("tpu") else d, *a, **k
            ),
        ),
        patch.object(torch.Tensor, "to", cpu_to),
    ):
        method.process_weights_after_loading(o_proj)
        mla.process_weights_after_loading()
        assert mla.W_O_dcp_qrep.shape == (k_local * 2, n_out)
        assert mla.W_UV_dcp_qrep is not None
        torch.testing.assert_close(
            mla.W_UV_dcp_qrep, fake_group.all_gather(mla.W_UV.contiguous(), dim=0)
        )
        w_ptr, s_ptr = mla.W_O_dcp_qrep.data_ptr(), mla.W_O_dcp_qrep_scale.data_ptr()
        first_deq = mla.W_O_dcp_qrep.float() * mla.W_O_dcp_qrep_scale

        caplog.clear()
        method.process_weights_after_loading(o_proj)
        mla.process_weights_after_loading()
        assert mla.W_O_dcp_qrep.data_ptr() == w_ptr
        assert not [r for r in caplog.records if "FP8 o_proj" in r.message]

        assert o_proj.weight_block_size == (1, k_local)
        w2 = torch.randn((n_out, k_local)).to(torch.float8_e4m3fn)
        o_proj.register_parameter("weight", torch.nn.Parameter(w2, requires_grad=False))
        o_proj.register_parameter(
            "weight_scale_inv",
            torch.nn.Parameter(torch.full((1, 2), 0.75), requires_grad=False),
        )
        kv_b_proj.register_parameter(
            "weight", torch.nn.Parameter(torch.ones((16, 8)) * 2.0, requires_grad=False)
        )
        method.process_weights_after_loading(o_proj)
        mla.process_weights_after_loading()
        assert (mla.W_O_dcp_qrep.data_ptr(), mla.W_O_dcp_qrep_scale.data_ptr()) == (
            w_ptr,
            s_ptr,
        )
        reloaded = mla.W_O_dcp_qrep.float() * mla.W_O_dcp_qrep_scale
        torch.testing.assert_close(
            reloaded,
            fake_group.all_gather(w2.float() * 0.75, dim=1).T,
            rtol=0.15,
            atol=0.15,
        )
        assert not torch.allclose(reloaded, first_deq)

        caplog.clear()
        saved_w_o, saved_w_o_scale = mla.W_O_dcp_qrep, mla.W_O_dcp_qrep_scale
        mla.W_O_dcp_qrep = mla.W_O_dcp_qrep_scale = None
        skipped_o = torch.nn.Module()
        skipped_o.logical_widths = [n_out]
        setattr(skipped_o, DCP_ROWS_ATTR, True)
        skipped_o.register_parameter(
            "weight", torch.nn.Parameter(w1.clone(), requires_grad=False)
        )
        skipped_o.register_parameter(
            "weight_scale_inv", torch.nn.Parameter(s1.clone(), requires_grad=False)
        )
        fp8_mod._process_fp8_linear_weights(  # noqa: SLF001
            skipped_o,
            block_quant=True,
            weight_block_size=(128, 128),
            linear_config=None,
            linear_quant_config=("float8_e4m3fn", torch.float8_e4m3fn, 128, True),
        )
        mla.o_proj = skipped_o
        with patch.object(mla_attention_op, "logger") as mock_logger:
            mla.process_weights_after_loading()
        assert mla.W_O_dcp_qrep is None
        assert mla.W_UV_dcp_qrep is None
        mock_logger.warning_once.assert_not_called()

        mla.o_proj = o_proj
        mla.process_weights_after_loading()
        assert mla.W_O_dcp_qrep is None
        assert mla.W_UV_dcp_qrep is None
        fallback_msgs = [r.message for r in caplog.records if "FP8 o_proj" in r.message]
        assert len(fallback_msgs) == 1
        assert "per-channel float8_e4m3fn" in fallback_msgs[0]

        # With eligible W_O_dcp_qrep, PCP=1 gathers W_UV_dcp_qrep (and scale)
        # while PCP > 1 skips them even with TPU_DCP_DUPLICATE_O_PROJ=1.
        mla.W_O_dcp_qrep, mla.W_O_dcp_qrep_scale = saved_w_o, saved_w_o_scale
        mla.W_UV_scale = torch.linspace(0.5, 1.5, 2 * 4).reshape(2, 1, 4)
        pcp1_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1)
        )
        with patch.object(
            mla_attention_op, "get_current_vllm_config_or_none", return_value=pcp1_cfg
        ):
            mla._gather_dcp_qrep_weights()
        assert mla.W_O_dcp_qrep is not None
        assert mla.W_UV_dcp_qrep is not None
        assert mla.W_UV_dcp_qrep_scale is not None
        torch.testing.assert_close(
            mla.W_UV_dcp_qrep, fake_group.all_gather(mla.W_UV.contiguous(), dim=0)
        )
        torch.testing.assert_close(
            mla.W_UV_dcp_qrep_scale,
            fake_group.all_gather(mla.W_UV_scale.contiguous(), dim=0),
        )

        pcp2_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=2)
        )
        with patch.object(
            mla_attention_op, "get_current_vllm_config_or_none", return_value=pcp2_cfg
        ):
            mla._gather_dcp_qrep_weights()
        assert mla.W_O_dcp_qrep is not None
        assert mla.W_UV_dcp_qrep is None
        assert mla.W_UV_dcp_qrep_scale is None

    # Under pcp_kv_gather=True, forward must not apply uv_first to
    # _forward_pcp_kv_gather output (which has kv_lora_rank, not v_head_dim).
    impl, layer, inputs = _setup_qrep_dcp_layer()
    impl.pcp_kv_gather = True
    layer.W_UV = torch.randn(16, 512, 128, dtype=torch.bfloat16) * 0.05
    pcp_out = torch.randn(4, 16, 512, dtype=torch.bfloat16)
    monkeypatch.setattr(attention_adapter, "is_pcp_kv_gather_metadata", lambda _m: True)
    monkeypatch.setattr(impl, "_forward_pcp_kv_gather", lambda *_a, **_k: pcp_out)
    got = impl.forward(
        layer=layer,
        **inputs,
        topk_indices=torch.zeros((4, 8), dtype=torch.int32),
        q_dcp_replicated=(torch.randn(4, 32, 128), torch.randn(4, 32, 64)),
    )
    want = (
        torch.bmm(pcp_out.transpose(0, 1), layer.W_UV)
        .transpose(0, 1)
        .to(got.dtype)
        .reshape(4, 16 * 128)
    )
    torch.testing.assert_close(got, want)


def test_fp8_linear_non_block_reentry_and_reload():
    """Verify `WEIGHT_FLIPPED_ATTR` on `layer.weight` prevents double-transpose on
    re-entry for non-block square FP8 weights while allowing fresh weight reload."""
    method = fp8_mod.VllmFp8LinearMethodTPU.__new__(fp8_mod.VllmFp8LinearMethodTPU)
    method.online_fp8, method.online_fp8_policy, method.linear_config = (
        False,
        None,
        None,
    )
    method.quant_config = SimpleNamespace(is_checkpoint_fp8_serialized=True)
    method.block_quant, method.weight_block_size = False, None
    method._linear_quant_config = ("float8_e4m3fn", torch.float8_e4m3fn, None, False)

    n = 16
    layer = torch.nn.Module()
    layer.logical_widths = [n]
    torch.manual_seed(41)
    # Asymmetric square weights so an accidental transpose changes values.
    w1 = torch.triu(torch.randn((n, n)) + 1.5).to(torch.float8_e4m3fn)
    s1 = torch.full((n, 1), 0.25)
    layer.register_parameter("weight", torch.nn.Parameter(w1, requires_grad=False))
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(s1, requires_grad=False)
    )

    method.process_weights_after_loading(layer)
    first_w = layer.weight.detach().clone()
    first_s = layer.weight_scale.detach().clone()
    first_ptr = layer.weight.data_ptr()
    torch.testing.assert_close(
        first_w.float() * first_s, (w1.float() * s1).T, rtol=0.15, atol=0.15
    )

    # Second call with the same Parameter must be a no-op (no double-transpose).
    method.process_weights_after_loading(layer)
    assert layer.weight.data_ptr() == first_ptr
    assert torch.equal(layer.weight, first_w)
    assert torch.equal(layer.weight_scale, first_s)

    # Fresh weight Parameter (simulating weight reload) must requantize and flip.
    w2 = torch.tril(torch.randn((n, n)) - 1.5).to(torch.float8_e4m3fn)
    s2 = torch.full((n, 1), 0.5)
    layer.register_parameter("weight", torch.nn.Parameter(w2, requires_grad=False))
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(s2, requires_grad=False)
    )
    method.process_weights_after_loading(layer)
    reloaded = layer.weight.float() * layer.weight_scale
    torch.testing.assert_close(reloaded, (w2.float() * s2).T, rtol=0.15, atol=0.15)
    assert not torch.allclose(reloaded, w2.float() * s2, rtol=0.15, atol=0.15)
    assert not torch.allclose(reloaded, first_w.float() * first_s)


def test_prequantized_matmul_jax_and_fake():
    rng = np.random.default_rng(20261222)
    m, k, n = 16, 32, 24
    x_q_np = rng.standard_normal((m, k)).astype(np.float32)
    x_s_np = (rng.random((m, 1)) + 0.25).astype(np.float32)
    w_q_np = rng.standard_normal((k, n)).astype(np.float32)
    w_s_np = (rng.random((n,)) + 0.25).astype(np.float32)

    x_q_j = jnp.asarray(x_q_np, dtype=jnp.float8_e4m3fn)
    x_s_j = jnp.asarray(x_s_np, dtype=jnp.float32)
    w_q_j = jnp.asarray(w_q_np, dtype=jnp.float8_e4m3fn)
    w_s_j = jnp.asarray(w_s_np, dtype=jnp.float32)

    got = linear_common._prequantized_matmul_jax(x_q_j, x_s_j, w_q_j, w_s_j)
    assert got.shape == (m, n) and got.dtype == jnp.bfloat16
    ref = (np.asarray(x_q_j, np.float32) * x_s_np) @ (
        np.asarray(w_q_j, np.float32) * w_s_np
    )
    np.testing.assert_allclose(np.asarray(got, np.float32), ref, rtol=2e-2, atol=2e-2)

    op = linear_common.get_prequantized_matmul_op()
    assert op is linear_common.get_prequantized_matmul_op()
    with FakeTensorMode():
        out = linear_common.prequantized_matmul(
            torch.empty((m, k), dtype=torch.float8_e4m3fn),
            torch.empty((m, 1), dtype=torch.float32),
            torch.empty((k, n), dtype=torch.float8_e4m3fn),
            torch.empty((n,), dtype=torch.float32),
        )
    assert out.shape == (m, n) and out.dtype == torch.bfloat16


@pytest.mark.tpu_test
def test_prequantized_matmul_op_on_tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("pallas::prequantized_matmul execution requires a TPU")
    torch.manual_seed(20261222)
    m, k, n = 16, 128, 64
    x_q = torch.randn((m, k)).to(torch.float8_e4m3fn)
    x_scale = torch.rand((m, 1), dtype=torch.float32) + 0.25
    w_q = torch.randn((k, n)).to(torch.float8_e4m3fn)
    w_s = torch.rand((n,), dtype=torch.float32) + 0.25

    linear_common.get_prequantized_matmul_op()
    got = linear_common.prequantized_matmul(
        x_q.to("tpu"), x_scale.to("tpu"), w_q.to("tpu"), w_s.to("tpu")
    ).cpu()
    assert got.shape == (m, n) and got.dtype == torch.bfloat16
    ref = (x_q.float() * x_scale) @ (w_q.float() * w_s)
    torch.testing.assert_close(got.float(), ref, rtol=2e-2, atol=2e-2)


def test_mla_forward_without_qrep_still_gathers(monkeypatch):
    """The gather is only skipped when a replicated q actually arrives; the
    unreplicated DCP path is untouched."""
    dcp_size, local_heads, num_tokens = 2, 16, 4
    impl, layer, inputs, _ = _make_impl_and_layer()
    impl.dcp_size = dcp_size

    partial = torch.randn(num_tokens, local_heads * dcp_size, 512)
    lse = torch.zeros(num_tokens, local_heads * dcp_size)
    layer.sparse_mla_dcp_op = MagicMock(return_value=(partial, lse))
    inputs["kv_cache"] = tuple(
        torch.zeros(spec.shape, dtype=spec.torch_dtype)
        for spec in PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            2, 8, 576, torch.float8_e4m3fn
        )
    )

    gathered = []
    monkeypatch.setattr(
        attention_adapter,
        "all_gather_heads",
        lambda t, **_kw: (gathered.append(t), t.repeat(1, dcp_size, 1))[1],
    )
    monkeypatch.setattr(
        attention_adapter,
        "merge_lse_partials_scatter_heads",
        lambda out, _lse, **_kw: out[:, :local_heads, :],
    )

    impl.forward(
        layer=layer,
        **inputs,
        topk_indices=torch.zeros((num_tokens, 8), dtype=torch.int32),
    )

    assert len(gathered) == 2
    assert all(t.shape[1] == local_heads for t in gathered)

    # Also verify the default fused Q gather path (`all_gather_q_nope_pe_heads`)
    fused_calls = []
    monkeypatch.setattr(
        attention_adapter,
        "all_gather_heads",
        cp_mla.all_gather_heads,
    )
    monkeypatch.setattr(
        attention_adapter,
        "all_gather_q_nope_pe_heads",
        lambda nope, pe, rank, **_kw: (
            fused_calls.append((nope, pe, rank)),
            (nope.repeat(1, dcp_size, 1), pe.repeat(1, dcp_size, 1)),
        )[1],
    )
    impl.forward(
        layer=layer,
        **inputs,
        topk_indices=torch.zeros((num_tokens, 8), dtype=torch.int32),
    )
    assert len(fused_calls) == 1
    assert fused_calls[0][0].shape[1] == local_heads
    assert fused_calls[0][1].shape[1] == local_heads
    assert fused_calls[0][2] == layer.kv_lora_rank

    # Negative control: disabling TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER falls back
    # to two separate all_gather_heads calls.
    unfused_calls = []
    monkeypatch.setenv("TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER", "0")
    monkeypatch.setattr(
        attention_adapter,
        "all_gather_heads",
        lambda t, **_kw: (unfused_calls.append(t), t.repeat(1, dcp_size, 1))[1],
    )
    impl.forward(
        layer=layer,
        **inputs,
        topk_indices=torch.zeros((num_tokens, 8), dtype=torch.int32),
    )
    assert len(unfused_calls) == 2
    assert len(fused_calls) == 1


def test_mla_forward_uses_context_without_runtime_kv_scale_state():
    attention = VllmMLAAttention.__new__(VllmMLAAttention)
    torch.nn.Module.__init__(attention)
    attention.layer_name = "model.layers.0.attn"
    attention.impl = MagicMock()
    attention.impl.forward.return_value = "out"
    q, kv_c_normed, k_pe = torch.zeros(1), torch.zeros(2), torch.zeros(3)
    with (
        patch.object(
            torch.ops.vllm, "maybe_calc_kv_scales", create=True
        ) as calc_scales,
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops."
            "mla_attention_op.get_attention_context",
            return_value=("meta", None, "cache", None),
        ),
    ):
        assert attention(q, kv_c_normed, k_pe) == "out"
    calc_scales.assert_not_called()
    attention.impl.forward.assert_called_once()
    assert attention.impl.forward.call_args.kwargs["attn_metadata"] == "meta"
    assert attention.impl.forward.call_args.kwargs["kv_cache"] == "cache"


def test_indexer_kv_cache_mode_env_validation(monkeypatch):
    """VLLM_TPU_INDEXER_KV_CACHE_MODE defaults to 'sal', normalizes case, and
    rejects unknown modes."""
    import importlib

    st_mod = importlib.import_module(
        "vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk"
    )
    assert "VLLM_TPU_INDEXER_KV_CACHE_MODE" in TpuPlatform.additional_env_vars
    assert "TPU_USE_RAIDEN_KV_CACHE_MANAGER" in TpuPlatform.additional_env_vars
    assert "TPU_RAIDEN_GLM_ADMISSION" in TpuPlatform.additional_env_vars
    assert "TPU_KV_RESHARD_TRANSPORT" in TpuPlatform.additional_env_vars
    assert (
        envs.DEFAULT_INDEXER_KV_CACHE_MODE
        == st_mod.DEFAULT_INDEXER_KV_CACHE_MODE
        == "sal"
    )
    monkeypatch.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    assert envs.environment_variables["VLLM_TPU_INDEXER_KV_CACHE_MODE"]() == "sal"
    assert st_mod.indexer_kv_layout(256) == st_mod.KVLayout.SEQ_ALONG_LANE

    for raw, expected in [("HAS", "has"), ("SAL", "sal"), ("Xla", "xla")]:
        monkeypatch.setenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raw)
        assert (
            envs.environment_variables["VLLM_TPU_INDEXER_KV_CACHE_MODE"]() == expected
        )

    monkeypatch.setenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", "invalid_mode")
    with pytest.raises(ValueError, match="VLLM_TPU_INDEXER_KV_CACHE_MODE"):
        envs.environment_variables["VLLM_TPU_INDEXER_KV_CACHE_MODE"]()


@pytest.mark.parametrize(
    "num_tokens,enabled,min_tokens,expected",
    [
        (16, True, 64, False),  # decode bucket keeps the all-gather merge
        (32, True, 64, False),
        (64, True, 64, True),  # the threshold itself takes the all-to-all
        (4096, True, 64, True),
        (4096, False, 64, False),  # the flag off wins at every bucket
        (16, False, 0, False),
        (16, True, 0, True),  # min_tokens=0: all-to-all at every bucket
    ],
)
def test_dcp_indexer_a2a_is_chosen_per_bucket(
    num_tokens, enabled, min_tokens, expected
):
    assert _dcp_indexer_a2a_for_bucket(num_tokens, enabled, min_tokens) is expected


def test_dcp_indexer_a2a_env_defaults_and_forwarding(monkeypatch):
    """Off by default, threshold 64, and both reach the workers on multi-host."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    monkeypatch.delenv("TPU_DCP_INDEXER_A2A_MERGE", raising=False)
    monkeypatch.delenv("TPU_DCP_INDEXER_A2A_MIN_TOKENS", raising=False)
    assert envs.environment_variables["TPU_DCP_INDEXER_A2A_MERGE"]() is False
    assert envs.environment_variables["TPU_DCP_INDEXER_A2A_MIN_TOKENS"]() == 64

    monkeypatch.setenv("TPU_DCP_INDEXER_A2A_MERGE", "1")
    monkeypatch.setenv("TPU_DCP_INDEXER_A2A_MIN_TOKENS", "256")
    assert envs.environment_variables["TPU_DCP_INDEXER_A2A_MERGE"]() is True
    assert envs.environment_variables["TPU_DCP_INDEXER_A2A_MIN_TOKENS"]() == 256

    monkeypatch.setenv("TPU_DCP_INDEXER_A2A_MIN_TOKENS", "-1")
    with pytest.raises(ValueError, match="TPU_DCP_INDEXER_A2A_MIN_TOKENS"):
        envs.environment_variables["TPU_DCP_INDEXER_A2A_MIN_TOKENS"]()

    assert "TPU_DCP_INDEXER_A2A_MERGE" in TpuPlatform.additional_env_vars
    assert "TPU_DCP_INDEXER_A2A_MIN_TOKENS" in TpuPlatform.additional_env_vars


def test_resolve_indexer_kv_cache_mode_and_fallback_warning(monkeypatch, caplog):
    """Single-source layout + strict fallback rule: HAS may fall back to 'xla',
    SAL never falls back to 'xla', and block_size < 128 downgrades SAL layout to HAS."""
    import importlib
    import logging

    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    st_mod = importlib.import_module(
        "vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk"
    )
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(mla_attention_op, "_INDEXER_KV_CACHE_FALLBACK_LOGGED", set())
    monkeypatch.setattr(mla_attention_op, "_INDEXER_KV_CACHE_INFO_LOGGED", set())
    monkeypatch.setattr(st_mod, "_INDEXER_KV_LAYOUT_FALLBACK_LOGGED", set())
    cache_has = jnp.zeros((4, 256, 4, 256), dtype=jnp.uint8)
    cache_has_64 = jnp.zeros((4, 16, 4, 256), dtype=jnp.uint8)
    cache_sal = jnp.zeros((4, 33, 4, 1024), dtype=jnp.uint8)
    k_packed = jnp.zeros((8, 129), dtype=jnp.uint8)

    # 'xla' never warns regardless of backend and logs info once.
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    caplog.clear()
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_has, k_packed, mode="xla"
    ) == ("xla", KVLayout.HEAD_ALONG_SUBLANE)
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_has, k_packed, mode="xla"
    ) == ("xla", KVLayout.HEAD_ALONG_SUBLANE)
    info_msgs = [
        r.message for r in caplog.records if "indexer kv cache: mode=" in r.message
    ]
    assert info_msgs == [
        "indexer kv cache: mode=xla writer=xla layout=HAS cache_shape=(4, 256, 4, 256)"
    ]

    # On CPU, 'has' falls back to 'xla' and warns once per (mode, reason).
    caplog.clear()
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_has, k_packed, mode="has"
    ) == ("xla", KVLayout.HEAD_ALONG_SUBLANE)
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_has, k_packed, mode="has"
    ) == ("xla", KVLayout.HEAD_ALONG_SUBLANE)
    warnings = [
        r.message
        for r in caplog.records
        if "VLLM_TPU_INDEXER_KV_CACHE_MODE" in r.message
    ]
    assert len(warnings) == 1
    assert "falling back to 'xla'" in warnings[0]

    # On CPU, 'sal' with a SAL-shaped cache MUST raise, never fall back to XLA.
    with pytest.raises(ValueError, match="cannot fall back to 'xla'"):
        mla_attention_op._resolve_indexer_kv_cache_mode(cache_sal, k_packed, mode="sal")

    # On TPU, valid HAS and SAL shapes resolve to ('pallas', layout).
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    caplog.clear()
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_has, k_packed, mode="has"
    ) == ("pallas", KVLayout.HEAD_ALONG_SUBLANE)
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_sal, k_packed, mode="sal"
    ) == ("pallas", KVLayout.SEQ_ALONG_LANE)
    prefix = "indexer kv cache: mode="
    info_msgs = [r.message for r in caplog.records if prefix in r.message]
    assert info_msgs == [
        f"{prefix}has writer=pallas layout=HAS cache_shape=(4, 256, 4, 256)",
        f"{prefix}sal writer=pallas layout=SAL cache_shape=(4, 33, 4, 1024)",
    ]

    # Mismatched cache shape (HAS cache with block_size=1024 under mode='sal', or
    # SAL cache under mode='has'/'xla') raises ValueError.
    with pytest.raises(ValueError, match="does not match expected"):
        mla_attention_op._resolve_indexer_kv_cache_mode(cache_has, k_packed, mode="sal")
    with pytest.raises(ValueError, match="does not match expected"):
        mla_attention_op._resolve_indexer_kv_cache_mode(cache_sal, k_packed, mode="has")

    # SAL with unsupported token count raises ValueError rather than falling back.
    with pytest.raises(ValueError, match="cannot fall back to 'xla'"):
        mla_attention_op._resolve_indexer_kv_cache_mode(
            cache_sal, jnp.zeros((65536, 129), dtype=jnp.uint8), mode="sal"
        )

    # block_size=64 + mode='sal' downgrades layout via indexer_kv_layout to HAS
    # (warning once) and uses the Pallas 'has' writer on TPU.
    caplog.clear()
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_has_64, k_packed, mode="sal"
    ) == ("pallas", KVLayout.HEAD_ALONG_SUBLANE)
    assert mla_attention_op._resolve_indexer_kv_cache_mode(
        cache_has_64, k_packed, mode="sal"
    ) == ("pallas", KVLayout.HEAD_ALONG_SUBLANE)
    layout_warnings = [
        r.message
        for r in caplog.records
        if "requires block_size to be a positive multiple of 128" in r.message
    ]
    assert len(layout_warnings) == 1


def test_sparse_attn_indexer_streamidx_op_xla_has_sal_equivalence(monkeypatch):
    """_build_streamidx_op produces bit-identical cache updates and top-k args
    across xla, has, and sal."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels.deepseek_v4 import streamindex_topk as st_lib
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        KVLayout,
        kv_cache_append,
    )
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    # Capture the inner JAX function passed to pallas.jax_op and run the writer
    # in interpret mode when executing on CPU so the full HAS/SAL paths run.
    captured = {}

    def _fake_jax_op(name, fn, donate_argnums=()):
        captured["name"] = name
        captured["fn"] = fn
        captured["donate_argnums"] = donate_argnums
        op = MagicMock(side_effect=fn)
        op.register_fake = MagicMock()
        return op

    monkeypatch.setattr(mla_attention_op.pallas, "jax_op", _fake_jax_op)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    orig_append = kv_cache_append.coalesced_kv_append
    monkeypatch.setattr(
        mla_attention_op,
        "coalesced_kv_append",
        lambda *a, **kw: orig_append(*a, **kw, interpret=True),
    )

    recorded_topk_calls = []

    def _fake_streamindex_topk(
        q,
        weights,
        cache_kv,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        *,
        k,
        kv_layout,
        **kwargs,
    ):
        recorded_topk_calls.append((kv_layout, np.asarray(cache_kv)))
        return jnp.zeros((q.shape[0], k), dtype=jnp.int32)

    monkeypatch.setattr(mla_attention_op, "streamindex_topk", _fake_streamindex_topk)

    rng = np.random.default_rng(42)
    num_pages, page_size, head_dim, lkv_dim = 4, 128, 128, 256
    num_tokens, num_heads, topk = 6, 32, 16
    init_has = jnp.asarray(
        rng.integers(
            0, 256, size=(num_pages, page_size // 4, 4, lkv_dim), dtype=np.uint8
        )
    )
    init_sal = st_lib.convert_cache_to_seq_along_lane(
        init_has, actual_head_dim=head_dim
    )
    q_bytes = jnp.asarray(
        rng.integers(0, 256, size=(num_tokens, num_heads, head_dim), dtype=np.uint8)
    )
    weights = jnp.ones((num_tokens, num_heads), dtype=jnp.bfloat16)
    k_packed = jnp.asarray(
        rng.integers(0, 256, size=(num_tokens, head_dim + 1), dtype=np.uint8)
    )
    seq_lens = jnp.array([5, 67], dtype=jnp.int32)
    page_indices = jnp.array([2, 0, 1, 3], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 2, 6], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    # Drop a value a previous test's monkeypatch.setattr undo may have left in the
    # module dict, so `envs.__getattr__` resolves the variable afresh. A bare
    # `delattr(raising=False)` is not enough: `hasattr` is True through
    # `__getattr__`, so it raises on a module dict without the name.
    if "VLLM_TPU_INDEXER_KV_CACHE_MODE" in vars(envs):
        monkeypatch.delattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE")
    # The mode comes only from the attribute: with the variable unset, an op
    # that re-read the environment would get the default ("sal") and fail the
    # "xla" and "has" cases below.
    monkeypatch.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    results = {}
    for mode, init_cache in [
        ("xla", init_has),
        ("has", init_has),
        ("sal", init_sal),
    ]:
        indexer = mla_attention_op.VllmTPUSparseAttnIndexer.__new__(
            mla_attention_op.VllmTPUSparseAttnIndexer
        )
        indexer.topk_tokens = topk
        indexer.pcp_size = 1
        indexer.k_cache = SimpleNamespace(prefix="model.layers.0.indexer")
        indexer.kv_cache_mode = mode
        indexer._build_streamidx_op()
        assert captured["donate_argnums"] == (2,)
        new_cache, topk_out = captured["fn"](
            q_bytes,
            weights,
            jnp.copy(init_cache),
            k_packed,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
        )
        results[mode] = (new_cache, np.asarray(topk_out))

    assert recorded_topk_calls[0][0] == KVLayout.HEAD_ALONG_SUBLANE
    assert recorded_topk_calls[1][0] == KVLayout.HEAD_ALONG_SUBLANE
    assert recorded_topk_calls[2][0] == KVLayout.SEQ_ALONG_LANE

    # HAS Pallas cache update matches XLA cache update bit-for-bit.
    np.testing.assert_array_equal(
        np.asarray(results["has"][0]), np.asarray(results["xla"][0])
    )
    # SAL Pallas cache update matches converted XLA cache update bit-for-bit.
    expected_sal = st_lib.convert_cache_to_seq_along_lane(
        results["xla"][0], actual_head_dim=head_dim
    )
    np.testing.assert_array_equal(
        np.asarray(results["sal"][0]), np.asarray(expected_sal)
    )
    np.testing.assert_array_equal(results["has"][1], results["xla"][1])
    np.testing.assert_array_equal(results["sal"][1], results["xla"][1])


def test_cp_scatter_indexer_k_xla_has_sal_equivalence(monkeypatch):
    """_cp_scatter_indexer_k updates the DCP shard identically across xla, has,
    and sal without re-resolving mode inside shard_map."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels.deepseek_v4 import streamindex_topk as st_lib
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        DCP_AXIS_NAME,
        KVLayout,
        kv_cache_append,
    )
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    orig_append_dcp = kv_cache_append.coalesced_kv_append_dcp
    monkeypatch.setattr(
        mla_attention_op,
        "coalesced_kv_append_dcp",
        lambda *a, **kw: orig_append_dcp(*a, **kw, interpret=True),
    )

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), (DCP_AXIS_NAME,))
    rng = np.random.default_rng(99)
    num_pages, page_size, head_dim, lkv_dim = 4, 128, 128, 256
    num_tokens = 8
    init_has = jnp.asarray(
        rng.integers(
            0, 256, size=(num_pages, page_size // 4, 4, lkv_dim), dtype=np.uint8
        )
    )
    init_sal = st_lib.convert_cache_to_seq_along_lane(
        init_has, actual_head_dim=head_dim
    )
    k_packed = jnp.asarray(
        rng.integers(0, 256, size=(num_tokens, head_dim + 1), dtype=np.uint8)
    )
    seq_lens = jnp.array([6, 70], dtype=jnp.int32)
    page_indices = jnp.array([1, 3, 0, 2], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 3, 8], dtype=jnp.int32)

    common_kw = dict(
        mesh=mesh,
        cp_size=1,
        interleave_size=1,
        axis_name=DCP_AXIS_NAME,
    )
    out_xla = mla_attention_op._cp_scatter_indexer_k(
        jnp.copy(init_has),
        k_packed,
        seq_lens,
        page_indices,
        cu_q_lens,
        writer="xla",
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        **common_kw,
    )
    out_has = mla_attention_op._cp_scatter_indexer_k(
        jnp.copy(init_has),
        k_packed,
        seq_lens,
        page_indices,
        cu_q_lens,
        writer="pallas",
        kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        **common_kw,
    )
    out_sal = mla_attention_op._cp_scatter_indexer_k(
        jnp.copy(init_sal),
        k_packed,
        seq_lens,
        page_indices,
        cu_q_lens,
        writer="pallas",
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        **common_kw,
    )

    np.testing.assert_array_equal(np.asarray(out_has), np.asarray(out_xla))
    np.testing.assert_array_equal(
        np.asarray(out_sal),
        np.asarray(
            st_lib.convert_cache_to_seq_along_lane(out_xla, actual_head_dim=head_dim)
        ),
    )

    with pytest.raises(ValueError, match="only supports HEAD_ALONG_SUBLANE"):
        mla_attention_op._cp_scatter_indexer_k(
            jnp.copy(init_sal),
            k_packed,
            seq_lens,
            page_indices,
            cu_q_lens,
            writer="xla",
            kv_layout=KVLayout.SEQ_ALONG_LANE,
            **common_kw,
        )


def _pcp_dcp_vllm_config(pcp_size: int, dcp_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=4,
        ),
    )


def _patch_default_indexer_sal_env(monkeypatch):
    import importlib

    st_mod = importlib.import_module(
        "vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk"
    )
    monkeypatch.setattr(st_mod, "_INDEXER_KV_LAYOUT_FALLBACK_LOGGED", set())
    monkeypatch.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", "sal")
    monkeypatch.setattr(envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", False)
    monkeypatch.setattr(envs, "TPU_RAIDEN_GLM_ADMISSION", False)
    return st_mod


def _patch_sparse_indexer_base_init(monkeypatch):
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    def _fake_indexer_init(self, *_a, **_kw):
        torch.nn.Module.__init__(self)
        self.topk_tokens = 4
        self.k_cache = SimpleNamespace(prefix="model.layers.0.indexer")

    monkeypatch.setattr(
        mla_attention_op.SparseAttnIndexer, "__init__", _fake_indexer_init
    )
    return mla_attention_op


def test_indexer_kv_layout_pcp(monkeypatch, caplog):
    """PCP (`pcp_enabled=True`) downgrades default 'sal' to HAS with a one-time
    warning and rejects explicit 'sal', while leaving explicit 'has'/'xla' on
    HAS and non-PCP on SEQ_ALONG_LANE."""
    import logging

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout

    caplog.set_level(logging.INFO)
    st_mod = _patch_default_indexer_sal_env(monkeypatch)

    assert st_mod.indexer_kv_layout(256, pcp_enabled=False) == KVLayout.SEQ_ALONG_LANE

    caplog.clear()
    assert (
        st_mod.indexer_kv_layout(256, pcp_enabled=True) == KVLayout.HEAD_ALONG_SUBLANE
    )
    assert (
        st_mod.indexer_kv_layout(256, pcp_enabled=True) == KVLayout.HEAD_ALONG_SUBLANE
    )
    warnings = [
        r.message
        for r in caplog.records
        if "prefill_context_parallel_size > 1" in r.message
    ]
    assert len(warnings) == 1

    monkeypatch.setenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", "sal")
    with pytest.raises(ValueError, match="prefill_context_parallel_size > 1"):
        st_mod.indexer_kv_layout(256, pcp_enabled=True)
    for explicit_mode in ("has", "xla"):
        monkeypatch.setenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", explicit_mode)
        monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", explicit_mode)
        assert (
            st_mod.indexer_kv_layout(256, pcp_enabled=True)
            == KVLayout.HEAD_ALONG_SUBLANE
        )


@pytest.mark.parametrize(
    "pcp_size, dcp_size, expected_pcp_kv_gather, expected_pcp_size",
    [
        (1, 8, False, 1),
        (2, 8, True, 2),
        (2, 1, False, 1),
    ],
)
def test_mla_backend_impl_pcp_kv_gather_flag(
    monkeypatch,
    pcp_size,
    dcp_size,
    expected_pcp_kv_gather,
    expected_pcp_size,
):
    """PallasMLAttentionBackendImpl gates pcp_kv_gather on pcp_size > 1 and
    dcp_size > 1."""
    monkeypatch.setattr(attention_adapter, "get_or_create_dcp_mesh", lambda: "dcp_mesh")
    monkeypatch.setattr(
        attention_adapter,
        "get_current_vllm_config_or_none",
        lambda: _pcp_dcp_vllm_config(pcp_size, dcp_size),
    )
    impl = PallasMLAttentionBackendImpl(
        num_heads=16,
        head_size=576,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
        logits_soft_cap=None,
        attn_type="decoder",
        kv_sharing_target_layer_name=None,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
    )
    assert impl.pcp_kv_gather is expected_pcp_kv_gather
    assert impl.pcp_size == expected_pcp_size


@pytest.mark.parametrize(
    "pcp_size, dcp_size, expected_layout",
    [
        (1, 8, "SEQ_ALONG_LANE"),
        (2, 8, "HEAD_ALONG_SUBLANE"),
    ],
)
def test_indexer_backend_kv_cache_shape_pcp(
    monkeypatch,
    pcp_size,
    dcp_size,
    expected_layout,
):
    """VllmTPUDeepseekV32IndexerBackend.get_kv_cache_shape keys layout on
    prefill_context_parallel_size > 1."""
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        KVLayout,
        get_kv_cache_shape,
    )
    from vllm_torchtpu.layers.adapter.attention import (
        VllmTPUDeepseekV32IndexerBackend,
    )

    _patch_default_indexer_sal_env(monkeypatch)
    monkeypatch.setattr(
        attention_adapter,
        "get_current_vllm_config_or_none",
        lambda: _pcp_dcp_vllm_config(pcp_size, dcp_size),
    )
    assert VllmTPUDeepseekV32IndexerBackend.get_kv_cache_shape(
        4, 256, 1, 128
    ) == get_kv_cache_shape(4, 256, 128, KVLayout[expected_layout])


@pytest.mark.parametrize(
    "pcp_size, dcp_size, expected_pcp_kv_gather",
    [
        (1, 8, False),
        (2, 8, True),
        (2, 1, False),
    ],
)
def test_sparse_attn_indexer_init_pcp(
    monkeypatch,
    pcp_size,
    dcp_size,
    expected_pcp_kv_gather,
):
    """VllmTPUSparseAttnIndexer.__init__ derives pcp_size and pcp_kv_gather
    from parallel_config."""
    _patch_default_indexer_sal_env(monkeypatch)
    mla_attention_op = _patch_sparse_indexer_base_init(monkeypatch)
    monkeypatch.setattr(
        mla_attention_op,
        "get_current_vllm_config_or_none",
        lambda: _pcp_dcp_vllm_config(pcp_size, dcp_size),
    )
    stream_op = MagicMock(return_value="stream_op")
    dcp_op = MagicMock(return_value="dcp_op")
    pcp_op = MagicMock(return_value="pcp_prefill_op")
    monkeypatch.setattr(
        mla_attention_op.VllmTPUSparseAttnIndexer, "_build_streamidx_op", stream_op
    )
    monkeypatch.setattr(
        mla_attention_op.VllmTPUSparseAttnIndexer, "_build_streamidx_dcp_op", dcp_op
    )
    monkeypatch.setattr(
        mla_attention_op.VllmTPUSparseAttnIndexer,
        "_build_pcp_prefill_topk_op",
        pcp_op,
    )

    indexer = mla_attention_op.VllmTPUSparseAttnIndexer()
    assert indexer.pcp_size == pcp_size
    assert indexer.pcp_kv_gather is expected_pcp_kv_gather
    stream_op.assert_called_once_with()
    if dcp_size > 1:
        dcp_op.assert_called_once_with(dcp_size, 4)
    else:
        dcp_op.assert_not_called()
    if expected_pcp_kv_gather:
        pcp_op.assert_called_once_with(dcp_size, pcp_size, 4, 8192)
        assert indexer.topk_op_pcp_prefill == "pcp_prefill_op"
    else:
        pcp_op.assert_not_called()
        assert not hasattr(indexer, "topk_op_pcp_prefill")


@pytest.mark.parametrize(
    "pcp_size, expected_pcp_enabled, expected_layout_name",
    [
        (1, False, "SEQ_ALONG_LANE"),
        (2, True, "HEAD_ALONG_SUBLANE"),
    ],
)
def test_sparse_attn_indexer_op_builders_match_cache_layout_under_pcp(
    monkeypatch, pcp_size, expected_pcp_enabled, expected_layout_name
):
    """_build_streamidx_op and _build_streamidx_dcp_op forward pcp_enabled
    from self.pcp_size > 1 to _resolve_indexer_kv_cache_mode and match
    VllmTPUDeepseekV32IndexerBackend.get_kv_cache_shape."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
    from vllm_torchtpu.layers.adapter.attention import (
        VllmTPUDeepseekV32IndexerBackend,
    )

    _patch_default_indexer_sal_env(monkeypatch)
    mla_attention_op = _patch_sparse_indexer_base_init(monkeypatch)
    monkeypatch.setattr(mla_attention_op, "_INDEXER_KV_CACHE_FALLBACK_LOGGED", set())
    monkeypatch.setattr(mla_attention_op, "_INDEXER_KV_CACHE_INFO_LOGGED", set())
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")

    class _StopAfterResolve(Exception):
        pass

    captured = {}

    def _capture_op(key):
        def _register(_name, fn, **_kwargs):
            captured[key] = fn
            op = MagicMock()
            op.register_fake = MagicMock()
            return op

        return _register

    real_resolve = mla_attention_op._resolve_indexer_kv_cache_mode
    resolved = []

    def _spy_resolve(cache_kv, k_packed, **kwargs):
        writer, kv_layout = real_resolve(cache_kv, k_packed, **kwargs)
        resolved.append((kwargs["pcp_enabled"], kv_layout))
        raise _StopAfterResolve((writer, kv_layout))

    monkeypatch.setattr(mla_attention_op.pallas, "jax_op", _capture_op("stream"))
    monkeypatch.setattr(mla_attention_op, "pcp_streaming_jax_op", _capture_op("dcp"))
    monkeypatch.setattr(
        mla_attention_op, "_resolve_indexer_kv_cache_mode", _spy_resolve
    )
    monkeypatch.setattr(
        mla_attention_op, "get_or_create_dcp_mesh", lambda **_kw: "dcp_mesh"
    )
    monkeypatch.setattr(
        mla_attention_op.VllmTPUSparseAttnIndexer,
        "_build_pcp_prefill_topk_op",
        MagicMock(return_value="pcp_prefill_op"),
    )

    cfg = _pcp_dcp_vllm_config(pcp_size, 8)
    monkeypatch.setattr(
        attention_adapter, "get_current_vllm_config_or_none", lambda: cfg
    )
    monkeypatch.setattr(
        mla_attention_op, "get_current_vllm_config_or_none", lambda: cfg
    )

    cache_shape = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_shape(4, 256, 1, 128)
    cache_kv = jnp.zeros(cache_shape, dtype=jnp.uint8)
    k_packed = jnp.zeros((1, 129), dtype=jnp.uint8)

    mla_attention_op.VllmTPUSparseAttnIndexer()
    for builder_key in ("stream", "dcp"):
        with pytest.raises(_StopAfterResolve):
            captured[builder_key](
                None, None, cache_kv, k_packed, None, None, None, None
            )

    expected_layout = KVLayout[expected_layout_name]
    assert resolved == [(expected_pcp_enabled, expected_layout)] * 2


def test_indexer_kv_layout_and_op_resolution_raiden_glm_admission(monkeypatch, caplog):
    """Raiden GLM admission downgrades default 'sal' to HAS with a one-time
    warning, rejects explicit 'sal' with ValueError, and leaves 'has'/'xla' and
    DSv4 admission unaffected."""
    import importlib
    import logging

    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    st_mod = importlib.import_module(
        "vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk"
    )
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(mla_attention_op, "_INDEXER_KV_CACHE_FALLBACK_LOGGED", set())
    monkeypatch.setattr(mla_attention_op, "_INDEXER_KV_CACHE_INFO_LOGGED", set())
    monkeypatch.setattr(st_mod, "_INDEXER_KV_LAYOUT_FALLBACK_LOGGED", set())

    # Pin the flags as module attributes rather than through os.environ: the
    # helpers read `envs.<NAME>`, so this stays correct after enable_envs_cache()
    # and regardless of attributes other tests' monkeypatch undo left behind.
    # The mode is pinned both ways, since explicitness is read from os.environ.
    monkeypatch.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", "sal")
    monkeypatch.setattr(envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", False)
    monkeypatch.setattr(envs, "TPU_RAIDEN_GLM_ADMISSION", False)
    monkeypatch.setattr(envs, "TPU_RAIDEN_DSV4_ADMISSION", False)

    # 1. No Raiden flags -> default 'sal' selects SEQ_ALONG_LANE.
    assert not envs.use_raiden_glm_admission()
    assert st_mod.indexer_kv_layout(256) == KVLayout.SEQ_ALONG_LANE

    # 2. Only one of the two flags or DSv4 admission alone -> still SEQ_ALONG_LANE.
    monkeypatch.setattr(envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", True)
    monkeypatch.setattr(envs, "TPU_RAIDEN_DSV4_ADMISSION", True)
    assert not envs.use_raiden_glm_admission()
    assert st_mod.indexer_kv_layout(256) == KVLayout.SEQ_ALONG_LANE

    monkeypatch.setattr(envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", False)
    monkeypatch.setattr(envs, "TPU_RAIDEN_GLM_ADMISSION", True)
    assert not envs.use_raiden_glm_admission()
    assert st_mod.indexer_kv_layout(256) == KVLayout.SEQ_ALONG_LANE

    # 3. Default 'sal' + Raiden GLM admission -> HEAD_ALONG_SUBLANE + one warning.
    monkeypatch.setattr(envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", True)
    monkeypatch.setattr(envs, "TPU_RAIDEN_GLM_ADMISSION", True)
    assert envs.use_raiden_glm_admission()
    assert not envs.is_indexer_kv_cache_mode_explicit()
    caplog.clear()
    assert st_mod.indexer_kv_layout(256) == KVLayout.HEAD_ALONG_SUBLANE
    assert st_mod.indexer_kv_layout(256) == KVLayout.HEAD_ALONG_SUBLANE
    warnings = [
        r.message
        for r in caplog.records
        if "incompatible with Raiden GLM admission" in r.message
    ]
    assert len(warnings) == 1
    assert "VLLM_TPU_INDEXER_KV_CACHE_MODE=has" in warnings[0]

    # 4. Explicit 'has' and 'xla' + Raiden GLM admission -> HAS, no warning.
    for explicit_mode in ("has", "xla"):
        caplog.clear()
        monkeypatch.setenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", explicit_mode)
        monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", explicit_mode)
        assert envs.is_indexer_kv_cache_mode_explicit()
        assert st_mod.indexer_kv_layout(256) == KVLayout.HEAD_ALONG_SUBLANE
        assert not [
            r.message
            for r in caplog.records
            if "incompatible with Raiden GLM admission" in r.message
        ]

    # 5. Explicit 'sal' (env or mode arg) + Raiden GLM admission -> ValueError.
    monkeypatch.setenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", "sal")
    monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", "sal")
    assert envs.is_indexer_kv_cache_mode_explicit()
    with pytest.raises(ValueError, match="Raiden GLM admission"):
        st_mod.indexer_kv_layout(256)
    monkeypatch.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE", "sal")
    with pytest.raises(ValueError, match="Raiden GLM admission"):
        st_mod.indexer_kv_layout(256, mode="sal")

    # 6. _resolve_indexer_kv_cache_mode under the downgrade returns
    #    ('pallas', HEAD_ALONG_SUBLANE) on TPU and ('xla', HEAD_ALONG_SUBLANE) on CPU.
    cache_has = jnp.zeros((4, 64, 4, 256), dtype=jnp.uint8)
    k_packed = jnp.zeros((8, 129), dtype=jnp.uint8)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    assert mla_attention_op._resolve_indexer_kv_cache_mode(cache_has, k_packed) == (
        "pallas",
        KVLayout.HEAD_ALONG_SUBLANE,
    )
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert mla_attention_op._resolve_indexer_kv_cache_mode(cache_has, k_packed) == (
        "xla",
        KVLayout.HEAD_ALONG_SUBLANE,
    )
    with pytest.raises(ValueError, match="Raiden GLM admission"):
        mla_attention_op._resolve_indexer_kv_cache_mode(cache_has, k_packed, mode="sal")


def test_sparse_page_size_packs_rope_by_default_on_sparsecore(monkeypatch):
    """SparseCore sparse MLA packs the 64B fp8 RoPE cache to 8 tokens/row
    (576 B/token total) by default; TensorCore keeps the 128B padded RoPE page
    (640 B/token total), and TPU_SPARSE_MLA_PACKED_ROPE is removed."""
    assert not hasattr(envs, "TPU_SPARSE_MLA_PACKED_ROPE")
    block_size, fp8 = 256, torch.float8_e4m3fn
    padded = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        block_size, 1, 576, fp8
    )
    assert padded == 640 * block_size

    nope, rope = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        3, block_size, 576, fp8
    )
    assert nope.shape == (3, block_size, 128)
    assert rope.shape == (3, block_size // 8, 128)
    assert rope.token_bytes == 64
    assert rope.tokens_per_row == 8
    assert (
        PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
            block_size, 576, fp8
        )
        == 576 * block_size
        == padded - 64 * block_size
    )

    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    _, rope_tc = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        3, block_size, 576, fp8
    )
    assert rope_tc.shape == (3, block_size // 4, 4, 128)
    assert rope_tc.token_bytes == 128
    assert (
        PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
            block_size, 576, fp8
        )
        == padded
    )


@pytest.mark.parametrize(
    ("writer", "layout_name", "match"),
    [
        ("bogus", "HEAD_ALONG_SUBLANE", "Expected writer"),
        ("xla", "SEQ_ALONG_LANE", "only supports HEAD_ALONG_SUBLANE"),
    ],
)
def test_indexer_k_append_rejects_what_the_dcp_writer_rejects(
    writer, layout_name, match
):
    """`indexer_k_append` refuses the same `writer` / `kv_layout` pairs as
    `_cp_scatter_indexer_k`, before touching the cache."""
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    zeros = jnp.zeros((1,), dtype=jnp.int32)
    with pytest.raises(ValueError, match=match):
        mla_attention_op.indexer_k_append(
            jnp.zeros((1, 1, 1, 1), dtype=jnp.uint8),
            jnp.zeros((1, 1), dtype=jnp.uint8),
            zeros,
            zeros,
            zeros,
            writer=writer,
            kv_layout=KVLayout[layout_name],
        )


def test_sparse_attn_indexer_resolves_the_kv_cache_mode_before_its_ops(monkeypatch):
    """`VllmTPUSparseAttnIndexer.__init__` stores the explicit indexer cache
    mode (None when unset) before it builds the ops that read it."""
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    cls = mla_attention_op.VllmTPUSparseAttnIndexer
    seen = []
    monkeypatch.setattr(
        mla_attention_op.SparseAttnIndexer, "__init__", lambda self, *a, **k: None
    )
    monkeypatch.setattr(
        cls, "_build_streamidx_op", lambda self: seen.append(self.kv_cache_mode)
    )
    monkeypatch.setattr(
        mla_attention_op, "get_current_vllm_config_or_none", lambda: None
    )
    # See `test_sparse_attn_indexer_streamidx_op_xla_has_sal_equivalence` for
    # why the module dict entry goes first.
    if "VLLM_TPU_INDEXER_KV_CACHE_MODE" in vars(envs):
        monkeypatch.delattr(envs, "VLLM_TPU_INDEXER_KV_CACHE_MODE")
    monkeypatch.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    assert mla_attention_op._explicit_indexer_kv_cache_mode() is None
    assert cls().kv_cache_mode is None

    monkeypatch.setenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", "has")
    assert mla_attention_op._explicit_indexer_kv_cache_mode() == "has"
    assert cls().kv_cache_mode == "has"
    assert seen == [None, "has"]


def test_indexer_k_append_xla_writes_every_row_in_place():
    """The XLA writer puts each real row at its sequence position's page and
    slot, across a page boundary, and drops the padded row."""
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        KVLayout,
        get_kv_cache_shape,
    )
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op

    page_size, num_pages, width = 16, 8, 129
    shape = get_kv_cache_shape(num_pages, page_size, width, KVLayout.HEAD_ALONG_SUBLANE)
    cache = jnp.zeros(shape, dtype=jnp.uint8)
    # Two requests: 3 new tokens at positions 5..7, 4 new tokens at 14..17
    # (crossing a page); one padded row.
    seq_lens = jnp.array([8, 18], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 3, 7], dtype=jnp.int32)
    pages = jnp.array([[2, 6], [3, 5]], dtype=jnp.int32).reshape(-1)
    rng = np.random.default_rng(0)
    k_packed = jnp.asarray(rng.integers(1, 255, (8, width), dtype=np.uint8))
    out = np.asarray(
        mla_attention_op.indexer_k_append(
            cache,
            k_packed,
            seq_lens,
            pages,
            cu_q_lens,
            writer="xla",
            kv_layout=KVLayout.HEAD_ALONG_SUBLANE,
        )
    )
    kv_packing = shape[2]
    expected = np.zeros_like(out)
    rows = [(0, p) for p in range(5, 8)] + [(1, p) for p in range(14, 18)]
    page_table = np.asarray(pages).reshape(2, -1)
    for t, (r, pos) in enumerate(rows):
        page = page_table[r, pos // page_size]
        slot = pos % page_size
        expected[page, slot // kv_packing, slot % kv_packing, :width] = np.asarray(
            k_packed[t]
        )
    np.testing.assert_array_equal(out, expected)
