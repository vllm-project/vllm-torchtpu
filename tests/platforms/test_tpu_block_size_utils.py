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
from unittest.mock import MagicMock, patch

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
from vllm.v1.attention.backend import AttentionType

from vllm_torchtpu.platforms.tpu_block_size_utils import (
    _hybrid_mamba_state_layout,
    _tpu_attention_kv_geometry,
    _tpu_attention_slot_size_bytes,
    update_tpu_block_size_and_slot_config,
)


class FakeBatchedRPAAttentionBackend:
    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_min_page_size(_vllm_config):
        return 16

    @staticmethod
    def get_supported_kernel_block_sizes():
        return [256]

    @staticmethod
    def get_kv_cache_page_size_bytes(block_size, *_args, **_kwargs):
        return block_size * 1024


class FakePlainAttentionBackend(FakeBatchedRPAAttentionBackend):
    @staticmethod
    def get_name():
        return "PALLAS"

    @staticmethod
    def get_supported_kernel_block_sizes():
        return []


class FakeLargeMinimumBackend(FakeBatchedRPAAttentionBackend):
    @staticmethod
    def get_min_page_size(_vllm_config):
        return 1536


class FakeNonLinearPageBackend(FakeBatchedRPAAttentionBackend):
    @staticmethod
    def get_kv_cache_page_size_bytes(block_size, *_args, **_kwargs):
        tail_bytes = 16 if block_size > 1 else 0
        return block_size * 1024 + tail_bytes


class FakeQwen3_5Fp8RPABackend(FakeBatchedRPAAttentionBackend):
    """The batched RPA backend's sizing at Qwen3.5-397B's fp8 KV shape. One fp8
    token row of a full-attention layer (2 KV heads, 1 per rank padded to the
    fp8 packing of 4, x head_dim 256) is 1024 bytes at TP1, TP2 and TP8."""

    @staticmethod
    def get_min_page_size(_vllm_config):
        return 64

    @staticmethod
    def get_supported_kernel_block_sizes():
        return [128, 256]


class FakeMisalignedSlotBackend(FakePlainAttentionBackend):
    @staticmethod
    def get_kv_cache_page_size_bytes(block_size, *_args, **_kwargs):
        return block_size * 1025


class FakeQwenMambaModel:
    @staticmethod
    def get_mamba_state_shape_from_config(vllm_config):
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        return ((3, 4096 // tp_size), (16 // tp_size, 128, 128))

    @staticmethod
    def get_mamba_state_dtype_from_config(_):
        return (torch.bfloat16, torch.float32)


class FakeConfiguredGdnModel:
    @staticmethod
    def get_mamba_state_shape_from_config(vllm_config):
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        local_kq_heads = hf_config.linear_num_key_heads // tp_size
        local_v_heads = hf_config.linear_num_value_heads // tp_size
        conv_dim = (
            2 * local_kq_heads * hf_config.linear_key_head_dim
            + local_v_heads * hf_config.linear_value_head_dim
        )
        return (
            (hf_config.linear_conv_kernel_dim - 1, conv_dim),
            (
                local_v_heads,
                hf_config.linear_value_head_dim,
                hf_config.linear_key_head_dim,
            ),
        )

    @staticmethod
    def get_mamba_state_dtype_from_config(_):
        return (torch.bfloat16, torch.float32)


class FakeSpecGdnModel(FakeConfiguredGdnModel):
    """FakeConfiguredGdnModel whose conv state vLLM widens by the drafts."""

    @staticmethod
    def get_mamba_state_shape_from_config(vllm_config):
        (taps, conv_dim), ssm = (
            FakeConfiguredGdnModel.get_mamba_state_shape_from_config(vllm_config)
        )
        num_spec = vllm_config.speculative_config.num_speculative_tokens
        return (taps + num_spec, conv_dim), ssm


class FakeCompactMambaModel:
    @staticmethod
    def get_mamba_state_shape_from_config(_):
        # 2 physical conv rows (fp32 in the pool) followed by 256 physical SSM
        # rows.
        return ((1, 512), (2, 128, 256))

    @staticmethod
    def get_mamba_state_dtype_from_config(_):
        return (torch.bfloat16, torch.float32)


class FakeBf16StateMambaModel(FakeQwenMambaModel):
    @staticmethod
    def get_mamba_state_dtype_from_config(_):
        return (torch.bfloat16, torch.bfloat16)


class FakeNonShardingMambaModel(FakeQwenMambaModel):
    @staticmethod
    def get_mamba_state_shape_from_config(_):
        return ((3, 4096), (16, 128, 128))


class FakeKimiLinearModel:
    """Kimi-Linear KDA state per TP shard: conv (taps, qkv, heads, head_dim)
    bf16 and recurrent (heads, head_dim, head_dim) fp32."""

    @staticmethod
    def get_mamba_state_shape_from_config(vllm_config):
        local_heads = 32 // vllm_config.parallel_config.tensor_parallel_size
        return ((3, 3, local_heads, 128), (local_heads, 128, 128))

    @staticmethod
    def get_mamba_state_dtype_from_config(_):
        return (torch.bfloat16, torch.float32)


class FakeKimiMLABackend(FakePlainAttentionBackend):
    """MLA page geometry: the pool packs the token axis (bf16 packing 2), so
    a pool row is a 2560 B packed pair; a 1-token page already takes a whole
    row. The real PallasMLAttentionBackend inherits MultipleOf(1) kernel
    block sizes, so the derivation's alignment step is a no-op ([] matches)."""

    @staticmethod
    def get_name():
        return "PALLAS_MLA"

    @staticmethod
    def get_min_page_size(_vllm_config):
        # Representative for max_model_len=32768, max_num_seqs=256.
        return 64

    @staticmethod
    def get_kv_cache_page_size_bytes(block_size, *_args, **_kwargs):
        return ((block_size + 1) // 2) * 2560


@pytest.fixture
def vllm_config():
    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.model_config = MagicMock(spec=ModelConfig)
    vllm_config.model_config.dtype = torch.bfloat16
    vllm_config.model_config.is_hybrid = False
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    vllm_config.model_config.get_num_kv_heads.return_value = 1
    vllm_config.model_config.get_head_size.return_value = 256
    vllm_config.cache_config = MagicMock(spec=CacheConfig)
    vllm_config.cache_config.block_size = None
    vllm_config.cache_config.user_specified_block_size = False
    vllm_config.cache_config.enable_prefix_caching = False
    vllm_config.cache_config.mamba_page_size_padded = None
    vllm_config.cache_config.mamba_block_size = None
    vllm_config.cache_config.cache_dtype = "auto"
    vllm_config.cache_config.use_replayssm = False
    vllm_config.kv_transfer_config = None
    vllm_config.parallel_config = MagicMock()
    vllm_config.parallel_config.tensor_parallel_size = 1
    vllm_config.parallel_config.prefill_context_parallel_size = 1
    # No layers registered: block sizing falls back to ModelConfig geometry.
    vllm_config.compilation_config = SimpleNamespace(static_forward_context={})
    return vllm_config


def _configure_hybrid(
    vllm_config,
    *,
    block_size=256,
    user_specified=False,
    tp_size=1,
    kv_transfer_config=None,
):
    vllm_config.model_config.is_hybrid = True
    vllm_config.model_config.architecture = "Qwen3_5MoeForCausalLM"
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    vllm_config.cache_config.block_size = block_size
    vllm_config.cache_config.user_specified_block_size = user_specified
    vllm_config.cache_config.mamba_block_size = block_size
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.cache_dtype = "fp8"
    vllm_config.kv_transfer_config = kv_transfer_config
    vllm_config.parallel_config.tensor_parallel_size = tp_size


def _update(
    vllm_config,
    backend_cls=FakeBatchedRPAAttentionBackend,
    model_cls=FakeQwenMambaModel,
):
    with patch(
        "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
        return_value=(model_cls, None),
    ):
        update_tpu_block_size_and_slot_config(vllm_config, backend_cls)


def test_custom_backend_does_not_lower_non_hybrid_block_size(vllm_config):
    vllm_config.cache_config.block_size = 2112

    update_tpu_block_size_and_slot_config(vllm_config, FakeBatchedRPAAttentionBackend)

    assert vllm_config.cache_config.block_size == 2112


def test_cache_slot_requires_16_byte_alignment(vllm_config):
    vllm_config.cache_config.block_size = 17

    with pytest.raises(AssertionError):
        update_tpu_block_size_and_slot_config(vllm_config, FakeMisalignedSlotBackend)


def test_hybrid_fit_uses_physical_gdn_extent(vllm_config):
    _configure_hybrid(vllm_config)

    _update(vllm_config)

    # SSM=1024 rows, raw conv=24 rows, tiled conv=32 rows.
    assert vllm_config.cache_config.block_size == 1280
    assert vllm_config.cache_config.mamba_block_size == 1280
    assert vllm_config.cache_config.mamba_page_size_padded == 1280 * 1024


def test_hybrid_fit_uses_configured_bf16_ssm_dtype(vllm_config):
    _configure_hybrid(vllm_config)

    _update(vllm_config, model_cls=FakeBf16StateMambaModel)

    # BF16 halves the SSM extent from 1024 to 512 rows. With 32 Conv rows,
    # the 544-row fit is aligned to this backend's 256-token block size.
    assert vllm_config.cache_config.block_size == 768
    assert vllm_config.cache_config.mamba_page_size_padded == 768 * 1024


def test_kimi_linear_padded_ssm_fit(vllm_config):
    """Kimi-Linear TP8: the f32 KDA state (2^18 B) does not divide the MLA
    pool row (2^9 * 5 B), so the derivation pads the SSM region up to whole
    rows; the pool's token-axis packing (2 tokens/row) then doubles the
    manager block the fit floor implies."""
    vllm_config.model_config.is_hybrid = True
    vllm_config.model_config.architecture = "KimiLinearForCausalLM"
    vllm_config.model_config.get_head_size.return_value = 576
    vllm_config.cache_config.block_size = 16
    vllm_config.cache_config.mamba_block_size = 16
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.parallel_config.tensor_parallel_size = 8

    _update(vllm_config, backend_cls=FakeKimiMLABackend, model_cls=FakeKimiLinearModel)

    # State regions: ceil(262144 / 2560) = 103 pool rows (1536 B of padding
    # in the last row) + fp32 conv pow2(ceil(18432 / 2560)) = 8 -> 111 packed
    # rows = 222 tokens at packing 2. The fit floor 222 beats the backend
    # minimum of 64 and the input block size of 16.
    assert vllm_config.cache_config.block_size == 222
    assert vllm_config.cache_config.mamba_block_size == 222
    assert vllm_config.cache_config.mamba_page_size_padded == 111 * 2560


def test_tp_sharding_changes_the_physical_gdn_fit(vllm_config):
    _configure_hybrid(vllm_config, tp_size=2)

    _update(vllm_config)

    # SSM=512 rows, raw conv=12 rows, tiled conv=16 rows.
    assert vllm_config.cache_config.block_size == 768
    assert vllm_config.cache_config.mamba_page_size_padded == 768 * 1024


def test_qwen3_5_27b_tp2_startup_fit(vllm_config):
    """Pins the Qwen3.5/3.6-27B TP=2 hybrid cache layout: 16 K / 48 V linear
    heads shard to 8 K + 24 V local heads per rank, requiring 1600 pool rows
    (1792 tokens after 256-token kernel block alignment)."""
    _configure_hybrid(vllm_config, tp_size=2)
    vllm_config.model_config.architecture = "Qwen3_5ForConditionalGeneration"
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )

    _update(
        vllm_config,
        backend_cls=FakePlainAttentionBackend,
        model_cls=FakeConfiguredGdnModel,
    )
    # Local SSM: 24*128*128*4 = 1.5 MiB (1536 rows). Pooled GDN Conv uses
    # fp32 (4 B): 3*(8+8+24)*128*4 = 61440 B = 60 rows, rounded to 64 physical
    # rows -> 1600 total rows.
    assert vllm_config.cache_config.block_size == 1600
    assert vllm_config.cache_config.mamba_page_size_padded == 1600 * 1024

    vllm_config.cache_config.block_size = 256
    vllm_config.cache_config.mamba_block_size = 256
    _update(vllm_config, model_cls=FakeConfiguredGdnModel)
    # 1600 aligned to this backend's 256-token kernel block is 1792.
    assert vllm_config.cache_config.block_size == 1792
    assert vllm_config.cache_config.mamba_block_size == 1792
    assert vllm_config.cache_config.mamba_page_size_padded == 1792 * 1024


def _configure_qwen3_5_397b(vllm_config, *, tp, num_spec, ssm_dtype, block_size):
    """Qwen3.5-397B-A17B's GDN geometry at one of its prefill/decode-disaggregated
    serving legs, with a user `--block-size`. The pool keeps the GDN conv state
    in float32 and the SSM state in the dtype the layer declares, which follows
    `--mamba-ssm-cache-dtype` (the checkpoints declare float32; bfloat16 is an
    explicit opt-in); MTP widens the conv state by `num_spec` taps."""
    _configure_hybrid(
        vllm_config, block_size=block_size, user_specified=True, tp_size=tp
    )
    vllm_config.model_config.architecture = "Qwen3_5MoeForConditionalGeneration"
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        mamba_ssm_dtype="float32",
    )
    vllm_config.model_config.get_num_kv_heads.return_value = max(1, 2 // tp)
    vllm_config.cache_config.mamba_page_size_padded = None
    vllm_config.cache_config.mamba_cache_dtype = "auto"
    vllm_config.cache_config.mamba_ssm_cache_dtype = ssm_dtype
    vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=num_spec)
    vllm_config.parallel_config.decode_context_parallel_size = 1


@pytest.mark.parametrize(
    ("tp", "num_spec", "ssm_dtype", "ssm_tokens", "conv_tokens"),
    [
        # Prefill legs: TP1, MTP K = 1 widens the conv state to 4 taps.
        (1, 1, "bfloat16", 2048, 256),
        (1, 1, "float32", 4096, 256),
        # Decode legs at DP4 x TP2 and at TP8: MTP K = 3.
        (2, 3, "bfloat16", 1024, 256),
        (2, 3, "float32", 2048, 256),
        (8, 3, "bfloat16", 256, 64),
        (8, 3, "float32", 512, 64),
    ],
)
def test_qwen3_5_397b_ssm_region_follows_the_declared_ssm_dtype(
    vllm_config, tp, num_spec, ssm_dtype, ssm_tokens, conv_tokens
):
    """vLLM's real Qwen3.5 MoE class gives the state shapes and dtypes."""
    _configure_qwen3_5_397b(
        vllm_config, tp=tp, num_spec=num_spec, ssm_dtype=ssm_dtype, block_size=16
    )
    with patch(
        "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
        return_value=(Qwen3_5MoeForConditionalGeneration, None),
    ):
        layout = _hybrid_mamba_state_layout(vllm_config, 1024)
    assert layout is not None
    assert (layout.ssm_tokens, layout.conv_tokens) == (ssm_tokens, conv_tokens)


@pytest.mark.parametrize(
    ("tp", "num_spec", "ssm_dtype", "user_block", "final_block"),
    [
        # The --block-size values the Qwen3.5-397B serving configurations used,
        # under the fp32 conv state.
        (1, 1, "bfloat16", 2176, 2304),
        (2, 3, "bfloat16", 640, 1280),
        (8, 3, "bfloat16", 640, 640),
        # The values its validation entries pass.
        (1, 1, "bfloat16", 2304, 2304),
        (2, 3, "bfloat16", 1280, 1280),
        # Without the bf16 opt-in (the default float32 SSM state).
        (1, 1, "float32", 2304, 4352),
        (2, 3, "float32", 1280, 2304),
        (8, 3, "float32", 640, 640),
    ],
)
def test_qwen3_5_397b_block_holds_the_whole_gdn_state(
    vllm_config, tp, num_spec, ssm_dtype, user_block, final_block
):
    """One manager block holds a request's whole GDN state, so the block is no
    smaller than `ssm tokens + conv tokens`, and a smaller user `--block-size`
    is raised."""
    _configure_qwen3_5_397b(
        vllm_config,
        tp=tp,
        num_spec=num_spec,
        ssm_dtype=ssm_dtype,
        block_size=user_block,
    )
    _update(
        vllm_config,
        backend_cls=FakeQwen3_5Fp8RPABackend,
        model_cls=Qwen3_5MoeForConditionalGeneration,
    )
    assert vllm_config.cache_config.block_size == final_block


def test_fit_has_no_fixed_16_token_alignment(vllm_config):
    _configure_hybrid(vllm_config)
    # This artificial state shape tests pool alignment, not Qwen's heads.
    vllm_config.model_config.architecture = "CompactHybridForCausalLM"

    _update(
        vllm_config,
        backend_cls=FakePlainAttentionBackend,
        model_cls=FakeCompactMambaModel,
    )

    assert vllm_config.cache_config.block_size == 258
    assert vllm_config.cache_config.mamba_page_size_padded == 258 * 1024


def test_user_block_size_below_fit_is_promoted(vllm_config):
    _configure_hybrid(vllm_config, block_size=1024, user_specified=True)

    _update(vllm_config)

    assert vllm_config.cache_config.block_size == 1280
    assert vllm_config.cache_config.mamba_page_size_padded == 1280 * 1024


def test_decode_explicit_nested_block_is_honored(vllm_config):
    _configure_hybrid(vllm_config, block_size=1536, user_specified=True)

    _update(vllm_config)

    assert vllm_config.cache_config.block_size == 1536
    assert vllm_config.cache_config.mamba_block_size == 1536
    assert vllm_config.cache_config.mamba_page_size_padded == 1536 * 1024


def test_disagg_uses_same_fit_as_single_server(vllm_config):
    _configure_hybrid(vllm_config, kv_transfer_config=object())

    _update(vllm_config)

    assert vllm_config.cache_config.block_size == 1280
    assert vllm_config.cache_config.mamba_page_size_padded == 1280 * 1024


def test_pcp_uses_effective_tp_mamba_state(vllm_config):
    _configure_hybrid(vllm_config, kv_transfer_config=object())
    vllm_config.parallel_config.prefill_context_parallel_size = 4

    _update(vllm_config)

    # Effective TP = 1 * 4 = 4. Fit = 272 -> aligned to 256 kernel block is 512.
    assert vllm_config.cache_config.block_size == 512
    assert vllm_config.cache_config.mamba_page_size_padded == 512 * 1024


@pytest.mark.parametrize(
    "architecture", ["KimiLinearForCausalLM", "KimiK3ForConditionalGeneration"]
)
def test_pcp_kimi_pool_keeps_model_state_geometry(vllm_config, architecture):
    _configure_hybrid(vllm_config, tp_size=2)
    vllm_config.model_config.architecture = architecture
    # Kimi has separate Q/K/V axes and no Qwen linear_num_* config fields.
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_attn_config=dict(num_heads=32, head_dim=128, short_conv_kernel_size=4)
    )
    vllm_config.parallel_config.prefill_context_parallel_size = 4

    class KimiModel:
        @staticmethod
        def get_mamba_state_shape_from_config(config):
            kda = config.model_config.hf_text_config.linear_attn_config
            heads = kda["num_heads"] // config.parallel_config.tensor_parallel_size
            return (
                (kda["short_conv_kernel_size"] - 1, 3, heads, kda["head_dim"]),
                (heads, kda["head_dim"], kda["head_dim"]),
            )

        @staticmethod
        def get_mamba_state_dtype_from_config(config):
            return torch.bfloat16, torch.float32

    with patch(
        "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
        return_value=(KimiModel, None),
    ):
        layout = _hybrid_mamba_state_layout(vllm_config, 1024)
    assert layout.ssm_bytes == 4 * 128 * 128 * 4
    assert layout.conv_bytes == 3 * 3 * 4 * 128 * 4
    assert vllm_config.parallel_config.tensor_parallel_size == 2


def test_pcp_gdn_pool_sizes_replicated_kq_state(vllm_config):
    _configure_hybrid(vllm_config)
    vllm_config.parallel_config.prefill_context_parallel_size = 8
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_num_key_heads=4,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )

    _update(
        vllm_config,
        backend_cls=FakePlainAttentionBackend,
        model_cls=FakeConfiguredGdnModel,
    )

    # Local SSM: 4*128*128*4 = 256 KiB (256 rows). Local Conv:
    # 3*(1Q+1K+4V)*128*4 = 9216 B, rounded to 16 physical rows.
    assert vllm_config.cache_config.block_size == 272
    assert vllm_config.cache_config.mamba_block_size == 272
    assert vllm_config.cache_config.mamba_page_size_padded == 272 * 1024


def test_backend_minimum_is_part_of_the_block_floor(vllm_config):
    _configure_hybrid(vllm_config)

    _update(vllm_config, backend_cls=FakeLargeMinimumBackend)

    assert vllm_config.cache_config.block_size == 1536
    assert vllm_config.cache_config.mamba_page_size_padded == 1536 * 1024


def test_unified_slot_rejects_non_compact_fa_pages(vllm_config):
    _configure_hybrid(vllm_config)

    with pytest.raises(ValueError, match="FA page is not token-linear"):
        _update(vllm_config, backend_cls=FakeNonLinearPageBackend)


def test_spec_ckpt_blocks_keep_block_size_independent_of_num_spec(
    vllm_config, monkeypatch
):
    """One block per checkpoint means the fit floor stops scaling with K.

    This is what the unified pool does for every speculative config: the
    checkpoints live in `num_spec` extra ordinary blocks, so a block only
    has to fit a single state and the floor is the no-spec one for every K.
    The affine test above still lands on 2560 for K=1 because it leaves the
    unified pool off, which is the only remaining user of that addressing.
    """
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    sizes = {}
    for num_spec in (1, 3, 7):
        vllm_config.model_config.is_hybrid = True
        vllm_config.model_config.architecture = "Qwen3_5MoeForConditionalGeneration"
        vllm_config.cache_config.block_size = 2112
        vllm_config.cache_config.mamba_block_size = 2112
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.cache_config.mamba_page_size_padded = None
        vllm_config.speculative_config = MagicMock()
        vllm_config.speculative_config.num_speculative_tokens = num_spec

        with patch(
            "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
            return_value=(FakeQwenMambaModel, None),
        ):
            update_tpu_block_size_and_slot_config(
                vllm_config, FakeBatchedRPAAttentionBackend
            )
        sizes[num_spec] = vllm_config.cache_config.block_size

    assert len(set(sizes.values())) == 1, sizes
    # One checkpoint's 1056 tokens padded to this backend's 256-token
    # kernel block = 1280, versus 2560 for K=1 on the affine path.
    assert sizes[1] == 1280, sizes


@pytest.mark.parametrize(
    ("two_slot", "conv_bytes", "block_size"), [(False, 65536, 576), (True, 70656, 640)]
)
def test_two_slot_ckpts_reserve_the_window_tokens_in_the_conv_region(
    vllm_config, monkeypatch, two_slot, conv_bytes, block_size
):
    """16 key / 32 value heads at TP4 with 5 drafts: the conv state widened by
    the drafts is 8 * 2048 fp32 values (64 rows of 1 KiB), exactly the
    power-of-two region; two-slot checkpoints also keep each draft's b and a
    rows, (3 * 2048 + 5 * (2048 + 256)) * 4 B = 69 rows, so the region grows
    to 128 rows after the 512 rows of SSM state."""
    turn_on(monkeypatch, gdn_two_slot_ckpts=two_slot)
    _configure_hybrid(vllm_config, tp_size=4)
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    vllm_config.speculative_config = MagicMock()
    vllm_config.speculative_config.num_speculative_tokens = 5
    with patch(
        "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
        return_value=(FakeSpecGdnModel, None),
    ):
        layout = _hybrid_mamba_state_layout(vllm_config, 1024)
    assert layout is not None
    assert layout.conv_bytes == conv_bytes

    _update(
        vllm_config, backend_cls=FakePlainAttentionBackend, model_cls=FakeSpecGdnModel
    )

    assert vllm_config.cache_config.block_size == block_size
    assert vllm_config.cache_config.mamba_page_size_padded == block_size * 1024


def test_hybrid_without_prefix_caching_still_sizes_the_envelope_slot(vllm_config):
    _configure_hybrid(vllm_config)
    vllm_config.cache_config.enable_prefix_caching = False

    _update(vllm_config)

    assert vllm_config.cache_config.block_size == 1280
    assert vllm_config.cache_config.mamba_block_size == 256
    assert vllm_config.cache_config.mamba_page_size_padded == 1280 * 1024


def test_hybrid_gdn_pcp_rejects_non_sharding_shape_calculator(vllm_config):
    vllm_config.model_config.is_hybrid = True
    vllm_config.model_config.architecture = "FutureHybridForCausalLM"
    vllm_config.cache_config.block_size = 256
    vllm_config.cache_config.mamba_block_size = 256
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.parallel_config.prefill_context_parallel_size = 4

    with (
        patch(
            "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
            return_value=(FakeNonShardingMambaModel, None),
        ),
        pytest.raises(ValueError, match="PCP-local Mamba state size must be exactly"),
    ):
        update_tpu_block_size_and_slot_config(
            vllm_config, FakeBatchedRPAAttentionBackend
        )


def _pallas_backend_for_fit():
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    class PallasBackendForFit(PallasAttentionBackend):
        """Real Pallas page geometry with a fixed minimum page size."""

        @staticmethod
        def get_min_page_size(_vllm_config):
            return 16

    return PallasBackendForFit


def _attention_layer(num_kv_heads, head_size, backend, attn_type=AttentionType.DECODER):
    """A registered `Attention` with only the fields block sizing reads."""
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads = num_kv_heads
    layer.head_size = head_size
    layer.attn_type = attn_type
    layer.attn_backend = backend
    return layer


def _register(vllm_config, **layers):
    vllm_config.compilation_config.static_forward_context = dict(layers)


def test_kv_geometry_reads_the_first_matching_decoder_attention(vllm_config):
    backend_cls = _pallas_backend_for_fit()
    _register(
        vllm_config,
        **{
            "vision.attn": _attention_layer(
                16, 64, backend_cls, AttentionType.ENCODER_ONLY
            ),
            "draft.attn": _attention_layer(1, 256, FakeBatchedRPAAttentionBackend),
            "layers.3.attn": _attention_layer(2, 128, backend_cls),
            "layers.7.attn": _attention_layer(1, 256, backend_cls),
        },
    )
    # Skips the encoder-only layer and the layer on another backend.
    assert _tpu_attention_kv_geometry(vllm_config, backend_cls) == (2, 128)


@pytest.mark.parametrize("unmatched_layers", [False, True])
def test_kv_geometry_falls_back_to_model_config(vllm_config, unmatched_layers):
    backend_cls = _pallas_backend_for_fit()
    if unmatched_layers:
        _register(
            vllm_config,
            not_attention=torch.nn.Linear(1, 1),
            other_backend=_attention_layer(2, 128, FakeBatchedRPAAttentionBackend),
        )
    # No layer matches (or none is registered yet, as before load_model).
    # get_num_kv_heads / get_head_size from the fixture: 1 x 256.
    assert _tpu_attention_kv_geometry(vllm_config, backend_cls) == (1, 256)


def _slot_bytes(vllm_config, backend_cls, block_size=1):
    geometry = _tpu_attention_kv_geometry(vllm_config, backend_cls)
    return _tpu_attention_slot_size_bytes(
        vllm_config, backend_cls, block_size, geometry
    )


def test_folded_fp8_layer_halves_the_slot_and_matches_the_pallas_page(vllm_config):
    _configure_hybrid(vllm_config)  # fp8 KV, 1 local KV head, head_dim 256.
    backend_cls = _pallas_backend_for_fit()
    assert _slot_bytes(vllm_config, backend_cls) == 1024

    # The layer registers its 256-wide fp8 head folded into two 128-lane rows.
    _register(vllm_config, **{"layers.3.attn": _attention_layer(2, 128, backend_cls)})
    assert _slot_bytes(vllm_config, backend_cls) == 512
    _update(vllm_config, backend_cls=backend_cls)

    # 512 B per token: SSM=2048 rows + pooled fp32 conv 96 -> 128 rows.
    block_size = vllm_config.cache_config.block_size
    assert block_size == 2176
    assert vllm_config.cache_config.mamba_block_size == block_size
    fp8 = torch.float8_e4m3fn
    # The pool slot equals one page of the layer the model registers.
    assert backend_cls.get_kv_cache_shape(3, block_size, 2, 128, fp8) == (
        3,
        block_size,
        1,
        4,
        128,
    )
    assert (
        vllm_config.cache_config.mamba_page_size_padded
        == backend_cls.get_kv_cache_page_size_bytes(block_size, 2, 128, fp8)
        == block_size * 512
    )


@pytest.mark.parametrize("cache_dtype", ["fp8", "auto"])
def test_unfolded_layer_keeps_the_1024_byte_page(vllm_config, cache_dtype):
    _configure_hybrid(vllm_config)
    vllm_config.cache_config.cache_dtype = cache_dtype  # auto: model dtype bf16.
    backend_cls = _pallas_backend_for_fit()
    _register(vllm_config, **{"layers.3.attn": _attention_layer(1, 256, backend_cls)})

    assert _slot_bytes(vllm_config, backend_cls) == 1024
    _update(vllm_config, backend_cls=backend_cls)
    # 1024 B per token: SSM=1024 rows + pooled fp32 conv 48 -> 64 rows.
    assert vllm_config.cache_config.block_size == 1088
    assert vllm_config.cache_config.mamba_page_size_padded == 1088 * 1024
