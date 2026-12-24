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
"""CPU unit tests for MiniMax-M3.1 config, KV dtype, and on-demand registration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

import vllm_torchtpu.envs as envs
from vllm_torchtpu.models.minimax_m3 import ARCHITECTURES
from vllm_torchtpu.models.minimax_m3 import attention as attn_mod
from vllm_torchtpu.models.minimax_m3.attention import (
    MiniMaxM3SparseAttention,
    _resolve_rope_parameters,
    _tp_head_counts,
    resolve_tpu_kv_dtype,
)
from vllm_torchtpu.models.minimax_m3.config import TPUMiniMaxM3Config, sparse_cfg_get


@pytest.fixture(autouse=True)
def _isolate_registries(monkeypatch: pytest.MonkeyPatch):
    """Isolate process-global quant, model, config, and adapter registries per test."""
    from vllm.model_executor.layers import quantization as vllm_quantization
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.platforms import current_platform

    from vllm_torchtpu.layers.adapter import quantization as tpu_quant
    from vllm_torchtpu.runner import model_adapters

    saved_models = dict(ModelRegistry.models)
    saved_config_map = dict(MODELS_CONFIG_MAP)

    monkeypatch.setattr(tpu_quant, "_MODEL_QUANT_CONFIGS", {})
    platform_cls = type(current_platform)
    monkeypatch.setattr(
        platform_cls,
        "supported_quantization",
        [m for m in platform_cls.supported_quantization if m != "mxfp8"],
    )
    monkeypatch.setattr(
        vllm_quantization,
        "_CUSTOMIZED_METHOD_TO_QUANT_CONFIG",
        dict(vllm_quantization._CUSTOMIZED_METHOD_TO_QUANT_CONFIG),
    )
    monkeypatch.setattr(
        vllm_quantization,
        "QUANTIZATION_METHODS",
        list(vllm_quantization.QUANTIZATION_METHODS),
    )
    monkeypatch.setattr(model_adapters, "_FACTORIES", dict(model_adapters._FACTORIES))
    monkeypatch.setattr(model_adapters, "_SETUPS", dict(model_adapters._SETUPS))
    try:
        yield
    finally:
        ModelRegistry.models.clear()
        ModelRegistry.models.update(saved_models)
        MODELS_CONFIG_MAP.clear()
        MODELS_CONFIG_MAP.update(saved_config_map)


def _make_valid_vllm_config(**parallel_overrides):
    flat_text = SimpleNamespace(
        num_attention_heads=64,
        num_key_value_heads=4,
        num_local_experts=128,
        index_block_size=128,
    )
    parallel_kwargs = dict(
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        tensor_parallel_size=8,
        data_parallel_size=1,
        enable_expert_parallel=True,
    )
    parallel_kwargs.update(parallel_overrides)
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=flat_text,
            hf_config=flat_text,
            max_model_len=262144,
        ),
        parallel_config=SimpleNamespace(**parallel_kwargs),
        cache_config=SimpleNamespace(block_size=128, user_specified_block_size=True),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        speculative_config=None,
    )


def test_sparse_cfg_and_rope_resolution_nested_and_flat() -> None:
    """Both nested `sparse_attention_config` and flat `index_*` schemas
    must resolve identical MSA and partial-RoPE parameters.
    """
    nested_cfg = SimpleNamespace(
        sparse_attention_config={
            "sparse_block_size": 128,
            "sparse_topk_blocks": 16,
            "sparse_local_block": 1,
            "sparse_init_block": 0,
            "sparse_num_index_heads": 4,
            "sparse_index_dim": 128,
        },
        rope_theta=10_000_000,
        partial_rotary_factor=0.5,
        head_dim=128,
    )
    flat_cfg = SimpleNamespace(
        index_block_size=128,
        index_topk_blocks=16,
        index_local_blocks=1,
        index_n_heads=4,
        index_head_dim=128,
        rope_parameters={"rope_theta": 10_000_000.0},
        rotary_dim=64,
        head_dim=128,
    )
    for key, expected in (
        ("sparse_block_size", 128),
        ("sparse_topk_blocks", 16),
        ("sparse_local_block", 1),
        ("sparse_init_block", 0),
        ("sparse_num_index_heads", 4),
        ("sparse_index_dim", 128),
    ):
        assert sparse_cfg_get(nested_cfg, key, 0) == expected
        assert sparse_cfg_get(flat_cfg, key, 0) == expected

    assert _resolve_rope_parameters(nested_cfg, 128) == {
        "rope_theta": 10_000_000.0,
        "partial_rotary_factor": 0.5,
    }
    assert _resolve_rope_parameters(flat_cfg, 128) == {
        "rope_theta": 10_000_000.0,
        "partial_rotary_factor": 0.5,
    }


def test_tpu_minimax_config_validates_block_size_and_rejects_unsupported() -> None:
    """Validate flat/nested block_size, TP/EP, and reject PP/DCP/PCP/spec."""
    vcfg = _make_valid_vllm_config()
    TPUMiniMaxM3Config.verify_and_update_config(vcfg)  # type: ignore[arg-type]
    assert vcfg.cache_config.block_size == 128

    # Nested sparse_attention_config schema (matching and non-default mismatch).
    vcfg_nested = _make_valid_vllm_config()
    vcfg_nested.model_config.hf_text_config = SimpleNamespace(
        num_attention_heads=64,
        num_key_value_heads=4,
        num_local_experts=128,
        sparse_attention_config={"sparse_block_size": 128},
    )
    TPUMiniMaxM3Config.verify_and_update_config(vcfg_nested)  # type: ignore[arg-type]

    vcfg_nested_256 = _make_valid_vllm_config()
    vcfg_nested_256.model_config.hf_text_config = SimpleNamespace(
        num_attention_heads=64,
        num_key_value_heads=4,
        num_local_experts=128,
        sparse_attention_config={"sparse_block_size": 256},
    )
    with pytest.raises(ValueError, match="--block-size 256"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_nested_256)  # type: ignore[arg-type]

    # Mismatched explicit block_size.
    vcfg_bad_bs = _make_valid_vllm_config()
    vcfg_bad_bs.cache_config = SimpleNamespace(
        block_size=64, user_specified_block_size=True
    )
    with pytest.raises(ValueError, match="--block-size 128"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_bad_bs)  # type: ignore[arg-type]

    # Implicit (non-user-specified) block_size even if equal to 128.
    vcfg_implicit = _make_valid_vllm_config()
    vcfg_implicit.cache_config = SimpleNamespace(
        block_size=128, user_specified_block_size=False
    )
    with pytest.raises(ValueError, match="--block-size 128"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_implicit)  # type: ignore[arg-type]

    vcfg_pp = _make_valid_vllm_config(pipeline_parallel_size=2)
    with pytest.raises(NotImplementedError, match="pipeline_parallel_size=1"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_pp)  # type: ignore[arg-type]

    vcfg_dcp = _make_valid_vllm_config(decode_context_parallel_size=2)
    with pytest.raises(NotImplementedError, match="decode_context_parallel_size"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_dcp)  # type: ignore[arg-type]

    vcfg_pcp = _make_valid_vllm_config(prefill_context_parallel_size=2)
    with pytest.raises(NotImplementedError, match="prefill_context_parallel_size"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_pcp)  # type: ignore[arg-type]

    vcfg_spec = _make_valid_vllm_config()
    vcfg_spec.speculative_config = SimpleNamespace(method="eagle3")
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_spec)  # type: ignore[arg-type]

    vcfg_bad_q_tp = _make_valid_vllm_config(
        tensor_parallel_size=3, enable_expert_parallel=False
    )
    with pytest.raises(ValueError, match="num_attention_heads"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_bad_q_tp)  # type: ignore[arg-type]

    vcfg_bad_kv_tp = _make_valid_vllm_config(
        tensor_parallel_size=8, enable_expert_parallel=False
    )
    vcfg_bad_kv_tp.model_config.hf_text_config.num_key_value_heads = 3
    with pytest.raises(ValueError, match="num_key_value_heads"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_bad_kv_tp)  # type: ignore[arg-type]

    # Exercise the `num_kv_heads >= tp` branch (valid TP=2 and invalid TP=4/KV=6).
    vcfg_kv_ge_tp_ok = _make_valid_vllm_config(
        tensor_parallel_size=2, enable_expert_parallel=False
    )
    TPUMiniMaxM3Config.verify_and_update_config(vcfg_kv_ge_tp_ok)  # type: ignore[arg-type]

    vcfg_kv_ge_tp_bad = _make_valid_vllm_config(
        tensor_parallel_size=4, enable_expert_parallel=False
    )
    vcfg_kv_ge_tp_bad.model_config.hf_text_config.num_attention_heads = 12
    vcfg_kv_ge_tp_bad.model_config.hf_text_config.num_key_value_heads = 6
    with pytest.raises(ValueError, match="num_key_value_heads"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_kv_ge_tp_bad)  # type: ignore[arg-type]

    vcfg_bad_idx = _make_valid_vllm_config()
    vcfg_bad_idx.model_config.hf_text_config.index_n_heads = 8
    with pytest.raises(NotImplementedError, match="sparse_num_index_heads"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_bad_idx)  # type: ignore[arg-type]

    vcfg_bad_ep = _make_valid_vllm_config(tensor_parallel_size=8, data_parallel_size=3)
    with pytest.raises(ValueError, match="num_local_experts"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_bad_ep)  # type: ignore[arg-type]


def test_tpu_minimax_block_size_lifecycle_with_real_cache_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real CacheConfig + TpuPlatform.update_block_size_for_backend lifecycle."""
    from unittest.mock import patch

    from vllm.config import CacheConfig, ParallelConfig
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    from vllm_torchtpu.layers.adapter.attention import PallasBatchedRPAAttentionBackend
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    flat_text = SimpleNamespace(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        num_attention_heads=64,
        num_key_value_heads=4,
        num_local_experts=128,
        index_block_size=128,
    )

    def _build(cache_cfg: CacheConfig, max_num_seqs: int, max_model_len: int):
        return SimpleNamespace(
            cache_config=cache_cfg,
            model_config=SimpleNamespace(
                use_mla=False,
                is_hybrid=False,
                max_model_len=max_model_len,
                architecture="MiniMaxM3SparseForConditionalGeneration",
                get_head_size=lambda: 128,
                hf_config=flat_text,
                hf_text_config=flat_text,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
            parallel_config=ParallelConfig(
                pipeline_parallel_size=1,
                tensor_parallel_size=8,
                enable_expert_parallel=True,
            ),
            speculative_config=None,
            kv_transfer_config=None,
        )

    # 1. Default CacheConfig() has block_size=64, user_specified=False -> rejected.
    vcfg_default = _build(CacheConfig(), max_num_seqs=8, max_model_len=262144)
    with pytest.raises(ValueError, match="--block-size 128"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_default)  # type: ignore[arg-type]

    # 2. Explicit --block-size 128 at max_num_seqs=8 survives platform update.
    vcfg_ok = _build(CacheConfig(block_size=128), max_num_seqs=8, max_model_len=262144)
    TPUMiniMaxM3Config.verify_and_update_config(vcfg_ok)  # type: ignore[arg-type]
    resolve_kv_cache_layout(vcfg_ok, [["LBNHC", "LBHNC"]])
    with patch.object(
        TpuPlatform,
        "_find_non_ssm_backend",
        return_value=PallasBatchedRPAAttentionBackend,
    ):
        TpuPlatform.update_block_size_for_backend(vcfg_ok)
    assert vcfg_ok.cache_config.block_size == 128

    # 3. Exact boundary: max_num_seqs=64 at 256K -> min_page_size=128 == required.
    vcfg_boundary = _build(
        CacheConfig(block_size=128), max_num_seqs=64, max_model_len=262144
    )
    TPUMiniMaxM3Config.verify_and_update_config(vcfg_boundary)  # type: ignore[arg-type]
    resolve_kv_cache_layout(vcfg_boundary, [["LBNHC", "LBHNC"]])
    with patch.object(
        TpuPlatform,
        "_find_non_ssm_backend",
        return_value=PallasBatchedRPAAttentionBackend,
    ):
        TpuPlatform.update_block_size_for_backend(vcfg_boundary)
    assert vcfg_boundary.cache_config.block_size == 128

    # 4. Explicit --block-size 128 at max_num_seqs=128 (256K): SMEM needs 256.
    vcfg_smem = _build(
        CacheConfig(block_size=128), max_num_seqs=128, max_model_len=262144
    )
    with pytest.raises(ValueError, match="min_page_size=256"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg_smem)  # type: ignore[arg-type]


def test_tpu_minimax_config_rejects_moe_requantize_block_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TPUMiniMaxM3Config fails fast if MOE_REQUANTIZE_BLOCK_SIZE is set."""
    monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", 128)
    vcfg = _make_valid_vllm_config()
    vcfg.cache_config.block_size = 128
    with pytest.raises(ValueError, match="MOE_REQUANTIZE_BLOCK_SIZE"):
        TPUMiniMaxM3Config.verify_and_update_config(vcfg)  # type: ignore[arg-type]


def test_resolve_tpu_kv_dtype_supports_bf16_and_e4m3_and_rejects_e5m2() -> None:
    """Only auto, bfloat16, and E4M3 FP8 KV dtypes are accepted; fp8_e5m2 raises."""
    assert resolve_tpu_kv_dtype(None) is None
    assert resolve_tpu_kv_dtype(SimpleNamespace(cache_dtype="auto")) is None  # type: ignore[arg-type]
    assert (
        resolve_tpu_kv_dtype(SimpleNamespace(cache_dtype="bfloat16"))  # type: ignore[arg-type]
        is torch.bfloat16
    )
    assert (
        resolve_tpu_kv_dtype(SimpleNamespace(cache_dtype="fp8"))  # type: ignore[arg-type]
        is torch.float8_e4m3fn
    )
    assert (
        resolve_tpu_kv_dtype(SimpleNamespace(cache_dtype="fp8_e4m3"))  # type: ignore[arg-type]
        is torch.float8_e4m3fn
    )
    with pytest.raises(ValueError, match="fp8_e5m2"):
        resolve_tpu_kv_dtype(SimpleNamespace(cache_dtype="fp8_e5m2"))  # type: ignore[arg-type]


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_architectures_register_the_tpu_models_and_config_hooks(arch: str) -> None:
    """MODEL_DIRECTORIES includes minimax_m3 and register() wires both archs."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models import MODEL_DIRECTORIES, minimax_m3
    from vllm_torchtpu.models.minimax_m3 import model as minimax_model

    assert "minimax_m3" in MODEL_DIRECTORIES
    minimax_m3.register()
    assert ModelRegistry.models[arch].load_model_cls() is getattr(minimax_model, arch)
    assert MODELS_CONFIG_MAP[arch] is TPUMiniMaxM3Config


def test_minimax_register_is_lazy_and_unrelated_arch_untouched() -> None:
    """register() and unrelated run_model_setup() leave `mxfp8` unregistered."""
    from vllm.platforms import current_platform

    from vllm_torchtpu.layers.adapter import quantization as tpu_quant
    from vllm_torchtpu.models import minimax_m3
    from vllm_torchtpu.runner.model_adapters import run_model_setup

    minimax_m3.register()
    assert "mxfp8" not in tpu_quant._MODEL_QUANT_CONFIGS
    assert "mxfp8" not in current_platform.supported_quantization

    unrelated = SimpleNamespace(
        model_config=SimpleNamespace(architecture="LlamaForCausalLM")
    )
    run_model_setup(unrelated)
    assert "mxfp8" not in tpu_quant._MODEL_QUANT_CONFIGS
    assert "mxfp8" not in current_platform.supported_quantization


def test_minimax_config_hook_registers_mxfp8_from_clean_registry() -> None:
    """Config hook independently registers `mxfp8` starting from an empty registry."""
    from vllm.platforms import current_platform

    from vllm_torchtpu.layers.adapter import quantization as tpu_quant
    from vllm_torchtpu.models.minimax_m3.quant import VllmMxfp8Config

    assert "mxfp8" not in tpu_quant._MODEL_QUANT_CONFIGS
    assert "mxfp8" not in current_platform.supported_quantization

    TPUMiniMaxM3Config.verify_and_update_model_config(SimpleNamespace())
    assert tpu_quant._MODEL_QUANT_CONFIGS["mxfp8"] is VllmMxfp8Config
    assert current_platform.supported_quantization.count("mxfp8") == 1


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_minimax_worker_setup_registers_mxfp8_from_clean_registry(arch: str) -> None:
    """Each MiniMax architecture independently registers `mxfp8` via run_model_setup."""
    from vllm.platforms import current_platform

    from vllm_torchtpu.layers.adapter import quantization as tpu_quant
    from vllm_torchtpu.models import minimax_m3
    from vllm_torchtpu.models.minimax_m3.quant import VllmMxfp8Config
    from vllm_torchtpu.runner.model_adapters import run_model_setup

    minimax_m3.register()
    assert "mxfp8" not in tpu_quant._MODEL_QUANT_CONFIGS
    assert "mxfp8" not in current_platform.supported_quantization

    vcfg = SimpleNamespace(model_config=SimpleNamespace(architecture=arch))
    run_model_setup(vcfg)
    assert tpu_quant._MODEL_QUANT_CONFIGS["mxfp8"] is VllmMxfp8Config
    assert current_platform.supported_quantization.count("mxfp8") == 1


def test_minimax_mxfp8_registration_is_idempotent_across_hooks() -> None:
    """Repeated config hook and worker setup calls do not duplicate `mxfp8`."""
    from vllm.platforms import current_platform

    from vllm_torchtpu.layers.adapter import quantization as tpu_quant
    from vllm_torchtpu.models import minimax_m3
    from vllm_torchtpu.models.minimax_m3.quant import VllmMxfp8Config
    from vllm_torchtpu.runner.model_adapters import run_model_setup

    minimax_m3.register()
    TPUMiniMaxM3Config.verify_and_update_model_config(SimpleNamespace())
    for arch in ARCHITECTURES:
        run_model_setup(
            SimpleNamespace(model_config=SimpleNamespace(architecture=arch))
        )
    TPUMiniMaxM3Config.verify_and_update_model_config(SimpleNamespace())

    assert tpu_quant._MODEL_QUANT_CONFIGS["mxfp8"] is VllmMxfp8Config
    assert current_platform.supported_quantization.count("mxfp8") == 1


@pytest.mark.parametrize(
    ("tp", "total_q", "total_kv", "expected"),
    [
        (2, 8, 4, (4, 2, 2)),
        (8, 32, 4, (4, 1, 1)),
    ],
)
def test_tp_head_counts_handles_sharded_and_replicated_kv(
    monkeypatch: pytest.MonkeyPatch,
    tp: int,
    total_q: int,
    total_kv: int,
    expected: tuple[int, int, int],
) -> None:
    """_tp_head_counts shards KV when total_kv >= tp and replicates when < tp."""
    monkeypatch.setattr(attn_mod, "get_tensor_model_parallel_world_size", lambda: tp)
    cfg = SimpleNamespace(
        num_attention_heads=total_q,
        num_key_value_heads=total_kv,
        sparse_attention_config={"sparse_num_index_heads": total_kv},
    )
    assert _tp_head_counts(cfg) == expected


@pytest.mark.parametrize(
    ("sparse_overrides", "match"),
    [
        ({"sparse_index_dim": 32}, "index_head_dim == head_dim"),
        (
            {"sparse_num_index_heads": 8},
            "sparse_num_index_heads == num_key_value_heads",
        ),
    ],
)
def test_sparse_attention_init_rejects_mismatched_index_dims(
    sparse_overrides: dict[str, int],
    match: str,
) -> None:
    """MiniMaxM3SparseAttention.__init__ fails fast on unsupported index dims/heads."""
    sparse_cfg = {
        "sparse_index_dim": 64,
        "sparse_num_index_heads": 4,
        "sparse_block_size": 128,
        "sparse_topk_blocks": 16,
    }
    sparse_cfg.update(sparse_overrides)
    cfg = SimpleNamespace(
        hidden_size=256,
        head_dim=64,
        num_attention_heads=8,
        num_key_value_heads=4,
        sparse_attention_config=sparse_cfg,
    )
    with pytest.raises(NotImplementedError, match=match):
        MiniMaxM3SparseAttention(cfg)


def test_sparse_attention_forward_empty_and_populated_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MiniMaxM3SparseAttention.forward exercises split, norms, dual RoPE, and MSA."""
    num_tokens = 3
    head_dim = 32
    o_proj_inputs: list[torch.Tensor] = []

    class _FakeQKVProj(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            # Local sizes under tp=2: q=64, k=32, v=32, iq=32, ik=32 -> 192.
            total = 2 * head_dim + head_dim + head_dim + head_dim + head_dim
            vals = torch.linspace(
                0.1, 1.0, x.shape[0] * total, dtype=x.dtype, device=x.device
            ).reshape(x.shape[0], total)
            return vals, None

    class _FakeOProj(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            o_proj_inputs.append(x.detach().clone())
            return x, None

    class _FakeAttention(nn.Module):
        def __init__(self, *args, prefix: str = "", **kwargs):
            super().__init__()
            self.layer_name = prefix
            self.kv_cache = torch.empty(0, dtype=torch.bfloat16)
            self._k_scale = torch.tensor(0.25, dtype=torch.float32)
            self._v_scale = torch.tensor(0.5, dtype=torch.float32)

    monkeypatch.setattr(attn_mod, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(attn_mod, "MinimaxM3QKVParallelLinearWithIndexer", _FakeQKVProj)
    monkeypatch.setattr(attn_mod, "RowParallelLinear", _FakeOProj)
    monkeypatch.setattr(attn_mod, "Attention", _FakeAttention)

    cfg = SimpleNamespace(
        hidden_size=128,
        head_dim=head_dim,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10_000_000.0, "partial_rotary_factor": 0.5},
        sparse_attention_config={
            "sparse_index_dim": head_dim,
            "sparse_num_index_heads": 2,
            "sparse_block_size": 128,
            "sparse_topk_blocks": 4,
            "sparse_local_block": 1,
            "sparse_init_block": 0,
        },
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        mod = MiniMaxM3SparseAttention(cfg, prefix="model.layers.0.self_attn")

    captured: list[dict[str, object]] = []
    sentinel_attn_out = torch.full(
        (num_tokens, 2, head_dim), 3.25, dtype=torch.bfloat16
    )

    def _fake_msa(**kwargs) -> torch.Tensor:
        captured.append(kwargs)
        return sentinel_attn_out

    monkeypatch.setattr(attn_mod, "msa_paged_attention", _fake_msa)

    positions = torch.tensor([0, 1, 2], dtype=torch.int64)
    hidden_states = torch.zeros((num_tokens, 128), dtype=torch.bfloat16)

    # 1. Empty KV pool (dummy warmup): skips msa_paged_attention and feeds zeros.
    out_empty = mod(positions, hidden_states)
    assert captured == []
    assert out_empty.shape == (num_tokens, 2 * head_dim)
    assert out_empty.dtype == torch.bfloat16
    assert torch.count_nonzero(o_proj_inputs[-1]) == 0

    # 2. Populated KV pools: dispatches to msa_paged_attention after norms & RoPE.
    main_pool = torch.zeros((2, 128, 1, 2, head_dim), dtype=torch.bfloat16)
    index_pool = torch.zeros((2, 128, 1, 2, head_dim), dtype=torch.bfloat16)
    mod.attn.kv_cache = main_pool
    mod.index_cache.kv_cache = index_pool

    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32),
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"model.layers.0.self_attn.attn": metadata}
        ),
    )

    out_pop = mod(positions, hidden_states)
    assert len(captured) == 1
    kw = captured[0]

    # Build exact expected Q/K/V/index_q/index_k from the raw fake projection.
    raw_qkv, _ = mod.qkv_proj(hidden_states)
    raw_q, raw_k, raw_v, raw_iq, raw_ik = raw_qkv.split(
        [2 * head_dim, head_dim, head_dim, head_dim, head_dim], dim=-1
    )
    norm_q = mod.q_norm(raw_q.view(-1, 2, head_dim)).reshape(-1, 2 * head_dim)
    norm_k = mod.k_norm(raw_k.view(-1, 1, head_dim)).reshape(-1, head_dim)
    norm_iq = mod.index_q_norm(raw_iq.view(-1, 1, head_dim)).reshape(-1, head_dim)
    norm_ik = mod.index_k_norm(raw_ik.view(-1, 1, head_dim)).reshape(-1, head_dim)
    exp_q, exp_k = mod.rotary_emb(positions, norm_q, norm_k)
    exp_iq, exp_ik = mod.rotary_emb(positions, norm_iq, norm_ik)
    assert not torch.equal(exp_iq, norm_iq), "RoPE must actively rotate index_q"

    assert isinstance(kw["q"], torch.Tensor)
    assert torch.equal(kw["q"], exp_q.view(num_tokens, 2, head_dim))
    assert isinstance(kw["k"], torch.Tensor)
    assert torch.equal(kw["k"], exp_k.view(num_tokens, 1, head_dim))
    assert isinstance(kw["v"], torch.Tensor)
    assert torch.equal(kw["v"], raw_v.view(num_tokens, 1, head_dim))
    assert isinstance(kw["index_q"], torch.Tensor)
    assert torch.equal(kw["index_q"], exp_iq.view(num_tokens, 1, head_dim))
    assert isinstance(kw["index_k"], torch.Tensor)
    assert torch.equal(kw["index_k"], exp_ik.view(num_tokens, head_dim))
    assert kw["positions"] is positions
    assert kw["query_start_loc"] is metadata.query_start_loc
    assert kw["seq_lens"] is metadata.seq_lens
    assert kw["block_tables"] is metadata.block_tables
    assert kw["main_pool"] is main_pool
    assert kw["index_pool"] is index_pool
    assert isinstance(kw["kv_scales"], torch.Tensor)
    assert torch.equal(kw["kv_scales"], torch.tensor([0.25, 0.5], dtype=torch.float32))
    assert kw["num_kv_heads"] == 1
    assert kw["block_size"] == 128
    assert kw["topk_blocks"] == 4
    assert kw["local_blocks"] == 1
    assert kw["init_blocks"] == 0
    assert kw["scale"] == pytest.approx(head_dim**-0.5)
    assert torch.equal(out_pop, sentinel_attn_out.reshape(num_tokens, 2 * head_dim))
