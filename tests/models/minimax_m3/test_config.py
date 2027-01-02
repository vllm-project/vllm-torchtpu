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
from vllm.config.compilation import CompilationConfig, CompilationMode

import vllm_torchtpu.envs as envs
from vllm_torchtpu.models.minimax_m3 import ARCHITECTURES
from vllm_torchtpu.models.minimax_m3 import attention as attn_mod
from vllm_torchtpu.models.minimax_m3 import model as model_mod
from vllm_torchtpu.models.minimax_m3 import moe as moe_mod
from vllm_torchtpu.models.minimax_m3.attention import (
    MiniMaxM3SparseAttention,
    _resolve_rope_parameters,
    _tp_head_counts,
    resolve_tpu_kv_dtype,
)
from vllm_torchtpu.models.minimax_m3.config import TPUMiniMaxM3Config, sparse_cfg_get
from vllm_torchtpu.models.minimax_m3.model import (
    MiniMaxM3DecoderLayer,
    MiniMaxM3Model,
    _is_moe_layer,
)
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MLP, MiniMaxM3MoE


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

    # Explicit None inside sparse_attention_config falls through to alias/default.
    none_nested = SimpleNamespace(
        sparse_attention_config={"sparse_block_size": None},
        index_block_size=128,
    )
    assert sparse_cfg_get(none_nested, "sparse_block_size", 64) == 128
    assert (
        sparse_cfg_get(
            SimpleNamespace(sparse_attention_config={"sparse_block_size": None}),
            "sparse_block_size",
            128,
        )
        == 128
    )


def _make_config_case(case: str):
    if case == "valid_default":
        return _make_valid_vllm_config()
    if case == "valid_nested":
        vcfg = _make_valid_vllm_config()
        vcfg.model_config.hf_text_config = SimpleNamespace(
            num_attention_heads=64,
            num_key_value_heads=4,
            num_local_experts=128,
            sparse_attention_config={"sparse_block_size": 128},
        )
        return vcfg
    if case == "valid_kv_ge_tp":
        return _make_valid_vllm_config(
            tensor_parallel_size=2, enable_expert_parallel=False
        )
    if case == "nested_block_256":
        vcfg = _make_valid_vllm_config()
        vcfg.model_config.hf_text_config = SimpleNamespace(
            num_attention_heads=64,
            num_key_value_heads=4,
            num_local_experts=128,
            sparse_attention_config={"sparse_block_size": 256},
        )
        return vcfg
    if case == "mismatched_block_64":
        vcfg = _make_valid_vllm_config()
        vcfg.cache_config = SimpleNamespace(
            block_size=64, user_specified_block_size=True
        )
        return vcfg
    if case == "implicit_block_128":
        vcfg = _make_valid_vllm_config()
        vcfg.cache_config = SimpleNamespace(
            block_size=128, user_specified_block_size=False
        )
        return vcfg
    if case == "pp_gt_1":
        return _make_valid_vllm_config(pipeline_parallel_size=2)
    if case == "dcp_gt_1":
        return _make_valid_vllm_config(decode_context_parallel_size=2)
    if case == "pcp_gt_1":
        return _make_valid_vllm_config(prefill_context_parallel_size=2)
    if case == "spec_decode":
        vcfg = _make_valid_vllm_config()
        vcfg.speculative_config = SimpleNamespace(method="eagle3")
        return vcfg
    if case == "bad_q_tp":
        return _make_valid_vllm_config(
            tensor_parallel_size=3, enable_expert_parallel=False
        )
    if case == "bad_kv_tp_replicated":
        vcfg = _make_valid_vllm_config(
            tensor_parallel_size=8, enable_expert_parallel=False
        )
        vcfg.model_config.hf_text_config.num_key_value_heads = 3
        return vcfg
    if case == "bad_kv_tp_sharded":
        vcfg = _make_valid_vllm_config(
            tensor_parallel_size=4, enable_expert_parallel=False
        )
        vcfg.model_config.hf_text_config.num_attention_heads = 12
        vcfg.model_config.hf_text_config.num_key_value_heads = 6
        return vcfg
    if case == "bad_idx_heads":
        vcfg = _make_valid_vllm_config()
        vcfg.model_config.hf_text_config.index_n_heads = 8
        return vcfg
    if case == "bad_ep":
        return _make_valid_vllm_config(tensor_parallel_size=8, data_parallel_size=3)
    raise AssertionError(f"Unknown case: {case}")


@pytest.mark.parametrize(
    ("case", "exc_type", "match"),
    [
        ("valid_default", None, None),
        ("valid_nested", None, None),
        ("valid_kv_ge_tp", None, None),
        ("nested_block_256", ValueError, "--block-size 256"),
        ("mismatched_block_64", ValueError, "--block-size 128"),
        ("implicit_block_128", ValueError, "--block-size 128"),
        ("pp_gt_1", NotImplementedError, "pipeline_parallel_size=1"),
        ("dcp_gt_1", NotImplementedError, "decode_context_parallel_size"),
        ("pcp_gt_1", NotImplementedError, "prefill_context_parallel_size"),
        ("spec_decode", NotImplementedError, "speculative decoding"),
        ("bad_q_tp", ValueError, "num_attention_heads"),
        ("bad_kv_tp_replicated", ValueError, "num_key_value_heads"),
        ("bad_kv_tp_sharded", ValueError, "num_key_value_heads"),
        ("bad_idx_heads", NotImplementedError, "sparse_num_index_heads"),
        ("bad_ep", ValueError, "num_local_experts"),
    ],
)
def test_tpu_minimax_config_validates_block_size_and_rejects_unsupported(
    case: str,
    exc_type: type[Exception] | None,
    match: str | None,
) -> None:
    """Validate flat/nested block_size, TP/EP, and reject PP/DCP/PCP/spec."""
    vcfg = _make_config_case(case)
    if exc_type is None:
        TPUMiniMaxM3Config.verify_and_update_config(vcfg)  # type: ignore[arg-type]
        assert vcfg.cache_config.block_size == 128
    else:
        with pytest.raises(exc_type, match=match):
            TPUMiniMaxM3Config.verify_and_update_config(vcfg)  # type: ignore[arg-type]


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


def test_minimax_m3_moe_and_mlp_routing_ebias_and_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MiniMaxM3MLP and MiniMaxM3MoE wire routing kwargs, fp32 ebias, and shared sum."""
    linear_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
    gate_calls: list[dict[str, object]] = []
    moe_factory_calls: list[dict[str, object]] = []

    class _FakeGateUp(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            linear_calls.append(("gate_up", args, kwargs))
            self.inter = int(args[1][0])

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            vals = torch.linspace(
                -1.0,
                2.0,
                x.shape[0] * 2 * self.inter,
                dtype=x.dtype,
                device=x.device,
            ).reshape(x.shape[0], 2 * self.inter)
            return vals, None

    class _FakeDown(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            linear_calls.append(("down", args, kwargs))
            self.in_dim = int(args[0])
            self.out_dim = int(args[1])

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            assert x.shape[-1] == self.in_dim
            return x[:, : self.out_dim] * 2.0, None

    class _FakeGateLinear(nn.Module):
        def __init__(self, input_size: int, output_size: int, **kwargs):
            super().__init__()
            self.out_dtype = kwargs["out_dtype"]
            self.output_size = output_size
            gate_calls.append(
                {"input_size": input_size, "output_size": output_size, **kwargs}
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return torch.full(
                (x.shape[0], self.output_size), 0.25, dtype=self.out_dtype
            ), None

    class _FakeExperts(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            moe_factory_calls.append(kwargs)
            self.return_tuple = True

        def forward(
            self, hidden_states: torch.Tensor, router_logits: torch.Tensor
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            assert hidden_states.ndim == 2
            assert router_logits.dtype == torch.float32
            routed = hidden_states + 1.0
            shared = hidden_states * 2.0
            return (routed, shared) if self.return_tuple else routed

    monkeypatch.setattr(moe_mod, "MergedColumnParallelLinear", _FakeGateUp)
    monkeypatch.setattr(moe_mod, "RowParallelLinear", _FakeDown)
    monkeypatch.setattr(moe_mod, "GateLinear", _FakeGateLinear)
    monkeypatch.setattr(moe_mod, "FusedMoEFactory", _FakeExperts)

    cfg = SimpleNamespace(
        hidden_size=8,
        intermediate_size=12,
        shared_intermediate_size=10,
        num_local_experts=4,
        num_experts_per_tok=2,
        routed_scaling_factor=3.5,
        swiglu_limit=6.0,
        swiglu_alpha=1.5,
    )

    with set_current_vllm_config(
        VllmConfig(
            device_config=DeviceConfig("cpu"),
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        )
    ):
        # 1. MiniMaxM3MLP forward and activation parameters.
        mlp = MiniMaxM3MLP(cfg, intermediate_size=12, prefix="model.layers.0.mlp")
        mlp_in = torch.zeros((3, 8), dtype=torch.bfloat16)
        mlp_out = mlp(mlp_in)
        raw_gate_up, _ = mlp.gate_up_proj(mlp_in)
        expected_mlp_out = mlp.act_fn(raw_gate_up)[:, :8] * 2.0
        assert mlp_out.shape == (3, 8)
        assert not torch.allclose(mlp_out, raw_gate_up[:, :8] * 2.0)
        torch.testing.assert_close(mlp_out, expected_mlp_out)
        assert mlp.act_fn.swiglu_limit == pytest.approx(6.0)
        assert mlp.act_fn.alpha == pytest.approx(1.5)

        # 2. MiniMaxM3MoE routing kwargs and FP32 router/ebias wiring.
        moe = MiniMaxM3MoE(cfg, prefix="model.layers.3.block_sparse_moe")
    assert len(gate_calls) == 1
    assert gate_calls[0]["params_dtype"] == torch.float32
    assert gate_calls[0]["out_dtype"] == torch.float32
    assert gate_calls[0]["bias"] is False

    assert len(moe_factory_calls) == 1
    fk = moe_factory_calls[0]
    assert fk["num_experts"] == 4
    assert fk["top_k"] == 2
    assert fk["scoring_func"] == "sigmoid"
    assert fk["e_score_correction_bias"] is moe.e_score_correction_bias
    assert fk["renormalize"] is True
    assert fk["activation"] == "swigluoai_uninterleave"
    assert fk["swiglu_limit"] == pytest.approx(6.0)
    assert fk["swiglu_alpha"] == pytest.approx(1.5)
    assert fk["swiglu_beta"] == pytest.approx(1.0)
    assert fk["routed_scaling_factor"] == pytest.approx(3.5)
    assert fk["router_logits_dtype"] == torch.float32
    assert fk["shared_experts"] is moe.shared_experts
    # Shared expert MLP uses shared_intermediate_size=10 and reduce_results=False.
    assert linear_calls[-2][1][1] == [10, 10]
    assert linear_calls[-1][1][0] == 10
    assert linear_calls[-1][2]["reduce_results"] is False

    # 3. _ebias_weight_loader converts BF16 -> FP32 and rejects mismatched shapes.
    bf16_bias = torch.tensor([0.5, -1.25, 2.0, 0.125], dtype=torch.bfloat16)
    moe.e_score_correction_bias.weight_loader(moe.e_score_correction_bias, bf16_bias)  # type: ignore[attr-defined]
    assert moe.e_score_correction_bias.dtype == torch.float32
    torch.testing.assert_close(
        moe.e_score_correction_bias.data, bf16_bias.to(torch.float32)
    )
    with pytest.raises(AssertionError, match="shape mismatch"):
        MiniMaxM3MoE._ebias_weight_loader(
            moe.e_score_correction_bias, torch.zeros((2,), dtype=torch.bfloat16)
        )

    # 4. Forward sums (routed, shared) and preserves 3-D shape.
    x = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)
    out_tuple = moe(x)
    assert out_tuple.shape == x.shape
    torch.testing.assert_close(out_tuple, (x + 1.0) + (x * 2.0))

    moe.experts.return_tuple = False
    out_single = moe(x)
    assert out_single.shape == x.shape
    torch.testing.assert_close(out_single, x + 1.0)


def test_minimax_m3_decoder_layer_and_model_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_is_moe_layer branches, decoder residual accumulation, and model forward."""
    # 1. Cover all three _is_moe_layer branches.
    cfg_freq = SimpleNamespace(moe_layer_freq=[0, 1, 0])
    assert [_is_moe_layer(cfg_freq, i) for i in range(3)] == [False, True, False]

    cfg_types = SimpleNamespace(mlp_layer_types=["dense", "sparse", "dense"])
    assert [_is_moe_layer(cfg_types, i) for i in range(3)] == [False, True, False]

    cfg_fallback = SimpleNamespace()
    assert [_is_moe_layer(cfg_fallback, i) for i in range(5)] == [
        False,
        False,
        False,
        True,
        True,
    ]

    # 2. Two-layer (dense -> MoE) model forward with deterministic fakes.
    class _FakeNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6):
            super().__init__()
            del hidden_size, eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    class _FakeAttn(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(
            self, positions: torch.Tensor, hidden_states: torch.Tensor
        ) -> torch.Tensor:
            del positions
            return hidden_states + 1.0

    class _FakeMLP(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 3.0

    class _FakeMoE(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 5.0

    class _FakeEmbed(nn.Module):
        def __init__(self, vocab_size: int, hidden_size: int, **kwargs):
            super().__init__()
            del vocab_size, kwargs
            self.hidden_size = hidden_size

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return (
                input_ids.to(torch.float32)
                .unsqueeze(-1)
                .expand(-1, self.hidden_size)
                .clone()
            )

    monkeypatch.setattr(model_mod, "GemmaRMSNorm", _FakeNorm)
    monkeypatch.setattr(model_mod, "MiniMaxM3SparseAttention", _FakeAttn)
    monkeypatch.setattr(model_mod, "MiniMaxM3MLP", _FakeMLP)
    monkeypatch.setattr(model_mod, "MiniMaxM3MoE", _FakeMoE)
    monkeypatch.setattr(model_mod, "VocabParallelEmbedding", _FakeEmbed)

    hf_cfg = SimpleNamespace(
        vocab_size=32,
        hidden_size=4,
        num_hidden_layers=2,
        rms_norm_eps=1e-6,
        dense_intermediate_size=8,
        intermediate_size=8,
        mlp_layer_types=["dense", "sparse"],
    )
    base_vcfg = VllmConfig(
        device_config=DeviceConfig("cpu"),
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
    )
    vcfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf_cfg),
        cache_config=None,
        quant_config=None,
        compilation_config=base_vcfg.compilation_config,
    )

    with set_current_vllm_config(base_vcfg):
        model = MiniMaxM3Model(vllm_config=vcfg)  # type: ignore[arg-type]

    assert isinstance(model.layers[0], MiniMaxM3DecoderLayer)
    assert isinstance(model.layers[1], MiniMaxM3DecoderLayer)
    assert model.layers[0].is_moe is False
    assert model.layers[0].mlp is not None
    assert model.layers[0].block_sparse_moe is None
    assert model.layers[1].is_moe is True
    assert model.layers[1].block_sparse_moe is not None
    assert model.layers[1].mlp is None

    # Trace exact residual arithmetic from input x:
    # Layer 0 (residual=None, dense MLP):
    #   r0 = x; h = attn(2*x) = 2*x + 1
    #   r0' = r0 + h = 3*x + 1; h0_out = mlp(2*r0') = 6*x + 5
    # Layer 1 (residual=r0', MoE):
    #   r1 = r0' + h0_out = 9*x + 6; h = attn(2*r1) = 18*x + 13
    #   r1' = r1 + h = 27*x + 19; h1_out = moe(2*r1') = 54*x + 43
    # Final norm(r1' + h1_out) = 2 * (81*x + 62) = 162*x + 124.
    positions = torch.tensor([0, 1], dtype=torch.int64)
    input_ids = torch.tensor([1, 2], dtype=torch.int64)
    x_from_ids = torch.tensor([[1.0] * 4, [2.0] * 4], dtype=torch.float32)

    out_ids = model(input_ids=input_ids, positions=positions)
    torch.testing.assert_close(out_ids, 162.0 * x_from_ids + 124.0)

    custom_embeds = torch.tensor([[0.5] * 4, [-1.0] * 4], dtype=torch.float32)
    out_embeds = model(input_ids=None, positions=positions, inputs_embeds=custom_embeds)
    torch.testing.assert_close(out_embeds, 162.0 * custom_embeds + 124.0)
