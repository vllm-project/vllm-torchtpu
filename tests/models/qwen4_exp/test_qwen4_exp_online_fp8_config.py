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
"""The default load-time FP8 for the QSA projections of an FP8 checkpoint."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from torch import nn
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8Config,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.layers.adapter.quantization.online_fp8 import (
    attach_online_fp8,
    validate_online_fp8,
)
from vllm_torchtpu.models.qwen4_exp import config as qwen4_config
from vllm_torchtpu.models.qwen4_exp.config import (
    ONLINE_FP8_KEY,
    TPUQwen4ExpConfig,
    checkpoint_keeps_qsa_projections_bf16,
    default_qsa_online_fp8,
    qsa_online_fp8_config,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM
from vllm_torchtpu.models.qwen4_exp.mtp import Qwen4ExpMTP

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("cpu_model_tests")

EXPECTED = {
    "enabled": True,
    "targets": ["*.self_attn.qkv_proj", "*.self_attn.o_proj"],
    "weight_scheme": "per_channel",
}
EXPECTED_EXCLUDE_MTP = {**EXPECTED, "exclude": ["mtp.*"]}


def _set_tpu_type(monkeypatch: pytest.MonkeyPatch, tpu_type: str | None) -> None:
    monkeypatch.setattr(qwen4_config.tpu_info, "get_tpu_type", lambda: tpu_type)


def _forbid_tpu_query(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> str:
        msg = "the accelerator type must not be queried"
        raise AssertionError(msg)

    monkeypatch.setattr(qwen4_config.tpu_info, "get_tpu_type", fail)


# Like the release: a QSA layer after every three GDN layers.
_LAYER_TYPES = ["linear_attention"] * 3 + ["indexed_attention"]


def _release_quant_cfg(
    qsa_layers: tuple[int, ...] = (3,),
    *,
    key: str = "modules_to_not_convert",
    qkv_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj"),
    o_proj: bool = True,
    text: str = "model.language_model",
    mtp_qsa: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> dict[str, Any]:
    """The release checkpoint's `quantization_config`: checkpoint-named
    (`model.language_model.`) BF16 modules, including the QSA projections."""
    names = ["lm_head", f"{text}.embed_tokens"]
    for i in qsa_layers:
        names += [f"{text}.layers.{i - 1}.linear_attn.{p}" for p in ("in_proj_qkv",)]
        attn = f"{text}.layers.{i}.self_attn"
        names += [f"{attn}.{p}" for p in qkv_names]
        names += [f"{attn}.o_proj"] if o_proj else []
        names.append(f"{attn}.indexer.index_qk_proj")
    names += [f"mtp.layers.0.self_attn.{p}" for p in mtp_qsa]
    return {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        key: names,
    }


def _config(
    quantization: str | None = "fp8",
    additional_config: object = None,
    *,
    layer_types: list[str] | None = None,
    quant_cfg: dict[str, Any] | None = None,
    bf16_checkpoint: bool = False,
    speculative_config: object = None,
) -> SimpleNamespace:
    if quant_cfg is None and not bf16_checkpoint:
        quant_cfg = _release_quant_cfg()
    return SimpleNamespace(
        model_config=SimpleNamespace(
            quantization=quantization,
            hf_text_config=SimpleNamespace(
                layer_types=_LAYER_TYPES if layer_types is None else layer_types
            ),
            model_arch_config=SimpleNamespace(quantization_config=quant_cfg),
        ),
        additional_config={} if additional_config is None else additional_config,
        speculative_config=speculative_config,
    )


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tpu_type", ["tpu7x-8", "v7x-16", "tpu8i-4"])
def test_fp8_checkpoint_on_native_fp8_chip_gets_qsa_online_fp8(
    monkeypatch: pytest.MonkeyPatch, tpu_type: str
) -> None:
    _set_tpu_type(monkeypatch, tpu_type)
    config = _config(additional_config={"other": 1})
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {"other": 1, ONLINE_FP8_KEY: EXPECTED}


def test_each_injection_is_a_fresh_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    first, second = _config(), _config()
    default_qsa_online_fp8(cast("VllmConfig", first))
    first.additional_config[ONLINE_FP8_KEY]["targets"].append("*.mlp.*")
    default_qsa_online_fp8(cast("VllmConfig", second))
    assert second.additional_config[ONLINE_FP8_KEY] == EXPECTED
    assert qsa_online_fp8_config() == EXPECTED
    excluded = qsa_online_fp8_config(exclude_mtp=True)
    cast("list[str]", excluded["exclude"]).append("extra.*")
    assert qsa_online_fp8_config(exclude_mtp=True) == EXPECTED_EXCLUDE_MTP


@pytest.mark.parametrize(
    "user_setting",
    [
        {"enabled": False},
        {"enabled": True, "targets": ["*.self_attn.o_proj"]},
        None,
    ],
)
def test_explicit_setting_wins(
    monkeypatch: pytest.MonkeyPatch, user_setting: dict[str, object] | None
) -> None:
    _forbid_tpu_query(monkeypatch)
    additional_config = {ONLINE_FP8_KEY: user_setting, "other": 1}
    config = _config(additional_config=additional_config)
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config is additional_config
    assert additional_config == {ONLINE_FP8_KEY: user_setting, "other": 1}


@pytest.mark.parametrize("quantization", [None, "modelopt_fp4", "compressed-tensors"])
def test_non_fp8_checkpoint_is_untouched(
    monkeypatch: pytest.MonkeyPatch, quantization: str | None
) -> None:
    _forbid_tpu_query(monkeypatch)
    config = _config(quantization)
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


@pytest.mark.parametrize("tpu_type", ["v6e-8", "v5p-8", "tpu99-4", None])
def test_chip_without_native_fp8_is_untouched(
    monkeypatch: pytest.MonkeyPatch, tpu_type: str | None
) -> None:
    _set_tpu_type(monkeypatch, tpu_type)
    config = _config()
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


@pytest.mark.parametrize(
    ("layer_types", "quant_cfg"),
    [
        (_LAYER_TYPES, _release_quant_cfg()),
        (_LAYER_TYPES * 2, _release_quant_cfg((3, 7))),
        (_LAYER_TYPES, _release_quant_cfg(key="ignored_layers")),
        (_LAYER_TYPES, _release_quant_cfg(qkv_names=("qkv_proj",))),
        (_LAYER_TYPES, _release_quant_cfg(text="model")),
    ],
    ids=[
        "release",
        "two_qsa_layers",
        "ignored_layers",
        "fused_qkv_name",
        "model_names",
    ],
)
def test_checkpoint_with_bf16_qsa_projections_gets_qsa_online_fp8(
    monkeypatch: pytest.MonkeyPatch,
    layer_types: list[str],
    quant_cfg: dict[str, Any],
) -> None:
    _set_tpu_type(monkeypatch, "tpu7x-8")
    config = _config(layer_types=layer_types, quant_cfg=quant_cfg)
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED}


def test_bf16_checkpoint_served_as_fp8_is_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `--quantization fp8` on a BF16 checkpoint quantizes every Linear on
    # load, so the QSA projections already have a checkpoint FP8 method.
    _forbid_tpu_query(monkeypatch)
    config = _config(bf16_checkpoint=True)
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


@pytest.mark.parametrize(
    "quant_cfg",
    [
        {"quant_method": "fp8", "modules_to_not_convert": ["lm_head"]},
        {"quant_method": "fp8"},
        _release_quant_cfg((3, 7), o_proj=False),
        _release_quant_cfg((3, 7), qkv_names=("q_proj", "k_proj")),
        {**_release_quant_cfg((3, 7)), "quant_method": "compressed-tensors"},
        _release_quant_cfg((3,)),
    ],
    ids=[
        "qsa_in_fp8",
        "no_exclusions",
        "o_proj_in_fp8",
        "partial_qkv",
        "not_fp8",
        "second_qsa_layer_in_fp8",
    ],
)
def test_checkpoint_with_fp8_qsa_projections_is_untouched(
    monkeypatch: pytest.MonkeyPatch, quant_cfg: dict[str, Any]
) -> None:
    _forbid_tpu_query(monkeypatch)
    config = _config(layer_types=_LAYER_TYPES * 2, quant_cfg=quant_cfg)
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


@pytest.mark.parametrize(
    "layer_types",
    [["linear_attention"] * 4, [], None],
    ids=["gdn_only", "empty", "none"],
)
def test_model_without_qsa_layers_is_untouched(
    monkeypatch: pytest.MonkeyPatch, layer_types: list[str] | None
) -> None:
    _forbid_tpu_query(monkeypatch)
    config = _config()
    config.model_config.hf_text_config.layer_types = layer_types
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


@pytest.mark.parametrize(
    "prefixes", ["self_attn", "layers.3", "model.layers.3.self_attn.o_proj", "qkv_proj"]
)
def test_quantize_on_load_selecting_qsa_projections_is_untouched(
    monkeypatch: pytest.MonkeyPatch, prefixes: str
) -> None:
    _forbid_tpu_query(monkeypatch)
    monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", prefixes)
    config = _config()
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


def test_quantize_on_load_elsewhere_still_gets_qsa_online_fp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "shared_expert,layers.0.mlp")
    config = _config()
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED}


@pytest.mark.parametrize(
    "mtp_qsa",
    [("q_proj", "k_proj", "v_proj", "o_proj"), ("qkv_proj", "o_proj")],
    ids=["sharded_qkv", "fused_qkv"],
)
def test_mtp_with_bf16_draft_qsa_gets_qsa_online_fp8(
    monkeypatch: pytest.MonkeyPatch, mtp_qsa: tuple[str, ...]
) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    config = _config(
        quant_cfg=_release_quant_cfg(mtp_qsa=mtp_qsa),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED}


@pytest.mark.parametrize(
    "mtp_qsa",
    [(), ("q_proj", "o_proj"), ("q_proj", "k_proj", "v_proj"), ("o_proj",)],
    ids=["mtp_fp8", "mtp_partial_qkv", "mtp_o_proj_fp8", "mtp_qkv_fp8"],
)
def test_mtp_with_fp8_draft_qsa_excludes_mtp(
    monkeypatch: pytest.MonkeyPatch, mtp_qsa: tuple[str, ...]
) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    config = _config(
        quant_cfg=_release_quant_cfg(mtp_qsa=mtp_qsa),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED_EXCLUDE_MTP}


@pytest.mark.parametrize(
    "speculative_config",
    [None, SimpleNamespace(method="ngram")],
    ids=["no_speculative_config", "non_mtp_method"],
)
def test_fp8_draft_qsa_without_mtp_is_not_excluded(
    monkeypatch: pytest.MonkeyPatch, speculative_config: object
) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    config = _config(
        quant_cfg=_release_quant_cfg(mtp_qsa=()),
        speculative_config=speculative_config,
    )
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED}


def test_mtp_with_fp8_draft_qsa_on_non_native_fp8_chip_is_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_tpu_type(monkeypatch, "v6e-8")
    config = _config(
        quant_cfg=_release_quant_cfg(mtp_qsa=()),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


@pytest.mark.parametrize(
    "prefixes",
    [
        "mtp",
        "mtp.layers.0",
        "layers.0",
        "mtp.layers.0.self_attn.o_proj",
        "mtp.layers.0.self_attn.qkv_proj",
    ],
)
def test_mtp_with_quantize_on_load_on_draft_qsa_excludes_mtp(
    monkeypatch: pytest.MonkeyPatch, prefixes: str
) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", prefixes)
    config = _config(speculative_config=SimpleNamespace(method="mtp"))
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED_EXCLUDE_MTP}


@pytest.mark.parametrize("prefixes", ["mtp.layers.0.mlp", "mtp.fc_hidden"])
def test_mtp_with_quantize_on_load_off_draft_qsa_is_not_excluded(
    monkeypatch: pytest.MonkeyPatch, prefixes: str
) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", prefixes)
    config = _config(speculative_config=SimpleNamespace(method="mtp"))
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED}


def test_mtp_without_target_qsa_layers_is_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_tpu_query(monkeypatch)
    config = _config(
        layer_types=["linear_attention"] * 4,
        speculative_config=SimpleNamespace(method="mtp"),
    )
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {}


def test_release_exclusions_match_the_fp8_config_skip_rule() -> None:
    # The same check, run through `VllmFp8Config` on the model's module names.
    quant_cfg = _release_quant_cfg()
    assert checkpoint_keeps_qsa_projections_bf16(
        quant_cfg, ["model.layers.3.self_attn"]
    )
    fp8_config = VllmFp8Config.from_config(quant_cfg)
    # Applies the model's checkpoint-name mapper, as model loading does.
    configure_quant_config(fp8_config, Qwen4ExpForCausalLM)
    for proj in ("qkv_proj", "o_proj"):
        assert is_layer_skipped(
            f"model.layers.3.self_attn.{proj}",
            fp8_config.ignored_layers or [],
            fp8_config.packed_modules_mapping,
        ), proj


def test_release_config_through_vllm_model_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The release keeps `quantization_config` at the top level of a
    # multimodal config; vLLM's ModelConfig must surface it through
    # `model_arch_config` for the default to fire on the real model.
    hf_config = Qwen4ExpConfig(
        text_config={
            "vocab_size": 512,
            "hidden_size": 64,
            "hc_count": 4,
            "hc_lowrank": 8,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        },
        architectures=["Qwen4ExpForConditionalGeneration"],
    )
    hf_config.save_pretrained(tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text())
    raw["quantization_config"] = _release_quant_cfg()
    (tmp_path / "config.json").write_text(json.dumps(raw))
    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=2048,
    )
    assert model_config.quantization == "fp8"
    assert model_config.model_arch_config.quantization_config == _release_quant_cfg()
    _set_tpu_type(monkeypatch, "tpu7x-8")
    config = SimpleNamespace(
        model_config=model_config, additional_config={}, speculative_config=None
    )
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config == {ONLINE_FP8_KEY: EXPECTED}


def test_hashable_additional_config_is_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_tpu_query(monkeypatch)
    additional_config = SimpleNamespace(compute_hash=lambda: "hash")
    config = _config(additional_config=additional_config)
    default_qsa_online_fp8(cast("VllmConfig", config))
    assert config.additional_config is additional_config


@pytest.mark.parametrize(("quantization", "injected"), [("fp8", True), (None, False)])
def test_verify_and_update_config_injects_for_fp8_only(
    monkeypatch: pytest.MonkeyPatch, quantization: str | None, injected: bool
) -> None:
    _set_tpu_type(monkeypatch, "tpu8i-4")
    text_config = Qwen4ExpTextConfig(
        vocab_size=32,
        hidden_size=16,
        hc_count=4,
        hc_lowrank=8,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=3,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Qwen4ExpForCausalLM",
            hf_config=text_config,
            hf_text_config=text_config,
            multimodal_config=None,
            max_model_len=2048,
            is_hybrid=True,
            quantization=quantization,
            # transformers labels the checkpoint's full_attention layers
            # indexed_attention, so layer 1 is the QSA layer.
            model_arch_config=SimpleNamespace(
                quantization_config=_release_quant_cfg((1,)) if quantization else None
            ),
        ),
        additional_config={},
        cache_config=SimpleNamespace(
            mamba_ssm_cache_dtype="auto", kv_cache_layout=None
        ),
        parallel_config=SimpleNamespace(
            enable_dbo=False,
            ubatch_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
    )
    TPUQwen4ExpConfig.verify_and_update_config(cast("VllmConfig", config))
    assert config.additional_config == ({ONLINE_FP8_KEY: EXPECTED} if injected else {})


# ---------------------------------------------------------------------------
# Selection on the real QSA layer
# ---------------------------------------------------------------------------
_QSA = "model.layers.3.self_attn"
_GDN = "model.layers.0.linear_attn"
_GDN_FUSED = ("in_proj_qkvz", "in_proj_ba", "out_proj")


def _fp8_checkpoint_config(
    quant_cfg: dict[str, Any] | None = None,
    online_fp8: dict[str, object] | None = None,
) -> VllmFp8Config:
    """An FP8 checkpoint config wired with online FP8 for `Qwen4ExpForCausalLM`."""
    if quant_cfg is None:
        not_converted = [
            *(f"{_QSA}.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")),
            f"{_QSA}.indexer.index_qk_proj",
            *(
                f"{_GDN}.{name}"
                for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
            ),
            f"{_GDN}.out_proj",
        ]
        quant_cfg = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": not_converted,
        }
    quant_config = VllmFp8Config.from_config(quant_cfg)
    attach_online_fp8(
        quant_config,
        cast(
            "VllmConfig",
            SimpleNamespace(
                additional_config={
                    ONLINE_FP8_KEY: (
                        qsa_online_fp8_config() if online_fp8 is None else online_fp8
                    )
                }
            ),
        ),
    )
    configure_quant_config(quant_config, Qwen4ExpForCausalLM)
    return quant_config


def _sparse_qsa_attention(
    monkeypatch: pytest.MonkeyPatch, quant_config: VllmFp8Config
) -> Qwen4ExpAttention:
    for mod in (parallel_state, vllm_linear, vllm_parameter, attn_mod):
        if hasattr(mod, "get_tensor_model_parallel_rank"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        if hasattr(mod, "get_tensor_model_parallel_world_size"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)
    cfg = Qwen4ExpTextConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7},
        max_position_embeddings=512,
    )
    cache_cfg = CacheConfig(cache_dtype="auto", block_size=16)
    monkeypatch.setattr(
        cache_cfg, "get_resolved_kv_cache_layout", lambda: KVCacheLayout.LBNHC
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=64, hf_text_config=cfg, hf_config=cfg
        ),
    )
    monkeypatch.setattr(vllm_rope, "_ROPE_DICT", {})
    previous_dtype = torch.get_default_dtype()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        torch.set_default_dtype(torch.bfloat16)
        try:
            return Qwen4ExpAttention(
                cfg,
                model_config=model_cfg,
                cache_config=cache_cfg,
                quant_config=quant_config,
                prefix=_QSA,
            )
        finally:
            torch.set_default_dtype(previous_dtype)


@pytest.mark.usefixtures("tensor_parallel_group")
def test_only_qsa_qkv_and_o_proj_convert(monkeypatch: pytest.MonkeyPatch) -> None:
    quant_config = _fp8_checkpoint_config()
    policy = quant_config.online_fp8_policy
    assert policy is not None
    # The checkpoint-name mapper leaves the patterns as they are.
    assert policy.targets == EXPECTED["targets"]
    model = nn.Module()
    model.attn = _sparse_qsa_attention(monkeypatch, quant_config)
    model.gdn = nn.ModuleList(
        ReplicatedLinear(
            256,
            256,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=f"{_GDN}.{name}",
            disable_tp=True,
        )
        for name in _GDN_FUSED
    )
    linears = {
        layer.prefix: layer
        for layer in model.modules()
        if isinstance(layer, vllm_linear.LinearBase)
    }
    converted = {
        prefix
        for prefix, layer in linears.items()
        if isinstance(layer.quant_method, VllmFp8LinearMethodTPU)
        and layer.quant_method.online_fp8
    }
    assert converted == {f"{_QSA}.qkv_proj", f"{_QSA}.o_proj"}
    assert set(linears) - converted == {
        f"{_QSA}.indexer.index_qk_proj",
        *(f"{_GDN}.{name}" for name in _GDN_FUSED),
    }
    for prefix in set(linears) - converted:
        assert isinstance(linears[prefix].quant_method, UnquantizedLinearMethod)

    generator = torch.Generator().manual_seed(0)
    for layer in linears.values():
        weight = cast("torch.Tensor", layer.weight)
        weight.data.copy_(torch.randn(weight.shape, generator=generator) * 0.05)
        layer.quant_method.process_weights_after_loading(layer)

    validate_online_fp8(model, quant_config)
    for prefix, layer in linears.items():
        dtype = cast("torch.Tensor", layer.weight).dtype
        assert dtype == (
            torch.float8_e4m3fn if prefix in converted else torch.bfloat16
        ), prefix


@pytest.mark.usefixtures("tensor_parallel_group")
@pytest.mark.parametrize(
    (
        "mtp_qsa",
        "quantize_on_load_prefixes",
        "collision_match",
        "expected_online_fp8",
        "expected_draft_methods",
    ),
    [
        pytest.param(
            ("q_proj", "k_proj", "v_proj", "o_proj"),
            None,
            None,
            EXPECTED,
            {"qkv_proj": "online_fp8", "o_proj": "online_fp8"},
            id="bf16_draft",
        ),
        pytest.param(
            (),
            None,
            "mtp.layers.0.self_attn.qkv_proj already has checkpoint method",
            EXPECTED_EXCLUDE_MTP,
            {"qkv_proj": "fp8", "o_proj": "fp8"},
            id="fp8_draft",
        ),
        pytest.param(
            ("q_proj", "k_proj", "v_proj", "o_proj"),
            "mtp.layers.0.self_attn.o_proj",
            "QUANTIZE_ON_LOAD_PREFIXES",
            EXPECTED_EXCLUDE_MTP,
            {"qkv_proj": "bf16", "o_proj": "fp8"},
            id="quantize_on_load_draft",
        ),
    ],
)
def test_mtp_exclude_avoids_draft_qsa_online_fp8_collision(
    monkeypatch: pytest.MonkeyPatch,
    mtp_qsa: tuple[str, ...],
    quantize_on_load_prefixes: str | None,
    collision_match: str | None,
    expected_online_fp8: dict[str, object],
    expected_draft_methods: dict[str, str],
) -> None:
    """`exclude=["mtp.*"]` lets target QSA convert when draft QSA is FP8 or
    selected by `QUANTIZE_ON_LOAD_PREFIXES`.

    Builds the QSA linears in model-loading order. `TPUModelRunner.load_model`
    builds one quant config and loads the target with it. Then
    `Eagle3Proposer._load_draft_model` shallow-copies the `VllmConfig`, so the
    draft's `initialize_model` configures that same object for `Qwen4ExpMTP`.
    """
    _set_tpu_type(monkeypatch, "tpu8i-4")
    if quantize_on_load_prefixes is not None:
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", quantize_on_load_prefixes)
    draft_qsa = "mtp.layers.0.self_attn"
    projs = ("qkv_proj", "o_proj")

    def make_linear(quant_config: VllmFp8Config, prefix: str) -> ReplicatedLinear:
        return ReplicatedLinear(
            128,
            128,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=prefix,
            disable_tp=True,
        )

    def load_qsa_methods(
        quant_cfg: dict[str, Any], online_fp8: dict[str, object]
    ) -> dict[str, str]:
        quant_config = _fp8_checkpoint_config(quant_cfg, online_fp8)
        linears = [make_linear(quant_config, f"{_QSA}.{proj}") for proj in projs]
        configure_quant_config(quant_config, Qwen4ExpMTP)
        linears += [make_linear(quant_config, f"{draft_qsa}.{proj}") for proj in projs]
        methods = {}
        for linear in linears:
            method = linear.quant_method
            if isinstance(method, VllmFp8LinearMethodTPU):
                methods[linear.prefix] = "online_fp8" if method.online_fp8 else "fp8"
            else:
                assert isinstance(method, UnquantizedLinearMethod), linear.prefix
                methods[linear.prefix] = "bf16"
        return methods

    quant_cfg = _release_quant_cfg(mtp_qsa=mtp_qsa)
    if collision_match is not None:
        with pytest.raises(ValueError, match=collision_match):
            load_qsa_methods(quant_cfg, qsa_online_fp8_config())

    config = _config(
        quant_cfg=quant_cfg, speculative_config=SimpleNamespace(method="mtp")
    )
    default_qsa_online_fp8(cast("VllmConfig", config))
    online_fp8 = config.additional_config[ONLINE_FP8_KEY]
    assert online_fp8 == expected_online_fp8
    assert load_qsa_methods(quant_cfg, online_fp8) == {
        **{f"{_QSA}.{proj}": "online_fp8" for proj in projs},
        **{
            f"{draft_qsa}.{proj}": method
            for proj, method in expected_draft_methods.items()
        },
    }
