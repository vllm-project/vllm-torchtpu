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
"""Tests for the TPU Qwen4Exp (Qwen3.8 Flash Next) text model."""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm.config import (
    CacheConfig,
    CompilationMode,
    DeviceConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor import parameter as vllm_parameter
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers import vocab_parallel_embedding as vpe
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.model_executor.models.interfaces import supports_kv_cache_grouping
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
    is_kv_cache_spec_uniform,
)
from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    HiddenStateCacheSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.gdn_pool_layout import QWEN_GDN_ARCHITECTURES
from vllm_torchtpu.kv_cache_materializer import layer_to_pool_index
from vllm_torchtpu.layers import register_layers
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.models.qwen4_exp import config as qwen4_config
from vllm_torchtpu.models.qwen4_exp import model as qwen4_model
from vllm_torchtpu.models.qwen4_exp import mtp as qwen4_mtp
from vllm_torchtpu.models.qwen4_exp.config import TPUQwen4ExpConfig
from vllm_torchtpu.models.qwen4_exp.distributed import (
    sequence_parallel as qwen4_sp,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.metadata import (
    read_num_valid_tokens,
)
from vllm_torchtpu.models.qwen4_exp.layers.ple import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLELayer,
    Qwen4ExpPLETable,
)
from vllm_torchtpu.models.qwen4_exp.model import Qwen4ExpForCausalLM
from vllm_torchtpu.models.qwen4_exp.ops import token_padding as qwen4_padding
from vllm_torchtpu.models.qwen4_exp.ops.ple import (
    head_vocab_sizes,
    layer_multipliers,
    ngram_ids,
    ple_checkpoint_plan,
    ple_spec_read_blocks,
    token_requests,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

HIDDEN = 16
HC = 4
VOCAB = 32
# The checkpoint's spelling; transformers relabels full_attention as a QSA
# layer type on load. PLE may only sit on linear_attention layers.
LAYER_TYPES = ["linear_attention", "full_attention"]


pytestmark = pytest.mark.usefixtures("cpu_model_tests")


def _text_config(**overrides: object) -> Qwen4ExpTextConfig:
    kwargs = dict(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        hc_count=HC,
        hc_lowrank=8,
        num_hidden_layers=len(LAYER_TYPES),
        layer_types=LAYER_TYPES,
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
    kwargs.update(overrides)
    return Qwen4ExpTextConfig(**kwargs)


# ---------------------------------------------------------------------------
# Registration and config checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "arch",
    [
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    ],
)
def test_qwen4_exp_is_registered(arch: str) -> None:
    previous_model = ModelRegistry.models.get(arch)
    previous_config = MODELS_CONFIG_MAP.get(arch)
    try:
        register_layers()
        model_cls = ModelRegistry.models[arch].load_model_cls()
        assert model_cls is Qwen4ExpForCausalLM
        assert supports_kv_cache_grouping(model_cls)
        model_info, _ = ModelRegistry.inspect_model_cls(
            [arch],
            cast(
                "ModelConfig",
                SimpleNamespace(hf_config=SimpleNamespace(), model_impl="auto"),
            ),
        )
        assert model_info.supports_kv_cache_grouping
        assert MODELS_CONFIG_MAP[arch] is TPUQwen4ExpConfig
        assert arch in QWEN_GDN_ARCHITECTURES
    finally:
        if previous_model is None:
            ModelRegistry.models.pop(arch, None)
        else:
            ModelRegistry.models[arch] = previous_model
        if previous_config is None:
            MODELS_CONFIG_MAP.pop(arch, None)
        else:
            MODELS_CONFIG_MAP[arch] = previous_config


_CHECKPOINT = "qwen/qwen4-exp"


def _vllm_config_for_checks(
    text_config: Qwen4ExpTextConfig,
    *,
    architecture: str = "Qwen4ExpForCausalLM",
    model: str = _CHECKPOINT,
    model_weights: str = "",
    quantization: str | None = None,
    max_model_len: int = 2048,
    speculative_config: object | None = None,
    kv_transfer_config: object | None = None,
    tensor_parallel_size: int = 1,
    enable_expert_parallel: bool = False,
    pipeline_parallel_size: int = 1,
    data_parallel_size: int = 1,
    enable_hc_sp: bool = False,
    use_sequence_parallel_moe: bool = False,
    prefill_context_parallel_size: int = 1,
    decode_context_parallel_size: int = 1,
    kv_connector: str | None = None,
    kv_offloading_size: float | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture=architecture,
            model=model,
            model_weights=model_weights,
            quantization=quantization,
            hf_config=text_config,
            hf_text_config=text_config,
            multimodal_config=None,
            max_model_len=max_model_len,
            is_hybrid=True,
        ),
        cache_config=SimpleNamespace(
            mamba_ssm_cache_dtype="auto", kv_offloading_size=kv_offloading_size
        ),
        parallel_config=SimpleNamespace(
            enable_dbo=False,
            enable_eplb=False,
            ubatch_size=1,
            tensor_parallel_size=tensor_parallel_size,
            enable_expert_parallel=enable_expert_parallel,
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
            enable_hc_sp=enable_hc_sp,
            use_sequence_parallel_moe=use_sequence_parallel_moe,
            prefill_context_parallel_size=prefill_context_parallel_size,
            decode_context_parallel_size=decode_context_parallel_size,
        ),
        speculative_config=speculative_config,
        additional_config={},
        kv_transfer_config=(
            kv_transfer_config
            if kv_transfer_config is not None or kv_connector is None
            else SimpleNamespace(kv_connector=kv_connector)
        ),
    )


def test_config_accepts_supported_text_model_and_strips_mrope() -> None:
    text_config = _text_config(
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        }
    )
    TPUQwen4ExpConfig.verify_and_update_config(_vllm_config_for_checks(text_config))
    assert "mrope_section" not in text_config.rope_parameters
    assert "mrope_interleaved" not in text_config.rope_parameters


_QSA = dict(
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=8,
    indexer_budget=2048,
    indexer_compress_ratio=4,
)


@pytest.mark.parametrize("max_model_len", [2048, 262144])
def test_config_accepts_qsa_at_any_length(max_model_len: int) -> None:
    vllm_config = _vllm_config_for_checks(
        _text_config(**_QSA), max_model_len=max_model_len
    )
    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def test_config_rejects_unknown_layer_type() -> None:
    text_config = _text_config()
    text_config.layer_types = ["linear_attention", "sliding_attention"]
    with pytest.raises(NotImplementedError, match="sliding_attention"):
        TPUQwen4ExpConfig.verify_and_update_config(_vllm_config_for_checks(text_config))


@pytest.mark.parametrize(
    ("text_overrides", "config_overrides", "match"),
    [
        (
            {},
            {"speculative_config": SimpleNamespace(method="ngram")},
            "only with method='mtp'",
        ),
        ({}, {"pipeline_parallel_size": 2}, "pipeline_parallel_size=1"),
        ({}, {"data_parallel_size": 2}, "data parallelism"),
        ({}, {"use_sequence_parallel_moe": True}, "sequence-parallel MoE"),
        ({}, {"prefill_context_parallel_size": 2}, "context parallelism"),
        ({}, {"decode_context_parallel_size": 2}, "context parallelism"),
    ],
    ids=["ngram", "pp", "dp", "sp_moe", "pcp", "dcp"],
)
def test_config_rejects_unsupported_features(
    text_overrides: dict[str, object],
    config_overrides: dict[str, object],
    match: str,
) -> None:
    vllm_config = _vllm_config_for_checks(
        _text_config(**text_overrides), **config_overrides
    )
    with pytest.raises(NotImplementedError, match=match):
        TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def _real_model_config(text_config: Qwen4ExpTextConfig) -> ModelConfig:
    model_config = object.__new__(ModelConfig)
    model_config.hf_config = text_config
    model_config.hf_text_config = text_config
    model_config.multimodal_config = None
    model_config.max_model_len = 2048
    model_config._architecture = "Qwen4ExpForCausalLM"
    model_config._model_info = SimpleNamespace(is_hybrid=True)
    model_config.model_arch_config = SimpleNamespace(
        total_num_attention_heads=text_config.num_attention_heads
    )
    return model_config


def test_config_disables_hc_sp_at_tp1() -> None:
    text_config = _text_config(
        num_attention_heads=4, architectures=["Qwen4ExpForCausalLM"]
    )
    model_config = _real_model_config(text_config)
    vllm_config = _vllm_config_for_checks(
        text_config, tensor_parallel_size=1, enable_hc_sp=True
    )
    vllm_config.model_config = model_config
    vllm_config.parallel_config.enable_expert_parallel = False
    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)
    model_config.verify_with_parallel_config(vllm_config.parallel_config)
    assert vllm_config.parallel_config.enable_hc_sp is False


def test_config_allows_hc_sp_through_upstream_model_config_verify() -> None:
    text_config = _text_config(
        num_attention_heads=4, architectures=["Qwen4ExpForCausalLM"]
    )
    model_config = _real_model_config(text_config)
    parallel_config = SimpleNamespace(
        enable_dbo=False,
        enable_eplb=False,
        ubatch_size=1,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_hc_sp=True,
        enable_expert_parallel=False,
        use_sequence_parallel_moe=False,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
        parallel_config=parallel_config,
        speculative_config=None,
        additional_config={},
    )
    # Without the hook, upstream rejects --enable-hc-sp on non-CUDA platforms.
    with pytest.raises(ValueError, match="CUDA or ROCm"):
        ModelConfig.verify_with_parallel_config(model_config, parallel_config)

    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)
    model_config.verify_with_parallel_config(parallel_config)
    assert parallel_config.enable_hc_sp is True

    # Other upstream parallel checks still run through the hook.
    bad_parallel = SimpleNamespace(**vars(parallel_config))
    bad_parallel.tensor_parallel_size = 3
    with pytest.raises(ValueError, match="divisible by tensor parallel size"):
        model_config.verify_with_parallel_config(bad_parallel)


# The MTP fields of the released Qwen3.8-Flash-Next config.json.
_MTP_HEAD: dict[str, object] = dict(
    mtp_num_hidden_layers=1,
    mtp_use_dedicated_embeddings=False,
    mtp={
        "hybrid": True,
        "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": None,
        "num_hidden_layers": 1,
        "rope_theta": 10000000,
    },
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
)


def _mtp_spec_config(
    *,
    draft_architecture: str = "Qwen4ExpMTP",
    draft_tp: int | None = 1,
    draft_quantization: str | None = None,
    index_share: bool = False,
    draft_model: str = _CHECKPOINT,
    draft_model_weights: str = "",
) -> SimpleNamespace:
    """Fields of SpeculativeConfig read by the Qwen4Exp MTP checks and model."""
    return SimpleNamespace(
        method="mtp",
        num_speculative_tokens=3,
        draft_tensor_parallel_size=draft_tp,
        draft_model_config=SimpleNamespace(
            architecture=draft_architecture,
            model=draft_model,
            model_weights=draft_model_weights,
            quantization=draft_quantization,
            hf_config=_text_config(index_share_for_mtp_iteration=index_share),
        ),
    )


@pytest.mark.parametrize(
    ("text_overrides", "spec_overrides"),
    [
        (_MTP_HEAD, {}),
        ({"mtp_num_hidden_layers": 1}, {}),
        # vLLM's own name for the layer count.
        ({"mtp_num_hidden_layers": None, "num_nextn_predict_layers": 1}, {}),
        # An unset draft TP means the target's.
        (_MTP_HEAD, {"draft_tp": None}),
    ],
    ids=["released_fields", "layer_count_only", "nextn_layer_count", "unset_draft_tp"],
)
def test_config_accepts_the_checkpoint_mtp_head(
    text_overrides: dict[str, object], spec_overrides: dict[str, object]
) -> None:
    vllm_config = _vllm_config_for_checks(
        _text_config(**text_overrides),
        speculative_config=_mtp_spec_config(**spec_overrides),
    )
    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def test_config_accepts_the_mtp_head_of_a_streamed_checkpoint() -> None:
    """Streamed checkpoints match on model_weights when local model paths differ."""
    vllm_config = _vllm_config_for_checks(
        _text_config(**_MTP_HEAD),
        model="/cache/target",
        model_weights="gs://bucket/qwen4-exp",
        speculative_config=_mtp_spec_config(
            draft_model="/cache/draft", draft_model_weights="gs://bucket/qwen4-exp"
        ),
    )
    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


@pytest.mark.parametrize(
    ("text_overrides", "spec_overrides", "config_overrides", "match"),
    [
        ({"mtp_num_hidden_layers": 2}, {}, {}, "one MTP layer"),
        ({"mtp_num_hidden_layers": None}, {}, {}, "one MTP layer"),
        (
            {"mtp_use_dedicated_embeddings": True},
            {},
            {},
            "mtp_use_dedicated_embeddings",
        ),
        ({"mtp": {"layer_types": ["linear_attention"]}}, {}, {}, "one QSA MTP layer"),
        ({"mtp": {"layer_types": []}}, {}, {}, "one QSA MTP layer"),
        (
            {"mtp": {"layer_types": ["full_attention"] * 2}},
            {},
            {},
            "one QSA MTP layer",
        ),
        (
            {"mtp": {"mtp_use_hidden_state_from_layer": 1}},
            {},
            {},
            "last layer's state",
        ),
        ({"mtp": {"rope_theta": 10000}}, {}, {}, "rope_theta"),
        (
            {},
            {"draft_tp": 1},
            {"tensor_parallel_size": 2},
            "draft_tensor_parallel_size",
        ),
        # Checked before the fields only a Qwen4Exp draft config has.
        (
            {},
            {"draft_model": "qwen/another", "index_share": True},
            {},
            "target's checkpoint",
        ),
        ({}, {"draft_quantization": "fp8"}, {}, "quantization"),
        ({}, {"index_share": True}, {}, "index_share_for_mtp_iteration"),
        # Rejected with every data-parallel Qwen4Exp config, MTP or not.
        (
            {},
            {},
            {"data_parallel_size": 2, "enable_expert_parallel": True},
            "data parallelism",
        ),
        (
            {},
            {"draft_tp": 2},
            {"tensor_parallel_size": 2, "enable_hc_sp": True},
            "enable-hc-sp",
        ),
        ({}, {}, {"kv_transfer_config": object()}, "KV transfer"),
        (
            {},
            {"draft_architecture": "Qwen4MoeForCausalLM"},
            {"architecture": "Qwen4MoeForCausalLM"},
            "Qwen4ExpMTP",
        ),
        (
            {},
            {"draft_architecture": "Qwen4ExpForCausalLM"},
            {},
            "Qwen4ExpMTP",
        ),
    ],
    ids=[
        "two_layers",
        "no_layer_count",
        "dedicated_embeddings",
        "gdn_layer",
        "no_layer_type",
        "two_layer_types",
        "hidden_state_from_layer",
        "rope_theta",
        "draft_tp",
        "another_checkpoint",
        "draft_quantization",
        "index_share",
        "dp_ep_lockstep",
        "hc_sp",
        "kv_transfer",
        "qwen4_moe_draft_arch",
        "non_mtp_draft_arch",
    ],
)
def test_config_rejects_unsupported_mtp(
    text_overrides: dict[str, object],
    spec_overrides: dict[str, object],
    config_overrides: dict[str, object],
    match: str,
) -> None:
    vllm_config = _vllm_config_for_checks(
        _text_config(**{**_MTP_HEAD, **text_overrides}),
        speculative_config=_mtp_spec_config(**spec_overrides),
        **config_overrides,
    )
    with pytest.raises(NotImplementedError, match=match):
        TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def test_config_accepts_ple_on_a_gdn_layer() -> None:
    text_config = _text_config(ple_layer_ids=[1], eos_token_id=3)
    TPUQwen4ExpConfig.verify_and_update_config(_vllm_config_for_checks(text_config))


@pytest.mark.parametrize(
    ("text_overrides", "speculative_config"),
    [
        (
            {
                "ple_layer_ids": [1],
                "eos_token_id": 3,
                "layer_types": ["linear_attention"] * 2,
            },
            None,
        ),
        ({"ple_layer_ids": []}, None),
        (
            {**_MTP_HEAD, "ple_layer_ids": [], "layer_types": ["linear_attention"] * 2},
            _mtp_spec_config(),
        ),
    ],
    ids=["ple", "hybrid_without_ple", "mtp_hybrid_without_ple"],
)
def test_config_rejects_ple_or_hybrid_without_the_unified_pool(
    monkeypatch: pytest.MonkeyPatch,
    text_overrides: dict[str, object],
    speculative_config: object | None,
) -> None:
    monkeypatch.setattr(
        "vllm_torchtpu.envs.TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", False, raising=False
    )
    text_config = _text_config(**text_overrides)
    with pytest.raises(NotImplementedError, match="unified KV pool"):
        TPUQwen4ExpConfig.verify_and_update_config(
            _vllm_config_for_checks(text_config, speculative_config=speculative_config)
        )


@pytest.mark.parametrize(
    "layer_types",
    [["linear_attention"] * 2, ["full_attention"] * 2],
    ids=["linear_only", "attention_only"],
)
def test_config_accepts_non_hybrid_non_ple_without_the_unified_pool(
    monkeypatch: pytest.MonkeyPatch, layer_types: list[str]
) -> None:
    monkeypatch.setattr(
        "vllm_torchtpu.envs.TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", False, raising=False
    )
    text_config = _text_config(ple_layer_ids=[], layer_types=layer_types)
    TPUQwen4ExpConfig.verify_and_update_config(_vllm_config_for_checks(text_config))


@pytest.mark.parametrize(
    ("text_overrides", "max_model_len", "speculative_config"),
    [
        ({"ple_layer_ids": [1], "eos_token_id": 3}, 2048, None),
        (_QSA, 4096, None),
        # The target has no QSA layer; the MTP head is one.
        (
            {**_QSA, **_MTP_HEAD, "layer_types": ["linear_attention"] * 2},
            4096,
            _mtp_spec_config(),
        ),
    ],
    ids=["ple", "sparse_qsa", "sparse_qsa_mtp_head"],
)
def test_config_rejects_block_major_pool(
    monkeypatch: pytest.MonkeyPatch,
    text_overrides: dict[str, object],
    max_model_len: int,
    speculative_config: object | None,
) -> None:
    monkeypatch.setattr(
        "vllm_torchtpu.envs.VLLM_TPU_BLOCK_MAJOR_KV", True, raising=False
    )
    vllm_config = _vllm_config_for_checks(
        _text_config(**text_overrides),
        max_model_len=max_model_len,
        speculative_config=speculative_config,
    )
    with pytest.raises(NotImplementedError, match="block-major"):
        TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def test_config_reports_the_method_before_the_block_major_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an MTP head adds a QSA layer, so another method gets its own error."""
    monkeypatch.setattr(
        "vllm_torchtpu.envs.VLLM_TPU_BLOCK_MAJOR_KV", True, raising=False
    )
    speculative_config = _mtp_spec_config()
    speculative_config.method = "ngram"
    vllm_config = _vllm_config_for_checks(
        _text_config(**{**_QSA, **_MTP_HEAD, "layer_types": ["linear_attention"] * 2}),
        max_model_len=4096,
        speculative_config=speculative_config,
    )
    with pytest.raises(NotImplementedError, match="method='mtp'"):
        TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


# 2048 keys plus up to three tokens in the unfinished block still fit.
_DENSE_LEN = 2051
_SPARSE_LEN = 2052


def test_config_accepts_sparse_qsa_attention_only_without_the_unified_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-hybrid sparse QSA still runs without the unified KV pool."""
    monkeypatch.setattr(
        "vllm_torchtpu.envs.TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", False, raising=False
    )
    vllm_config = _vllm_config_for_checks(
        _text_config(**_QSA, layer_types=["full_attention", "full_attention"]),
        max_model_len=_SPARSE_LEN,
    )
    TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


@pytest.mark.parametrize(
    ("config_overrides", "max_model_len", "rejected"),
    [
        ({"kv_connector": "TPUConnector"}, _SPARSE_LEN, True),
        ({"kv_connector": "TPURaidenOffloadingConnector"}, _SPARSE_LEN, True),
        ({"kv_offloading_size": 1.0}, _SPARSE_LEN, True),
        (
            {
                "kv_transfer_config": SimpleNamespace(
                    kv_connector="TPUMultiConnector",
                    kv_connector_extra_config={
                        "connectors": [
                            {"kv_connector": "DecodeBenchConnector"},
                            {"kv_connector": "TPURaidenConnector"},
                        ]
                    },
                )
            },
            _SPARSE_LEN,
            True,
        ),
        # Empty connector name means no connector is active.
        (
            {
                "kv_transfer_config": SimpleNamespace(
                    kv_connector="", kv_connector_extra_config={}
                )
            },
            _SPARSE_LEN,
            False,
        ),
        # DecodeBench serves synthetic KV, so its outputs are not meaningful.
        ({"kv_connector": "DecodeBenchConnector"}, _SPARSE_LEN, False),
        (
            {
                "kv_transfer_config": SimpleNamespace(
                    kv_connector="TPUMultiConnector",
                    kv_connector_extra_config={
                        "connectors": [{"kv_connector": "DecodeBenchConnector"}]
                    },
                )
            },
            _SPARSE_LEN,
            False,
        ),
        ({"kv_connector": "TPUConnector"}, _DENSE_LEN, False),
        ({"kv_offloading_size": 1.0}, _DENSE_LEN, False),
    ],
    ids=[
        "sparse_transfer",
        "sparse_offload",
        "sparse_offloading_size",
        "sparse_multi_mixed",
        "sparse_empty_connector",
        "sparse_decode_bench",
        "sparse_multi_decode_bench_only",
        "dense_transfer",
        "dense_offloading_size",
    ],
)
def test_config_rejects_kv_connectors_with_sparse_qsa(
    config_overrides: dict[str, object],
    max_model_len: int,
    rejected: bool,
) -> None:
    """A connector moves KV blocks but would leave their index keys behind."""
    vllm_config = _vllm_config_for_checks(
        _text_config(**_QSA), max_model_len=max_model_len, **config_overrides
    )
    if not rejected:
        TPUQwen4ExpConfig.verify_and_update_config(vllm_config)
        return
    with pytest.raises(NotImplementedError, match="KV transfer and offload"):
        TPUQwen4ExpConfig.verify_and_update_config(vllm_config)


def test_config_warns_for_decode_bench_only_when_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DecodeBench warning logs when accepted, never before MTP rejects it."""
    seen: list[str] = []
    monkeypatch.setattr(qwen4_config.logger, "warning_once", seen.append)
    # MTP rejects kv_transfer_config before the sparse-QSA warning runs.
    mtp_cfg = _vllm_config_for_checks(
        _text_config(**{**_QSA, **_MTP_HEAD}),
        max_model_len=_SPARSE_LEN,
        speculative_config=_mtp_spec_config(),
        kv_connector="DecodeBenchConnector",
    )
    with pytest.raises(NotImplementedError, match="KV transfer"):
        TPUQwen4ExpConfig.verify_and_update_config(mtp_cfg)
    assert seen == []

    # Without MTP, DecodeBench is accepted with a synthetic-output warning.
    sparse_cfg = _vllm_config_for_checks(
        _text_config(**_QSA),
        max_model_len=_SPARSE_LEN,
        kv_connector="DecodeBenchConnector",
    )
    TPUQwen4ExpConfig.verify_and_update_config(sparse_cfg)
    assert len(seen) == 1
    assert "DecodeBenchConnector" in seen[0]
    assert "zeroed" in seen[0]


# ---------------------------------------------------------------------------
# Decoder wiring with stand-in sublayers
# ---------------------------------------------------------------------------
class _FakeSublayer(nn.Module):
    """A deterministic hidden_size -> hidden_size stand-in that records calls."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        self.args = args
        self.kwargs = kwargs
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.calls: list[dict[str, torch.Tensor]] = []
        self.indexer = None
        self.attn = SimpleNamespace(layer_name=f"{kwargs.get('prefix', '')}.attn")

    def num_valid_tokens(self) -> torch.Tensor | None:
        return read_num_valid_tokens(self.attn.layer_name)

    def forward(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
        self.calls.append(kwargs)
        hidden_states = (
            kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        )
        return torch.tanh(self.proj(hidden_states))


class _FakeEmbedding(nn.Embedding):
    def __init__(
        self, num_embeddings: int, embedding_dim: int, prefix: str = ""
    ) -> None:
        del prefix
        super().__init__(num_embeddings, embedding_dim)


class _FakeLMHead(nn.Module):
    def __init__(
        self, num_embeddings: int, embedding_dim: int, prefix: str = ""
    ) -> None:
        del prefix
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_embeddings, embedding_dim))


@pytest.fixture
def fake_sublayers(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "QwenGatedDeltaNetAttention",
        "Qwen4ExpAttention",
        "Qwen4ExpSparseMoeBlock",
    ):
        monkeypatch.setattr(qwen4_model, name, _FakeSublayer)
    monkeypatch.setattr(qwen4_model, "VocabParallelEmbedding", _FakeEmbedding)
    monkeypatch.setattr(qwen4_model, "ParallelLMHead", _FakeLMHead)
    monkeypatch.setattr(qwen4_model, "LogitsProcessor", lambda _vocab_size: None)


def _model_vllm_config(
    text_config: Qwen4ExpTextConfig,
    speculative_config: object | None = None,
    *,
    enable_hc_sp: bool = False,
    additional_config: dict[str, object] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text_config),
        cache_config=SimpleNamespace(block_size=16, kv_cache_layout=None),
        parallel_config=SimpleNamespace(enable_hc_sp=enable_hc_sp),
        quant_config=None,
        speculative_config=speculative_config,
        compilation_config=SimpleNamespace(
            mode=CompilationMode.NONE, static_forward_context={}
        ),
        additional_config={} if additional_config is None else additional_config,
    )


def _randomize_norms(model: nn.Module, *, match: str = "norm") -> None:
    for name, param in model.named_parameters():
        if match in name:
            with torch.no_grad():
                param.normal_(0.0, 0.1)


def _ref_mix(hc: nn.Module, hyper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference GatedResidual.mix with per-stream norm (hc_per_branch_norm)."""
    streams = hyper.unflatten(-1, (HC, HIDDEN))
    weight = hc.hc_norm.weight.view(HC, HIDDEN)
    eps = hc.hc_norm.variance_epsilon
    normed = streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + eps)
    normed = (normed * (1.0 + weight)).flatten(-2)
    gate = F.silu(normed @ hc.input_mix_weight_down.weight.T / HC)
    gate = torch.sigmoid(gate @ hc.input_mix_weight_up.weight.T)
    mixed = (gate * normed).unflatten(-1, (HC, HIDDEN)).mean(-2)
    return mixed, normed


def _ref_combine(
    hc: nn.Module, hyper: torch.Tensor, normed: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    inject = 2.0 * torch.sigmoid(normed @ hc.block_inject_weight.weight.T / HC)
    streams = hyper.unflatten(-1, (HC, HIDDEN))
    return (streams + out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


@pytest.mark.usefixtures("fake_sublayers")
def test_model_matches_hyper_connection_reference() -> None:
    torch.manual_seed(0)
    model = qwen4_model.Qwen4ExpModel(
        vllm_config=_model_vllm_config(_text_config()), prefix="model"
    )
    _randomize_norms(model, match="hc_norm.weight")
    input_ids = torch.tensor([1, 5, 7, 30, 2])
    positions = torch.arange(input_ids.numel())

    with torch.no_grad():
        output = model(input_ids, positions)

        hyper = model.embed_tokens(input_ids).repeat(1, HC)
        for layer in model.layers:
            sublayer = (
                layer.linear_attn
                if layer.layer_type == "linear_attention"
                else layer.self_attn
            )
            for hc, block in (
                (layer.attn_hyper_connection, sublayer),
                (layer.mlp_hyper_connection, layer.mlp),
            ):
                mixed, normed = _ref_mix(hc, hyper)
                block_out = torch.tanh(block.proj(mixed))
                hyper = _ref_combine(hc, hyper, normed, block_out)
        expected, _ = _ref_mix(model.hyper_connection_mixer, hyper)

    assert output.shape == (input_ids.numel(), HIDDEN)
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("fake_sublayers")
@pytest.mark.parametrize(
    ("additional_config", "expect_batched_rpa"),
    [
        ({"tpu_attn_batched_rpa": True}, True),
        ({}, False),
    ],
)
def test_model_forwards_additional_config_attn_flags(
    additional_config: dict[str, object],
    expect_batched_rpa: bool,
) -> None:
    model = qwen4_model.Qwen4ExpModel(
        vllm_config=_model_vllm_config(
            _text_config(), additional_config=additional_config
        ),
        prefix="model",
    )
    attn_layers = [
        layer for layer in model.layers if layer.layer_type == "indexed_attention"
    ]
    assert attn_layers
    for layer in attn_layers:
        assert layer.self_attn.kwargs["attn_batched_rpa"] is expect_batched_rpa


@pytest.mark.usefixtures("fake_sublayers")
def test_layer_types_select_gdn_or_qsa_attention() -> None:
    text_config = _text_config()
    model = qwen4_model.Qwen4ExpModel(
        vllm_config=_model_vllm_config(text_config), prefix="model"
    )
    gdn_layer, attn_layer = model.layers
    assert not hasattr(gdn_layer, "self_attn")
    assert not hasattr(attn_layer, "linear_attn")
    # Upstream Qwen4Exp, like Qwen3.5, uses the non-interleaved GDN layout.
    assert gdn_layer.linear_attn.kwargs["gqa_interleaved_layout"] is False
    assert gdn_layer.linear_attn.args[0] is text_config
    assert attn_layer.self_attn.kwargs["prefix"] == "model.layers.1.self_attn"
    # The final mixer only mixes; the checkpoint has no injection for it.
    assert not hasattr(model.hyper_connection_mixer, "block_inject_weight")

    positions = torch.arange(3)
    with torch.no_grad():
        model(torch.tensor([1, 2, 3]), positions)
    assert attn_layer.self_attn.calls[0]["positions"] is positions
    assert "positions" not in gdn_layer.linear_attn.calls[0]


@pytest.mark.usefixtures("fake_sublayers")
@pytest.mark.parametrize(
    ("metadata_key", "want"),
    [
        # The runner pads request slots with the last real entry, so 5 rows
        # with query_start_loc [0, 2, 3, 3] hold 3 real tokens.
        pytest.param("model.layers.1.self_attn.attn", [3], id="metadata"),
        pytest.param("other.attn", None, id="no_entry"),
        pytest.param(None, None, id="no_context"),
    ],
)
def test_model_passes_num_valid_tokens_to_mlp(
    metadata_key: str | None, want: list[int] | None
) -> None:
    model = qwen4_model.Qwen4ExpModel(
        vllm_config=_model_vllm_config(_text_config()), prefix="model"
    )
    input_ids = torch.tensor([1, 2, 3, 0, 0])
    positions = torch.arange(input_ids.numel())
    forward_context = None
    if metadata_key is not None:
        metadata = SimpleNamespace(
            query_start_loc=torch.tensor([0, 2, 3, 3], dtype=torch.int32)
        )
        forward_context = create_forward_context(
            {metadata_key: metadata},
            SimpleNamespace(  # pyright: ignore[reportArgumentType]
                compilation_config=SimpleNamespace(
                    fast_moe_cold_start=False, static_forward_context={}
                )
            ),
        )
    with torch.no_grad(), override_forward_context(forward_context):
        model(input_ids, positions)

    for layer in model.layers:
        (call,) = layer.mlp.calls
        got = call["num_valid_tokens"]
        assert (got if got is None else got.tolist()) == want


@pytest.mark.usefixtures("fake_sublayers")
def test_unknown_layer_type_is_rejected() -> None:
    text_config = _text_config()
    text_config.layer_types = ["linear_attention", "sliding_attention"]
    with pytest.raises(ValueError, match="sliding_attention"):
        qwen4_model.Qwen4ExpModel(
            vllm_config=_model_vllm_config(text_config), prefix="model"
        )


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------
@pytest.mark.usefixtures("fake_sublayers")
def test_load_weights_maps_hyper_connection_names_and_skips_mtp_and_indexer() -> None:
    model = Qwen4ExpForCausalLM(vllm_config=_model_vllm_config(_text_config()))
    prefix = "model.language_model"
    skipped = (
        # MTP weights belong to the draft model.
        "mtp.fc_hidden.weight",
        # Dense attention does not use the QSA indexer.
        f"{prefix}.layers.1.self_attn.indexer.index_qk_proj.weight",
    )
    weights = {
        f"{prefix}.layers.0.attn_hyper_connection.hc_norm.weight": torch.randn(
            HC * HIDDEN
        ),
        f"{prefix}.layers.1.mlp_hyper_connection.input_mix_weight_down.weight": (
            torch.randn(8, HC * HIDDEN)
        ),
        f"{prefix}.layers.1.mlp_hyper_connection.block_inject_weight.weight": (
            torch.randn(HC, HC * HIDDEN)
        ),
        f"{prefix}.hyper_connection_mixer.input_mix_weight_up.weight": torch.randn(
            HC * HIDDEN, 8
        ),
        f"{prefix}.embed_tokens.weight": torch.randn(VOCAB, HIDDEN),
        "lm_head.weight": torch.randn(VOCAB, HIDDEN),
        **{name: torch.randn(HIDDEN, HIDDEN) for name in skipped},
    }

    loaded = model.load_weights(iter(weights.items()))

    params = dict(model.named_parameters())
    for name, tensor in weights.items():
        if name in skipped:
            continue
        vllm_name = name.replace(f"{prefix}.", "model.")
        assert vllm_name in loaded
        param = params[vllm_name]
        torch.testing.assert_close(param, tensor.to(param.dtype))
    assert not any("mtp." in name or ".indexer." in name for name in loaded)


_LM = "model.language_model"


@pytest.mark.parametrize(
    ("checkpoint_name", "expected"),
    [
        (f"{_LM}.embed_tokens.weight", ("model.embed_tokens.weight", None)),
        ("lm_head.weight", ("lm_head.weight", None)),
        (
            f"{_LM}.hyper_connection_mixer.hc_norm.weight",
            ("model.hyper_connection_mixer.hc_norm.weight", None),
        ),
        (
            f"{_LM}.layers.0.linear_attn.in_proj_qkv.weight",
            ("model.layers.0.linear_attn.in_proj_qkvz.weight", (0, 1, 2)),
        ),
        (
            f"{_LM}.layers.0.linear_attn.in_proj_z.weight",
            ("model.layers.0.linear_attn.in_proj_qkvz.weight", 3),
        ),
        (
            f"{_LM}.layers.0.linear_attn.in_proj_b.weight",
            ("model.layers.0.linear_attn.in_proj_ba.weight", 0),
        ),
        (
            f"{_LM}.layers.0.linear_attn.in_proj_a.weight",
            ("model.layers.0.linear_attn.in_proj_ba.weight", 1),
        ),
        (
            f"{_LM}.layers.3.self_attn.q_proj.weight",
            ("model.layers.3.self_attn.qkv_proj.weight", "q"),
        ),
        (
            f"{_LM}.layers.0.mlp.shared_expert.up_proj.weight",
            ("model.layers.0.mlp.shared_expert.gate_up_proj.weight", 1),
        ),
        (
            f"{_LM}.layers.0.mlp.experts.7.down_proj.weight_scale_inv",
            ("model.layers.0.mlp.experts.7.down_proj.weight_scale_inv", None),
        ),
        (
            f"{_LM}.layers.3.self_attn.indexer.index_qk_proj.weight",
            ("model.layers.3.self_attn.indexer.index_qk_proj.weight", None),
        ),
        (
            f"{_LM}.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
            ("model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", None),
        ),
        (
            f"{_LM}.layers.0.ple.key_proj.weight",
            ("model.layers.0.ple.key_proj.weight", None),
        ),
        (
            f"{_LM}.layers.0.ple.conv1d.weight",
            ("model.layers.0.ple.conv1d.weight", None),
        ),
        (f"{_LM}.layers.0.ple.ple_embedding.hashstats_ngram_counts", None),
        (f"{_LM}.layers.0.ple.ple_embedding.token_lookup", None),
        ("model.visual.blocks.0.attn.qkv.weight", None),
        ("mtp.layers.0.mlp.experts.0.gate_proj.weight", None),
    ],
)
def test_checkpoint_names_map_to_params_or_are_dropped(
    checkpoint_name: str, expected: tuple[str, object] | None
) -> None:
    mapped = list(
        Qwen4ExpForCausalLM.hf_to_vllm_mapper.apply([(checkpoint_name, torch.empty(0))])
    )
    if expected is None:
        assert mapped == []
        return
    ((name, tensor),) = mapped
    assert (name, getattr(tensor, "shard_id", None)) == expected


def test_fp8_checkpoint_quantizes_routed_experts_and_ple_table() -> None:
    not_converted = [
        "lm_head",
        f"{_LM}.embed_tokens",
        *(
            f"{_LM}.layers.0.linear_attn.{name}"
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")
        ),
        f"{_LM}.layers.0.linear_attn.out_proj",
        *(
            f"{_LM}.layers.1.self_attn.{name}"
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        ),
        *(
            f"{_LM}.layers.{idx}.mlp.shared_expert.{name}"
            for idx in (0, 1)
            for name in ("gate_proj", "up_proj", "down_proj")
        ),
        *(
            f"{_LM}.layers.0.ple.{name}"
            for name in ("conv1d", "key_proj", "value_proj")
        ),
    ]
    quant_config = VllmFp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": not_converted,
        }
    )
    configure_quant_config(quant_config, Qwen4ExpForCausalLM)

    def skipped(prefix: str) -> bool:
        return is_layer_skipped(
            prefix,
            quant_config.ignored_layers,
            fused_mapping=quant_config.packed_modules_mapping,
        )

    for prefix in (
        "model.layers.0.linear_attn.in_proj_qkvz",
        "model.layers.0.linear_attn.in_proj_ba",
        "model.layers.0.linear_attn.out_proj",
        "model.layers.1.self_attn.qkv_proj",
        "model.layers.1.self_attn.o_proj",
        "model.layers.0.mlp.shared_expert.gate_up_proj",
        "model.layers.1.mlp.shared_expert.down_proj",
        "model.layers.0.ple.key_proj",
        "model.layers.0.ple.value_proj",
    ):
        assert skipped(prefix), prefix
    assert not skipped("model.layers.0.mlp.experts")
    table_method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
        quant_config, "model.layers.0.ple.ple_embedding.ngram_embedding"
    )
    assert isinstance(table_method, Qwen4ExpPLEFp8EmbeddingMethod)


# ---------------------------------------------------------------------------
# N-gram PLE
# ---------------------------------------------------------------------------
_PLE = dict(
    ple_layer_ids=[1],
    ngram_size=3,
    heads_per_ngram=2,
    # The 4 heads hash into 11, 13, 17 and 19 rows: 60 rows, padded to 64.
    ngram_vocab_size_base=10,
    make_ngram_vocab_size_divisible_by=16,
    # The checkpoint splits the table into shards of 22, 22 and 20 rows.
    split_ngram_parts=3,
    ple_embed_dim=16,
    ple_conv_kernel_size=4,
    rms_norm_eps=1e-6,
    eos_token_id=3,
)
_TABLE_ROWS = 64
_HEAD_DIM = 4

# Step i runs chunk i of every request: one prefill step, chunks that start
# on and right after an EOS, and token-by-token decode.
_CHUNKS = {
    "one_step": [[12], [7]],
    "chunked": [[5, 1, 6], [2, 4, 1]],
    "decode": [[4] + [1] * 8, [1] * 7],
}


def _set_tp(monkeypatch: pytest.MonkeyPatch, rank: int, size: int) -> None:
    for module in (vllm_linear, vllm_parameter, vpe):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: size
        )


def _sequences(vocab_size: int, eos: int) -> list[torch.Tensor]:
    """Two requests: one with back-to-back EOS mid-sequence, one starting
    with EOS."""
    generator = torch.Generator().manual_seed(0)
    first = torch.randint(vocab_size, (12,), generator=generator)
    first[4:6] = eos
    second = torch.randint(vocab_size, (7,), generator=generator)
    second[0] = eos
    return [first, second]


def _steps(chunks: list[list[int]]) -> list[list[tuple[int, int, int]]]:
    """(request, start, end) of chunk i of every request, for each step i."""
    return [
        [
            (request, sum(lens[:step]), sum(lens[: step + 1]))
            for request, lens in enumerate(chunks)
            if step < len(lens)
        ]
        for step in range(max(map(len, chunks)))
    ]


def _batch(
    sequences: list[torch.Tensor], step: list[tuple[int, int, int]], eos: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packs a step as the TPU runner does: padding tokens go to an empty
    trailing request, and each chunk's context is the two tokens before it."""
    chunks = [sequences[request][start:end] for request, start, end in step]
    lens = torch.tensor([len(chunk) for chunk in chunks])
    num_tokens = int(lens.sum())
    padding = torch.zeros(num_tokens // 8 * 8 + 8 - num_tokens, dtype=torch.long)
    query_start_loc = torch.tensor([0, *lens.cumsum(0).tolist(), num_tokens])
    context = []
    for request, start, _ in step:
        before = sequences[request][max(0, start - 2) : start].tolist()
        context.append([eos] * (2 - len(before)) + before)
    context.append([eos, eos])
    return torch.cat([*chunks, padding]), query_start_loc, torch.tensor(context)


# Reference math adapted from HF transformers' Qwen4Exp modeling code
# (Qwen4ExpTextNGramEmbedding and Qwen4ExpTextPLELayer without a cache), which
# the transformers version CI installs does not include.
def _ref_shift_right_ignore_eos(
    tokens: torch.Tensor, shift: int, eos: int
) -> torch.Tensor:
    positions = torch.arange(tokens.numel())
    eos_positions = torch.where(tokens == eos, positions, -1)
    previous_eos = torch.cat(
        [eos_positions.new_full((1,), -1), eos_positions.cummax(0).values[:-1]]
    )
    source = positions - shift
    valid = (positions - previous_eos - 1 >= shift) & (source >= 0)
    return torch.where(valid, tokens[source.clamp(min=0)], eos)


def _ref_ngram_ids(
    tokens: torch.Tensor,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    ngram_size = multipliers.numel()
    history = torch.cat([torch.full((ngram_size - 1,), eos), tokens])
    shifted = [
        _ref_shift_right_ignore_eos(history, shift, eos) for shift in range(ngram_size)
    ]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        heads = slice((ngram - 2) * heads_per_ngram, (ngram - 1) * heads_per_ngram)
        mixed = shifted[0] * multipliers[0]
        for index in range(1, ngram):
            mixed = mixed ^ (shifted[index] * multipliers[index])
        blocks.append(mixed.unsqueeze(-1) % sizes[heads] + offsets[heads])
    return torch.cat(blocks, dim=-1)[ngram_size - 1 :]


@pytest.mark.parametrize(
    ("ple_layer_index", "multipliers", "sizes"),
    [
        # The buffers stored in the released Qwen3.8-Flash-Next checkpoint.
        (
            0,
            [23703573157769, 20109073645365, 8052911324071],
            [
                *(20000003, 20000023, 20000033, 20000047, 20000059, 20000063),
                *(20000069, 20000077, 20000081, 20000093, 20000107, 20000147),
                *(20000153, 20000159, 20000161, 20000171),
            ],
        ),
        # Upstream's _make_layer_multipliers and _make_vocab_layout for a
        # second PLE layer.
        (
            1,
            [3352040966061, 19752442147475, 10742103100073],
            [
                *(20000213, 20000221, 20000243, 20000269, 20000287, 20000297),
                *(20000303, 20000311, 20000327, 20000329, 20000339, 20000353),
                *(20000359, 20000377, 20000389, 20000429),
            ],
        ),
    ],
    ids=["released_checkpoint", "second_ple_layer"],
)
def test_hash_buffers_match_checkpoint_and_upstream(
    ple_layer_index: int, multipliers: list[int], sizes: list[int]
) -> None:
    """Config-derived multipliers and head sizes at the released checkpoint's
    vocab (248320) and ngram_vocab_size_base (20M)."""
    assert layer_multipliers(248320, 3, ple_layer_index, 1234) == multipliers
    assert head_vocab_sizes(20_000_000, 16, ple_layer_index) == sizes


@pytest.mark.parametrize(
    ("query_start_loc", "num_tokens", "expected_request", "expected_chunk_pos"),
    [
        # Requests 1 and 3 are empty; the two padding tokens go to request 3.
        ([0, 2, 2, 5, 5], 7, [0, 0, 2, 2, 2, 3, 3], [0, 1, 0, 1, 2, 0, 1]),
        # A request start past the token bucket is dropped.
        ([0, 2, 6, 8], 4, [0, 0, 1, 1], [0, 1, 0, 1]),
    ],
    ids=["empty_requests_and_padding", "start_past_bucket"],
)
def test_token_requests(
    query_start_loc: list[int],
    num_tokens: int,
    expected_request: list[int],
    expected_chunk_pos: list[int],
) -> None:
    request, chunk_pos = token_requests(torch.tensor(query_start_loc), num_tokens)
    assert request.tolist() == expected_request
    assert chunk_pos.tolist() == expected_chunk_pos


@pytest.mark.parametrize("chunks", list(_CHUNKS.values()), ids=list(_CHUNKS))
def test_ngram_ids_match_reference_for_any_chunking(chunks: list[list[int]]) -> None:
    """Hashing each chunk with the two tokens before it gives the same ids as
    hashing the whole sequence, at the released checkpoint's sizes."""
    vocab_size, eos, heads_per_ngram = 248320, 248044, 8
    multipliers = torch.tensor(layer_multipliers(vocab_size, 3, 0, 1234))
    sizes = torch.tensor(head_vocab_sizes(20_000_000, 2 * heads_per_ngram, 0))
    offsets = sizes.cumsum(0) - sizes
    sequences = _sequences(vocab_size, eos)
    got: list[list[torch.Tensor]] = [[] for _ in sequences]
    for step in _steps(chunks):
        input_ids, query_start_loc, context = _batch(sequences, step, eos)
        request, chunk_pos = token_requests(query_start_loc, input_ids.numel())
        ids = ngram_ids(
            input_ids,
            context,
            request,
            chunk_pos,
            multipliers=multipliers,
            vocab_sizes=sizes,
            offsets=offsets,
            eos_token_id=eos,
            heads_per_ngram=heads_per_ngram,
        )
        for index, (request, _, _) in enumerate(step):
            start, end = query_start_loc[index], query_start_loc[index + 1]
            got[request].append(ids[start:end])
    for request, tokens in enumerate(sequences):
        expected = _ref_ngram_ids(
            tokens, multipliers, sizes, offsets, eos, heads_per_ngram
        )
        assert torch.equal(torch.cat(got[request]), expected)


@pytest.mark.parametrize("fp8", [True, False], ids=["fp8", "unquantized"])
def test_ple_table_shards_load_across_tp_ranks(
    monkeypatch: pytest.MonkeyPatch, fp8: bool
) -> None:
    """Each of two TP ranks keeps its rows of every checkpoint shard, and the
    ranks' lookups sum to the dequantized table."""
    quant_config = (
        VllmFp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
            }
        )
        if fp8
        else None
    )
    table = torch.randn(_TABLE_ROWS, _HEAD_DIM)
    if fp8:
        table = table.to(torch.float8_e4m3fn)
    # The middle shard straddles the two ranks' row ranges.
    weights = {
        f"ngram_embedding.shard_{index}.weight": rows
        for index, rows in enumerate(table.split(22))
    }
    expected_loaded = {"ngram_embedding.weight"}
    if fp8:
        weights["ngram_embedding.weight_scale"] = torch.tensor(
            [0.25], dtype=torch.bfloat16
        )
        expected_loaded.add("ngram_embedding.weight_scale")
    ids = torch.randperm(_TABLE_ROWS).view(-1, 4)
    rows = torch.zeros(*ids.shape, _HEAD_DIM)
    for rank in range(2):
        _set_tp(monkeypatch, rank, 2)
        embedding = Qwen4ExpNGramEmbedding(
            _text_config(**_PLE),
            _PLE["ple_embed_dim"],
            0,
            quant_config,
            prefix="model.layers.0.ple.ple_embedding",
        )
        assert embedding.load_weights(iter(weights.items())) == expected_loaded
        rank_table = embedding.ngram_embedding
        assert rank_table.weight.shape == (_TABLE_ROWS // 2, _HEAD_DIM)
        assert rank_table.weight.dtype == table.dtype
        # Raises if an FP8 table's scale was never loaded.
        rank_table.embedding_method.process_weights_after_loading(rank_table)
        rows += rank_table.local_rows(ids)
    expected = table.float() * 0.25 if fp8 else table
    torch.testing.assert_close(rows, expected[ids])


@pytest.mark.usefixtures("fake_sublayers")
@pytest.mark.parametrize("ple_layer_ids", [[1], []], ids=["ple", "ple_disabled"])
def test_load_weights_loads_ple_or_drops_it_when_disabled(
    monkeypatch: pytest.MonkeyPatch, ple_layer_ids: list[int]
) -> None:
    _set_tp(monkeypatch, 0, 1)
    text_config = _text_config(**{**_PLE, "ple_layer_ids": ple_layer_ids})
    model = Qwen4ExpForCausalLM(vllm_config=_model_vllm_config(text_config))
    prefix = f"{_LM}.layers.0.ple"
    weights = {
        f"{prefix}.key_proj.weight": torch.randn(HC * HIDDEN, _PLE["ple_embed_dim"]),
        f"{prefix}.conv1d.weight": torch.randn(
            HC * HIDDEN, 1, _PLE["ple_conv_kernel_size"]
        ),
        f"{prefix}.norm_conv.weight": torch.randn(HC * HIDDEN),
        f"{prefix}.ple_embedding.layer_multipliers": torch.tensor([3, 5, 7]),
        f"{prefix}.ple_embedding.ngram_embedding.shard_2.weight": torch.randn(
            20, _HEAD_DIM
        ),
    }

    loaded = model.load_weights(iter(weights.items()))
    finalize_model_weights(model)

    if not ple_layer_ids:
        assert loaded == set()
        return
    expected = {
        name.replace(f"{_LM}.", "model."): tensor for name, tensor in weights.items()
    }
    table = "model.layers.0.ple.ple_embedding.ngram_embedding"
    last_shard = expected.pop(f"{table}.shard_2.weight")
    assert loaded == {*expected, f"{table}.weight"}
    state = model.state_dict()
    for name, tensor in expected.items():
        torch.testing.assert_close(state[name], tensor)
    last_shard_start = 2 * math.ceil(_TABLE_ROWS / _PLE["split_ngram_parts"])
    ple_table = cast("Qwen4ExpPLETable", model.get_submodule(table))
    assert ple_table._packed_table is not None
    torch.testing.assert_close(
        ple_table.local_rows(torch.arange(last_shard_start, _TABLE_ROWS)),
        last_shard,
        rtol=0,
        atol=0,
    )


@pytest.mark.usefixtures("fake_sublayers")
def test_ple_cache_shares_the_gdn_state_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """PLEStateCache registers as a mamba layer whose spec is its GDN layer's,
    so vLLM puts it in the GDN cache groups instead of a group of its own."""
    _set_tp(monkeypatch, 0, 1)
    vllm_config = _model_vllm_config(_text_config(**_PLE))
    model = qwen4_model.Qwen4ExpModel(vllm_config=vllm_config, prefix="model")
    ple_cache = model.layers[0].ple_cache
    gdn = model.layers[0].linear_attn
    gdn.get_kv_cache_spec = lambda config: ("gdn spec", config)
    gdn.get_prefill_checkpoint_alignment = lambda: 1
    assert vllm_config.compilation_config.static_forward_context == {
        "model.layers.0.ple": ple_cache
    }
    assert ple_cache.get_kv_cache_spec(vllm_config) == ("gdn spec", vllm_config)
    assert ple_cache.get_prefill_checkpoint_alignment() == 1
    assert "linear_attn" not in dict(ple_cache.named_modules())


@pytest.mark.usefixtures("fake_sublayers")
def test_ple_state_cache_step_before_kv_cache_uses_scratch_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory profiling runs before any KV cache exists: PLE uses a scratch pool."""
    _set_tp(monkeypatch, 0, 1)
    vllm_config = _model_vllm_config(_text_config(**_PLE))
    model = qwen4_model.Qwen4ExpModel(vllm_config=vllm_config, prefix="model")
    ple_cache = model.layers[0].ple_cache
    assert ple_cache is not None
    step = ple_cache.step(torch.zeros((5, HC * HIDDEN)))
    assert step.pool.shape[0] == 2
    assert step.pool.dtype == torch.float8_e4m3fn
    assert torch.equal(step.block_ids, torch.tensor([1], dtype=torch.int32))
    assert step.write_block_ids is None
    assert torch.equal(step.has_history, torch.tensor([False]))
    assert torch.equal(step.query_start_loc, torch.tensor([0, 5], dtype=torch.int32))
    assert step.checkpoint_block_ids is None
    assert step.checkpoint_offsets is None
    assert step.pages_per_block == 1


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        (
            {"ngram_embedding.shard_0.weight": torch.zeros(21, _HEAD_DIM)},
            "shard 0 has shape",
        ),
        (
            {"ngram_embedding.shard_3.weight": torch.zeros(22, _HEAD_DIM)},
            "out of range",
        ),
        (
            {"ngram_embedding.shard_x.weight": torch.zeros(22, _HEAD_DIM)},
            "shard_<index>",
        ),
        ({"ngram_embedding.weight_scale": torch.ones(1)}, "Unexpected PLE"),
        ({"layer_multipliers": torch.tensor([1 << 62, 3, 5])}, "overflows int64"),
    ],
    ids=["shard_shape", "shard_index", "shard_name", "scale_without_fp8", "overflow"],
)
def test_ngram_embedding_rejects_malformed_checkpoint_tensors(
    monkeypatch: pytest.MonkeyPatch, weights: dict[str, torch.Tensor], match: str
) -> None:
    _set_tp(monkeypatch, 0, 1)
    embedding = Qwen4ExpNGramEmbedding(
        _text_config(**_PLE),
        _PLE["ple_embed_dim"],
        0,
        None,
        prefix="model.layers.0.ple.ple_embedding",
    )
    with pytest.raises(ValueError, match=match):
        embedding.load_weights(iter(weights.items()))


def test_ple_layer_rejects_mismatched_input_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_tp(monkeypatch, 0, 1)
    ple = Qwen4ExpPLELayer(_text_config(**_PLE), 0, None, prefix="model.layers.0.ple")
    with torch.no_grad(), pytest.raises(ValueError, match="input ids"):
        ple(torch.zeros(3, HC * HIDDEN), torch.arange(2) + 5, cast("object", None))


def test_ple_layer_rejects_kernel_size_one(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_tp(monkeypatch, 0, 1)
    config = _text_config(**{**_PLE, "ple_conv_kernel_size": 1})
    with pytest.raises(NotImplementedError, match="ple_conv_kernel_size"):
        Qwen4ExpPLELayer(config, 0, None, prefix="model.layers.0.ple")


@pytest.mark.usefixtures("fake_sublayers")
def test_ple_state_cache_rejects_lbhnc_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_KV_CACHE_LAYOUT=HND resolves to LBHNC and fails at PLE cache init."""
    _set_tp(monkeypatch, 0, 1)
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")
    vllm_config = _model_vllm_config(_text_config(**_PLE))
    vllm_config.cache_config = CacheConfig(block_size=16)
    resolve_kv_cache_layout(vllm_config, [["LBNHC", "LBHNC"]])
    with pytest.raises(NotImplementedError, match="LBHNC"):
        qwen4_model.Qwen4ExpModel(vllm_config=vllm_config, prefix="model")


def test_ple_layer_rejects_non_trigram_ngram_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_tp(monkeypatch, 0, 1)
    config = _text_config(**{**_PLE, "ngram_size": 4, "ple_embed_dim": 24})
    with pytest.raises(NotImplementedError, match="ngram_size=3"):
        Qwen4ExpPLELayer(config, 0, None, prefix="model.layers.0.ple")


@pytest.mark.parametrize(
    ("fp8", "embedding_dim"),
    [(False, 8), (True, 8), (True, 160)],
    ids=["bf16-d8", "fp8-d8", "fp8-d160-pack3"],
)
@pytest.mark.parametrize("tp_size", [1, 2], ids=["tp1", "tp2"])
def test_ple_table_process_weights_after_loading_packs_table(
    monkeypatch: pytest.MonkeyPatch, fp8: bool, embedding_dim: int, tp_size: int
) -> None:
    """Packed lookup matches unpacked lookup bit-exact across FP8, pack-3, and TP."""
    quant_config = (
        VllmFp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
            }
        )
        if fp8
        else None
    )
    torch.manual_seed(0)
    ids = torch.tensor([[0, 7, 8, 15, 16, 23, 31]])
    for rank in range(tp_size):
        _set_tp(monkeypatch, rank, tp_size)
        method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, "ple", None)
        table = Qwen4ExpPLETable(
            32, embedding_dim, embedding_method=method, padding_size=8, prefix="ple"
        )
        with torch.no_grad():
            raw = torch.randn(table.weight.shape)
            table.weight.copy_(raw.to(table.weight.dtype))
            if fp8:
                table.weight_scale.fill_(0.25)
        expected = table.local_rows(ids)

        table.process_weights_after_loading()
        assert table.weight is None
        assert table._packed_table is not None
        assert table._packed_table.dtype == torch.int32
        torch.testing.assert_close(table.local_rows(ids), expected, rtol=0, atol=0)


def test_ple_table_process_weights_after_loading_unpacked_fallback_and_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-packable rows fall back when small and raise above the 32-bit gather cap."""
    _set_tp(monkeypatch, 0, 1)
    method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(None, "ple", None)
    # BF16 D=320 -> 640 B/row > 512 B (128 int32 lanes), so pack_table returns None.
    table = Qwen4ExpPLETable(
        16, 320, embedding_method=method, padding_size=8, prefix="ple"
    )
    torch.manual_seed(0)
    with torch.no_grad():
        table.weight.copy_(torch.randn(table.weight.shape, dtype=table.weight.dtype))
    ids = torch.tensor([[0, 5, 15]])
    expected = table.local_rows(ids)

    table.process_weights_after_loading()
    assert table._packed_table is None
    assert table.weight is not None
    torch.testing.assert_close(table.local_rows(ids), expected, rtol=0, atol=0)

    # 4M * 640 = 2.56B > 2^31 - 1 on meta device (0 RAM) must fail loudly.
    table._parameters["weight"] = nn.Parameter(
        torch.empty((4_000_000, 640), dtype=torch.bfloat16, device="meta"),
        requires_grad=False,
    )
    with pytest.raises(ValueError, match="32-bit TPU gather limit"):
        table.process_weights_after_loading()


# ---------------------------------------------------------------------------
# Sequence parallelism helpers and decoder parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rows", "num_valid", "shard", "want_kept"),
    [
        pytest.param(4, 4, None, 4, id="all_real"),
        pytest.param(4, 1, None, 1, id="mostly_padding"),
        pytest.param(4, 0, None, 0, id="all_padding"),
        # Shard rank 1 of rows 4 to 7: real rows 4 and 5.
        pytest.param(4, 6, 1, 2, id="shard_partial"),
        pytest.param(4, 3, 1, 0, id="shard_all_padding"),
        # Share padding past the step's rows is padding too.
        pytest.param(4, 10, 2, 2, id="shard_share_padding"),
    ],
)
def test_zero_padded_rows(
    rows: int, num_valid: int, shard: int | None, want_kept: int
) -> None:
    x = torch.arange(1, rows * HIDDEN + 1, dtype=torch.float32).reshape(rows, HIDDEN)
    # NaN padding fails a multiply-by-mask version, which leaves NaN behind.
    x[want_kept:] = torch.nan
    out = qwen4_padding.zero_padded_rows(
        x,
        torch.tensor([num_valid], dtype=torch.int32),
        shard_index=None if shard is None else torch.tensor([shard], dtype=torch.int32),
    )
    torch.testing.assert_close(out[:want_kept], x[:want_kept], rtol=0, atol=0)
    assert torch.all(out[want_kept:] == 0)


@pytest.mark.parametrize("tp_size", [2, 4], ids=["tp2", "tp4"])
@pytest.mark.parametrize("num_tokens", [1, 3, 4, 5, 7, 8])
def test_sequence_parallel_helpers_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    num_tokens: int,
) -> None:
    torch.manual_seed(0)
    monkeypatch.setattr(
        qwen4_sp, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    x = torch.randn(num_tokens, HIDDEN)
    padded = qwen4_sp._pad_to_shares(x)
    expected_rows = math.ceil(num_tokens / tp_size) * tp_size
    assert padded.shape == (expected_rows, HIDDEN)
    torch.testing.assert_close(padded[:num_tokens], x, rtol=0, atol=0)
    if expected_rows > num_tokens:
        assert torch.all(padded[num_tokens:] == 0)

    shards = [
        qwen4_sp.sp_shard(x, tp_rank=torch.tensor([rank], dtype=torch.int32))
        for rank in range(tp_size)
    ]
    assert all(s.shape == (expected_rows // tp_size, HIDDEN) for s in shards)
    monkeypatch.setattr(
        qwen4_sp,
        "tensor_model_parallel_all_gather",
        lambda _shard, dim: torch.cat(shards, dim=dim),
    )
    gathered = qwen4_sp.sp_all_gather(shards[0], num_tokens=num_tokens)
    torch.testing.assert_close(gathered, x, rtol=0, atol=0)

    partials = [torch.randn(num_tokens, HIDDEN) for _ in range(tp_size)]
    padded_partials = [qwen4_sp._pad_to_shares(p) for p in partials]
    reduced_full = torch.stack(padded_partials, dim=0).sum(dim=0)
    rs_shards = []
    for rank in range(tp_size):
        monkeypatch.setattr(
            qwen4_sp,
            "tensor_model_parallel_reduce_scatter",
            lambda _x, dim, r=rank: reduced_full.chunk(tp_size, dim=dim)[r],
        )
        rs_shards.append(qwen4_sp.sp_reduce_scatter(partials[rank]))
    monkeypatch.setattr(
        qwen4_sp,
        "tensor_model_parallel_all_gather",
        lambda _shard, dim: torch.cat(rs_shards, dim=dim),
    )
    recovered = qwen4_sp.sp_all_gather(rs_shards[0], num_tokens=num_tokens)
    torch.testing.assert_close(
        recovered, torch.stack(partials, dim=0).sum(dim=0), rtol=1e-5, atol=1e-5
    )
    if expected_rows > num_tokens:
        full_rs = torch.cat(rs_shards, dim=0)
        assert torch.all(full_rs[num_tokens:] == 0)


class _FakeSPScalingSublayer(_FakeSublayer):
    """Returns a 1/tp_size partial sum when reduce_results=False."""

    def __init__(self, *args: object, tp_size: int, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._scale = 1.0 / tp_size if kwargs.get("reduce_results") is False else 1.0

    def forward(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
        return super().forward(*args, **kwargs) * self._scale


class _FakePLELayer(nn.Module):
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        super().__init__()
        self.proj = nn.Linear(HC * HIDDEN, HC * HIDDEN, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        _input_ids: torch.Tensor,
        _state: object,
    ) -> torch.Tensor:
        return hidden_states + torch.tanh(self.proj(hidden_states)) * 0.1


class _FakePLECache(nn.Module):
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        super().__init__()


@pytest.mark.parametrize(
    ("layer_types", "ple_layer_ids"),
    [
        (["linear_attention", "full_attention"], []),
        (["linear_attention", "full_attention"], [1]),
        (["linear_attention", "linear_attention"], [2]),
    ],
    ids=["no_ple", "layer0_ple", "layer1_ple"],
)
def test_model_sequence_parallel_matches_replicated(
    monkeypatch: pytest.MonkeyPatch,
    layer_types: list[str],
    ple_layer_ids: list[int],
) -> None:
    tp_size = 3
    num_tokens = 5
    torch.manual_seed(0)

    def _make_sublayer(*args: object, **kwargs: object) -> _FakeSPScalingSublayer:
        return _FakeSPScalingSublayer(*args, tp_size=tp_size, **kwargs)

    for name in (
        "QwenGatedDeltaNetAttention",
        "Qwen4ExpAttention",
        "Qwen4ExpSparseMoeBlock",
    ):
        monkeypatch.setattr(qwen4_model, name, _make_sublayer)
    monkeypatch.setattr(qwen4_model, "VocabParallelEmbedding", _FakeEmbedding)
    monkeypatch.setattr(qwen4_model, "Qwen4ExpPLELayer", _FakePLELayer)
    monkeypatch.setattr(qwen4_model, "PLEStateCache", _FakePLECache)

    text_config = _text_config(
        layer_types=layer_types,
        ple_layer_ids=ple_layer_ids,
        eos_token_id=3,
    )
    ref_model = qwen4_model.Qwen4ExpModel(
        vllm_config=_model_vllm_config(text_config, enable_hc_sp=False),
        prefix="model",
    )
    _randomize_norms(ref_model, match="hc_norm.weight")

    rank_state = threading.local()
    monkeypatch.setattr(
        qwen4_sp, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(
        qwen4_sp, "get_tensor_model_parallel_rank", lambda: rank_state.rank
    )

    rank_models = []
    for rank in range(tp_size):
        rank_state.rank = rank
        sp_model = qwen4_model.Qwen4ExpModel(
            vllm_config=_model_vllm_config(text_config, enable_hc_sp=True),
            prefix="model",
        )
        sp_model.load_state_dict(ref_model.state_dict())
        rank_models.append(sp_model)

    barrier = threading.Barrier(tp_size)
    ag_slots: list[torch.Tensor | None] = [None] * tp_size
    rs_slots: list[torch.Tensor | None] = [None] * tp_size

    def _fake_all_gather(x: torch.Tensor, dim: int) -> torch.Tensor:
        ag_slots[rank_state.rank] = x
        barrier.wait(timeout=5.0)
        gathered = torch.cat([s for s in ag_slots if s is not None], dim=dim)
        barrier.wait(timeout=5.0)
        return gathered

    def _fake_reduce_scatter(x: torch.Tensor, dim: int) -> torch.Tensor:
        rs_slots[rank_state.rank] = x
        barrier.wait(timeout=5.0)
        summed = torch.stack([s for s in rs_slots if s is not None], dim=0).sum(dim=0)
        out = summed.chunk(tp_size, dim=dim)[rank_state.rank]
        barrier.wait(timeout=5.0)
        return out

    monkeypatch.setattr(qwen4_sp, "tensor_model_parallel_all_gather", _fake_all_gather)
    monkeypatch.setattr(
        qwen4_sp, "tensor_model_parallel_reduce_scatter", _fake_reduce_scatter
    )

    input_ids = torch.tensor([1, 5, 7, 30, 2])
    positions = torch.arange(num_tokens)

    with torch.no_grad():
        ref_out = ref_model(input_ids, positions)

        def _run_rank(rank: int) -> torch.Tensor:
            rank_state.rank = rank
            return rank_models[rank](input_ids, positions)

        with ThreadPoolExecutor(max_workers=tp_size) as pool:
            sp_outputs = list(pool.map(_run_rank, range(tp_size)))

    for rank_out in sp_outputs:
        assert rank_out.shape == ref_out.shape
        torch.testing.assert_close(rank_out, ref_out, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("num_spec", [0, 3])
def test_mamba_state_shape_has_a_conv_row_per_speculative_token(num_spec: int) -> None:
    """Conv state adds one row per speculative token to match GDN pool sizing."""
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=_text_config(linear_conv_kernel_dim=4)
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(num_speculative_tokens=num_spec)
        if num_spec
        else None,
    )
    assert Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(
        cast("VllmConfig", vllm_config)
    ) == (
        (3 + num_spec, 40),
        (3, 8, 8),
    )


# ---------------------------------------------------------------------------
# MTP draft model
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_mtp_sublayers(
    fake_sublayers: None, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    del fake_sublayers
    _set_tp(monkeypatch, 0, 1)
    monkeypatch.setattr(qwen4_mtp, "VocabParallelEmbedding", _FakeEmbedding)
    monkeypatch.setattr(qwen4_mtp, "ParallelLMHead", _FakeLMHead)
    monkeypatch.setattr(qwen4_mtp, "LogitsProcessor", lambda _vocab_size: None)
    # The draft's real linear layers read the current config. A CPU device
    # config keeps these tests off torch's TPU device type, which a host
    # without chips does not register.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(config):
        yield


def _ref_gemma_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.variance_epsilon)
    return x * (1.0 + norm.weight)


def test_mtp_is_registered() -> None:
    arch = "Qwen4ExpMTP"
    previous_model = ModelRegistry.models.get(arch)
    try:
        register_layers()
        assert ModelRegistry.models[arch].load_model_cls() is qwen4_mtp.Qwen4ExpMTP
    finally:
        if previous_model is None:
            ModelRegistry.models.pop(arch, None)
        else:
            ModelRegistry.models[arch] = previous_model


@pytest.mark.usefixtures("fake_sublayers")
def test_target_returns_its_streams_as_the_aux_state_only_under_mtp() -> None:
    torch.manual_seed(0)
    text_config = _text_config()
    plain = qwen4_model.Qwen4ExpModel(
        vllm_config=_model_vllm_config(text_config), prefix="model"
    )
    serving_mtp = qwen4_model.Qwen4ExpModel(
        vllm_config=_model_vllm_config(text_config, _mtp_spec_config()),
        prefix="model",
    )
    _randomize_norms(plain)
    serving_mtp.load_state_dict(plain.state_dict())
    input_ids = torch.tensor([1, 5, 7, 30, 2])
    positions = torch.arange(input_ids.numel())

    with torch.no_grad():
        expected = plain(input_ids, positions)
        mixed, (streams,) = serving_mtp(input_ids, positions)
        remixed, _ = _ref_mix(serving_mtp.hyper_connection_mixer, streams)

    assert isinstance(expected, torch.Tensor)
    torch.testing.assert_close(mixed, expected, rtol=0, atol=0)
    # The aux state is the residual the final mix reduces to `mixed`.
    assert streams.shape == (input_ids.numel(), HC * HIDDEN)
    torch.testing.assert_close(remixed, mixed, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    # In bfloat16 the fusion's fp32 add is a real upcast and downcast, and the
    # reference below rounds every step to bfloat16.
    [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)],
    ids=["float32", "bfloat16"],
)
@pytest.mark.usefixtures("fake_mtp_sublayers")
def test_mtp_draft_matches_reference_math(dtype: torch.dtype, tolerance: float) -> None:
    torch.manual_seed(0)
    # ple_layer_ids names the target's first layer. The draft's one layer has
    # index 0 too, and must stay a QSA layer without PLE.
    text_config = _text_config(ple_layer_ids=[1], eos_token_id=3)
    draft = qwen4_mtp.Qwen4ExpMTP(
        vllm_config=_model_vllm_config(text_config, _mtp_spec_config())
    )
    _randomize_norms(draft)
    head = draft.model
    with torch.no_grad():
        head.fc_embedding.weight.normal_(0.0, 0.1)
        head.fc_hidden.weight.normal_(0.0, 0.1)
    draft.to(dtype)
    layer = head.layers[0]
    input_ids = torch.tensor([1, 5, 7])
    positions = torch.arange(input_ids.numel())
    target_streams = torch.randn(input_ids.numel(), HC * HIDDEN).to(dtype)

    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2, 2], dtype=torch.int32)
    )
    forward_context = create_forward_context(
        {layer.self_attn.attn.layer_name: metadata},
        SimpleNamespace(  # pyright: ignore[reportArgumentType]
            compilation_config=SimpleNamespace(
                fast_moe_cold_start=False, static_forward_context={}
            )
        ),
    )
    with torch.no_grad():
        with override_forward_context(forward_context):
            mixed, streams = draft(
                input_ids, positions, target_streams, spec_step_idx=2
            )
        from_embeddings = draft(
            None,
            positions,
            target_streams,
            inputs_embeds=draft.embed_input_ids(input_ids),
        )

        embedding = (
            _ref_gemma_norm(head.pre_fc_norm_embedding, head.embed_tokens(input_ids))
            @ head.fc_embedding.weight.T
        )
        hyper = (
            _ref_gemma_norm(head.pre_fc_norm_hidden, target_streams).unflatten(
                -1, (HC, HIDDEN)
            )
            @ head.fc_hidden.weight.T
        )
        hyper = (hyper + embedding.unsqueeze(-2)).flatten(-2)
        for hc, block in (
            (layer.attn_hyper_connection, layer.self_attn),
            (layer.mlp_hyper_connection, layer.mlp),
        ):
            block_input, normed = _ref_mix(hc, hyper)
            hyper = _ref_combine(hc, hyper, normed, torch.tanh(block.proj(block_input)))
        expected_mixed, _ = _ref_mix(head.hyper_connection_mixer, hyper)

    assert mixed.dtype == streams.dtype == dtype
    torch.testing.assert_close(streams, hyper, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(mixed, expected_mixed, rtol=tolerance, atol=tolerance)
    for actual, expected in zip(from_embeddings, (mixed, streams), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert layer.self_attn.calls[0]["positions"] is positions
    assert layer.mlp.calls[0]["num_valid_tokens"].tolist() == [2]
    assert layer.mlp.calls[1]["num_valid_tokens"] is None
    assert draft.uses_target_aux_hidden_states is True
    # The compile-cache folder the plugin's compile_prefix patch gives it.
    assert draft.prefix == "mtp"


class _PackedAttention(_FakeSublayer):
    """With the packed projection of Qwen4ExpAttention."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.qkv_proj = vllm_linear.QKVParallelLinear(HIDDEN, 8, 2, 1, bias=False)


class _PackedMoe(_FakeSublayer):
    """With the packed shared-expert projection of the MoE block."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.shared_expert = nn.Module()
        self.shared_expert.gate_up_proj = vllm_linear.MergedColumnParallelLinear(
            HIDDEN, [8, 8], bias=False
        )


@pytest.mark.usefixtures("fake_mtp_sublayers")
def test_mtp_draft_loads_only_the_mtp_subtree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    monkeypatch.setattr(qwen4_model, "Qwen4ExpAttention", _PackedAttention)
    monkeypatch.setattr(qwen4_model, "Qwen4ExpSparseMoeBlock", _PackedMoe)
    vllm_config = _model_vllm_config(_text_config(), _mtp_spec_config())
    draft = qwen4_mtp.Qwen4ExpMTP(vllm_config=vllm_config)
    assert draft.quant_config is vllm_config.quant_config
    # Register a storage-aliased weight_scale / weight_scale_inv pair (matching
    # VllmFp8LinearMethodTPU) so load_weights proves storage deduplication.
    scale_inv = nn.Parameter(torch.ones(2, 2))
    scale_alias = nn.Parameter(scale_inv.data)
    draft.model.fc_hidden.register_parameter("weight_scale_inv", scale_inv)
    draft.model.fc_hidden.register_parameter("weight_scale", scale_alias)
    attention = "layers.0.self_attn"
    shared_expert = "layers.0.mlp.shared_expert"
    q, k, v, gate, up = (torch.randn(rows, HIDDEN) for rows in (16, 8, 8, 8, 8))
    packed = {
        f"{attention}.qkv_proj.weight": torch.cat([q, k, v]),
        f"{shared_expert}.gate_up_proj.weight": torch.cat([gate, up]),
    }
    head_weights = {
        name: torch.randn_like(param)
        for name, param in draft.model.named_parameters()
        if not name.startswith("embed_tokens.")
        and name not in packed
        and name != "fc_hidden.weight_scale"
    }
    mtp_weights = {
        **{
            (
                f"model.language_model.mtp.{name}"
                if name == "fc_hidden.weight_scale_inv"
                else f"mtp.{name}"
            ): weight
            for name, weight in head_weights.items()
        },
        f"mtp.{attention}.q_proj.weight": q,
        f"mtp.{attention}.k_proj.weight": k,
        f"mtp.{attention}.v_proj.weight": v,
        f"mtp.{shared_expert}.gate_proj.weight": gate,
        f"mtp.{shared_expert}.up_proj.weight": up,
        # Dense attention does not use the QSA indexer, and use_combine=False
        # omits block_inject_weight on the final mixer.
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": torch.randn(4, 4),
        "mtp.hyper_connection_mixer.block_inject_weight": torch.randn(4, 4),
    }
    head_weights |= packed
    # The target's tensors: the proposer shares its embeddings and LM head
    # with the draft, and the loader skips the rest without reading it.
    target_names = (
        "lm_head.weight",
        f"{_LM}.embed_tokens.weight",
        f"{_LM}.layers.1.self_attn.q_proj.weight",
        f"{_LM}.hyper_connection_mixer.hc_norm.weight",
    )
    assert all(draft.is_unused_checkpoint_weight(name) for name in target_names)
    assert not any(draft.is_unused_checkpoint_weight(name) for name in mtp_weights)
    # At most one wrapper prefix is stripped.
    assert draft.is_unused_checkpoint_weight(
        "language_model.model.mtp.fc_hidden.weight"
    )

    loaded = draft.load_weights(iter(mtp_weights.items()))

    assert loaded == {f"model.{name}" for name in head_weights}
    params = dict(draft.model.named_parameters())
    for name, weight in head_weights.items():
        torch.testing.assert_close(params[name], weight)

    with pytest.raises(ValueError, match="no mtp"):
        draft.load_weights(
            iter({name: torch.randn(4, 4) for name in target_names}.items())
        )

    partial_weights = {
        name: weight
        for name, weight in mtp_weights.items()
        if name != "mtp.fc_hidden.weight"
    }
    with pytest.raises(ValueError, match=r"model\.fc_hidden\.weight"):
        draft.load_weights(iter(partial_weights.items()))


def test_mtp_parameter_storage_key_distinguishes_zero_data_ptr_tensors() -> None:
    """Unmaterialized meta tensors have data_ptr()==0 yet distinct storages."""
    first = nn.Parameter(torch.empty((4, 4), device="meta"))
    second = nn.Parameter(torch.empty((4, 4), device="meta"))
    alias = nn.Parameter(first.data)
    assert first.untyped_storage().data_ptr() == 0
    assert second.untyped_storage().data_ptr() == 0
    assert qwen4_mtp._parameter_storage_key(first) == qwen4_mtp._parameter_storage_key(
        alias
    )
    assert qwen4_mtp._parameter_storage_key(first) != qwen4_mtp._parameter_storage_key(
        second
    )


# The mtp. entries of the released Qwen3.8-Flash-Next quantization ignore list.
_MTP_NOT_CONVERTED = [
    "mtp.fc_embedding",
    "mtp.fc_hidden",
    "mtp.hyper_connection_mixer.input_mix_weight_down",
    "mtp.hyper_connection_mixer.input_mix_weight_up",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",
    "mtp.layers.0.mlp.gate",
    "mtp.layers.0.mlp.shared_expert.down_proj",
    "mtp.layers.0.mlp.shared_expert.gate_proj",
    "mtp.layers.0.mlp.shared_expert.up_proj",
    "mtp.layers.0.mlp.shared_expert_gate",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
    "mtp.layers.0.self_attn.indexer.index_qk_proj",
    "mtp.layers.0.self_attn.k_proj",
    "mtp.layers.0.self_attn.o_proj",
    "mtp.layers.0.self_attn.q_proj",
    "mtp.layers.0.self_attn.v_proj",
]


@pytest.mark.usefixtures("fake_mtp_sublayers")
def test_mtp_draft_keeps_the_checkpoint_quantization_ignore_list() -> None:
    """Released mtp. ignore-list layers stay unquantized while experts quantize."""
    quant_config = VllmFp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": _MTP_NOT_CONVERTED,
        }
    )
    configure_quant_config(quant_config, Qwen4ExpForCausalLM)
    configure_quant_config(quant_config, qwen4_mtp.Qwen4ExpMTP)
    vllm_config = _model_vllm_config(_text_config(), _mtp_spec_config())
    vllm_config.quant_config = quant_config
    draft = qwen4_mtp.Qwen4ExpMTP(vllm_config=vllm_config)
    assert draft.quant_config is quant_config

    def skipped(prefix: str) -> bool:
        return is_layer_skipped(
            prefix,
            quant_config.ignored_layers,
            fused_mapping=quant_config.packed_modules_mapping,
        )

    head = draft.model
    for linear in (head.fc_embedding, head.fc_hidden):
        assert isinstance(linear.quant_method, UnquantizedLinearMethod)
    # The sublayers build their linears under the prefix the draft gives them.
    layer = head.layers[0]
    attention = layer.self_attn.kwargs["prefix"]
    mlp = layer.mlp.kwargs["prefix"]
    for prefix in (
        f"{attention}.qkv_proj",
        f"{attention}.o_proj",
        f"{attention}.indexer.index_qk_proj",
        f"{mlp}.gate",
        f"{mlp}.shared_expert.gate_up_proj",
        f"{mlp}.shared_expert.down_proj",
        f"{mlp}.shared_expert_gate",
    ):
        assert skipped(prefix), prefix
    assert not skipped(f"{mlp}.experts")


def _kv_grouping_vllm_config(
    *,
    max_model_len: int = 262144,
    num_spec: int = 3,
    disable_hybrid: bool = False,
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
) -> VllmConfig:
    return cast(
        "VllmConfig",
        SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=max_model_len,
                supports_kv_cache_grouping=supports_kv_cache_grouping(
                    Qwen4ExpForCausalLM
                ),
                architectures=["Qwen4ExpForCausalLM"],
                registry=SimpleNamespace(
                    resolve_model_cls=lambda *_args: (
                        Qwen4ExpForCausalLM,
                        "Qwen4ExpForCausalLM",
                    )
                ),
            ),
            cache_config=SimpleNamespace(
                mamba_cache_mode="align",
                prefix_cache_retention_interval=0,
                enable_prefix_caching=True,
                num_gpu_blocks_override=None,
                get_resolved_kv_cache_layout=lambda: layout,
            ),
            scheduler_config=SimpleNamespace(
                disable_hybrid_kv_cache_manager=disable_hybrid,
            ),
            attention_config=SimpleNamespace(hisparse_config=None),
            speculative_config=(
                SimpleNamespace(num_speculative_tokens=num_spec) if num_spec else None
            ),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
        ),
    )


def test_ple_layer_rejects_conv_window_above_kernel_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused PLE rejects conv windows exceeding the 9-row tokamax frame limit."""
    _set_tp(monkeypatch, 0, 1)
    cfg = _text_config(**{**_PLE, "ple_conv_kernel_size": 5})
    with pytest.raises(NotImplementedError, match="conv window <= 9"):
        Qwen4ExpPLELayer(cfg, 0, None, prefix="model.layers.0.ple")


def test_ple_spec_read_blocks_and_checkpoint_plan() -> None:
    """MTP read clamps out-of-range slots; plan emits [R, C] with -1 skips."""
    state_blocks = torch.tensor([2, 5, 9, 1, 0], dtype=torch.int32)
    ckpt_blocks = torch.tensor(
        [
            [10, 11, 12, 13],
            [20, 0, 22, 23],
            [30, 31, 32, 33],
            [40, 41, 42, 43],
            [0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    slot_read_offsets = torch.zeros(12, dtype=torch.int32)
    slot_read_offsets[2] = 0
    slot_read_offsets[5] = 2
    slot_read_offsets[9] = 99  # clamps to last slot (3)
    slot_read_offsets[1] = -3  # clamps to slot 0

    read = ple_spec_read_blocks(state_blocks, ckpt_blocks, slot_read_offsets)
    assert torch.equal(read, torch.tensor([10, 22, 33, 40, 0], dtype=torch.int32))

    # Req 0: decode (len 1), req 1: verify (len 4, null block 0 in slot 1),
    # req 2: prefill (len 10), req 3: zero-len padded row, req 4: active null row.
    query_lens = torch.tensor([1, 4, 10, 0, 2], dtype=torch.int32)
    blocks, ends = ple_checkpoint_plan(
        ckpt_blocks, query_lens, torch.tensor(2, dtype=torch.int32)
    )
    assert torch.equal(
        blocks,
        torch.tensor(
            [
                [10, -1, -1, -1],
                [20, -1, 22, 23],
                [30, -1, -1, -1],
                [-1, -1, -1, -1],
                [-1, -1, -1, -1],
            ],
            dtype=torch.int32,
        ),
    )
    assert torch.equal(
        ends,
        torch.tensor(
            [
                [1, 1, 1, 1],
                [1, 2, 3, 4],
                [10, 10, 10, 10],
                [0, 0, 0, 0],
                [2, 2, 2, 2],
            ],
            dtype=torch.int32,
        ),
    )


def _hybrid_kv_specs(
    *,
    num_mamba: int,
    num_attn: int,
    block_size: int,
    page_size_padded: int | None,
    num_spec: int,
    num_prefill_ckpts: int = 1,
    num_draft_attn: int = 0,
) -> dict[str, KVCacheSpec]:
    mamba_spec = MambaSpec(
        shapes=((1, 1),),
        dtypes=(torch.bfloat16,),
        block_size=block_size,
        mamba_type="mamba2",
        mamba_cache_mode="align",
        page_size_padded=page_size_padded,
        num_speculative_blocks=num_spec,
        num_prefill_checkpoint_blocks=num_prefill_ckpts,
    )
    attn_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float8_e4m3fn,
        page_size_padded=page_size_padded,
    )
    draft_attn_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float8_e4m3fn,
        page_size_padded=page_size_padded,
        is_draft=True,
    )
    num_target_attn = num_attn - num_draft_attn
    return {
        **{f"model.layers.{i}.linear_attn": mamba_spec for i in range(num_mamba)},
        **{f"model.layers.{i}.self_attn": attn_spec for i in range(num_target_attn)},
        **{f"mtp.layers.{i}.self_attn": draft_attn_spec for i in range(num_draft_attn)},
    }


@pytest.mark.parametrize(
    "layout",
    [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC],
    ids=["lbnhc", "blnhc"],
)
def test_kv_cache_grouping_recovers_capacity_at_k3(layout: KVCacheLayout) -> None:
    """At K=3 (37 Mamba + 26 FullAttn), grouping avoids padding FullAttn to 37."""
    assert supports_kv_cache_grouping(Qwen4ExpForCausalLM)
    vllm_config = _kv_grouping_vllm_config(
        max_model_len=262144, num_spec=3, layout=layout
    )
    specs = _hybrid_kv_specs(
        num_mamba=37,
        num_attn=26,
        block_size=896,
        page_size_padded=917504,
        num_spec=3,
        num_draft_attn=2,
    )
    pool_bytes = 17179869184

    default_groups = get_kv_cache_groups(vllm_config, dict(specs))
    default_cfg = get_kv_cache_config_from_groups(
        vllm_config, default_groups, pool_bytes
    )
    default_tokens, _ = get_kv_cache_capacity(vllm_config, default_cfg)
    assert [len(group.layer_names) for group in default_groups] == [37, 26]
    assert default_cfg.num_blocks == 506
    assert default_tokens == 443628

    # Exercise vLLM's own builder dispatch into SupportsKVCacheGrouping.
    model_groups = DefaultKVCacheConfigBuilder().get_kv_cache_groups(
        vllm_config, dict(specs)
    )
    model_cfg = get_kv_cache_config_from_groups(vllm_config, model_groups, pool_bytes)
    model_tokens, _ = get_kv_cache_capacity(vllm_config, model_cfg)
    assert [len(group.layer_names) for group in model_groups] == [19, 18, 26]
    assert sorted(
        name for group in model_groups for name in group.layer_names
    ) == sorted(specs)
    assert len(set(layer_to_pool_index(model_cfg).values())) == 26
    assert model_cfg.num_blocks == 720
    assert model_tokens == 618831


def test_kv_cache_grouping_matches_default_at_k0_and_short_context() -> None:
    """K=0 and short-context regimes keep default groups; attention stays unsplit."""
    k0_config = _kv_grouping_vllm_config(max_model_len=262144, num_spec=0)
    k0_specs = _hybrid_kv_specs(
        num_mamba=37,
        num_attn=24,
        block_size=832,
        page_size_padded=851968,
        num_spec=0,
        num_prefill_ckpts=1,
    )
    k0_groups = Qwen4ExpForCausalLM.get_kv_cache_groups(k0_config, dict(k0_specs))
    assert k0_groups == get_kv_cache_groups(k0_config, dict(k0_specs))
    k0_cfg = get_kv_cache_config_from_groups(k0_config, k0_groups, 17179869184)
    k0_tokens, _ = get_kv_cache_capacity(k0_config, k0_cfg)
    assert k0_cfg.num_blocks == 840
    assert k0_tokens == 683853

    # On a 37M+26A shape at max_model_len=4096 (5 attn blocks/req vs
    # 6 mamba blocks/req), group_size=37 (407 layer-blocks) beats 26 (442).
    short_config = _kv_grouping_vllm_config(max_model_len=4096, num_spec=3)
    short_specs = _hybrid_kv_specs(
        num_mamba=37,
        num_attn=26,
        block_size=896,
        page_size_padded=917504,
        num_spec=3,
        num_draft_attn=2,
    )
    short_groups = Qwen4ExpForCausalLM.get_kv_cache_groups(
        short_config, dict(short_specs)
    )
    assert [len(group.layer_names) for group in short_groups] == [37, 26]

    # When attention outnumbers Mamba, keep one unsplit attention group.
    attn_heavy_config = _kv_grouping_vllm_config(max_model_len=262144, num_spec=3)
    attn_heavy_specs = _hybrid_kv_specs(
        num_mamba=2,
        num_attn=6,
        block_size=896,
        page_size_padded=917504,
        num_spec=3,
    )
    attn_heavy_groups = Qwen4ExpForCausalLM.get_kv_cache_groups(
        attn_heavy_config, dict(attn_heavy_specs)
    )
    assert [len(group.layer_names) for group in attn_heavy_groups] == [2, 6]

    # Exact cost tie: 3 Mamba + 2 attention at max_model_len=5376 (6 blocks/req
    # each) gives 36 layer-blocks for both group_size=3 and group_size=2; ties
    # break toward the larger group size (fewer groups).
    tie_config = _kv_grouping_vllm_config(max_model_len=5376, num_spec=3)
    tie_specs = _hybrid_kv_specs(
        num_mamba=3,
        num_attn=2,
        block_size=896,
        page_size_padded=917504,
        num_spec=3,
    )
    tie_groups = Qwen4ExpForCausalLM.get_kv_cache_groups(tie_config, dict(tie_specs))
    assert [len(group.layer_names) for group in tie_groups] == [3, 2]


def test_kv_cache_grouping_delegates_uniform_and_disabled_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty, hidden-state, uniform, disabled, and unequal-page specs delegate."""
    base_specs = _hybrid_kv_specs(
        num_mamba=37,
        num_attn=26,
        block_size=896,
        page_size_padded=917504,
        num_spec=3,
    )
    k3_config = _kv_grouping_vllm_config(max_model_len=262144, num_spec=3)
    assert Qwen4ExpForCausalLM.get_kv_cache_groups(k3_config, {}) == (
        get_kv_cache_groups(k3_config, {})
    )

    hidden_state_specs: dict[str, KVCacheSpec] = {
        **base_specs,
        "hidden_state": HiddenStateCacheSpec(
            block_size=896,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float8_e4m3fn,
            page_size_padded=917504,
        ),
    }
    assert Qwen4ExpForCausalLM.get_kv_cache_groups(
        k3_config, dict(hidden_state_specs)
    ) == get_kv_cache_groups(k3_config, dict(hidden_state_specs))

    uniform_specs = {
        name: spec
        for name, spec in base_specs.items()
        if isinstance(spec, FullAttentionSpec)
    }
    assert Qwen4ExpForCausalLM.get_kv_cache_groups(
        k3_config, dict(uniform_specs)
    ) == get_kv_cache_groups(k3_config, dict(uniform_specs))

    # Distinct same-type attention geometries with the same padded page size
    # bypass is_kv_cache_spec_uniform and must hit UniformTypeKVCacheSpecs.
    uniform_type_specs: dict[str, KVCacheSpec] = {
        "model.layers.0.self_attn": FullAttentionSpec(
            block_size=896,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float8_e4m3fn,
            page_size_padded=917504,
        ),
        "model.layers.1.self_attn": FullAttentionSpec(
            block_size=896,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            page_size_padded=917504,
        ),
    }
    assert not is_kv_cache_spec_uniform(uniform_type_specs)
    assert UniformTypeKVCacheSpecs.from_specs(uniform_type_specs) is not None
    assert Qwen4ExpForCausalLM.get_kv_cache_groups(
        k3_config, dict(uniform_type_specs)
    ) == get_kv_cache_groups(k3_config, dict(uniform_type_specs))

    # With the hybrid manager off, vLLM cannot promote Mamba and attention specs
    # to one type; match the TPU runtime behavior without leaking global patches.
    original_promote = kv_cache_planning._promote_local_kv_cache_specs

    def _promote_without_raising(
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> dict[str, KVCacheSpec]:
        try:
            return original_promote(kv_cache_spec)
        except ValueError:
            return kv_cache_spec

    monkeypatch.setattr(
        kv_cache_planning,
        "_promote_local_kv_cache_specs",
        _promote_without_raising,
    )
    disabled_config = _kv_grouping_vllm_config(
        max_model_len=262144, num_spec=3, disable_hybrid=True
    )
    assert Qwen4ExpForCausalLM.get_kv_cache_groups(
        disabled_config, dict(base_specs)
    ) == get_kv_cache_groups(disabled_config, dict(base_specs))

    unequal_page_size_specs = _hybrid_kv_specs(
        num_mamba=37,
        num_attn=26,
        block_size=896,
        page_size_padded=None,
        num_spec=3,
    )
    assert Qwen4ExpForCausalLM.get_kv_cache_groups(
        k3_config, dict(unequal_page_size_specs)
    ) == get_kv_cache_groups(k3_config, dict(unequal_page_size_specs))


def test_kv_cache_grouping_keeps_distinct_attention_specs_separate() -> None:
    """Attention specs with equal page sizes may require different groups."""
    config = _kv_grouping_vllm_config(max_model_len=262144, num_spec=3)
    mamba_specs = _hybrid_kv_specs(
        num_mamba=37,
        num_attn=0,
        block_size=896,
        page_size_padded=917504,
        num_spec=3,
    )
    main_spec = FullAttentionSpec(
        block_size=896,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float8_e4m3fn,
        page_size_padded=917504,
    )
    other_spec = FullAttentionSpec(
        block_size=896,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        page_size_padded=917504,
    )
    unrelated_spec: dict[str, KVCacheSpec] = {
        **mamba_specs,
        **{f"model.layers.{i}.self_attn.attn": main_spec for i in range(13)},
        **{f"model.layers.{i + 13}.self_attn": other_spec for i in range(12)},
    }
    unrelated_groups = Qwen4ExpForCausalLM.get_kv_cache_groups(
        config, dict(unrelated_spec)
    )
    assert [len(group.layer_names) for group in unrelated_groups] == [
        13,
        12,
        12,
        13,
        12,
    ]


@pytest.mark.usefixtures("fake_sublayers")
def test_ple_state_cache_step_k0_masks_padding_and_invalid_prefill_ckpts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At K=0, zero-token rows and invalid/null prefill checkpoints are skipped."""
    _set_tp(monkeypatch, 0, 1)
    vllm_config = _model_vllm_config(_text_config(**_PLE))
    vllm_config.cache_config.block_size = 800
    model = qwen4_model.Qwen4ExpModel(vllm_config=vllm_config, prefix="model")
    ple_cache = model.layers[0].ple_cache
    assert ple_cache is not None
    ple_cache.kv_cache = (torch.zeros((40, 400, 1, 4, 256), dtype=torch.uint8),)

    # Req 0: valid prefill ckpt (off=2 < qlen=4, block=25)
    # Req 1: unset offset 0 with real block -> skipped (-1)
    # Req 2: out-of-range offset == qlen -> skipped (-1)
    # Req 3: active row with null state/prefill block 0 -> write & ckpt skipped (-1)
    # Req 4: padded row with stale seq_lens and stale state block 19 -> masked
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4, 8, 12, 16, 16], dtype=torch.int32),
        seq_lens=torch.tensor([4, 10, 4, 4, 99], dtype=torch.int32),
        mamba_state_indices=torch.tensor([5, 6, 7, 0, 19], dtype=torch.int32),
        mamba_ckpt_indices=None,
        mamba_slot_read_offsets=None,
        mamba_request_distribution=None,
        mamba_prefill_ckpt_offsets=torch.tensor([2, 0, 4, 2, 0], dtype=torch.int32),
        mamba_prefill_ckpt_indices=torch.tensor([25, 26, 27, 0, -1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen4_exp.layers.ple.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={ple_cache.prefix: metadata}),
    )
    step = ple_cache.step(torch.zeros((16, HC * HIDDEN)))
    assert step.pages_per_block == 2
    assert torch.equal(
        step.block_ids, torch.tensor([5, 6, 7, 0, 19], dtype=torch.int32)
    )
    assert step.write_block_ids is not None
    assert torch.equal(
        step.write_block_ids, torch.tensor([5, 6, 7, -1, -1], dtype=torch.int32)
    )
    assert torch.equal(
        step.has_history, torch.tensor([False, True, False, False, False])
    )
    assert step.checkpoint_block_ids is not None
    assert step.checkpoint_offsets is not None
    assert torch.equal(
        step.checkpoint_block_ids, torch.tensor([25, -1, -1, -1, -1], dtype=torch.int32)
    )
    assert torch.equal(
        step.checkpoint_offsets, torch.tensor([2, 0, 0, 0, 0], dtype=torch.int32)
    )
    vllm_config.cache_config.block_size = 500
    with pytest.raises(ValueError, match="must divide block_size"):
        ple_cache.step(torch.zeros((16, HC * HIDDEN)))


@pytest.mark.usefixtures("fake_sublayers")
def test_ple_state_cache_step_mtp_with_prefill_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MTP step builds read_blocks, write_block_ids=-1, and [R, K+2] ckpts."""
    _set_tp(monkeypatch, 0, 1)
    vllm_config = _model_vllm_config(_text_config(**_PLE))
    vllm_config.cache_config.block_size = 400
    model = qwen4_model.Qwen4ExpModel(vllm_config=vllm_config, prefix="model")
    ple_cache = model.layers[0].ple_cache
    assert ple_cache is not None
    ple_cache.kv_cache = (torch.zeros((40, 400, 1, 4, 256), dtype=torch.uint8),)

    slot_read_offsets = torch.zeros(16, dtype=torch.int32)
    slot_read_offsets[3] = 2
    slot_read_offsets[7] = 0
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4, 14, 18, 18], dtype=torch.int32),
        seq_lens=torch.tensor([8, 10, 4, 99], dtype=torch.int32),
        mamba_state_indices=torch.tensor([3, 7, 9, 0], dtype=torch.int32),
        mamba_ckpt_indices=torch.tensor(
            [
                [10, 11, 12, 13],
                [20, 21, 22, 23],
                [30, 31, 32, 33],
                [0, 0, 0, 0],
            ],
            dtype=torch.int32,
        ),
        mamba_slot_read_offsets=slot_read_offsets,
        mamba_request_distribution=torch.tensor([1, 1, 3], dtype=torch.int32),
        mamba_prefill_ckpt_offsets=torch.tensor([0, 6, 2, 0], dtype=torch.int32),
        mamba_prefill_ckpt_indices=torch.tensor([-1, 35, 0, -1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen4_exp.layers.ple.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={ple_cache.prefix: metadata}),
    )
    step = ple_cache.step(torch.zeros((18, HC * HIDDEN)))
    assert torch.equal(step.block_ids, torch.tensor([12, 20, 30, 0], dtype=torch.int32))
    assert step.write_block_ids is not None
    assert torch.equal(
        step.write_block_ids, torch.tensor([-1, -1, -1, -1], dtype=torch.int32)
    )
    assert torch.equal(step.has_history, torch.tensor([True, False, False, False]))
    assert step.checkpoint_block_ids is not None
    assert step.checkpoint_offsets is not None
    assert torch.equal(
        step.checkpoint_block_ids,
        torch.tensor(
            [
                [-1, 10, 11, 12, 13],
                [35, 20, -1, -1, -1],
                [-1, 30, -1, -1, -1],
                [-1, -1, -1, -1, -1],
            ],
            dtype=torch.int32,
        ),
    )
    assert torch.equal(
        step.checkpoint_offsets,
        torch.tensor(
            [
                [0, 1, 2, 3, 4],
                [6, 10, 10, 10, 10],
                [0, 4, 4, 4, 4],
                [0, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        ),
    )
