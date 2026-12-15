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
"""Unit tests for the TPU Reflection Beam model.

Covers registration, the config checks, checkpoint loading, the decoder-stack
wiring and the pure PyTorch ops, on CPU and on TPU.
"""

import functools
import hashlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.models.beam.nvidia.model import BeamModel as UpstreamBeamModel
from vllm.models.beam.nvidia.model import (
    _depth_scaled_coeffs as upstream_depth_scaled_coeffs,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.beam import BeamConfig
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_torchtpu.models.beam.model as beam_model
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    VllmCompressedTensorsConfig,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.beam import ops
from vllm_torchtpu.models.beam.config import TPUBeamConfig
from vllm_torchtpu.models.beam.dflash2 import DFlash2BeamForCausalLM
from vllm_torchtpu.models.beam.model import BeamForCausalLM, _depth_scaled_coeffs
from vllm_torchtpu.spec_decode import dflash2_architectures

BF16, FP32, FP8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn

# The fields of the released Beam-1.0-501B-A23B config.json.
RELEASED_CONFIG = dict(
    vocab_size=151936,
    hidden_size=5120,
    intermediate_size=20480,
    num_hidden_layers=52,
    num_attention_heads=48,
    num_key_value_heads=8,
    head_dim=128,
    hidden_act="silu",
    max_position_embeddings=1048576,
    rms_norm_eps=1e-06,
    tie_word_embeddings=False,
    rope_parameters={
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": None,
    },
    sliding_window=512,
    # Five sliding layers per full one, then three sliding and one full: 52.
    layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 8
    + ["sliding_attention"] * 3
    + ["full_attention"],
    mlp_layer_types=["dense"] * 3 + ["sparse"] * 49,
    moe_intermediate_size=2560,
    num_experts_per_tok=8,
    num_experts=256,
    norm_topk_prob=True,
    n_group=8,
    topk_group=4,
    routed_scaling_factor=2.5,
    final_logit_softcapping=30.0,
)

# The fields of the released Beam-1.0-501B-A23B-DFlash2 drafter config.json.
RELEASED_DRAFTER_CONFIG = dict(
    vocab_size=151936,
    hidden_size=5120,
    intermediate_size=17408,
    num_hidden_layers=5,
    num_attention_heads=40,
    num_key_value_heads=8,
    head_dim=128,
    max_position_embeddings=1048576,
    rms_norm_eps=1e-6,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    is_causal=False,
    layer_types=["sliding_attention"] * 5,
    sliding_window=4096,
    dflash_config=dict(
        block_size=16,
        mask_token_id=151935,
        final_logit_softcapping=30.0,
        target_layer_ids=[4, 16, 28, 40, 46],
        selector_rank=256,
        selector_top_k=16,
        conv_kernel_size=2,
        conv_group_size=16,
    ),
)

# Op-test heads: 6 Q heads and 1 K / V head of 128 channels.
HEAD_DIM, Q_HEADS = 128, 6
EPS, SOFTCAP = 1e-6, 30.0
# A two-layer Beam small enough to build and load on the host.
TINY_CONFIG = dict(
    vocab_size=256, hidden_size=128, intermediate_size=256, moe_intermediate_size=256,
    num_hidden_layers=2, num_attention_heads=16, num_key_value_heads=8, head_dim=16,
    num_experts=16, num_experts_per_tok=4, rms_norm_eps=EPS,
    layer_types=["sliding_attention", "full_attention"],
    mlp_layer_types=["dense", "sparse"],
)  # fmt: skip
# Positions up to the last of the released max_position_embeddings.
SSMAX_POSITIONS = [0, 1, 15, 2047, 2048, 16384, 100000, 1048575]


def test_beam_resolves_to_this_package():
    """BeamForCausalLM and DFlash2BeamDraftModel resolve to this package."""
    register_model_directories()
    assert ModelRegistry.models["BeamForCausalLM"].load_model_cls() is BeamForCausalLM
    assert (
        ModelRegistry.models["DFlash2BeamDraftModel"].load_model_cls()
        is DFlash2BeamForCausalLM
    )
    assert MODELS_CONFIG_MAP["BeamForCausalLM"] is TPUBeamConfig


UNSUPPORTED_FLAGS = (
    "TPU_MOE_SEQUENCE_PARALLEL",
    "VLLM_TPU_BLOCK_MAJOR_KV",
    "TPU_GREEDY_TOP_TOKENS",
)


@pytest.fixture
def clean_check_flags(monkeypatch):
    """Unsets the TPU flags the config checks reject."""
    for name in UNSUPPORTED_FLAGS:
        monkeypatch.delenv(name, raising=False)


_PARALLEL_DEFAULTS = dict(
    tensor_parallel_size=8,
    pipeline_parallel_size=1,
    prefill_context_parallel_size=1,
    decode_context_parallel_size=1,
    enable_eplb=False,
)


def _config_for_checks(
    dtype=BF16, speculative_config=None, lora_config=None, **overrides
):
    """A VllmConfig stand-in: the released Beam config, no extra features.

    ``overrides`` set parallel_config fields, or else BeamConfig fields.
    """
    parallel = {
        key: overrides.pop(key, value) for key, value in _PARALLEL_DEFAULTS.items()
    }
    hf_config = BeamConfig(**{**RELEASED_CONFIG, **overrides})
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, dtype=dtype),
        parallel_config=SimpleNamespace(**parallel),
        speculative_config=speculative_config,
        lora_config=lora_config,
        # As arg_utils fills it from the model's sliding_window.
        cache_config=SimpleNamespace(sliding_window=hf_config.sliding_window),
    )


def test_config_accepts_released_model(clean_check_flags):
    config = _config_for_checks()
    assert config.cache_config.sliding_window is not None
    TPUBeamConfig.verify_and_update_config(config)
    # The full-attention layers must not inherit the window.
    assert config.cache_config.sliding_window is None


_LINEAR_ROPE = {"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0}
REJECTED_CONFIGS = {  # id: (overrides, error match)
    "dtype": ({"dtype": torch.float16}, "--dtype bfloat16"),
    "lora": ({"lora_config": object()}, "--enable-lora"),
    "pp": ({"pipeline_parallel_size": 2}, "--pipeline-parallel-size 1"),
    "pcp": ({"prefill_context_parallel_size": 2}, "context parallelism"),
    "dcp": ({"decode_context_parallel_size": 2}, "context parallelism"),
    "eplb": ({"enable_eplb": True}, "--enable-eplb"),
    # Divides the 48 Q heads but not the 8 KV heads.
    "tp": ({"tensor_parallel_size": 3}, r"use one of \[1, 2, 4, 8\], got 3"),
    "hidden_act": ({"hidden_act": "gelu"}, "hidden_act='silu'"),
    "rope_type": ({"rope_parameters": _LINEAR_ROPE}, "rope_type='default'"),
    "tied_embeddings": ({"tie_word_embeddings": True}, "tie_word_embeddings=False"),
}


@pytest.mark.parametrize(
    "overrides,match", REJECTED_CONFIGS.values(), ids=REJECTED_CONFIGS.keys()
)
def test_config_rejects_unsupported(clean_check_flags, overrides, match):
    """Rejected when the config is built, before any worker starts."""
    with pytest.raises(NotImplementedError, match=match):
        TPUBeamConfig.verify_and_update_config(_config_for_checks(**overrides))


def _dflash2_spec(*, hf_overrides=None, hf_remove=(), **overrides):
    hf = {
        **RELEASED_DRAFTER_CONFIG,
        "dflash_config": dict(RELEASED_DRAFTER_CONFIG["dflash_config"]),
    }
    if hf_overrides:
        hf.update(hf_overrides)
    for key in hf_remove:
        hf.pop(key, None)
    spec = dict(
        method="dflash",
        num_speculative_tokens=7,
        draft_tensor_parallel_size=None,
        draft_model_config=SimpleNamespace(
            architectures=["DFlash2BeamDraftModel"],
            hf_config=SimpleNamespace(**hf),
        ),
    )
    spec.update(overrides)
    return SimpleNamespace(**spec)


@pytest.mark.parametrize(
    ("tp_size", "draft_tp", "num_speculative_tokens"),
    [(1, None, 7), (1, 1, 7), (8, None, 7), (2, 2, 7), (8, None, 15)],
    ids=["tp1", "tp1-explicit-draft-tp", "tp8", "tp2", "n15"],
)
def test_config_admits_dflash2(
    clean_check_flags, tp_size, draft_tp, num_speculative_tokens
):
    config = _config_for_checks(
        tensor_parallel_size=tp_size,
        speculative_config=_dflash2_spec(
            draft_tensor_parallel_size=draft_tp,
            num_speculative_tokens=num_speculative_tokens,
        ),
    )
    TPUBeamConfig.verify_and_update_config(config)
    assert config.cache_config.sliding_window is None


@pytest.mark.parametrize(
    ("spec", "overrides", "exc", "match"),
    [
        pytest.param(
            _dflash2_spec(
                draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"])
            ),
            {},
            NotImplementedError,
            "supports only the DFlash2 drafter",
            id="other-arch",
        ),
        pytest.param(
            _dflash2_spec(
                draft_model_config=SimpleNamespace(
                    architectures=["DFlash2BeamDraftModel", "DFlash2DraftModel"]
                )
            ),
            {},
            NotImplementedError,
            "supports only the DFlash2 drafter",
            id="mixed-arch",
        ),
        pytest.param(
            _dflash2_spec(method="eagle3"),
            {},
            NotImplementedError,
            "supports only the DFlash2 drafter",
            id="other-method",
        ),
        pytest.param(
            _dflash2_spec(num_speculative_tokens=16),
            {},
            NotImplementedError,
            "use 15 or fewer",
            id="n16",
        ),
        pytest.param(
            _dflash2_spec(draft_model_config=None),
            {},
            NotImplementedError,
            "supports only the DFlash2 drafter",
            id="no-draft-config",
        ),
        pytest.param(
            _dflash2_spec(
                hf_overrides={
                    "dflash_config": {
                        "block_size": 16,
                        "target_layer_ids": [4, 52],
                    }
                }
            ),
            {},
            ValueError,
            r"target layers \[52\]",
            id="target-layer",
        ),
        pytest.param(
            _dflash2_spec(
                hf_overrides={
                    "dflash_config": {
                        "block_size": 16,
                        "target_layer_ids": [4, -1],
                    }
                }
            ),
            {},
            ValueError,
            r"target layers \[-1\]",
            id="target-layer-negative",
        ),
        pytest.param(
            _dflash2_spec(
                hf_overrides={"dflash_config": {"target_layer_ids": [4, 16]}}
            ),
            {},
            ValueError,
            "block_size",
            id="missing-block-size",
        ),
        pytest.param(
            _dflash2_spec(
                hf_overrides={
                    "dflash_config": {"block_size": 1, "target_layer_ids": [4, 16]}
                }
            ),
            {},
            ValueError,
            "block_size",
            id="block-size-too-small",
        ),
        pytest.param(
            _dflash2_spec(
                hf_overrides={
                    "dflash_config": {
                        "block_size": True,
                        "target_layer_ids": [4, 16],
                    }
                }
            ),
            {},
            ValueError,
            "block_size",
            id="block-size-bool",
        ),
        pytest.param(
            _dflash2_spec(hf_remove=("dflash_config",)),
            {},
            ValueError,
            "target_layer_ids",
            id="missing-dflash-config",
        ),
        pytest.param(
            _dflash2_spec(hf_overrides={"dflash_config": {"target_layer_ids": []}}),
            {},
            ValueError,
            "target_layer_ids",
            id="empty-target-layers",
        ),
        pytest.param(
            _dflash2_spec(draft_tensor_parallel_size=1),
            {},
            NotImplementedError,
            "leave draft_tensor_parallel_size unset or set it to 8",
            id="draft-tp1",
        ),
        pytest.param(
            _dflash2_spec(draft_tensor_parallel_size=2),
            {},
            NotImplementedError,
            "leave draft_tensor_parallel_size unset or set it to 8",
            id="draft-tp2",
        ),
        pytest.param(
            # TP=3 divides neither target (8 KV) nor draft (8 KV) heads:
            # _check_parallelism fires before _check_speculative.
            _dflash2_spec(),
            {"tensor_parallel_size": 3},
            NotImplementedError,
            r"use one of \[1, 2, 4, 8\], got 3",
            id="target-tp-before-draft",
        ),
        pytest.param(
            # TP=4 divides the target's 8 KV heads, so the drafter check fires.
            _dflash2_spec(
                hf_overrides={"num_attention_heads": 10, "num_key_value_heads": 2}
            ),
            {"tensor_parallel_size": 4},
            NotImplementedError,
            r"tensor_parallel_size in \[1, 2\]",
            id="draft-tp-divisibility",
        ),
        pytest.param(
            # TP=4 divides the drafter's 4 KV heads, exercising the Q-head check.
            _dflash2_spec(
                hf_overrides={"num_attention_heads": 10, "num_key_value_heads": 4}
            ),
            {"tensor_parallel_size": 4},
            NotImplementedError,
            r"tensor_parallel_size in \[1, 2\]",
            id="draft-q-head-tp-divisibility",
        ),
        pytest.param(
            _dflash2_spec(hf_overrides={"is_causal": True}),
            {},
            ValueError,
            "must be non-causal",
            id="draft-causal",
        ),
        pytest.param(
            _dflash2_spec(hf_remove=("is_causal",)),
            {},
            ValueError,
            "must be non-causal",
            id="draft-missing-is-causal",
        ),
        pytest.param(
            _dflash2_spec(hf_overrides={"layer_types": []}),
            {},
            ValueError,
            "non-empty layer_types",
            id="draft-empty-layer-types",
        ),
        pytest.param(
            _dflash2_spec(
                hf_overrides={"layer_types": ["sliding_attention", "full_attention"]}
            ),
            {},
            ValueError,
            "sliding_attention",
            id="draft-full-attn",
        ),
        pytest.param(
            _dflash2_spec(hf_overrides={"sliding_window": None}),
            {},
            ValueError,
            '"use_sliding_window": true',
            id="draft-window-none",
        ),
        pytest.param(
            _dflash2_spec(hf_overrides={"rope_parameters": _LINEAR_ROPE}),
            {},
            NotImplementedError,
            "default RoPE",
            id="draft-rope-type",
        ),
    ],
)
def test_config_rejects_unsupported_speculative(
    clean_check_flags, spec, overrides, exc, match
):
    with pytest.raises(exc, match=match):
        TPUBeamConfig.verify_and_update_config(
            _config_for_checks(speculative_config=spec, **overrides)
        )


def test_config_rejects_other_models_served_drafter(clean_check_flags, monkeypatch):
    """A DFlash2 drafter served for another model still fails Beam's gate."""
    monkeypatch.setitem(
        dflash2_architectures.SERVED_DFLASH2_DRAFT_TARGET_ARCHITECTURES,
        "DFlash2OtherDraftModel",
        "OtherForCausalLM",
    )
    monkeypatch.setattr(
        dflash2_architectures,
        "SERVED_DFLASH2_DRAFT_ARCHITECTURES",
        dflash2_architectures.SERVED_DFLASH2_DRAFT_ARCHITECTURES
        | {"DFlash2OtherDraftModel"},
    )
    spec = _dflash2_spec(
        draft_model_config=SimpleNamespace(architectures=["DFlash2OtherDraftModel"])
    )
    with pytest.raises(NotImplementedError, match="supports only the DFlash2 drafter"):
        TPUBeamConfig.verify_and_update_config(
            _config_for_checks(speculative_config=spec)
        )


@pytest.mark.parametrize("flag", UNSUPPORTED_FLAGS)
def test_config_rejects_unsupported_flag(clean_check_flags, monkeypatch, flag):
    monkeypatch.setenv(flag, "1")
    with pytest.raises(NotImplementedError, match=f"unset {flag}"):
        TPUBeamConfig.verify_and_update_config(_config_for_checks())


@pytest.mark.parametrize("is_attention", [True, False], ids=["attention", "mlp"])
def test_depth_scaled_coeffs_match_upstream(is_attention):
    """The copied residual coefficients equal upstream's on all 52 released layers."""
    for layer_id in range(52):
        assert _depth_scaled_coeffs(layer_id, is_attention) == (
            upstream_depth_scaled_coeffs(layer_id, is_attention)
        )


def test_weights_mapper_matches_upstream():
    """The copied mapper equals upstream's merged QKV + gate mapper at TP=8."""
    config = BeamConfig(**RELEASED_CONFIG)
    upstream = UpstreamBeamModel.get_weights_mapper(config, tp_size=8)
    assert BeamForCausalLM.hf_to_vllm_mapper == upstream


# The quantization_config of Beam-1.0-501B-A23B-FP8 (revision 077872da), without
# its null and bookkeeping fields.
_FP8_TENSORS = dict(num_bits=8, symmetric=True, type="float")
FP8_QUANTIZATION_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "config_groups": {
        "FP8_DYNAMIC": {
            "targets": ["Linear"],
            "weights": dict(_FP8_TENSORS, dynamic=False, strategy="channel"),
            "input_activations": dict(_FP8_TENSORS, dynamic=True, strategy="token"),
        }
    },
    "ignore": ["lm_head", "model.embed_tokens", "re:.*mlp\\.gate$"],
}


def _checkpoint_tensors(config: BeamConfig, *, fp8: bool):
    """Yields (name, shape, dtype) of every tensor of a Beam checkpoint.

    FP8 checkpoints hold e4m3 linear weights with a bf16 scale per output row.
    """
    hidden, head_dim, experts = config.hidden_size, config.head_dim, config.num_experts
    q_size = config.num_attention_heads * head_dim
    kv_size = config.num_key_value_heads * head_dim
    weight_dtype = FP8 if fp8 else BF16

    def linears(prefix, *projs):
        for proj, out_size, in_size in projs:
            yield f"{prefix}.{proj}_proj.weight", (out_size, in_size), weight_dtype
            if fp8:
                yield f"{prefix}.{proj}_proj.weight_scale", (out_size, 1), BF16

    yield "model.embed_tokens.weight", (config.vocab_size, hidden), BF16
    yield "model.norm.weight", (hidden,), BF16
    yield "lm_head.weight", (config.vocab_size, hidden), BF16
    for layer, mlp_type in enumerate(config.mlp_layer_types):
        prefix = f"model.layers.{layer}"
        for norm in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            yield f"{prefix}.{norm}_layernorm.weight", (hidden,), BF16
        attn = f"{prefix}.self_attn"
        yield from linears(
            attn,
            ("q", q_size, hidden),
            ("k", kv_size, hidden),
            ("v", kv_size, hidden),
            ("gate", q_size, hidden),
            ("o", hidden, q_size),
        )
        yield f"{attn}.gate_bias", (config.num_attention_heads,), BF16
        yield f"{attn}.q_norm.weight", (head_dim,), BF16
        yield f"{attn}.k_norm.weight", (head_dim,), BF16
        if mlp_type == "dense":
            mlps, size = [f"{prefix}.mlp"], config.intermediate_size
        else:
            yield f"{prefix}.mlp.gate.weight", (experts, hidden), FP32
            yield f"{prefix}.mlp.gate.e_score_correction_bias", (experts,), FP32
            mlps = [f"{prefix}.mlp.experts.{e}" for e in range(experts)]
            size = config.moe_intermediate_size
        for mlp in mlps:
            yield from linears(
                mlp,
                ("gate", size, hidden),
                ("up", size, hidden),
                ("down", hidden, size),
            )


@pytest.mark.parametrize(
    "fp8,count,digest",
    [
        (False, 38366, "9161379b68290704feb12d19059067bb3517578c734bce86faa83674ed06e75d"),  # noqa: E501
        (True,  76267, "ee4b6ffe4fcb9af2b76104d924dc60fe1fcfd88604af241bbed78f80399fc4a1"),  # noqa: E501
    ],
    ids=["bf16", "fp8"],
)  # fmt: skip
def test_checkpoint_tensors_match_released_index(fp8, count, digest):
    """``_checkpoint_tensors`` names exactly the released checkpoint's tensors.

    The digests are sha256("\\n".join(sorted(index["weight_map"]))) of the
    model.safetensors.index.json of reflection/Beam-1.0-501B-A23B and
    Beam-1.0-501B-A23B-FP8 (rev 077872da). Without this, the load test's names
    would only echo the model's own.
    """
    config = BeamConfig(**RELEASED_CONFIG)
    names = sorted(name for name, _, _ in _checkpoint_tensors(config, fp8=fp8))
    assert len(names) == count
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == digest


@pytest.fixture
def load_beam(monkeypatch, request):
    """Builds BeamForCausalLM on the host and loads tensors into it at TP ``tp``."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")  # A CPU (gloo) group, after the patch.
    monkeypatch.setattr(beam_model, "Attention", lambda *args, **kwargs: nn.Identity())

    def load(config, tensors, *, fp8, device, tp=(0, 1)):
        rank, size = tp
        monkeypatch.setattr(
            parallel_state, "_TP", SimpleNamespace(rank_in_group=rank, world_size=size)
        )
        vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vllm_config.model_config = SimpleNamespace(
            hf_config=config, max_model_len=4096, dtype=BF16, head_dtype=None
        )
        vllm_config.compilation_config.mode = CompilationMode.NONE
        if fp8:
            vllm_config.quant_config = VllmCompressedTensorsConfig.from_config(
                FP8_QUANTIZATION_CONFIG
            )
            # Mirrors VllmConfig._set_quant_config / set_configs on TPU quant classes.
            for cls in (VllmCompressedTensorsConfig, VllmFp8Config):
                monkeypatch.setattr(cls, "vllm_config", vllm_config, raising=False)
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(BF16),
            torch.device(device),
        ):
            model = BeamForCausalLM(vllm_config=vllm_config)
        with set_current_vllm_config(vllm_config):
            loaded = model.load_weights(tensors)
        return model, loaded

    return load


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_released_checkpoint_loads_into_every_parameter(load_beam, fp8):
    """Every released tensor loads into the full-size meta model, filling it."""
    config = BeamConfig(**RELEASED_CONFIG)
    tensors = (
        (name, torch.zeros(shape, dtype=dtype, device="meta"))
        for name, shape, dtype in _checkpoint_tensors(config, fp8=fp8)
    )
    model, loaded = load_beam(config, tensors, fp8=fp8, device="meta")
    assert loaded == {name for name, _ in model.named_parameters()}
    # The router is upstream's fp32 GateLinear, with one fp32 row per expert.
    gates = [
        module.gate
        for module in model.modules()
        if isinstance(module, beam_model.BeamSparseMoeBlock)
    ]
    assert gates
    for gate in gates:
        assert isinstance(gate, GateLinear)
        assert gate.weight.dtype == FP32
        assert gate.weight.shape == (config.num_experts, config.hidden_size)


def _tp_shard(full, shard, sections, rank, size):
    """The slice of TP=1 ``full`` that ``rank`` holds, per merged-layer section."""
    dims = [d for d in range(full.ndim) if full.shape[d] != shard.shape[d]]
    if not dims:
        return full
    (dim,) = dims
    parts = full.split(sections, dim) if sections else (full,)
    return torch.cat([part.chunk(size, dim)[rank] for part in parts], dim)


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_attention_and_mlp_weights_shard_across_tp_ranks(load_beam, fp8):
    """At TP=8 (one KV head per rank), attention and MLP weights slice the TP=1 ones."""
    size = 8
    config = BeamConfig(**{**RELEASED_CONFIG, **TINY_CONFIG})
    generator = torch.Generator().manual_seed(0)
    tensors = [
        (name, torch.randn(shape, generator=generator).to(dtype))
        for name, shape, dtype in _checkpoint_tensors(config, fp8=fp8)
    ]
    full_model, _ = load_beam(config, tensors, fp8=fp8, device="cpu")
    full_params = dict(full_model.named_parameters())
    for rank in range(size):
        model, _ = load_beam(config, tensors, fp8=fp8, device="cpu", tp=(rank, size))
        for name, module in model.named_modules():
            if not isinstance(module, (beam_model.BeamAttention, beam_model.BeamMLP)):
                continue
            for param_name, shard in module.named_parameters():
                owner = module.get_submodule(param_name.rpartition(".")[0])
                sections = getattr(owner, "output_sizes", None)
                full_param = full_params[f"{name}.{param_name}"]
                # Every projection weight is split; only norms are replicated.
                assert (
                    not param_name.endswith("proj.weight")
                    or shard.shape != full_param.shape
                )
                expected = _tp_shard(full_param, shard, sections, rank, size)
                assert torch.equal(shard.float(), expected.float()), (name, param_name)
    assert (
        model.model.layers[0].self_attn.gate_bias.numel()
        == config.num_attention_heads // size
    )


@torch.no_grad()
def test_aux_hidden_states_capture_the_residual_stream(monkeypatch):
    """Aux index 0 is the embedding, index i the residual stream after layer i-1."""
    for name in ("BeamAttention", "BeamMLP", "BeamSparseMoeBlock"):
        monkeypatch.setattr(beam_model, name, _StubSublayer)
    for name in ("VocabParallelEmbedding", "ParallelLMHead"):
        monkeypatch.setattr(beam_model, name, _StubEmbedding)
    config = BeamConfig(
        **{
            **TINY_CONFIG,
            "num_hidden_layers": 3,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse", "dense"],
        }
    )
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(hf_config=config, head_dtype=None)
    vllm_config.compilation_config.mode = CompilationMode.NONE
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(BF16):
        model = BeamForCausalLM(vllm_config=vllm_config)
    generator = torch.Generator().manual_seed(0)
    for param in model.parameters():
        scale = 1.0 if param.dim() == 1 else param.shape[-1] ** -0.5
        param.copy_(_randn(generator, *param.shape, scale=scale))
    input_ids = torch.randint(config.vocab_size, (9,), generator=generator)
    positions = torch.arange(9)

    with set_current_vllm_config(vllm_config):
        plain = model(input_ids, positions)
        model.set_aux_hidden_state_layers((3, 0, 2, 2))
        assert model.model.aux_hidden_state_layers == (0, 2, 3)
        hidden, aux = model(input_ids, positions)
        torch._dynamo.reset()
        compiled = torch.compile(
            model.model, backend="eager", fullgraph=True, dynamic=False
        )
        comp_hidden, comp_aux = compiled(input_ids, positions)

    # The residual streams, by a manual pass over the layers.
    inner = model.model
    eps = config.rms_norm_eps
    residual = inner.embed_input_ids(input_ids)
    streams = [residual]
    normalized = ops.beam_rms_norm(
        residual, inner.layers[0].input_layernorm.weight, eps
    )
    next_weights = [layer.input_layernorm.weight for layer in inner.layers[1:]]
    for layer, next_weight in zip(inner.layers, [*next_weights, inner.norm.weight]):
        residual, normalized = layer(positions, residual, normalized, next_weight)
        streams.append(residual)
    assert isinstance(plain, torch.Tensor)
    assert torch.equal(hidden, plain) and torch.equal(plain, normalized)
    assert torch.equal(comp_hidden, hidden)
    assert len(aux) == len(comp_aux) == 3
    for value, comp_value, reference in zip(
        aux, comp_aux, [streams[0], streams[2], streams[3]], strict=True
    ):
        assert torch.equal(value, reference) and torch.equal(comp_value, reference)

    with pytest.raises(ValueError, match=r"must lie in \[0, 3\].*got \[4\]"):
        model.set_aux_hidden_state_layers((0, 4))
    with pytest.raises(ValueError, match=r"must lie in \[0, 3\].*got \[-1\]"):
        model.set_aux_hidden_state_layers((-1,))

    model.set_aux_hidden_state_layers(())
    with set_current_vllm_config(vllm_config):
        reset_plain = model(input_ids, positions)
    assert isinstance(reset_plain, torch.Tensor)
    assert torch.equal(reset_plain, plain)


def _randn(generator, *shape, dtype=BF16, scale=1.0):
    return (torch.randn(*shape, generator=generator) * scale).to(dtype)


def _strided(generator, rows, cols, *, scale=1.0):
    """An unaligned ``[rows, cols]`` slice inside wider padded rows, like packed QKV."""
    row_padding = 64
    wide = _randn(generator, rows, cols + row_padding, scale=scale)
    return wide[:, 1 : cols + 1]


def _ref_rms(x, weight):
    normed = F.rms_norm(x.float(), (x.shape[-1],), eps=EPS)
    return (normed * weight.float()).to(x.dtype)


def _rms_norm_case(generator):
    x, weight = _strided(generator, 33, 513), _randn(generator, 513)
    return ops.beam_rms_norm, (x, weight, EPS), (_ref_rms(x, weight),)


def _norm_residual_norm_case(generator):
    x = _strided(generator, 33, 256)
    residual = _randn(generator, 33, 256)
    post_weight, next_weight = _randn(generator, 256), _randn(generator, 256)
    # Not powers of two, so rounding after each scale changes bits (1/sqrt(n)).
    scales = ops.ResidualScales(branch=3**-0.5, residual=(2 / 3) ** 0.5)

    def op(x, residual, post_weight, next_weight):
        return ops.beam_norm_residual_norm(
            x,
            residual,
            post_weight=post_weight,
            next_weight=next_weight,
            eps=EPS,
            scales=scales,
        )

    # Rounds after the post-norm affine, after each scale and after the add.
    scaled_branch = (_ref_rms(x, post_weight).float() * scales.branch).to(BF16)
    scaled_residual = (residual.float() * scales.residual).to(BF16)
    hidden = (scaled_branch.float() + scaled_residual.float()).to(BF16)
    args = (x, residual, post_weight, next_weight)
    return op, args, (hidden, _ref_rms(hidden, next_weight))


def _silu_mul_case(generator):
    x = _randn(generator, 33, 1024, scale=4.0)
    gate, up = x.float().chunk(2, -1)
    return ops.beam_silu_mul, (x,), ((F.silu(gate) * up).to(BF16),)


def _softcap_case(generator, cap=SOFTCAP):
    logits = _strided(generator, 8, 257, scale=90.0)
    # Upstream's _softcap_logits_kernel: one FP32 expression, rounded once.
    expected = (torch.tanh(logits.float() * (1.0 / cap)) * cap).to(BF16)
    return ops.beam_softcap_logits, (logits, cap), (expected,)


def _qk_inputs(generator, rows):
    """Q and K sliced from a packed QKV projection, and their norm weights."""
    qkv = _strided(generator, rows, (Q_HEADS + 2) * HEAD_DIM)
    q, k, _ = qkv.split((Q_HEADS * HEAD_DIM, HEAD_DIM, HEAD_DIM), -1)
    q_weight = _randn(generator, HEAD_DIM)
    k_weight = _randn(generator, HEAD_DIM)
    return q, k, q_weight, k_weight


def _head_rms(x, weight):
    return _ref_rms(x.unflatten(-1, (-1, HEAD_DIM)), weight).flatten(-2)


def _qk_norm(q, k, q_weight, k_weight, positions, rotary_emb):
    return ops.beam_qk_norm_rope(
        q,
        k,
        q_weight=q_weight,
        k_weight=k_weight,
        eps=EPS,
        positions=positions,
        rotary_emb=rotary_emb,
    )


def _qk_norm_rope_case(generator, *, cache_dtype=FP32):
    q, k, q_weight, k_weight = _qk_inputs(generator, 17)
    positions = torch.arange(17) * 3
    max_position = 51
    # Random angles rather than a RoPE schedule, so every channel pair differs.
    angle = torch.randn(max_position, HEAD_DIM // 2, generator=generator)
    cache = torch.cat((angle.cos(), angle.sin()), -1).to(cache_dtype)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        # Base is unused; cos_sin_cache is replaced below.
        rope = RotaryEmbedding(
            HEAD_DIM,
            HEAD_DIM,
            max_position,
            10000.0,
            is_neox_style=True,
            dtype=cache_dtype,
        )
    rope.cos_sin_cache = cache
    q_rotated, k_rotated = RotaryEmbedding.forward_static(
        positions, _head_rms(q, q_weight).float(), _head_rms(k, k_weight).float(),
        HEAD_DIM, HEAD_DIM, cache, True,
    )  # fmt: skip
    args = (q, k, q_weight, k_weight, positions, rope)
    return _qk_norm, args, (q_rotated.to(BF16), k_rotated.to(BF16))


def _qk_norm_ssmax_case(generator):
    q, k, q_weight, k_weight = _qk_inputs(generator, len(SSMAX_POSITIONS))
    positions = torch.tensor(SSMAX_POSITIONS, dtype=torch.int32)
    # Beam's SSMax: Q * (1 + (position + 1) / 2048) ** 0.1, here in float64.
    scale = torch.pow(1.0 + (positions.double() + 1.0) / 2048.0, 0.1).float()
    q_heads = _head_rms(q, q_weight).float().unflatten(-1, (Q_HEADS, HEAD_DIM))
    q_ref = (q_heads * scale[:, None, None]).to(BF16).flatten(-2)
    # K is normalized but never position-scaled.
    args = (q, k, q_weight, k_weight, positions, None)
    return _qk_norm, args, (q_ref, _head_rms(k, k_weight))


def _output_gate_case(generator):
    attn_output = _randn(generator, 17, Q_HEADS * HEAD_DIM)
    bias = _randn(generator, Q_HEADS)
    gate = _strided(generator, 17, Q_HEADS * HEAD_DIM, scale=8.0)
    heads = (17, Q_HEADS, HEAD_DIM)
    gate_logits = (gate.float().view(heads) + bias.float()[:, None]).to(BF16)
    gate_sigmoid = torch.sigmoid(gate_logits.float()).to(BF16)
    gated = attn_output.float().view(heads) * gate_sigmoid.float()
    args = (attn_output, gate, bias)
    return ops.beam_output_gate, args, (gated.flatten(-2).to(BF16),)


# (op, args, expected) in BF16, where the kernels' rounding points show.
OP_CASES = {
    "rms_norm": _rms_norm_case,
    "norm_residual_norm": _norm_residual_norm_case,
    "silu_mul": _silu_mul_case,
    "softcap": _softcap_case,
    "qk_norm_rope": _qk_norm_rope_case,
    "qk_norm_rope_bf16": functools.partial(_qk_norm_rope_case, cache_dtype=BF16),
    "qk_norm_ssmax": _qk_norm_ssmax_case,
    "output_gate": _output_gate_case,
}


def _as_tuple(output):
    return output if isinstance(output, tuple) else (output,)


@pytest.mark.parametrize("case", OP_CASES.values(), ids=OP_CASES.keys())
@torch.no_grad()
def test_beam_op_matches_reference(case):
    """Each op matches its fp32 reference and its rounding points, bit-exact."""
    op, args, expected = case(torch.Generator().manual_seed(0))
    rope = args[-1] if isinstance(args[-1], RotaryEmbedding) else None
    cache_dtype = rope.cos_sin_cache.dtype if rope is not None else None
    for value, reference in zip(_as_tuple(op(*args)), expected, strict=True):
        assert value.dtype == reference.dtype == BF16
        # Bit-exact: a dropped or extra rounding step changes some elements.
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    if rope is not None:
        assert rope.cos_sin_cache.dtype == cache_dtype


@torch.no_grad()
def test_softcap_logits_writes_in_place():
    """The softcap writes into its (strided) input and leaves the rest alone."""
    vocab, padded_vocab = 257, 264
    storage = _randn(torch.Generator().manual_seed(0), 8, padded_vocab, scale=90.0)
    padding = storage[:, vocab:].clone()
    logits = storage[:, :vocab]
    capped = (torch.tanh(logits.float() * (1.0 / SOFTCAP)) * SOFTCAP).to(BF16)
    assert ops.beam_softcap_logits(logits, SOFTCAP) is logits
    assert torch.equal(storage[:, :vocab], capped)
    assert torch.equal(storage[:, vocab:], padding)


class _StubSublayer(nn.Module):
    """Stands in for attention or an MLP: ``tanh`` of a fixed random linear."""

    def __init__(self, vllm_config, prefix):
        super().__init__()
        hidden = vllm_config.model_config.hf_config.hidden_size
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.positions = []

    def forward(self, *args):
        # Attention is called as (positions, x), the MLP as (x).
        *positions, x = args
        self.positions.extend(positions)
        return torch.tanh(self.proj(x))


class _StubEmbedding(nn.Embedding):
    """VocabParallelEmbedding without a TP group; ignores quant_config and prefix."""

    def __init__(self, vocab_size, hidden_size, **kwargs):
        super().__init__(vocab_size, hidden_size)


@torch.no_grad()
def test_model_matches_reference_decoder_stack(monkeypatch):
    """Two decoder layers with stubbed sublayers match an unfused reference.

    Covers what the op tests cannot: the depth-scaled coefficients of each add,
    the order of the four norms, the next layer's input norm fused into the
    previous layer (``next_norm_weight``) and the final norm. FP32, so the ops'
    rounding points (tested per op) do not matter here.
    """
    for name in ("BeamAttention", "BeamMLP", "BeamSparseMoeBlock"):
        monkeypatch.setattr(beam_model, name, _StubSublayer)
    monkeypatch.setattr(beam_model, "VocabParallelEmbedding", _StubEmbedding)
    config = BeamConfig(**TINY_CONFIG)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(hf_config=config)
    vllm_config.compilation_config.mode = CompilationMode.NONE
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.tensor([1, 5, 7, 30, 2])
    positions = torch.arange(input_ids.numel())
    with set_current_vllm_config(vllm_config):
        model = beam_model.BeamModel(vllm_config=vllm_config, prefix="model")
        # Distinct norm weights, so a swapped or skipped norm changes the output.
        for name, param in model.named_parameters():
            mean, std = (1.0, 0.5) if name.endswith("norm.weight") else (0.0, 0.1)
            param.normal_(mean, std, generator=generator)
        output = model(input_ids, positions)
    # Each attention stub saw the model's own positions.
    for layer in model.layers:
        assert [p is positions for p in layer.self_attn.positions] == [True]

    hidden = model.embed_tokens(input_ids)
    for one_based, layer in enumerate(model.layers, start=1):
        for num_adds, block, pre_norm, post_norm in (
            (2 * one_based, functools.partial(layer.self_attn, positions),
             layer.input_layernorm, layer.post_attention_layernorm),
            (2 * one_based + 1, layer.mlp, layer.pre_feedforward_layernorm,
             layer.post_feedforward_layernorm),
        ):  # fmt: skip
            branch = block(_ref_rms(hidden, pre_norm.weight))
            hidden = (
                _ref_rms(branch, post_norm.weight) / num_adds**0.5
                + hidden * ((num_adds - 1) / num_adds) ** 0.5
            )
    expected = _ref_rms(hidden, model.norm.weight)

    # Two FP32 RMSNorm spellings differ by a few ulp; 1e-5 (~100 FP32 ulp at
    # O(1) outputs) is far below the O(0.1) change of a wrong coefficient or norm.
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)


def _to_device(arg, device):
    """Moves an op argument, keeping a tensor view's strides (padded-row slices)."""
    if isinstance(arg, nn.Module):
        return arg.to(device)
    if not isinstance(arg, torch.Tensor):
        return arg
    base = arg if arg._base is None else arg._base
    return base.to(device).as_strided(arg.size(), arg.stride(), arg.storage_offset())


@pytest.mark.tpu_test
@pytest.mark.parametrize("case", OP_CASES.values(), ids=OP_CASES.keys())
@torch.no_grad()
def test_beam_op_on_tpu_matches_cpu(case):
    """Compiled on TPU, each op gives the CPU result (rel. error <= 5e-4)."""
    op, args, _ = case(torch.Generator().manual_seed(0))
    expected = _as_tuple(op(*args))
    # Fresh inputs from the same seed: the softcap writes into its own.
    op, args, _ = case(torch.Generator().manual_seed(0))
    args = [_to_device(arg, "tpu") for arg in args]
    compiled = torch.compile(op, backend="tpu", fullgraph=True, dynamic=False)
    for value, reference in zip(_as_tuple(compiled(*args)), expected, strict=True):
        value = value.cpu()
        assert value.shape == reference.shape and value.dtype == reference.dtype
        error = (value.float() - reference.float()).norm() / reference.float().norm()
        # Bit-exact on v7x (libtpu 0.0.50) except qk_norm_rope: TPU's RoPE leaves
        # one-ulp BF16 differences (~4e-6). The headroom is for libtpu changes.
        assert error.item() <= 5e-4


@pytest.mark.parametrize("cache_dtype", [FP32, BF16], ids=["fp32", "bf16"])
@torch.no_grad()
def test_beam_qk_norm_rope_tier2_in_graph(monkeypatch, cache_dtype):
    """Tier-2 patched RoPE (no cos_sin_cache) works via forward_native."""
    import vllm.model_executor.layers.rotary_embedding as rope_mod

    import vllm_torchtpu.layers.adapter.rotary_embedding  # noqa: F401
    from vllm_torchtpu import rope_in_graph_flag, rope_patch

    monkeypatch.setattr(rope_mod, "_ROPE_DICT", {})
    gen = torch.Generator().manual_seed(0)
    q, k, q_weight, k_weight = _qk_inputs(gen, 17)
    positions = torch.arange(17, dtype=torch.int32) * 3
    cfg = VllmConfig(
        device_config=DeviceConfig("cpu"),
        additional_config={rope_in_graph_flag.KEY: False},
    )
    with set_current_vllm_config(cfg):
        rope = rope_mod.get_rope(
            HEAD_DIM,
            max_position=64,
            is_neox_style=True,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            dtype=cache_dtype,
        )
    expected = _qk_norm(q, k, q_weight, k_weight, positions, rope)

    assert (
        rope_patch.patch_in_graph_rotary_embedding(rope, allow_table_recovery=True) == 1
    )
    assert not hasattr(rope, "cos_sin_cache")
    actual = _qk_norm(q, k, q_weight, k_weight, positions, rope)
    for value, reference in zip(actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("cache_dtype", [FP32, BF16], ids=["fp32", "bf16"])
@torch.no_grad()
def test_beam_qk_norm_rope_in_graph_on_tpu_matches_cpu(monkeypatch, cache_dtype):
    """Compiled under fullgraph=True with tpu_rope_in_graph=True, matches CPU."""
    import torch_tpu  # noqa: F401
    import vllm.model_executor.layers.rotary_embedding as rope_mod

    import vllm_torchtpu.layers.adapter.rotary_embedding  # noqa: F401
    from vllm_torchtpu import rope_in_graph, rope_in_graph_flag

    monkeypatch.setattr(rope_mod, "_ROPE_DICT", {})
    gen = torch.Generator().manual_seed(0)
    q, k, q_weight, k_weight = _qk_inputs(gen, 17)
    positions = torch.arange(17, dtype=torch.int32) * 3
    max_position = 64

    def make_rope(in_graph, device):
        rope_mod._ROPE_DICT.clear()
        cfg = VllmConfig(
            device_config=DeviceConfig("cpu"),
            additional_config={rope_in_graph_flag.KEY: in_graph},
        )
        with set_current_vllm_config(cfg), torch.device(device):
            return rope_mod.get_rope(
                HEAD_DIM,
                max_position=max_position,
                is_neox_style=True,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
                dtype=cache_dtype,
            )

    cpu_rope = make_rope(False, "cpu")
    expected = _qk_norm(q, k, q_weight, k_weight, positions, cpu_rope)

    tpu_rope = make_rope(True, "tpu")
    assert isinstance(tpu_rope.cos_sin_cache, rope_in_graph.InGraphCosSinCache)
    tpu_args = tuple(
        _to_device(t, "tpu") for t in (q, k, q_weight, k_weight, positions)
    )
    compiled = torch.compile(
        lambda q_, k_, qw, kw, pos: _qk_norm(q_, k_, qw, kw, pos, tpu_rope),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    for value, reference in zip(compiled(*tpu_args), expected, strict=True):
        value = value.cpu()
        assert value.shape == reference.shape and value.dtype == reference.dtype
        error = (value.float() - reference.float()).norm() / reference.float().norm()
        assert error.item() <= 5e-4
    assert isinstance(tpu_rope.cos_sin_cache, rope_in_graph.InGraphCosSinCache)
