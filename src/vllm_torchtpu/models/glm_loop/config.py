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
"""HF configs and vLLM control-plane registration for GLM-Loop."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from transformers import PretrainedConfig

from vllm_torchtpu import envs
from vllm_torchtpu.models.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.glm_loop.layout import (
    GLM_LOOP_REQUIRED_INDEX_TOPK,
    GLM_LOOP_WINDOW_GRANULARITY,
    _expand_quantization_exclusions,
    expand_glm_loop_config,
    glm_loop_pp4_partition,
    strip_language_model_prefix,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

GLM_LOOP_MODEL_TYPES = ("glm_loop", "glm_loop_text", "glm_loop_mtp")

_ORIG_IS_DEEPSEEK_MLA: Any = None
_ORIG_SPEC_HF_CONFIG_OVERRIDE: Any = None


class GlmLoopTextConfig(PretrainedConfig):
    """Physical GLM-Loop decoder configuration (``model_type = glm_loop_text``)."""

    model_type = "glm_loop_text"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_local_experts": "n_routed_experts"}

    def __init__(
        self,
        vocab_size: int = 154880,
        hidden_size: int = 6144,
        intermediate_size: int = 12288,
        moe_intermediate_size: int = 2048,
        num_hidden_layers: int = 78,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 64,
        n_shared_experts: int = 1,
        n_routed_experts: int = 256,
        output_router_logits: bool = False,
        routed_scaling_factor: float = 2.5,
        kv_lora_rank: int = 512,
        q_lora_rank: int = 2048,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 256,
        qk_nope_head_dim: int = 192,
        n_group: int = 1,
        topk_group: int = 1,
        num_experts_per_tok: int = 8,
        norm_topk_prob: bool = True,
        hidden_act: str = "silu",
        max_position_embeddings: int = 1048576,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-05,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 0,
        eos_token_id: int | list[int] | None = 1,
        tie_word_embeddings: bool = False,
        rope_parameters: dict[str, Any] | None = None,
        mlp_layer_types: list[str] | None = None,
        attention_bias: bool = False,
        attention_dropout: float | int = 0.0,
        index_topk: int = 2048,
        index_head_dim: int = 128,
        index_n_heads: int = 32,
        head_dim: int = 64,
        first_k_dense_replace: int = 3,
        layer_types: list[str] | None = None,
        indexer_types: list[str] | None = None,
        loop_prelude_layers: int = 26,
        loop_layers: int = 28,
        loop_cycles: int = 2,
        loop_coda_layers: int = 24,
        loop_swa_window: int = 128,
        num_nextn_predict_layers: int = 1,
        index_share_for_mtp_iteration: bool = True,
        position_embedding_type: str = "mrope-interleave",
        rope_interleave: bool = True,
        indexer_rope_interleave: bool = True,
        scoring_func: str = "sigmoid",
        topk_method: str = "noaux_tc",
        moe_router_dtype: str = "float32",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("swiglu_limit", None)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.output_router_logits = output_router_logits
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        del head_dim
        self.head_dim = qk_rope_head_dim
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.loop_prelude_layers = loop_prelude_layers
        self.loop_layers = loop_layers
        self.loop_cycles = loop_cycles
        self.loop_coda_layers = loop_coda_layers
        self.loop_swa_window = loop_swa_window
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration
        self.position_embedding_type = position_embedding_type
        self.rope_interleave = rope_interleave
        self.indexer_rope_interleave = indexer_rope_interleave
        self.scoring_func = scoring_func
        self.topk_method = topk_method
        self.moe_router_dtype = moe_router_dtype

        if rope_parameters is None:
            rope_parameters = {
                "rope_type": "default",
                "rope_theta": 8000000,
                "partial_rotary_factor": 1.0,
                "mrope_section": [8, 12, 12],
            }
        self.rope_parameters = dict(rope_parameters)

        if mlp_layer_types is None:
            n_dense = min(first_k_dense_replace, num_hidden_layers)
            mlp_layer_types = ["dense"] * n_dense + ["sparse"] * (
                num_hidden_layers - n_dense
            )
        self.mlp_layer_types = list(mlp_layer_types)
        self.first_k_dense_replace = next(
            (i for i, kind in enumerate(self.mlp_layer_types) if kind == "sparse"),
            len(self.mlp_layer_types),
        )
        if indexer_types is None:
            indexer_types = ["full"] * num_hidden_layers
        self.indexer_types = list(indexer_types)
        self.layer_types = (
            list(layer_types)
            if layer_types is not None
            else ["indexed_attention"] * num_hidden_layers
        )

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class GlmLoopVisionConfig(PretrainedConfig):
    """GLM-Loop vision configuration (kept for parsing nested HF configs)."""

    model_type = "glm_loop_vision"
    attribute_map = {"num_attention_heads": "num_heads"}

    def __init__(
        self,
        depth: int = 24,
        hidden_size: int = 1024,
        hidden_act: str = "silu",
        attention_bias: bool = True,
        attention_dropout: float | int = 0.0,
        num_heads: int = 16,
        in_channels: int = 3,
        image_size: int | list[int] | tuple[int, int] = 336,
        patch_size: int | list[int] | tuple[int, int] = 14,
        rms_norm_eps: float = 1e-05,
        spatial_merge_size: int = 2,
        temporal_patch_size: int | list[int] | tuple[int, int] = 2,
        out_hidden_size: int = 6144,
        intermediate_size: int = 4096,
        initializer_range: float = 0.02,
        rope_parameters: dict[str, Any] | None = None,
        projection_intermediate_size: int = 10240,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("swiglu_limit", None)
        kwargs.pop("model_type", None)
        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.rms_norm_eps = rms_norm_eps
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.intermediate_size = intermediate_size
        self.initializer_range = initializer_range
        self.rope_parameters = rope_parameters
        self.projection_intermediate_size = projection_intermediate_size
        super().__init__(**kwargs)


class GlmLoopConfig(PretrainedConfig):
    """Nested GLM-Loop text + vision configuration (``model_type = glm_loop``)."""

    model_type = "glm_loop"
    sub_configs = {
        "text_config": GlmLoopTextConfig,
        "vision_config": GlmLoopVisionConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        text_config: dict[str, Any] | PretrainedConfig | None = None,
        vision_config: dict[str, Any] | PretrainedConfig | None = None,
        image_token_id: int = 154854,
        video_token_id: int = 154855,
        image_start_token_id: int = 154830,
        image_end_token_id: int = 154831,
        video_start_token_id: int = 154832,
        video_end_token_id: int = 154833,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict):
            self.text_config = GlmLoopTextConfig(**text_config)
        elif text_config is None:
            self.text_config = GlmLoopTextConfig()
        else:
            self.text_config = text_config

        if isinstance(vision_config, dict):
            self.vision_config = GlmLoopVisionConfig(**vision_config)
        elif vision_config is None:
            self.vision_config = GlmLoopVisionConfig()
        else:
            self.vision_config = vision_config

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.video_start_token_id = video_start_token_id
        self.video_end_token_id = video_end_token_id
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(
        self, decoder: bool | None = None, encoder: bool | None = None
    ) -> PretrainedConfig:
        del decoder, encoder
        return self.text_config


def _strip_text_only_mrope_section(text_config: Any) -> None:
    """Degenerate MRoPE to standard 1D GPT-J interleaved RoPE for pure text."""
    for attr in ("rope_parameters", "rope_scaling"):
        val = getattr(text_config, attr, None)
        if isinstance(val, dict) and "mrope_section" in val:
            updated = dict(val)
            updated.pop("mrope_section", None)
            setattr(text_config, attr, updated)


def _verify_folded_pipeline(vllm_config: VllmConfig) -> None:
    """Keep each TP1/PP4 replica on one host, with two replicas per host."""
    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size != 4:
        raise NotImplementedError(
            "GLM Loop pipeline parallelism on TPU supports only "
            "pipeline-parallel-size 4 (folded PP4)."
        )
    hf = vllm_config.model_config.hf_text_config
    shape = (
        hf.loop_prelude_layers,
        hf.loop_layers,
        hf.loop_cycles,
        hf.loop_coda_layers,
    )
    pattern = hf.index_topk_pattern
    crop = (
        shape == (4, 6, 2, 2)
        and hf.num_hidden_layers == 18
        and pattern == "FFFSFSSSFSSSSSSSFS"
        and vllm_config.load_config.load_format == "dummy"
        and parallel.data_parallel_size == 2
    )
    full = (
        shape == (26, 28, 2, 24)
        and hf.num_hidden_layers == 106
        and len(pattern) == 106
        and all(pattern[i] == "F" for i in (0, 26, 82))
        and pattern[54:82] == "S" * 28
        and parallel.data_parallel_size == 4
    )
    if (
        not (crop or full)
        or hf.loop_swa_window != GLM_LOOP_WINDOW_GRANULARITY
        or hf.index_topk != GLM_LOOP_REQUIRED_INDEX_TOPK
        or parallel.pipeline_parallel_size != 4
        or parallel.tensor_parallel_size != 1
        or not parallel.enable_expert_parallel
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.nnodes != 1
        or parallel.data_parallel_size_local != 2
    ):
        raise NotImplementedError(
            "GLM Loop PP4 requires the 12-layer dummy crop (DP2) or 78-layer "
            "model (DP4, full indexers at slots 0/26/82), local DP2, TP1, EP, "
            "DCP1, PCP1, SWA-128 and Top2048."
        )
    if envs.TPU_PP_HANDOFF_DEPTH not in (1, 2):
        raise ValueError("GLM Loop PP4 supports TPU_PP_HANDOFF_DEPTH=1 or 2.")
    if envs.TPU_PARALLEL_PRECOMPILE or envs.TPU_PRECOMPILE_PEER_REPLAY:
        raise NotImplementedError(
            "GLM Loop PP4 needs matching forward order on all stages. Set "
            "TPU_PARALLEL_PRECOMPILE=0 and TPU_PRECOMPILE_PEER_REPLAY=0."
        )
    scheduler = vllm_config.scheduler_config
    if (
        vllm_config.speculative_config is not None
        or vllm_config.kv_transfer_config is not None
        or scheduler.async_scheduling
        or not scheduler.enable_chunked_prefill
        or scheduler.max_num_batched_tokens != 1024
    ):
        raise NotImplementedError(
            "GLM Loop PP4 requires synchronous 1024-token chunked prefill "
            "without speculative decoding or KV transfer."
        )
    from vllm.distributed.utils import get_pp_indices

    pp = parallel.pipeline_parallel_size
    bounds = (get_pp_indices(hf.num_hidden_layers, i, pp) for i in range(pp))
    partition = glm_loop_pp4_partition(hf.num_hidden_layers)
    if tuple(end - start for start, end in bounds) != partition:
        expected = ",".join(map(str, partition))
        raise ValueError(f"GLM Loop PP4 requires VLLM_PP_LAYER_PARTITION={expected}.")


def verify_and_update_model_config_impl(model_config: ModelConfig) -> None:
    config = model_config.hf_text_config
    already_expanded = hasattr(config, "loop_physical_num_hidden_layers")
    layout = expand_glm_loop_config(config)
    _strip_text_only_mrope_section(config)
    if model_config.hf_config is not config and not already_expanded:
        _expand_quantization_exclusions(model_config.hf_config, layout)
    model_config.model_arch_config = model_config.get_model_arch_config()


def verify_and_update_config_impl(vllm_config: VllmConfig) -> None:
    hf_config = vllm_config.model_config.hf_text_config
    window = hf_config.loop_swa_window
    if window <= 0 or window % GLM_LOOP_WINDOW_GRANULARITY != 0:
        raise ValueError(
            f"GLM LoopLM loop_swa_window={window} must be a positive multiple of "
            f"{GLM_LOOP_WINDOW_GRANULARITY}."
        )
    # Validate additional_config.loop_kv_cache_swa early.
    GlmLoopKVCacheOptions.from_vllm_config(vllm_config)

    if vllm_config.parallel_config.pipeline_parallel_size != 1:
        _verify_folded_pipeline(vllm_config)
    if vllm_config.parallel_config.prefill_context_parallel_size != 1:
        raise NotImplementedError(
            "GLM-Loop currently supports only prefill-context-parallel-size 1 on TPU."
        )
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise ValueError(
            "GLM-Loop does not support TPU_MOE_SEQUENCE_PARALLEL=1 because "
            "region boundaries materialize the full residual stream."
        )
    spec = vllm_config.speculative_config
    if spec is not None and spec.method != "mtp":
        raise ValueError(
            f"GLM-Loop only supports speculative method 'mtp', got {spec.method!r}."
        )
    # Validate optional model_plan eagerly in the engine config process.
    from vllm_torchtpu.models.glm_loop.experimental import plan as glm_plan

    resolved_plan = glm_plan.validate_config_plan(vllm_config)
    backbone = resolved_plan.slots["backbone"]
    if (
        vllm_config.parallel_config.pipeline_parallel_size != 1
        and backbone != "prefill_pp4"
    ):
        raise NotImplementedError(
            f"GLM-Loop profile {resolved_plan.profile!r} resolves backbone "
            f"{backbone!r}, which does not support pipeline_parallel_size="
            f"{vllm_config.parallel_config.pipeline_parallel_size}; use "
            "'prefill-pp4-dp4'."
        )
    if backbone == "prefill_pp4" and not envs.TPU_SPARSE_MLA_UNIFIED_CACHE:
        raise NotImplementedError(
            "GLM Loop PP4 requires unified sparse MLA KV cache "
            "(TPU_SPARSE_MLA_UNIFIED_CACHE=1)."
        )
    cache_cfg = getattr(vllm_config, "cache_config", None)
    if cache_cfg is not None:
        from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend

        block_size = getattr(cache_cfg, "block_size", None)
        cache_dtype = getattr(cache_cfg, "cache_dtype", None)
        kv_lora_rank = getattr(hf_config, "kv_lora_rank", None)
        qk_rope_head_dim = getattr(hf_config, "qk_rope_head_dim", None)
        if (
            block_size is not None
            and cache_dtype is not None
            and kv_lora_rank is not None
            and qk_rope_head_dim is not None
        ):
            use_unified = PallasMLAttentionBackend.use_unified_sparse_kv_cache(
                int(block_size),
                int(kv_lora_rank) + int(qk_rope_head_dim),
                cache_dtype,
            )
            if backbone == "prefill_pp4" and not use_unified:
                raise NotImplementedError(
                    "GLM Loop PP4 requires unified sparse MLA KV cache "
                    "(TPU_SPARSE_MLA_UNIFIED_CACHE=1 with sparsecore layouts "
                    "and unified-compatible block_size/cache_dtype)."
                )
            if backbone == "generic" and use_unified:
                raise NotImplementedError(
                    "GLM-Loop 'baseline' generic backbone uses split-bank MLA "
                    "caches and does not support TPU_SPARSE_MLA_UNIFIED_CACHE=1 "
                    "yet; set TPU_SPARSE_MLA_UNIFIED_CACHE=0 or select a "
                    "unified-cache profile."
                )


def _register_hf_configs() -> None:
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    for cls in (GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig):
        model_type = cls.model_type
        if model_type not in CONFIG_MAPPING:
            AutoConfig.register(model_type, cls)
        if model_type not in _CONFIG_REGISTRY:
            _CONFIG_REGISTRY[model_type] = cls


def _patched_is_deepseek_mla(self: Any) -> bool:
    model_type = getattr(self.hf_text_config, "model_type", None)
    if model_type in GLM_LOOP_MODEL_TYPES:
        return getattr(self.hf_text_config, "kv_lora_rank", None) is not None
    assert _ORIG_IS_DEEPSEEK_MLA is not None
    return _ORIG_IS_DEEPSEEK_MLA(self)


_patched_is_deepseek_mla._glm_loop_patched = True  # type: ignore[attr-defined]


def _patch_model_arch_convertor() -> None:
    global _ORIG_IS_DEEPSEEK_MLA
    from vllm.transformers_utils import model_arch_config_convertor as conv_mod

    if "glm_loop_mtp" not in conv_mod.MODEL_ARCH_CONFIG_CONVERTORS:
        conv_mod.MODEL_ARCH_CONFIG_CONVERTORS["glm_loop_mtp"] = (
            conv_mod.DeepSeekMTPModelArchConfigConvertor
        )

    base_cls = conv_mod.ModelArchConfigConvertorBase
    if getattr(base_cls.is_deepseek_mla, "_glm_loop_patched", False):
        return
    _ORIG_IS_DEEPSEEK_MLA = base_cls.is_deepseek_mla
    base_cls.is_deepseek_mla = _patched_is_deepseek_mla


def _patched_hf_config_override(
    hf_config: Any,
    transformers_mtp_overrides: dict[str, Any] | None = None,
) -> Any:
    if transformers_mtp_overrides is None and getattr(
        hf_config, "model_type", None
    ) in ("glm_loop", "glm_loop_text"):
        text_config = copy.deepcopy(hf_config.get_text_config())
        n_predict = getattr(text_config, "num_nextn_predict_layers", 0)
        if n_predict < 1:
            raise ValueError("GLM Loop MTP requires num_nextn_predict_layers > 0")
        text_config.num_hidden_layers = (
            text_config.loop_prelude_layers
            + text_config.loop_layers
            + text_config.loop_coda_layers
        )
        if hasattr(text_config, "loop_physical_num_hidden_layers"):
            delattr(text_config, "loop_physical_num_hidden_layers")
        if hasattr(text_config, "index_topk_pattern"):
            delattr(text_config, "index_topk_pattern")
        quantization_config = getattr(hf_config, "quantization_config", None)
        if quantization_config is not None:
            qcfg = copy.deepcopy(quantization_config)
            for excl_key in ("ignored_layers", "modules_to_not_convert"):
                entries = (
                    qcfg.get(excl_key)
                    if isinstance(qcfg, dict)
                    else getattr(qcfg, excl_key, None)
                )
                if not isinstance(entries, list):
                    continue
                extra: list[str] = []
                for entry in entries:
                    if not isinstance(entry, str):
                        continue
                    norm = strip_language_model_prefix(entry)
                    if norm != entry and norm not in entries and norm not in extra:
                        extra.append(norm)
                    if norm.startswith("model.layers."):
                        prefixed = f"mtp.{norm}"
                        if prefixed not in entries and prefixed not in extra:
                            extra.append(prefixed)
                entries.extend(extra)
            text_config.quantization_config = qcfg
        text_config.model_type = "glm_loop_mtp"
        _strip_text_only_mrope_section(text_config)
        text_config.update(
            {
                "n_predict": n_predict,
                "architectures": ["GlmLoopMTPModel"],
            }
        )
        return text_config
    if _ORIG_SPEC_HF_CONFIG_OVERRIDE is None:
        from vllm.config.speculative import SpeculativeConfig

        orig = SpeculativeConfig.hf_config_override
        if orig is _patched_hf_config_override:
            raise RuntimeError(
                "Original SpeculativeConfig.hf_config_override was not captured."
            )
        return orig(hf_config, transformers_mtp_overrides)
    return _ORIG_SPEC_HF_CONFIG_OVERRIDE(hf_config, transformers_mtp_overrides)


_patched_hf_config_override._glm_loop_patched = True  # type: ignore[attr-defined]


def _patch_speculative_hf_config_override() -> None:
    global _ORIG_SPEC_HF_CONFIG_OVERRIDE
    from vllm.config.speculative import SpeculativeConfig

    orig_fn = SpeculativeConfig.hf_config_override
    if getattr(orig_fn, "_glm_loop_patched", False):
        return
    _ORIG_SPEC_HF_CONFIG_OVERRIDE = orig_fn
    SpeculativeConfig.hf_config_override = staticmethod(_patched_hf_config_override)


def register_glm_loop_control_plane() -> None:
    """Install all GLM-Loop control-plane hooks idempotently."""
    _register_hf_configs()
    _patch_model_arch_convertor()
    _patch_speculative_hf_config_override()
