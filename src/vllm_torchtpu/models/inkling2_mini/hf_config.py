# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""HF config classes for looped Inkling2 checkpoints (``model_type:
inkling2_loop``, text ``inkling2_loop_text``).

Ported from upstream vLLM's ``vllm/models/inkling2/configs.py`` (the loop
fields of ``Inkling2ModelConfig`` and ``Inkling2LoopMMConfig``), without the
variable-loop serving options, which the TPU model does not serve.
transformers in the pinned image knows neither model type;
``register_inkling2_loop_hf_config`` lets vLLM parse the checkpoint's
``config.json``.
"""

from __future__ import annotations

from typing import Any, ClassVar

from transformers.configuration_utils import PreTrainedConfig
from vllm.transformers_utils.config import _CONFIG_REGISTRY

INKLING2_LOOP_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
_LOOP_INT_FIELDS = frozenset({"core_start", "core_end", "num_passes", "gate_rank"})


class Inkling2LoopTextConfig(PreTrainedConfig):
    """The text decoder's config (``text_config`` of the checkpoint).

    ``vocab_size`` is the unpadded vocabulary the sampler sees;
    ``padded_vocab_size`` is the row count of the embedding and unembedding.
    Layers ``loop_config["core_start"]`` to ``core_end - 1`` run
    ``num_passes`` times with shared weights (``layer_visits``).
    """

    model_type = "inkling2_loop_text"
    keys_to_ignore_at_inference: ClassVar[list[str]] = ["past_key_values"]

    def __init__(
        self,
        *,
        vocab_size: int = 201024,
        unpadded_vocab_size: int | None = None,
        hidden_size: int = 2304,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 24,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        swa_num_attention_heads: int | None = None,
        swa_num_key_value_heads: int | None = None,
        swa_head_dim: int | None = None,
        d_rel: int = 16,
        rel_extent: int = 1024,
        local_layer_ids: list[int] | None = None,
        sliding_window_size: int = 1024,
        sconv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        model_max_length: int = 1048576,
        log_scaling_n_floor: int | None = 8192,
        log_scaling_alpha: float = 0.1,
        pre_norm_pre_affine: bool = False,
        final_norm_pre_affine: bool = False,
        use_value_norm_no_gamma: bool = True,
        qk_l2_clip_threshold: float = 22.627416997969522,
        rel_l2_clip_threshold: float = 8.0,
        n_layers_per_attn_res_block: int = 6,
        attn_res_normalize_values: bool = True,
        final_logit_softcapping: float | None = 30.0,
        n_routed_experts: int = 128,
        num_experts_per_tok: int = 8,
        n_shared_experts: int = 0,
        intermediate_size: int = 1152,
        mlp_gate_softcap: float = 0.0,
        mlp_up_softcap: float = 0.0,
        route_scale: float = 8.0,
        use_gate_bias: bool = True,
        loop_config: dict[str, Any] | None = None,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        if pre_norm_pre_affine or final_norm_pre_affine:
            raise ValueError("Inkling2 pre-affine norms are not supported")
        _check_loop_config(loop_config, num_hidden_layers, n_layers_per_attn_res_block)
        # The caches and conv states are sized from the global layers' heads.
        swa = (swa_num_attention_heads, swa_num_key_value_heads, swa_head_dim)
        full = (num_attention_heads, num_key_value_heads, head_dim)
        if any(s is not None and s != f for s, f in zip(swa, full, strict=True)):
            raise ValueError(
                "Inkling2 loop models on TPU need the sliding-window layers' heads "
                f"(swa_*: {swa}) to equal the global layers' {full}"
            )
        if not attn_res_normalize_values:
            raise ValueError("Loop K/V messages require attn_res_normalize_values=True")
        self.padded_vocab_size = vocab_size
        self.vocab_size = unpadded_vocab_size or vocab_size
        self.unpadded_vocab_size = self.vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.swa_num_attention_heads = swa_num_attention_heads or num_attention_heads
        self.swa_num_key_value_heads = swa_num_key_value_heads or num_key_value_heads
        self.swa_head_dim = swa_head_dim or head_dim
        self.d_rel = d_rel
        self.rel_extent = rel_extent
        self.local_layer_ids = list(local_layer_ids or [])
        self.sliding_window_size = sliding_window_size
        self.sconv_kernel_size = sconv_kernel_size
        self.rms_norm_eps = rms_norm_eps
        self.model_max_length = model_max_length
        self.max_position_embeddings = model_max_length
        self.log_scaling_n_floor = log_scaling_n_floor
        self.log_scaling_alpha = log_scaling_alpha
        self.use_value_norm_no_gamma = use_value_norm_no_gamma
        self.qk_l2_clip_threshold = qk_l2_clip_threshold
        self.rel_l2_clip_threshold = rel_l2_clip_threshold
        self.n_layers_per_attn_res_block = n_layers_per_attn_res_block
        self.attn_res_normalize_values = attn_res_normalize_values
        self.final_logit_softcapping = final_logit_softcapping
        self.n_routed_experts = n_routed_experts
        self.num_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.n_shared_experts = n_shared_experts
        self.intermediate_size = intermediate_size
        self.mlp_gate_softcap = mlp_gate_softcap
        self.mlp_up_softcap = mlp_up_softcap
        self.route_scale = route_scale
        self.use_gate_bias = use_gate_bias
        self.loop_config = loop_config
        # vLLM counts the attention layers of a hybrid model from layer_types.
        self.layer_types = [
            "sliding_attention" if i in self.local_layer_ids else "full_attention"
            for i in range(num_hidden_layers)
        ]
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def loop_core_layers(self) -> range:
        """The layers that run ``num_loop_passes`` times."""
        loop = self.loop_config
        return range(0) if loop is None else range(loop["core_start"], loop["core_end"])

    @property
    def num_loop_passes(self) -> int:
        return 1 if self.loop_config is None else int(self.loop_config["num_passes"])

    @property
    def loop_gate_rank(self) -> int:
        return 0 if self.loop_config is None else int(self.loop_config["gate_rank"])

    @property
    def visit_layer_ids(self) -> list[int]:
        """The decoder layer of each visit, in execution order: the prelude,
        every pass of the core, then the coda."""
        core = self.loop_core_layers
        if not core:
            return list(range(self.num_hidden_layers))
        return [
            *range(core.start),
            *(list(core) * self.num_loop_passes),
            *range(core.stop, self.num_hidden_layers),
        ]


def _check_loop_config(
    loop_config: dict[str, Any] | None, num_layers: int, block_size: int
) -> None:
    if loop_config is None:
        return
    if (
        set(loop_config) != _LOOP_INT_FIELDS | {"is_varloop"}
        or any(type(loop_config[name]) is not int for name in _LOOP_INT_FIELDS)
        or type(loop_config["is_varloop"]) is not bool
    ):
        raise ValueError(
            f"loop_config requires integer fields {sorted(_LOOP_INT_FIELDS)} and "
            f"a boolean is_varloop, got {loop_config}"
        )
    if loop_config["is_varloop"]:
        raise ValueError("Variable-loop Inkling2 checkpoints are not supported on TPU")
    start, end = loop_config["core_start"], loop_config["core_end"]
    # The core must start and end on attention-residual block boundaries.
    if not 0 < start < end <= num_layers or start % block_size or end % block_size:
        raise ValueError(f"loop_config core layers [{start}, {end}) are invalid")
    if loop_config["num_passes"] < 2 or loop_config["gate_rank"] < 1:
        raise ValueError(
            f"loop_config needs num_passes >= 2, gate_rank >= 1: {loop_config}"
        )


class Inkling2LoopMMConfig(PreTrainedConfig):
    """The checkpoint's top-level config; the TPU model reads only
    ``text_config`` (``get_text_config``). A ``text_config`` without a
    ``loop_config`` is a plain stack (each layer visited once), as the
    one-layer and prelude-only test models are."""

    model_type = "inkling2_loop"
    checkpoint_architecture = INKLING2_LOOP_ARCHITECTURE
    keys_to_ignore_at_inference: ClassVar[list[str]] = ["past_key_values"]
    sub_configs: ClassVar[dict[str, type[PreTrainedConfig]]] = {
        "text_config": Inkling2LoopTextConfig,
    }

    def __init__(
        self,
        *,
        text_config: dict[str, Any] | Inkling2LoopTextConfig | None = None,
        vision_config: dict[str, Any] | None = None,
        mtp_config: dict[str, Any] | None = None,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        text_config_class = self.sub_configs["text_config"]
        self.text_config = (
            text_config
            if isinstance(text_config, text_config_class)
            else text_config_class(**(text_config or {}))
        )
        architectures = kwargs.get("architectures")
        if architectures is not None and architectures != [
            self.checkpoint_architecture
        ]:
            raise ValueError(
                f"model_type {self.model_type} checkpoints use architectures "
                f"[{self.checkpoint_architecture!r}], got {architectures!r}"
            )
        self.vision_config = vision_config
        self.mtp_config = mtp_config
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(self, *args: Any, **kwargs: Any) -> Inkling2LoopTextConfig:
        return self.text_config


def register_inkling2_loop_hf_config() -> None:
    """Let vLLM parse ``model_type: inkling2_loop``; a model type vLLM or
    transformers already registers keeps its own config."""
    for config_class in (Inkling2LoopMMConfig, Inkling2LoopTextConfig):
        _CONFIG_REGISTRY.setdefault(config_class.model_type, config_class)
