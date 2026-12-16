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
"""DSpark speculative draft model for DeepSeek-V4.1 on TPU."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from typing import cast

import torch
import torch.nn as nn
from torch import Tensor
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.deepseek_v41.nvidia import model as upstream
from vllm.transformers_utils.config import get_hf_text_config
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.deepseek_v4.model import _HostStagedParams
from vllm_torchtpu.spec_decode.utils import _resolve_target_layer_ids

from .attention import DeepseekV41Attention
from .model import (
    DeepseekV41DecoderLayer,
    collapse,
    finalize_mhc_broadcast_weights,
    get_mhc_post_op,
    mhc_post,
    populate_moe_parameters,
    validate_draft_tp,
)

logger = init_logger(__name__)

type ContextSlotMeta = Tensor | AttentionMetadata | None
_DEFAULT_DSPARK_LAYERS: int = 3
_LAYER_PARAM_PREFIX = "model.layers."
_MTP_NAME_RE = re.compile(r"mtp\.(\d+)\.(.*)")
# Routed-expert scale names; their suffix depends on the expert dtype (fp4
# experts register ``.weight_scale``, block-fp8 experts ``.weight_scale_inv``).
_EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")
# Decoder-layer params whose checkpoint shards stack into one fused param:
# (param_name, ckpt_shard_name, shard_id).
_STACKED_PARAMS_MAPPING: tuple[tuple[str, str, int], ...] = (
    ("gate_up_proj", "w1", 0),
    ("gate_up_proj", "w3", 1),
    ("attn.fused_wqa_wkv", "attn.wq_a", 0),
    ("attn.fused_wqa_wkv", "attn.wkv", 1),
)
# Head-stack params that live at model level (main_proj / main_norm under
# mtp.0, the rest under the last stage) rather than under model.layers.{i}.
_HEAD_STACK_PREFIXES: tuple[str, ...] = (
    "main_proj.",
    "main_norm.",
    "norm.",
    "markov_head.",
    "confidence_head.",
)


_TARGET_LAYER_ID_KEYS: tuple[str, ...] = (
    "eagle_aux_hidden_state_layer_ids",
    "dspark_target_layer_ids",
    "target_layer_ids",
)


def _resolve_draft_target_layers(hf_config: object) -> tuple[int, ...]:
    """Return the draft's target layer IDs (``()`` if none are configured).

    Uses the same priority as ``spec_decode.utils.normalize_draft_config``,
    which the DFlash/DSpark proposer uses to tag and concatenate the target aux
    states: an existing ``dflash_config.target_layer_ids`` wins, otherwise the
    proposer's own ``_resolve_target_layer_ids`` decides (1-based
    ``eagle_aux_hidden_state_layer_ids``, then ``dspark_target_layer_ids`` /
    ``target_layer_ids``). Reusing it keeps ``main_proj`` sized for exactly the
    aux layers the proposer feeds it.
    """
    dflash_config = getattr(hf_config, "dflash_config", None)
    dflash_ids = (
        dflash_config.get("target_layer_ids")
        if isinstance(dflash_config, dict)
        else getattr(dflash_config, "target_layer_ids", None)
    )
    if dflash_ids:
        resolved = tuple(int(idx) for idx in dflash_ids)
    else:
        hf_dict = {key: getattr(hf_config, key, None) for key in _TARGET_LAYER_ID_KEYS}
        raw = _resolve_target_layer_ids(hf_dict)
        resolved = () if raw is None else tuple(int(idx) for idx in raw)
    # Check the final IDs, not the raw config key: the proposer runs
    # normalize_draft_config before the drafter is built and writes 1-based
    # eagle aux IDs minus 1 into dflash_config, so a 0 aux ID arrives here as
    # -1 through the dflash_config branch.
    if any(idx < 0 for idx in resolved):
        raise ValueError(
            f"DSpark target layer IDs must be >= 0, got {resolved}; "
            "eagle_aux_hidden_state_layer_ids must be 1-based layer indices (>= 1)."
        )
    return resolved


def _draft_layer_index(name: str) -> int:
    """Draft layer index of a ``model.layers.{i}.*`` param name.

    Not ``extract_layer_index``: routed-expert names (``...experts.{e}...``)
    carry a second integer.
    """
    return int(name.removeprefix(_LAYER_PARAM_PREFIX).split(".", 1)[0])


def _make_draft_model_config(
    model_config: ModelConfig, hf_config: object
) -> ModelConfig:
    """Shallow-copy the target ``model_config`` and rebind it to the draft config.

    The copy keeps the target's TPU-normalized fields (dtype, quantization,
    overrides), which ``spec_config.draft_model_config`` does not get. Besides
    ``hf_config``, ``hf_text_config`` must be rebound too: ModelConfig derives
    it once in ``__post_init__`` and ``get_model_arch_config()`` reads it, so a
    plain copy would rebuild the *target's* arch config for the draft. (DSV4.1
    drafts reuse the target's config.json today, so the two arch configs match;
    the draft depth comes from ``n_mtp_layers``, not ``num_hidden_layers``.)
    """
    draft_model_config = copy(model_config)
    draft_model_config.hf_config = hf_config
    if isinstance(draft_model_config, ModelConfig):
        draft_model_config.hf_text_config = get_hf_text_config(hf_config)
        draft_model_config.model_arch_config = (
            draft_model_config.get_model_arch_config()
        )
    return draft_model_config


def _insert_context_kv(
    attn: DeepseekV41Attention,
    kv_latent: Tensor,
    positions: Tensor,
    slot_meta: ContextSlotMeta,
) -> None:
    """Write target-derived context KV into ``attn.swa_cache_layer`` (placeholder).

    Intentionally a no-op: the SWA KV-cache layout, slot mapping, trailing-window
    filtering, and write op are owned (and tested) by the DeepSeek-V4.1 KV cache
    design / attention PRs. DSpark keeps the call site so only this body changes.
    It must stay free of Python side effects (logging included): it runs inside
    the proposer's ``torch.compile(fullgraph=True)`` context-KV graph, where a
    logger call is unsupported. ``DSparkDeepseekV41Model.__init__`` warns once
    instead, so a drafter whose context KV is never written (correct outputs,
    collapsed acceptance) still shows up in logs.

    TODO: Once the DeepSeek-V4.1 KV cache design PR lands, apply RoPE with
    ``attn.rotate(kv_latent, positions)`` and scatter the trailing
    ``attn.window_size`` positions into ``attn.swa_cache_layer`` through the
    SWA cache write API. ``kv_latent`` must be the post-``kv_norm``, pre-RoPE
    latent from ``attn.project_context_kv`` (upstream: ``wkv`` -> ``kv_norm`` ->
    RoPE -> insert).
    """
    del attn, kv_latent, positions, slot_meta


class DSparkDeepseekV41Model(nn.Module):
    """Three-layer non-causal SWA speculative draft backbone for DeepSeek-V4.1."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        spec_config = vllm_config.speculative_config
        assert spec_config is not None and spec_config.draft_model_config is not None
        hf_config = spec_config.draft_model_config.hf_config
        quant_config = vllm_config.quant_config
        hidden_size: int = hf_config.hidden_size
        num_backbone_layers: int = hf_config.num_hidden_layers
        raw_mtp_layers = getattr(hf_config, "n_mtp_layers", None)
        if raw_mtp_layers is None:
            raw_mtp_layers = getattr(hf_config, "num_nextn_predict_layers", None)
        num_mtp_layers = (
            _DEFAULT_DSPARK_LAYERS if raw_mtp_layers is None else int(raw_mtp_layers)
        )
        if num_mtp_layers <= 0:
            raise ValueError(
                f"DSpark draft requires at least 1 MTP layer, got {num_mtp_layers}."
            )

        self.config = hf_config
        self.hidden_size = hidden_size
        self.hc_mult: int = hf_config.hc_mult
        self.hc_eps: float = hf_config.hc_eps
        self.rms_norm_eps: float = hf_config.rms_norm_eps
        self.num_hidden_layers = num_backbone_layers
        self.start_layer = 0
        self.end_layer = num_mtp_layers
        target_layer_ids = _resolve_draft_target_layers(hf_config)
        if not target_layer_ids:
            raise ValueError(
                "DSpark draft config requires non-empty target layer IDs "
                "(dspark_target_layer_ids, target_layer_ids, "
                "dflash_config.target_layer_ids, or eagle_aux_hidden_state_layer_ids)."
            )
        self.target_layer_ids: tuple[int, ...] = target_layer_ids
        self.num_dspark_layers = num_mtp_layers
        self.embed_tokens: nn.Module | None = None

        # Rebind draft hf_config onto a shallow VllmConfig copy without mutating
        # the caller's target config; DeepseekV41MoE selects dspark_* expert
        # counts for layer indices >= num_hidden_layers.
        draft_vllm_config = copy(vllm_config)
        draft_vllm_config.model_config = _make_draft_model_config(
            vllm_config.model_config, hf_config
        )

        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        topk_buffer = torch.empty(max_tokens, hf_config.index_topk, dtype=torch.int32)
        self.topk_indices_buffer = topk_buffer

        with (
            set_default_torch_dtype(cast(torch.dtype, vllm_config.model_config.dtype)),
            set_current_vllm_config(draft_vllm_config),
        ):
            proj_in_dim = hidden_size * len(self.target_layer_ids)
            self.main_proj = ReplicatedLinear(
                proj_in_dim,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                return_bias=False,
                prefix=maybe_prefix(prefix, "main_proj"),
            )
            self.main_norm = RMSNorm(hidden_size, eps=hf_config.rms_norm_eps)
            draft_layers = [
                DeepseekV41DecoderLayer(
                    draft_vllm_config,
                    maybe_prefix(prefix, f"layers.{num_backbone_layers + idx}"),
                    topk_buffer,
                )
                for idx in range(num_mtp_layers)
            ]
            self.layers = nn.ModuleList(draft_layers)
            self.norm = RMSNorm(hidden_size, hf_config.rms_norm_eps)
            vocab_size: int = hf_config.vocab_size
            draft_vocab_size = getattr(hf_config, "draft_vocab_size", None)
            if draft_vocab_size is not None and int(draft_vocab_size) != vocab_size:
                # TODO: Wire ParallelLMHead(draft_vocab_size),
                # LogitsProcessor(draft_vocab_size), has_own_lm_head, and d2t
                # remapping if pruned-vocab DeepSeek-V4.1 drafts ship.
                raise NotImplementedError(
                    "DSparkDeepseekV41Model supports full-vocab drafts only "
                    f"(vocab_size={vocab_size}), got "
                    f"draft_vocab_size={draft_vocab_size}."
                )
            markov_rank: int = hf_config.dspark_markov_rank
            self.markov_head = DSparkMarkovHead(
                vocab_size,
                vocab_size,
                markov_rank,
                prefix=maybe_prefix(prefix, "markov_head"),
            )
            self.confidence_head: DSparkConfidenceHead | None = (
                DSparkConfidenceHead(
                    hidden_size + markov_rank,
                    prefix=maybe_prefix(prefix, "confidence_head"),
                )
                if getattr(hf_config, "enable_confidence_head", True)
                else None
            )

        num_spec = int(spec_config.num_speculative_tokens)
        query_block_size = int(vllm_config.num_lookahead_tokens)
        self.query_block_size = query_block_size
        for layer in cast(Iterable[DeepseekV41DecoderLayer], self.layers):
            if (
                query_block_size > layer.attn.window_size
                or num_spec + 1 > layer.attn.window_size
            ):
                raise ValueError(
                    f"DSpark block (query_block_size={query_block_size}, "
                    f"num_spec={num_spec}) exceeds sliding window "
                    f"({layer.attn.window_size})."
                )
            layer.attn.non_causal_multi_token_decode = True
            layer.attn.dspark_block_size = query_block_size

        # Outside any compiled graph (see _insert_context_kv).
        logger.warning_once(
            "DeepSeek-V4.1 DSpark context-KV insertion is a placeholder: target "
            "context is not written to the draft SWA cache, so draft acceptance "
            "will be near zero until the DeepSeek-V4.1 KV cache PR lands."
        )

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    def combine_hidden_states(self, aux_hidden_states: Tensor) -> Tensor:
        return self.main_norm(self.main_proj(aux_hidden_states))

    def finalize_mhc_broadcast_weights(self) -> None:
        finalize_mhc_broadcast_weights(self.layers, self.start_layer, self.end_layer)

    @property
    def mhc_post_op(self) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]:
        # Scanned by tpu_runner._prebuild_module_ops to register the Pallas op
        # under the active mesh before torch.compile tracing.
        return get_mhc_post_op()

    def precompute_and_store_context_kv(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        kv_caches: Sequence[ContextSlotMeta] | None = None,
    ) -> Tensor:
        """Project target aux hidden states ``[T, K*D]`` into draft SWA KV.

        ``kv_caches`` holds one slot mapping / ``AttentionMetadata`` per draft
        layer, in ``self.layers`` order; a length mismatch raises.
        """
        main_hidden = self.combine_hidden_states(hidden_states)
        layers = cast(Sequence[DeepseekV41DecoderLayer], self.layers)
        slot_metas: Sequence[ContextSlotMeta] = (
            [None] * len(layers) if kv_caches is None else kv_caches
        )
        for layer, slot_meta in zip(layers, slot_metas, strict=True):
            kv_latent = layer.attn.project_context_kv(main_hidden)
            _insert_context_kv(layer.attn, kv_latent, positions, slot_meta)
        return main_hidden

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        hidden: Tensor = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        residual: Tensor | None = None
        post_mix: Tensor | None = None
        res_mix: Tensor | None = None
        pre_mix: Tensor | None = None
        for raw_layer in self.layers:
            layer = cast(DeepseekV41DecoderLayer, raw_layer)
            hidden, residual, post_mix, res_mix, pre_mix, _ = layer(
                hidden, positions, input_ids, pre_mix, post_mix, res_mix, residual
            )
        assert (
            residual is not None
            and post_mix is not None
            and res_mix is not None
            and pre_mix is not None
        )
        return collapse(mhc_post(hidden, residual, post_mix, res_mix), pre_mix)


class _StagedParamsDict:
    """``named_parameters()`` lookup that hands loaders host-staged stand-ins."""

    def __init__(
        self, params: dict[str, nn.Parameter], staged: _HostStagedParams
    ) -> None:
        self._params = params
        self._staged = staged

    def __getitem__(self, name: str) -> nn.Parameter:
        return self._staged.stage(name, self._params[name])


class DSparkDeepseekV41ForCausalLM(nn.Module, upstream.DeepseekV4MixtureOfExperts):
    """Registry entry for ``architectures=["DSparkV41DraftModel"]`` on TPU.

    Implements the DFlash/DSpark proposer hooks and the ``mtp.{i}.*`` weight
    loading itself (as ``deepseek_v4/dspark.py`` does) rather than subclassing
    vLLM's NVIDIA ``DSparkDeepseekV4ForCausalLM``, so GPU internals and their
    changes across vLLM versions do not leak in.
    """

    # Draft weights ship in the target checkpoint (mtp.*) without embed/head;
    # the proposer aliases the target's embed_tokens / lm_head after load.
    has_own_embed_tokens = False
    has_own_lm_head = False
    # Full-vocab draft: draft ids are target ids, no d2t remapping.
    draft_id_to_target_id = None
    # Opt into DFlashProposer's model-native context-KV path.
    owns_context_kv = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        validate_draft_tp(vllm_config)
        assert vllm_config.speculative_config is not None
        draft_model_config = vllm_config.speculative_config.draft_model_config
        assert draft_model_config is not None
        self.draft_model_config = draft_model_config
        self.config = draft_model_config.hf_config
        self.parallel_config = vllm_config.parallel_config
        self.quant_config = vllm_config.quant_config
        # TPU block-FP8 linear layers register weight_scale_inv (as the
        # DeepSeek-V4.1 target model assumes); upstream's MXFP8 weight_scale
        # variant ([32, 32] blocks + fp4 experts) is not supported here.
        self.linear_scale_name = "weight_scale_inv"
        self.pad_shared_expert = (
            isinstance(self.quant_config, Fp8Config)
            and self.quant_config.weight_block_size is not None
        )
        self.model = DSparkDeepseekV41Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # Aliased to the target's lm_head by the proposer's sharing utility.
        self.lm_head: nn.Module | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        # Load bookkeeping across (possibly chunked) load_weights calls,
        # checked once in process_weights_after_loading. _load_weights_called
        # tells a real load apart from a dummy / random-init one, which never
        # calls load_weights.
        self._load_weights_called = False
        self._loaded_mtp_stages: set[int] = set()
        self._loaded_confidence_head = False
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        populate_moe_parameters(
            self, self.model.layers, self.parallel_config, self.config
        )

    # --- Hooks consumed by DFlashProposer / DSparkProposer -----------------

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        return self.model.embed_input_ids(input_ids)

    def combine_hidden_states(self, aux_hidden_states: Tensor) -> Tensor:
        return self.model.combine_hidden_states(aux_hidden_states)

    def get_draft_attn_causal(self) -> list[bool]:
        return [False] * len(self.model.layers)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        layers = cast(Iterable[DeepseekV41DecoderLayer], self.model.layers)
        return [layer.attn.swa_cache_layer.prefix for layer in layers]

    def precompute_and_store_context_kv(
        self,
        context_states: Tensor,
        context_positions: Tensor,
        context_slot_mappings: Sequence[ContextSlotMeta] | None = None,
    ) -> Tensor:
        return self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mappings
        )

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        """Return the pre-norm collapsed head hidden ``[T, hidden_size]``."""
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        """Base logits = lm_head(norm(pre-norm head hidden))."""
        if self.lm_head is None:
            raise RuntimeError(
                "DSpark lm_head is not set; the proposer shares the target's "
                "lm_head after load (has_own_lm_head=False)."
            )
        return self.logits_processor(self.lm_head, self.model.norm(hidden_states))

    def compute_draft_logits(self, hidden_states: Tensor) -> Tensor:
        # Full-vocab draft: base logits, no d2t scatter.
        return self.compute_logits(hidden_states)

    def map_draft_to_target(self, draft_ids: Tensor) -> Tensor:
        return draft_ids.to(torch.int32)

    def markov_embed(self, token_ids: Tensor) -> Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: Tensor) -> Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def compute_confidence(self, head_hidden: Tensor, markov_embed: Tensor) -> Tensor:
        """Per-position acceptance probability for each drafted token."""
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    # --- Weight loading ----------------------------------------------------

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Skip non-``mtp.*`` target and vision checkpoint weights before fetch."""
        return self._remap_dspark_name(name) is None

    def _remap_dspark_name(self, name: str) -> str | None:
        """Map a checkpoint ``mtp.{i}.*`` name to this model's parameter path.

        Returns None for weights the drafter does not own: non-``mtp`` names
        (target model), the vision-only ``ffn.gate.bias_vl``, and the
        confidence head when it is disabled.
        """
        match = _MTP_NAME_RE.fullmatch(name)
        if match is None or name.endswith(".ffn.gate.bias_vl"):
            return None
        stage, rest = int(match.group(1)), match.group(2)
        if rest.startswith("confidence_head.") and self.model.confidence_head is None:
            return None
        # The checkpoint calls the Markov head's factors embed/head;
        # DSparkMarkovHead registers them as markov_w1/markov_w2.
        if rest.startswith("markov_head.embed."):
            return "model.markov_head.markov_w1." + rest.removeprefix(
                "markov_head.embed."
            )
        if rest.startswith("markov_head.head."):
            return "model.markov_head.markov_w2." + rest.removeprefix(
                "markov_head.head."
            )
        if rest.startswith(_HEAD_STACK_PREFIXES):
            return f"model.{rest}"
        return f"{_LAYER_PARAM_PREFIX}{stage}.{rest}"

    def _expert_params_mapping(self) -> list[tuple[str, str, int, str]]:
        # Draft MoE layers use the dspark_* expert counts, not the backbone's.
        num_experts = int(
            getattr(self.config, "dspark_n_routed_experts", 0)
            or self.config.n_routed_experts
        )
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=num_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        """Load the ``mtp.{i}.*`` draft weights from the target checkpoint.

        Non-``mtp`` weights belong to the target model and are skipped;
        embed_tokens / lm_head are aliased from the target. Stages and the
        confidence head are tracked across calls and checked once in
        ``process_weights_after_loading``.
        """
        self._load_weights_called = True
        expert_mapping = self._expert_params_mapping()
        loaded_params: set[str] = set()
        # Loaders write per expert / shard / TP-rank slices. On TPU, slice
        # copy_() into a device tensor materializes fresh full-size buffers:
        # measured on v7x, loading a 512 MiB / 1 GiB expert param slice by
        # slice raised peak HBM by ~2x the param size (freed afterwards, no
        # lasting growth). Stage every write on the host and flush each param
        # with one whole-tensor copy_, which caps the peak at ~1x (see
        # _HostStagedParams in deepseek_v4/model.py).
        staged = _HostStagedParams()
        params_dict = _StagedParamsDict(dict(self.named_parameters()), staged)
        try:
            with torch.no_grad():
                for ckpt_name, ckpt_weight in weights:
                    name = self._remap_dspark_name(ckpt_name)
                    if name is None:
                        continue
                    if name.startswith(_LAYER_PARAM_PREFIX):
                        self._loaded_mtp_stages.add(_draft_layer_index(name))
                    elif name.startswith("model.confidence_head."):
                        self._loaded_confidence_head = True
                    loaded_params |= self._load_param(
                        params_dict, expert_mapping, name, ckpt_weight
                    )
        finally:
            with torch.no_grad():
                staged.flush_all()
        return loaded_params

    def _load_param(
        self,
        params_dict: _StagedParamsDict,
        expert_mapping: list[tuple[str, str, int, str]],
        name: str,
        loaded_weight: Tensor,
    ) -> set[str]:
        """Load one remapped checkpoint tensor; return the param names it filled."""
        # .scale -> the scale param name registered by the quant method.
        if name.endswith(".scale"):
            if _EXPERT_SCALE_RE.search(name):
                expert_fp4 = getattr(self.config, "expert_dtype", "fp4") == "fp4"
                suffix = ".weight_scale" if expert_fp4 else ".weight_scale_inv"
            else:
                suffix = f".{self.linear_scale_name}"
            name = name.removesuffix(".scale") + suffix

        if ".shared_experts." in name:
            name = name.replace(".shared_experts.w2", ".shared_experts.down_proj")
            if self.pad_shared_expert:
                loaded_weight = upstream.DeepseekV4Model._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )
        elif ".experts." in name:
            return self._load_routed_expert(
                params_dict, expert_mapping, name, loaded_weight
            )

        # Stacked rules apply only to decoder-layer weights; head-stack params
        # load directly (e.g. markov_w1 must not hit the w1 shard rule).
        if name.startswith(_LAYER_PARAM_PREFIX):
            for param_name, weight_name, shard_id in _STACKED_PARAMS_MAPPING:
                if weight_name in name:
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    param.weight_loader(param, loaded_weight, shard_id)
                    return {name}
        if name.endswith(".ffn.gate.bias"):
            name = name.replace(".ffn.gate.bias", ".ffn.gate.e_score_correction_bias")
        param = params_dict[name]
        getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
        return {name}

    @staticmethod
    def _load_routed_expert(
        params_dict: _StagedParamsDict,
        expert_mapping: list[tuple[str, str, int, str]],
        name: str,
        loaded_weight: Tensor,
    ) -> set[str]:
        # E8M0 expert scales: keep the raw exponent bytes.
        if "weight_scale" in name and loaded_weight.dtype == torch.float8_e8m0fnu:
            loaded_weight = loaded_weight.view(torch.uint8)
        loaded: set[str] = set()
        matched = False
        # A checkpoint expert can map to several local physical replicas, so
        # load every match; experts owned by other EP ranks return False.
        for param_name, weight_name, expert_id, shard_id in expert_mapping:
            if weight_name not in name:
                continue
            matched = True
            mapped = name.replace(weight_name, param_name)
            param = params_dict[mapped]
            if param.weight_loader(
                param,
                loaded_weight,
                mapped,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            ):
                loaded.add(mapped)
        if not matched:
            # E.g. an expert id beyond dspark_n_routed_experts, or a shard name
            # the mapping does not know: skipping it would leave that expert
            # uninitialized with no error (FP8 loads skip vLLM's own check).
            # Experts owned by another EP rank do match and just load nothing.
            raise ValueError(
                f"DSpark routed-expert weight {name!r} matches no expert "
                "parameter mapping; check dspark_n_routed_experts and the "
                "checkpoint's expert names."
            )
        return loaded

    def process_weights_after_loading(self) -> None:
        """Validate the loaded checkpoint, then finalize mHC broadcast weights.

        Called once by the vLLM model loader after every ``load_weights`` call,
        so the checks also cover chunked loading.
        """
        if self._load_weights_called:
            self._validate_loaded_mtp_stages()
            if (
                self.model.confidence_head is not None
                and not self._loaded_confidence_head
            ):
                # Uninitialized weights would score drafts at random; without
                # the head the proposer verifies every draft.
                logger.warning(
                    "DSpark checkpoint has no confidence_head weights; disabling "
                    "the confidence head."
                )
                self.model.confidence_head = None
        self.model.finalize_mhc_broadcast_weights()

    def _validate_loaded_mtp_stages(self) -> None:
        expected_stages = set(range(len(self.model.layers)))
        if self._loaded_mtp_stages != expected_stages:
            # With FP8 checkpoints the model loader skips its own
            # weights-not-loaded check, so a missing stage (at the end or in
            # the middle, or all of them) would otherwise leave draft layers
            # uninitialized without any error.
            raise ValueError(
                "DSpark checkpoint provides decoder weights for mtp stage(s) "
                f"{sorted(self._loaded_mtp_stages)} but the config builds "
                f"draft layers {sorted(expected_stages)} (n_mtp_layers / "
                "num_nextn_predict_layers); they must match."
            )
