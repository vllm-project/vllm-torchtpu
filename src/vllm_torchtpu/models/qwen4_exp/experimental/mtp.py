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

# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/mtp.py at
# 31f5b61dcb10bc804dd665b2a9e4584bb22e44dc.
#   Owned by models/qwen4_exp from this copy on.
"""Qwen4Exp (Qwen3.8 Flash Next) MTP draft on the TPU-native backbone.

Follows upstream ``vllm.models.qwen4_exp.{nvidia,amd}.mtp`` exactly:

* the token embedding (shared with the target) passes ``pre_fc_norm_embedding``
  and ``fc_embedding`` to [T, H];
* the target's *pre-final-mixer* multi-stream hidden state [T, hc*H] passes one
  RMSNorm over all hc*H elements (``pre_fc_norm_hidden``), then the shared
  ``fc_hidden`` per HC stream; the embedding is added to every stream;
* one full-attention decoder layer (QSA with its indexer, routed + shared MoE
  and both hyper-connections; no PLE) runs on that multi-stream state;
* the MTP's own ``hyper_connection_mixer`` collapses it to [T, H] for the
  shared LM head, while the multi-stream state feeds the next draft step.

The QSA layer owns ordinary unified-pool pages (``mtp.layers.<L>.self_attn``
plus its compressed-key and raw-ring groups), planned by ``native_cache_specs``
and bound by ``Qwen4ExpPooledCache``. Its ragged geometry comes from its own
forward-context metadata, which the runner's MTP proposer builds for step 0
(the target's chunk) and for the one-token loop steps.
"""

import copy
import itertools
import re
from collections.abc import Iterable
from typing import Any, ClassVar, Literal, cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.v1.kv_cache_interface import CircularBufferSpec, FullAttentionSpec

from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

from . import envs, plan
from .attention import QSAMetadata
from .config import mtp_layer_prefixes
from .hyperconnection import GatedResidual, legacy_prefill_policy
from .model import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpForCausalLM,
    _parameter_storage_key,
    hc_config,
    is_remote_expert_block_scale,
    load_layer_mlp_weights,
    local_expert_ids,
    moe_weights_mapper,
    verify_moe_checkpoint,
)

_CHECKPOINT_LAYER = re.compile(r"^mtp\.layers\.(\d+)\.")


def remap_mtp_ignored_layers(names, first_layer):
    """Checkpoint ``mtp.layers.<i>`` -> draft module ``mtp.layers.<first+i>``."""
    return [
        _CHECKPOINT_LAYER.sub(
            lambda m: f"mtp.layers.{first_layer + int(m.group(1))}.", name
        )
        if name.startswith("mtp.layers.")
        else name
        for name in names
    ]


def draft_quant_config(quant_config, first_layer):
    """The target's FP8 config with the MTP layer's BF16 modules renamed.

    The draft shares the target's quant config object; mutating it would
    change the target's layer matching, so return a shallow copy with only
    the skip list replaced.
    """
    if quant_config is None:
        return None
    ignored = getattr(quant_config, "ignored_layers", None)
    if not ignored:
        return quant_config
    config = copy.copy(quant_config)
    config.ignored_layers = remap_mtp_ignored_layers(ignored, first_layer)
    return config


# The target's embedding in the checkpoint (Qwen4ExpForCausalLM.hf_to_vllm_mapper maps
# "model.language_model." to "model."); the draft shares it.
TARGET_EMBED_CHECKPOINT_NAMES = (
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
)


def draft_needs_own_embedding(vllm_config) -> bool:
    """Whether this engine's draft must hold its own copy of the shared embedding.

    A pipeline builds the target's ``embed_tokens`` on its first stage only
    (``Qwen4ExpBackbone``: ``PPMissingLayer`` elsewhere), while the draft runs
    on the last stage: there the draft loads the checkpoint embedding itself;
    everywhere else it borrows the target's.
    """
    parallel = getattr(vllm_config, "parallel_config", None)
    if int(getattr(parallel, "pipeline_parallel_size", 1) or 1) <= 1:
        return False
    from vllm.distributed import get_pp_group

    return not get_pp_group().is_first_rank


def mtp_checkpoint_name(name):
    """Draft parameter name for a checkpoint tensor; None for target tensors.

    The draft shares the target's embedding and LM head, so only ``mtp.*``
    tensors belong to it. Checkpoint layer ``i`` is ModuleList entry ``i``.
    """
    if not name.startswith("mtp."):
        return None
    return "model." + name.removeprefix("mtp.")


def draft_additional_config(additional_config):
    """The target's additional_config without the HC prefill tile options.

    The tiled HC kernels are chosen by `tokens >= tile and tokens % tile == 0`
    while tracing. The backbone is re-traced per token-bucket group, but the
    draft is traced once and its graph serves every bucket, so a draft traced
    at fewer than `tile` tokens cannot serve a larger bucket
    (ShapeSpecializationError) and vice versa. The draft's HC therefore keeps
    the untiled path at every token count.
    """
    qwen = {
        k: v
        for k, v in additional_config.get("qwen4_exp", {}).items()
        if not k.startswith("hc_prefill_")
    }
    return {**additional_config, "qwen4_exp": qwen}


class Qwen4ExpMultiTokenPredictor(nn.Module):
    fc_embedding: ReplicatedLinear
    fc_hidden: ReplicatedLinear

    def __init__(self, cfg, prefixes):
        super().__init__()
        t = cfg.model_config.hf_text_config
        self.hidden_size = t.hidden_size
        self.hc_count = t.hc_count
        self.embed_tokens = VocabParallelEmbedding(t.vocab_size, t.hidden_size)
        self.pre_fc_norm_embedding = GemmaRMSNorm(t.hidden_size, eps=t.rms_norm_eps)
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            t.hidden_size * t.hc_count, eps=t.rms_norm_eps
        )
        # BF16 in the checkpoint (modules_to_not_convert); replicated so the
        # [T*hc, H] projection needs no collective.
        for name in ("fc_embedding", "fc_hidden"):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    t.hidden_size,
                    t.hidden_size,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=None,
                    prefix=f"mtp.{name}",
                    return_bias=False,
                ),
            )
        self.layers = nn.ModuleList(
            Qwen4ExpDecoderLayer(
                cfg,
                t.num_hidden_layers + i,
                prefix,
                layer_type="full_attention",
            )
            for i, prefix in enumerate(prefixes)
        )
        tiles = cfg.additional_config.get("qwen4_exp", {})
        hc_full_tile = tiles.get("hc_prefill_full_tile", 0)
        self.hyper_connection_mixer = GatedResidual(
            hc_config(t),
            use_combine=False,
            prefill_up_tile=int(tiles.get("hc_prefill_up_tile", 0)),
            prefill_norm_tile=int(tiles.get("hc_prefill_norm_tile", 0)),
            prefill_full_tile=hc_full_tile if isinstance(hc_full_tile, int) else 0,
        )
        # The draft is traced once for every token bucket (see
        # draft_additional_config): its attention must not choose its
        # structure by the token count either, and its HCs keep the unfused
        # decode/prefill mix (auto prefill and decode fusion pick by token count).
        for layer in self.layers:
            cast(Any, layer.self_attn).single_graph = True
        for module in self.modules():
            if isinstance(module, GatedResidual):
                module.disable_decode_fused()
                if not legacy_prefill_policy():
                    module.disable_prefill_fused()
        # Set by the Qwen3.8 megakernel driver before the first trace: the
        # layer's o_proj, both HCs and the MoE as one tail-kernel call.
        self.mk_tail: nn.Module | None = None
        # VLLM_TPU_MK_DRAFT: the whole draft step as one kernel call
        # (megakernel_runtime.qwen38_draft.MkDraft), attached by the MK driver.
        self.mk_draft: nn.Module | None = None

    def fuse_inputs(self, input_ids, hidden_states, inputs_embeds=None):
        """[T, hc*H] decoder input from the token and the previous hidden."""
        tokens = hidden_states.shape[0]
        embeds = (
            self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        )
        embeds = self.fc_embedding(self.pre_fc_norm_embedding(embeds))
        hidden = self.pre_fc_norm_hidden(hidden_states)
        hidden = self.fc_hidden(hidden.reshape(tokens * self.hc_count, -1))
        hidden = hidden.reshape(tokens, self.hc_count, self.hidden_size)
        return (hidden + embeds.unsqueeze(1)).reshape(tokens, -1)

    def _step_inputs(self, input_ids, positions, hidden_states, inputs_embeds, step):
        """`(fused input, layer, starts, seq_lens, context, block tables)` of a step."""
        hidden = self.fuse_inputs(input_ids, hidden_states, inputs_embeds)
        layer = cast(Qwen4ExpDecoderLayer, self.layers[step % len(self.layers)])
        metadata = cast(
            dict[str, AttentionMetadata], get_forward_context().attn_metadata
        )[layer.self_attn.prefix]
        starts = cast(torch.Tensor, metadata.query_start_loc)
        seq_lens = cast(torch.Tensor, metadata.seq_lens)
        # The same ragged geometry the target adapter derives: context is the
        # length before this chunk. Loop steps advance seq_lens in place.
        context = (seq_lens - (starts[1:] - starts[:-1])).to(torch.int64)
        tables = cast(torch.Tensor, metadata.block_tables)
        return hidden, layer, starts, seq_lens, context, tables

    @staticmethod
    def _tail_attention(
        hidden,
        positions,
        layer,
        starts,
        seq_lens,
        context,
        tables,
        rows=None,
        loop_step=False,
    ):
        """Stock attention (caches written for every token) before the tail kernel:
        `(hidden at the attended rows, attention)`. `loop_step` (a fused-loop step,
        VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY): main K/V only."""
        block, _ = layer.attn_hyper_connection.mix(hidden)
        qsa_md = QSAMetadata(
            starts,
            context,
            torch.zeros_like(seq_lens, dtype=torch.int32),
            tables,
            tables,
        )
        pos = positions.to(torch.int64)
        if rows is not None:
            rows = rows.to(torch.int64)
            attention = layer.self_attn.attend_with_indices(
                block, pos, qsa_md, rows=rows
            )[0]
            return hidden[rows.clamp_min(0)], attention
        main_kv_only = loop_step and envs.VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY
        return hidden, layer.self_attn.attend(
            block, pos, qsa_md, main_kv_only=main_kv_only
        )

    def forward_greedy(self, input_ids, positions, hidden_states, step):
        """`(next hidden carry, greedy tokens int32)` of a fused-loop step through the
        tail kernel that also runs the final mixer, lm_head and greedy pick
        (`VLLM_TPU_MEGAKERNEL=...,mtpgreedy=1`): `forward` followed by the draft's
        `compute_logits(...).argmax(-1)`, in one kernel call after attention."""
        tail = self.mk_tail
        assert tail is not None and tail.greedy_kind is not None
        hidden, layer, starts, seq_lens, context, tables = self._step_inputs(
            input_ids, positions, hidden_states, None, step
        )
        hidden, attention = self._tail_attention(
            hidden,
            positions,
            layer,
            starts,
            seq_lens,
            context,
            tables,
            loop_step=step > 0,
        )
        return tail.greedy(hidden, attention)

    def forward(
        self, input_ids, positions, hidden_states, inputs_embeds, step, rows=None
    ):
        hidden, layer, starts, seq_lens, context, tables = self._step_inputs(
            input_ids, positions, hidden_states, inputs_embeds, step
        )
        tail = self.mk_tail
        # No branch on the token count: vLLM rejects a traced graph that does
        # (ShapeSpecializationError). The tail op resolves concrete rows itself;
        # the driver attaches it only when step 0 uses draft rows, so the
        # all-token path below is the fused loop's (<= request capacity rows).
        if tail is not None:
            hidden, attention = self._tail_attention(
                hidden,
                positions,
                layer,
                starts,
                seq_lens,
                context,
                tables,
                rows,
                loop_step=step > 0,
            )
            hidden = tail(hidden, attention)
            return self.hyper_connection_mixer.mix(hidden)[0], hidden
        if rows is not None:
            hidden = layer.forward_rows(
                hidden,
                positions.to(torch.int64),
                rows.to(torch.int64),
                starts,
                torch.zeros_like(seq_lens, dtype=torch.int32),
                context,
                tables,
                tables,
            )
            return self.hyper_connection_mixer.mix(hidden)[0], hidden
        hidden = layer(
            hidden,
            positions.to(torch.int64),
            input_ids.to(torch.int64),
            starts,
            None,
            # Pooled QSA reads its ring slot and page tables from the
            # per-group forward-context metadata; these are placeholders.
            torch.zeros_like(seq_lens, dtype=torch.int32),
            context,
            torch.arange(hidden.shape[0], device=hidden.device) < starts[-1],
            tables,
            tables,
        )
        return self.hyper_connection_mixer.mix(hidden)[0], hidden


# Only the token dimension is dynamic. `draft_rows` (draft step 0's per-request
# rows) must stay static: vLLM compiles one trace per token bucket by setting
# every symbol of the trace to the bucket size (create_concrete_args), so a
# dynamic draft_rows dim was compiled at the bucket size (s64[256] at bucket
# 256) and failed against the request-sized rows a step passes. The proposer
# always passes it at the chunk's fixed request capacity instead.
QWEN4_EXP_MTP_DYNAMIC_ARG_DIMS: dict[str, Any] = {
    "input_ids": 0,
    "positions": 0,
    "hidden_states": 0,
}


@support_torch_compile(dynamic_arg_dims=QWEN4_EXP_MTP_DYNAMIC_ARG_DIMS)
class Qwen4ExpMTP(nn.Module):
    """Draft returning (LM-head input [T, H], next-step hidden [T, hc*H])."""

    # Draft step 0 consumes the target's second output, the multi-stream
    # hidden state, rather than its LM-head input (see Eagle3Proposer).
    uses_target_aux_hidden_states = True
    # Borrowed from the target, except on a pipeline stage without the target's
    # embedding (draft_needs_own_embedding, set per instance in __init__).
    has_own_embed_tokens = False
    has_own_lm_head = False
    # compute_logits is exactly lm_head + logits_processor (spec_step_idx is
    # unused), so vocabulary-parallel argmax reproduces its argmax.
    plain_compute_logits = True
    # Draft cache specs a prefill-only producer may hold: the QSA main KV and
    # compressed keys (FullAttentionSpec family) and the raw ring.
    prefill_only_kv_spec_types = (FullAttentionSpec, CircularBufferSpec)
    # Draft step 0 may pass `draft_rows` (each request's last token): the
    # draft then writes its QSA caches for every token but evaluates the
    # layer, and returns both outputs, at those rows only.
    supports_draft_rows = True
    # Identical to the target's: vLLM writes this onto the shared quant config.
    packed_modules_mapping = Qwen4ExpForCausalLM.packed_modules_mapping
    # A pipeline producer runs this draft (prefill-only, K = 1) whole on its
    # last stage. vLLM's config check requires every model under a pipeline to
    # satisfy SupportsPP.
    supports_pp: ClassVar[Literal[True]] = True

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        raise NotImplementedError(
            "the Qwen4Exp MTP draft runs whole on the last pipeline stage; it has "
            "no intermediate tensors"
        )

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        prefixes = mtp_layer_prefixes(vllm_config)
        if len(prefixes) != 1:
            raise ValueError("Qwen4Exp TPU MTP requires exactly one MTP layer")
        t = vllm_config.model_config.hf_text_config
        cfg = copy.copy(vllm_config)
        cfg.quant_config = draft_quant_config(
            vllm_config.quant_config, t.num_hidden_layers
        )
        cfg.additional_config = draft_additional_config(vllm_config.additional_config)
        self.config = t
        self.has_own_embed_tokens = draft_needs_own_embedding(vllm_config)
        self.model = Qwen4ExpMultiTokenPredictor(cfg, prefixes)
        self.lm_head = ParallelLMHead(t.vocab_size, t.hidden_size, prefix="lm_head")
        self.logits_processor = LogitsProcessor(t.vocab_size)
        # Hidden width of draft step 0's target input and the loop carry.
        self.target_hidden_size = t.hidden_size * t.hc_count

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        intermediate_tensors=None,
        inputs_embeds=None,
        spec_step_idx: int = 0,
        draft_rows: torch.Tensor | None = None,
    ):
        if intermediate_tensors is not None:
            raise NotImplementedError("Qwen4Exp MTP runs whole on one stage")
        return self.model(
            input_ids,
            positions,
            hidden_states,
            inputs_embeds,
            spec_step_idx,
            draft_rows,
        )

    def bind_shared_selection(self, target_model: nn.Module, max_tokens: int) -> bool:
        """VLLM_TPU_QSA_DRAFT_SHARED_SELECTION: the draft's QSA layers attend
        the target's last QSA layer selection instead of their own indexer.

        The target layer writes its ``selected`` rows into a shared buffer;
        draft step 0 reads each request's last verified row from it and
        carries those rows to the later steps. Returns whether it bound.
        """
        if not plan.value("VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"):
            return False
        backbone = getattr(target_model, "model", None)
        layers = [
            layer
            for layer in getattr(backbone, "layers", ())
            if getattr(layer, "layer_type", None) == "full_attention"
        ]
        drafts = [
            cast(Qwen4ExpDecoderLayer, layer).self_attn for layer in self.model.layers
        ]
        # The shared ops are built when the pool is bound, after this load-time
        # call; the forward takes the shared path only once they exist.
        if not layers:
            return False
        target = layers[-1].self_attn
        width = target.max_selected_tokens
        # VLLM_TPU_MTP_DRAFT_DECODE_ROWS: one row past the budget. The draft
        # slices the carried rows by its token count, and a bound at the largest
        # bucket can pin that bucket's trace (compilation/shape_variants.py).
        if envs.VLLM_TPU_MTP_DRAFT_DECODE_ROWS:
            max_tokens += 1
        sink = torch.full(
            (max_tokens, width), -1, dtype=torch.int32, device=target.rope_cache.device
        )
        target.register_buffer("_selection_sink", sink, persistent=False)
        for attention in drafts:
            assert attention.max_selected_tokens == width
            attention.register_buffer("_selection_source", sink, persistent=False)
            attention.register_buffer(
                "_selection_rows", torch.full_like(sink, -1), persistent=False
            )
        return True

    def mk_draft_step(
        self,
        input_ids,
        positions,
        hidden_states,
        rows_per_request: int,
        starts=None,
        seq_lens=None,
    ):
        """VLLM_TPU_MK_DRAFT: `(next hidden carry, greedy tokens int32)` of one draft
        step: `forward(...)` then `compute_logits(...).argmax(-1)` as one kernel call
        (the input fusion stays here). `starts` / `seq_lens`: see `MkDraft.step`."""
        mk = self.model.mk_draft
        assert mk is not None
        hidden = self.model.fuse_inputs(input_ids, hidden_states, None)
        metadata = get_forward_context().attn_metadata
        return mk.step(
            hidden,
            positions,
            rows_per_request,
            metadata,
            starts=starts,
            seq_lens=seq_lens,
        )

    def mk_tail_greedy_step(self, input_ids, positions, hidden_states, step: int):
        """`(next hidden carry, greedy tokens int32)` of one fused-loop step with the
        greedy tail kernel attached (`Qwen4ExpMultiTokenPredictor.forward_greedy`)."""
        return self.model.forward_greedy(input_ids, positions, hidden_states, step)

    def has_mk_tail_greedy(self) -> bool:
        tail = self.model.mk_tail
        return tail is not None and getattr(tail, "greedy_kind", None) is not None

    def compute_logits(self, hidden_states, spec_step_idx: int = 0):
        return self.logits_processor(self.lm_head, hidden_states)

    def is_unused_checkpoint_weight(self, weight_name: str) -> bool:
        """Checkpoint tensors the draft does not load (the main model's, and
        other EP ranks' routed-expert FP8 block scales), so the loader can
        skip them before reading their bytes."""
        if (
            getattr(self, "has_own_embed_tokens", False)
            and weight_name in TARGET_EMBED_CHECKPOINT_NAMES
        ):
            return False
        if mtp_checkpoint_name(weight_name) is None:
            return True
        if not weight_name.endswith(".weight_scale_inv"):
            return False
        # Called once per checkpoint tensor: resolve this rank's experts once.
        if "_unused_check_local_ids" not in self.__dict__:
            layers = cast(nn.ModuleList, self.model.layers)
            self._unused_check_local_ids = (
                local_expert_ids(layers[0].mlp) if len(layers) else None
            )
        return is_remote_expert_block_scale(weight_name, self._unused_check_local_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        moe_mapper = moe_weights_mapper()
        layers = cast(nn.ModuleList, self.model.layers)
        moe_loaders = [
            AutoWeightsLoader(cast(nn.Module, layer.mlp)) for layer in layers
        ]
        loaded: set[str] = set()
        source: set[str] = set()
        own_embed = bool(self.has_own_embed_tokens)
        seen_embed = False

        def _classified_weights():
            """(("mlp", layer), item) for MLP tensors, (None, item) otherwise,
            so consecutive tensors of one layer's MLP load as one batch."""
            nonlocal seen_embed
            for original, weight in weights:
                if own_embed and original in TARGET_EMBED_CHECKPOINT_NAMES:
                    if seen_embed:
                        raise ValueError(f"Duplicate checkpoint embedding {original}")
                    seen_embed = True
                    yield None, (original, "model.embed_tokens.weight", "", weight)
                    continue
                name = mtp_checkpoint_name(original)
                if name is None:
                    continue
                if name in source:
                    raise ValueError(f"Duplicate checkpoint tensor {original}")
                source.add(name)
                if name.startswith("model.layers."):
                    _, _, idx, family, relative = name.split(".", 4)
                    if int(idx) >= len(layers):
                        raise ValueError(f"Unexpected Qwen4Exp MTP layer {original}")
                    if family == "mlp":
                        yield ("mlp", int(idx)), (original, name, relative, weight)
                        continue
                yield None, (original, name, "", weight)

        for group_key, group in itertools.groupby(
            _classified_weights(), key=lambda item: item[0]
        ):
            if group_key is not None:
                _, layer_idx = group_key
                loaded.update(
                    load_layer_mlp_weights(
                        moe_loaders[layer_idx],
                        cast(nn.Module, layers[layer_idx].mlp),
                        ((relative, weight) for _, (_, _, relative, weight) in group),
                        moe_mapper,
                        layer_idx,
                    )
                )
                continue
            for _, (original, name, _, weight) in group:
                if name.startswith("model.layers."):
                    _, _, idx, family, relative = name.split(".", 4)
                    layer = cast(Qwen4ExpDecoderLayer, layers[int(idx)])
                    if family == "self_attn":
                        layer.self_attn.load_weights([(relative, weight)])
                        continue
                if name not in parameters:
                    raise ValueError(
                        f"Unknown Qwen4Exp MTP checkpoint tensor {original}"
                    )
                param = parameters[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(name)
        for i, layer in enumerate(layers):
            verify_moe_checkpoint(
                layer.mlp,
                f"model.layers.{i}.mlp.",
                source,
                moe_mapper,
                f"MTP layer{i}",
            )
            cast(Any, layer.self_attn).finalize_weights()
        ordinary = {
            name
            for name in parameters
            if not name.startswith(("model.embed_tokens.", "lm_head."))
            and not any(marker in name for marker in (".mlp.experts.", ".self_attn."))
        }
        # Quantization methods may register names for the same storage.
        loaded_storage = {
            _parameter_storage_key(parameters[name])
            for name in loaded & parameters.keys()
        }
        missing = {
            name
            for name in ordinary - loaded
            if _parameter_storage_key(parameters[name]) not in loaded_storage
        }
        if own_embed and "model.embed_tokens.weight" not in loaded:
            missing.add("model.embed_tokens.weight (the shared checkpoint embedding)")
        if missing:
            raise ValueError(f"Incomplete Qwen4Exp MTP checkpoint: {sorted(missing)}")
        for module in self.modules():
            if isinstance(module, GatedResidual) and module.use_mix:
                module.transpose_up_weight()
        return set(parameters)
