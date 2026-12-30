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
"""Qwen3.5 MTP drafts that one pipeline stage hosts whole."""

import re
from typing import Any, ClassVar, Literal, cast

import torch
from torch import _check as torch_check
from vllm.distributed import (
    get_pp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.models import qwen3_5_mtp as upstream
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.sequence import IntermediateTensors

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm import qwen3_5_patch
from vllm_torchtpu.models.vllm.qwen3_next_patch import all_gather_sharded_stream

logger = init_logger(__name__)

# Upstream's forward, kept for the drift pin in test_qwen3_next_patch.py.
UPSTREAM_PREDICTOR_FORWARD = upstream.Qwen3_5MultiTokenPredictor.forward


_SPARSECORE_OFFLOAD_RE = re.compile(
    r"--xla_tpu_enable_sparse_core_collective_offload\w*(?:=(?:true|1)|(?=\s|$))",
    re.IGNORECASE,
)


def _has_sparsecore_collective_offload(libtpu_init_args: str) -> bool:
    return _SPARSECORE_OFFLOAD_RE.search(libtpu_init_args) is not None


def _maybe_configure_mtp_sharded_layers(draft: Any, vllm_config: Any) -> bool:
    if not envs.TPU_MTP_SHARDED_COLLECTIVES:
        return False
    if isinstance(draft, Qwen3_5MTP):
        raise ValueError(
            "TPU_MTP_SHARDED_COLLECTIVES=1 is only supported for "
            "Qwen3_5MoeMTP, not dense Qwen3_5MTP."
        )
    if not (envs.TPU_ATTN_MOE_OVERLAP and envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER):
        raise ValueError(
            "TPU_MTP_SHARDED_COLLECTIVES requires TPU_ATTN_MOE_OVERLAP=1 "
            "and TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER=1"
        )
    if qwen3_5_patch.Qwen3_5DecoderLayer.forward is not qwen3_5_patch._overlap_forward:
        raise RuntimeError(
            "TPU_MTP_SHARDED_COLLECTIVES requires Qwen3_5DecoderLayer.forward "
            "to be patched with qwen3_5_patch._overlap_forward."
        )
    if _has_sparsecore_collective_offload(envs.LIBTPU_INIT_ARGS):
        logger.warning(
            "TPU_MTP_SHARDED_COLLECTIVES=1 with SparseCore collective offload "
            "enabled in LIBTPU_INIT_ARGS can degrade draft acceptance on large "
            "overlap buckets (T >= 2048); keep TPU_MTP_SHARDED_COLLECTIVES=0 "
            "unless validated."
        )
    layers = list(getattr(draft.model, "layers", ()))
    hidden_size = (
        draft.config.get_text_config().hidden_size
        if hasattr(draft.config, "get_text_config")
        else draft.config.hidden_size
    )
    min_tokens = qwen3_5_patch.configure_sharded_residual_layers(
        layers, vllm_config, hidden_size=hidden_size
    )
    if min_tokens is not None:
        if getattr(torch, "tpu", None) is not None and hasattr(torch.tpu, "pallas"):
            from vllm_torchtpu.layers.adapter.custom_ops.dense_vocab_embed_op import (
                get_dense_vocab_embed_op,
            )

            get_dense_vocab_embed_op()
        draft._mtp_sharded_collectives_enabled = True
        logger.info(
            "Qwen3.5 MTP sharded collectives enabled on %d layer(s) (min_tokens=%d).",
            len(layers),
            min_tokens,
        )
        return True
    draft._mtp_sharded_collectives_enabled = False
    return False


def _predictor_forward(
    self: upstream.Qwen3_5MultiTokenPredictor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    spec_step_idx: int = 0,
) -> torch.Tensor | IntermediateTensors:
    """Upstream's forward, branching on the inputs instead of the PP rank.

    The draft runs whole on the last pipeline stage, where
    ``get_pp_group().is_first_rank`` is False; the embedding branch is the
    one with no intermediate tensors (vllm-project/vllm#46994).
    """
    current_step_idx = spec_step_idx % self.num_mtp_layers
    mtp_layer = self.layers[current_step_idx]
    num_tokens = positions.shape[-1]
    embed_mod = getattr(self, "embed_tokens", None)
    fc_mod = getattr(self, "fc", None)
    embed_tp = int(getattr(embed_mod, "tp_size", 1))
    can_shard_mtp = (
        envs.TPU_MTP_SHARDED_COLLECTIVES
        and intermediate_tensors is None
        and inputs_embeds is None
        and not mtp_layer.use_attn_reduce_scatter_for_moe
        and bool(getattr(mtp_layer, "uses_sharded_residual", False))
        and get_pp_group().is_last_rank
        and embed_mod is not None
        and embed_tp > 1
        and getattr(embed_mod, "parallel_group", None) is None
        and int(getattr(getattr(mtp_layer, "mlp", None), "tp_size", 1)) == embed_tp
        and fc_mod is not None
        and bool(getattr(fc_mod, "gather_output", False))
        and int(getattr(fc_mod, "tp_size", 1)) == embed_tp
        and getattr(fc_mod, "quant_method", None) is not None
    )
    if can_shard_mtp:
        torch_check(
            input_ids.shape[0] == num_tokens,
            lambda: "MTP input_ids and positions token counts must match",
        )
        torch_check(
            hidden_states.shape[0] == num_tokens,
            lambda: "MTP hidden_states and positions token counts must match",
        )
        if (
            qwen3_5_patch._is_sharded_residual_active(cast(Any, mtp_layer), num_tokens)
            and num_tokens % embed_tp == 0
        ):
            # Toggle reduce_results instead of bypassing VocabParallelEmbedding.forward
            # so trace1 keeps the exact shard-bound buffers (and TP cache key)
            # that trace0 registers in _patch_vllm_vocab_parallel_embedding.
            orig_reduce = bool(getattr(embed_mod, "reduce_results", True))
            cast(Any, embed_mod).reduce_results = False
            try:
                embeds_partial = self.embed_input_ids(input_ids)
            finally:
                cast(Any, embed_mod).reduce_results = orig_reduce
            assert hidden_states.shape[-1] == embeds_partial.shape[-1]
            embeds_loc = tensor_model_parallel_reduce_scatter(embeds_partial, 0)
            embeds_loc = self.pre_fc_norm_embedding(embeds_loc)
            # Apply pre_fc_norm_hidden before sequence_parallel_chunk so
            # placeholder order matches trace0 for shape_variants hand-over.
            #
            # mtp.fc is ColumnParallelLinear (W sharded on output cols N):
            # applying fc_mod to token-sharded fc_in [T/tp, 2H] and gathering
            # dim=-1 mixes different tokens' slices. For unbiased 1-D-scale FP8
            # weights in canonical (k, n) layout, gather W [2H, H/tp] (as int8)
            # and weight_scale [H/tp] instead so each rank computes its exact
            # local X_r @ W_full [T/tp, H] with zero output AG. Fall back to
            # gathering embeds_loc -> self.fc -> sequence_parallel_chunk else.
            fc_bias = (
                cast(Any, fc_mod).bias
                if not getattr(fc_mod, "skip_bias_add", False)
                else None
            )
            fc_weight: Any = getattr(fc_mod, "weight", None)
            fc_scale: Any = getattr(fc_mod, "weight_scale", None)
            from vllm_torchtpu.layers.adapter.linear_common import (
                KEEP_VLLM_LAYOUT_ATTR,
                quantized_matmul,
            )
            from vllm_torchtpu.layers.adapter.quantization.fp8 import (
                ATTN_OUT_FENCE_OP_ATTR,
            )

            can_gather_fc_fp8_w = (
                fc_bias is None
                and isinstance(fc_weight, torch.Tensor)
                and isinstance(fc_scale, torch.Tensor)
                and fc_weight.ndim == 2
                and fc_weight.dtype == torch.float8_e4m3fn
                and not getattr(fc_mod, KEEP_VLLM_LAYOUT_ATTR, False)
                and getattr(fc_mod, ATTN_OUT_FENCE_OP_ATTR, None) is None
                and fc_scale.ndim == 1
                and fc_scale.shape[0] == fc_weight.shape[1]
            )
            if can_gather_fc_fp8_w:
                assert isinstance(fc_weight, torch.Tensor)
                assert isinstance(fc_scale, torch.Tensor)
                hidden_loc = sequence_parallel_chunk(
                    self.pre_fc_norm_hidden(hidden_states)
                )
                fc_in = torch.cat([embeds_loc, hidden_loc], dim=-1)
                w_full = tensor_model_parallel_all_gather(
                    fc_weight.view(torch.int8), dim=-1
                ).view(fc_weight.dtype)
                s_full = tensor_model_parallel_all_gather(fc_scale, dim=0)
                w8a16_max_rows = int(
                    getattr(cast(Any, fc_mod).quant_method, "w8a16_max_rows", 0) or 0
                )
                hidden_loc = quantized_matmul(
                    fc_in, w_full, s_full, w8a16_max_rows=w8a16_max_rows
                )
            else:
                embeds_full = all_gather_sharded_stream(embeds_loc, [], num_tokens)[0]
                hidden_full = self.pre_fc_norm_hidden(hidden_states)
                hidden_full = self.fc(torch.cat([embeds_full, hidden_full], dim=-1))
                hidden_loc = sequence_parallel_chunk(hidden_full)
            hidden_loc, residual = mtp_layer(
                positions=positions,
                hidden_states=hidden_loc,
                residual=None,
                _tpu_sharded_input=True,
            )
            hidden_loc, _ = self.norm(hidden_loc, residual)
            return all_gather_sharded_stream(hidden_loc, [], num_tokens)[0]

    residual: torch.Tensor | None
    if intermediate_tensors is None:
        embeds = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        assert hidden_states.shape[-1] == embeds.shape[-1]
        embeds = self.pre_fc_norm_embedding(embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        hidden_states = torch.cat([embeds, hidden_states], dim=-1)
        hidden_states = self.fc(hidden_states)
        residual = None
    else:
        hidden_states = cast(torch.Tensor, intermediate_tensors["hidden_states"])
        residual = cast(torch.Tensor, intermediate_tensors["residual"])

    if mtp_layer.use_attn_reduce_scatter_for_moe:
        assert hidden_states.shape[0] == positions.shape[-1]
        hidden_states = sequence_parallel_chunk(hidden_states)
        assert residual is None
    hidden_states, residual = mtp_layer(
        positions=positions,
        hidden_states=hidden_states,
        residual=residual,
    )

    if not get_pp_group().is_last_rank:
        return IntermediateTensors(
            {"hidden_states": hidden_states, "residual": residual}
        )

    hidden_states, _ = self.norm(hidden_states, residual)
    if mtp_layer.use_attn_reduce_scatter_for_moe:
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        hidden_states = hidden_states[: positions.shape[-1]]
    elif (
        envs.TPU_MTP_SHARDED_COLLECTIVES
        and embed_tp > 1
        and bool(getattr(mtp_layer, "uses_sharded_residual", False))
        and qwen3_5_patch._is_sharded_residual_active(cast(Any, mtp_layer), num_tokens)
    ):
        hidden_states = all_gather_sharded_stream(hidden_states, [], num_tokens)[0]
    return hidden_states


cast(Any, upstream.Qwen3_5MultiTokenPredictor).forward = _predictor_forward


class Qwen3_5MTP(upstream.Qwen3_5MTP):
    """Upstream's draft, admitted under pipeline parallelism.

    vLLM's config check requires every model under a pipeline to satisfy
    `SupportsPP`; the upstream class inherits it and sets
    `make_empty_intermediate_tensors` on the instance in `__init__`, so this
    subclass must not shadow that attribute with a read-only property (doing
    so fails the assignment: "property ... has no setter"). The pipeline never
    splits this draft: the last stage builds and runs it whole, and the
    predictor's forward above takes its embedding branch there.
    """

    supports_pp: ClassVar[Literal[True]] = True

    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        if envs.TPU_MTP_SHARDED_COLLECTIVES:
            raise ValueError(
                "TPU_MTP_SHARDED_COLLECTIVES=1 is only supported for "
                "Qwen3_5MoeMTP, not dense Qwen3_5MTP."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)


class Qwen3_5MoeMTP(upstream.Qwen3_5MoeMTP):
    """The MoE draft, admitted under pipeline parallelism; see `Qwen3_5MTP`."""

    supports_pp: ClassVar[Literal[True]] = True

    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _maybe_configure_mtp_sharded_layers(self, vllm_config)
