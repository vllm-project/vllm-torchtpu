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
# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/model.py at
# 77eff5e0908cb1a06ad640223adbc3d87ffeeaa3.
#   Owned by models/qwen4_exp from this copy on.
"""Checkpoint-native text backbone with explicit TPU state/input ownership."""

import itertools
import math
from collections.abc import Iterable, Sequence
from functools import partial
from typing import Any, cast

import torch
from torch import nn
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.model_loader.ep_weight_filter import parse_expert_id
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsPP,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextMLP, Qwen3NextSparseMoeBlock
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    is_pp_missing_parameter,
)
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_torchtpu import envs as shared_envs  # experimental-env-read: GDN layout guard
from vllm_torchtpu.compilation import bucket_filter
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger

from . import envs, moe_method, plan
from . import sequence_parallel as sp
from .attention import QSAMetadata, Qwen4ExpQSA
from .config import (
    gdn_cache_spec,
    num_speculative_tokens,
    pd_transfer_enabled,
    use_unified_pool,
)
from .gdn import Qwen4ExpGatedDeltaNetAttention
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .kernels.hc_prefill_policy import HcPrefillMode
from .mamba_tail_fold import prefill_checkpoint_of
from .metadata_access import (
    mamba_ckpt_of,
    mamba_state_of,
)
from .ops import tp_ar_decode
from .ops.gdn_attention_op import (
    GdnStepMetadataCache,
)
from .parallel import PLEParallel
from .pd_identity import LoadedWeightIdentity
from .ple import PLEInputs, merged_embed_all_reduce
from .ple_geometry import ple_state_shape
from .pool_layout import POOLED_GDN_CONV_STATE_DTYPE
from .pooled_ple import Qwen4ExpPooledPLE
from .pp import is_first_stage, is_last_stage, pipeline_size, stage_layers

logger = init_logger(__name__)

_VLLM_VOCAB_PARALLEL_EMBEDDING = VocabParallelEmbedding


def replicated_lookup(table: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """TP-summed vocab-parallel embedding lookup from one replicated table.

    ``VocabParallelEmbedding`` returns the owner rank's row for every id in
    ``[0, table.shape[0])`` and an exact zero row for every other id (negative
    or vocab padding). Looking up the assembled full table gives the same
    values without a TP all-reduce.
    """
    ids = input_ids.long()
    valid = (ids >= 0) & (ids < table.shape[0])
    rows = torch.nn.functional.embedding(ids * valid, table)
    return rows.masked_fill(~valid.unsqueeze(-1), 0)


class _ReplicatedTargetEmbedding(VocabParallelEmbedding):
    """VocabParallelEmbedding that reads ``_q38_repl_table`` when bound.

    Used by ``Qwen4ExpBackbone`` when ``VLLM_TPU_TARGET_EMBED_REPL=1`` so every
    target forward path (stock, segment, whole-step, megakernel) skips the
    embedding all-reduce once ``Qwen4ExpMTP.bind_replicated_embedding`` binds
    the shared replicated table onto this module.
    """

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        table = getattr(self, "_q38_repl_table", None)
        if table is not None:
            return replicated_lookup(table, input_)
        return super().forward(input_)


def _attn_out_full_name(layer, family: str, relative: str) -> str | None:
    """The ``attn_out_full`` parameter (relative to the layer) that checkpoint
    tensor ``family.relative`` also loads, unsliced, or None."""
    if getattr(layer, "attn_out_full", None) is None:
        return None
    projection = {"linear_attn": "out_proj.", "self_attn": "o_proj."}.get(family)
    if projection is None or not relative.startswith(projection):
        return None
    return "attn_out_full." + relative[len(projection) :]


def _hc_prefill_mode_arg(
    qwen_cfg: dict[str, object],
    key: str,
    default: HcPrefillMode | None,
) -> HcPrefillMode | None:
    if key not in qwen_cfg or qwen_cfg[key] is None:
        return default
    if (
        default is None
        and envs.VLLM_TPU_HC_PREFILL_TILE is not None
        and not envs.VLLM_TPU_HC_RESPECT_CONFIG_TILE
    ):
        # The env policy overrides the backbone's additional-config tile.
        return None
    val = qwen_cfg[key]
    if isinstance(val, str) and val == "auto":
        return "auto"
    if isinstance(val, bool):
        return val  # type: ignore[return-value]
    return int(val)  # type: ignore[arg-type]


def _parameter_storage_key(parameter):
    return (
        parameter.untyped_storage()._cdata,
        parameter.storage_offset(),
        parameter.shape,
        parameter.stride(),
    )


def moe_weights_mapper():
    """Checkpoint shared-expert projections into the packed TPU module."""
    return WeightsMapper(
        orig_to_new_stacked={
            "shared_expert.gate_proj": ("shared_expert.gate_up_proj", 0),
            "shared_expert.up_proj": ("shared_expert.gate_up_proj", 1),
        }
    )


_SHARED_LOCAL_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "shared_expert_local.gate_proj": ("shared_expert_local.gate_up_proj", 0),
        "shared_expert_local.up_proj": ("shared_expert_local.gate_up_proj", 1),
    }
)


def local_expert_ids(mlp) -> set[int] | None:
    """Global ids of the routed experts this rank owns, or None without EP."""
    experts = mlp.experts.routed_experts
    if not getattr(experts, "use_ep", False):
        return None
    return {
        expert_id
        for expert_id in range(experts.global_num_experts)
        if experts._map_global_expert_id_to_local_expert_id(expert_id) >= 0
    }


def is_remote_expert_block_scale(name: str, local_ids: set[int] | None) -> bool:
    """True for a routed expert's FP8 block scale (``...experts.<id>....
    weight_scale_inv``, full checkpoint name) of an expert this rank does not
    own: the loader skips it before reading its bytes, like the expert's
    weight, which vLLM's EP weight filter already skips."""
    if local_ids is None or not name.endswith(".weight_scale_inv"):
        return False
    expert_id = parse_expert_id(name)
    return expert_id is not None and expert_id not in local_ids


def is_remote_expert(relative: str, local_ids: set[int] | None) -> bool:
    """True for an ``experts.<id>.`` tensor (MLP-relative name) of an expert
    this rank does not own."""
    if local_ids is None or not relative.startswith("experts."):
        return False
    expert = relative.split(".", 2)[1]
    return expert.isdigit() and int(expert) not in local_ids


def load_layer_mlp_weights(
    loader: AutoWeightsLoader,
    mlp: nn.Module,
    items: Iterable[tuple[str, torch.Tensor]],
    moe_mapper: WeightsMapper,
    layer_idx: int,
) -> set[str]:
    """Load a contiguous batch of one layer's MLP checkpoint tensors in one
    ``AutoWeightsLoader.load_weights`` call; the shared expert's tensors also
    go, unsliced, into the replicated ``shared_expert_local`` copy."""
    has_shared_local = hasattr(mlp, "shared_expert_local")
    local_shared: list[tuple[str, torch.Tensor]] = []

    def _stream() -> Iterable[tuple[str, torch.Tensor]]:
        for relative, weight in items:
            if has_shared_local and relative.startswith("shared_expert."):
                local_shared.append(
                    ("shared_expert_local." + relative.split(".", 1)[1], weight)
                )
            yield relative, weight

    prefix = f"model.layers.{layer_idx}.mlp."
    loaded = {
        prefix + target for target in loader.load_weights(_stream(), mapper=moe_mapper)
    }
    if local_shared:
        loaded.update(
            prefix + target
            for target in loader.load_weights(
                iter(local_shared), mapper=_SHARED_LOCAL_MAPPER
            )
        )
    return loaded


def verify_shared_expert_replica(mlp, tp, label):
    """The replicated shared expert holds exactly this rank's TP slices at their offsets
    (QWEN4_EXP_PREFILL_SP_SHARED_LOCAL): both load the same checkpoint tensors."""
    rank, size = tp.rank_in_group, tp.world_size
    sliced, full = mlp.shared_expert, mlp.shared_expert_local
    gate_up, full_gate_up = sliced.gate_up_proj.weight, full.gate_up_proj.weight
    half, full_half = gate_up.shape[0] // 2, full_gate_up.shape[0] // 2
    pieces = [
        (gate_up[:half], full_gate_up[:full_half].narrow(0, rank * half, half)),
        (gate_up[half:], full_gate_up[full_half:].narrow(0, rank * half, half)),
    ]
    down, full_down = sliced.down_proj.weight, full.down_proj.weight
    pieces.append((down, full_down.narrow(1, rank * down.shape[1], down.shape[1])))
    if full_half != half * size or full_down.shape[1] != down.shape[1] * size:
        raise ValueError(f"{label}: shared-expert replica is not the unsliced shape")
    if not all(bool(torch.equal(a, b)) for a, b in pieces):
        raise ValueError(f"{label}: shared-expert replica differs from its TP slices")


def verify_attn_out_full_replica(layer, tp, label):
    """The replicated output projection holds exactly this rank's TP slice at
    its offset (QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL): both load the same
    checkpoint tensor."""
    if layer.layer_type == "linear_attention":
        sliced = layer.linear_attn.out_proj.weight
    else:
        sliced = layer.self_attn.o_proj.weight
    full, width = layer.attn_out_full.weight, sliced.shape[1]
    if full.shape != (sliced.shape[0], width * tp.world_size):
        raise ValueError(f"{label}: o_proj replica is not the unsliced shape")
    if not torch.equal(full.narrow(1, tp.rank_in_group * width, width), sliced):
        raise ValueError(f"{label}: o_proj replica differs from its TP slice")


def verify_moe_checkpoint(mlp, prefix, source, moe_mapper, label):
    """Every locally owned routed expert and each shared-expert shard loaded.

    ``prefix`` is the MoE block's name in ``source`` (the set of mapped
    checkpoint tensor names), ending with ``.mlp.``.
    """
    experts = mlp.experts.routed_experts
    required = {
        prefix + weight_name + field
        for _, weight_name, expert_id, _ in experts.get_expert_mapping()
        if experts._map_global_expert_id_to_local_expert_id(expert_id) >= 0
        for field in ("weight", "weight_scale_inv")
    }
    required.update(
        prefix + name
        for name in (
            "gate.weight",
            "shared_expert_gate.weight",
            "shared_expert.gate_proj.weight",
            "shared_expert.up_proj.weight",
            "shared_expert.down_proj.weight",
        )
    )
    if required - source:
        raise ValueError(
            f"Incomplete {label} expert checkpoint: {len(required - source)} missing"
        )
    for checkpoint_projection, (
        projection,
        _,
    ) in moe_mapper.orig_to_new_stacked.items():
        required_shards = {}
        for field, parameter in mlp.get_submodule(projection).named_parameters(
            recurse=False
        ):
            aliases = required_shards.setdefault(
                _parameter_storage_key(parameter), set()
            )
            aliases.add(prefix + checkpoint_projection + "." + field)
        missing_shards = [
            sorted(aliases)
            for aliases in required_shards.values()
            if aliases.isdisjoint(source)
        ]
        if missing_shards:
            raise ValueError(f"Incomplete {label} shared checkpoint: {missing_shards}")


def ple_speculative_state(metadata):
    """PLE checkpoint addressing from its own Mamba group's metadata.

    None without speculative decoding. Otherwise (read_ids, ckpt_ids,
    windowed): each request resumes from the checkpoint its slot's read
    offset selects (the last accepted token), writes one checkpoint per
    window position when it is in the runner's leading windowed segment
    (decodes and verify windows) and its final history to checkpoint 0
    otherwise; the same contract the pooled GDN kernel follows.
    """
    ckpt = mamba_ckpt_of(metadata)
    if ckpt is None:
        return None
    state = cast(torch.Tensor, mamba_state_of(metadata))
    offsets = cast(torch.Tensor, metadata.mamba_slot_read_offsets)
    distribution = cast(torch.Tensor, metadata.mamba_request_distribution)
    assert offsets is not None and distribution is not None
    ckpt = cast(torch.Tensor, ckpt).to(torch.int32)
    offset = offsets[state.long()].to(torch.int64).clamp(0, ckpt.shape[1] - 1)
    # A compare-select over the few window columns fuses with its neighbours.
    columns = torch.arange(ckpt.shape[1], device=ckpt.device)
    read_ids = torch.where(offset[:, None] == columns, ckpt, 0).sum(1, dtype=ckpt.dtype)
    rows = torch.arange(ckpt.shape[0], device=ckpt.device)
    windowed = rows < distribution[0].to(rows.dtype)
    return read_ids, ckpt, windowed


# Row tile of the HC prefill kernels (up, norm and full mix) of the backbone.
HC_PREFILL_TILE = 128


def hc_config(config):
    return HyperConnectionConfig(
        hc_count=config.hc_count,
        hidden_size=config.hidden_size,
        params_dtype=torch.bfloat16,
        hc_lowrank=config.hc_lowrank,
        rms_norm_eps=config.rms_norm_eps,
        hc_per_branch_norm=True,
    )


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(self, cfg, index, prefix, *, layer_type=None):
        """``layer_type`` overrides the checkpoint's per-index type; the MTP
        draft builds its full-attention layer past the target's layer count.
        """
        super().__init__()
        t = cfg.model_config.hf_text_config
        tp = get_tp_group()
        has_ple = index < t.num_hidden_layers and index + 1 in t.ple_layer_ids
        cpu_offload = bool(plan.value("PLE_CPU_OFFLOAD"))
        self.pooled = use_unified_pool()
        self.ple = (
            Qwen4ExpPooledPLE(
                config=t,
                ple_layer_index=sorted(set(t.ple_layer_ids)).index(index + 1),
                quant_config=cfg.quant_config,
                table_group=tp,
                parallel=PLEParallel(tp),
                prefix=prefix + ".ple",
                cpu_offload=cpu_offload,
            )
            if has_ple
            else None
        )
        if self.ple is not None and cpu_offload:
            cfg.compilation_config.static_forward_context[prefix + ".ple"] = self.ple
        raw_layer_type = layer_type or t.layer_types[index]
        self.layer_type = (
            "linear_attention"
            if raw_layer_type == "linear_attention"
            else "full_attention"
        )
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4ExpGatedDeltaNetAttention(
                t,
                vllm_config=cfg,
                prefix=prefix + ".linear_attn",
                gqa_interleaved_layout=False,
                pooled_conv_state_dtype=POOLED_GDN_CONV_STATE_DTYPE,
            )
            # The layer sums the TP partial outputs itself: an all-reduce on
            # the replicated path, a reduce-scatter on the sequence-parallel
            # one (see ``sequence_parallel``).
            out_proj = getattr(self.linear_attn, "out_proj", None)
            if out_proj is not None:
                out_proj.reduce_results = False
            if (
                envs.VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8
                and int(
                    getattr(cfg.parallel_config, "prefill_context_parallel_size", 1)
                    or 1
                )
                <= 1
            ):
                from vllm.model_executor.layers.linear import (
                    UnquantizedLinearMethod,
                )

                from .quant import enable_fp8_projection

                # Quantize in_proj_qkvz & out_proj; leave in_proj_ba BF16 for
                # GDN decay-gate precision.
                for _proj in (
                    getattr(self.linear_attn, "in_proj_qkvz", None),
                    out_proj,
                ):
                    if _proj is not None and isinstance(
                        getattr(_proj, "quant_method", None),
                        UnquantizedLinearMethod,
                    ):
                        enable_fp8_projection(_proj)
        else:
            scheduler_cfg = getattr(cfg, "scheduler_config", None)
            self.self_attn = Qwen4ExpQSA(
                config=t,
                max_model_len=cfg.model_config.max_model_len,
                tp_rank=tp.rank_in_group,
                tp_size=tp.world_size,
                device=cfg.device_config.device,
                cache_dtype=cfg.cache_config.cache_dtype,
                prefix=prefix + ".self_attn",
                pooled=use_unified_pool(),
                max_query_len=num_speculative_tokens(cfg) + 1,
                max_num_seqs=scheduler_cfg.max_num_seqs
                if scheduler_cfg is not None
                else 0,
            )
            cfg.compilation_config.static_forward_context[prefix + ".self_attn"] = (
                self.self_attn
            )
        self.mlp = Qwen3NextSparseMoeBlock(vllm_config=cfg, prefix=prefix + ".mlp")
        # The routed experts run the model-owned FP8 MoE method (moe_method):
        # its adaptive EP op gathers the FP8 activations over a leading axis,
        # with a token-sharded variant for SP prefill steps.
        experts = getattr(self.mlp, "experts", None)
        routed_experts = getattr(experts, "routed_experts", experts)
        if routed_experts is not None:
            moe_method.own_moe_layer(
                routed_experts,
                sequence_parallel_variant=bool(
                    plan.value("QWEN4_EXP_PREFILL_SP")
                    and plan.value("QWEN4_EXP_PREFILL_SP_MOE")
                    and index < t.num_hidden_layers
                ),
            )
        if (
            plan.value("QWEN4_EXP_PREFILL_SP_SHARED_LOCAL")
            and index
            < t.num_hidden_layers  # backbone only: the MTP draft never takes SP
            and plan.value("QWEN4_EXP_PREFILL_SP_MOE")
            and sp.enabled(tp.world_size)
            and getattr(self.mlp, "shared_expert", None) is not None
            and not getattr(self.mlp, "replicate_shared_expert", True)
        ):
            # Replicated copy of the TP-sliced shared expert for sequence-parallel steps
            # (`_sequence_parallel_moe`); same prefix, so it takes the same
            # quantization.
            self.mlp.shared_expert_local = Qwen3NextMLP(
                hidden_size=t.hidden_size,
                intermediate_size=t.shared_expert_intermediate_size,
                hidden_act=t.hidden_act,
                quant_config=cfg.quant_config,
                reduce_results=False,
                expert_gate=cast(Any, self.mlp.shared_expert_gate),
                disable_tp=True,
                prefix=prefix + ".mlp.shared_expert",
            )
        if envs.VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8:
            from vllm.model_executor.layers.linear import (
                UnquantizedLinearMethod,
            )

            from .quant import enable_fp8_projection

            for _se in (
                getattr(self.mlp, "shared_expert", None),
                getattr(self.mlp, "shared_expert_local", None),
            ):
                if _se is None:
                    continue
                for _proj in (
                    getattr(_se, "gate_up_proj", None),
                    getattr(_se, "down_proj", None),
                ):
                    if _proj is not None and isinstance(
                        getattr(_proj, "quant_method", None),
                        UnquantizedLinearMethod,
                    ):
                        enable_fp8_projection(_proj)
        self.attn_out_full = None
        if index < t.num_hidden_layers and sp.exit_all_to_all_enabled(tp.world_size):
            # Replicated copy of the attention block's TP-sliced output projection
            # for sequence-parallel steps (QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL),
            # with the prefix, quantization and dtype of the projection it copies.
            if self.layer_type == "linear_attention":
                width = t.linear_num_value_heads * t.linear_value_head_dim
                quant_config, params_dtype = cfg.quant_config, None
                out_prefix = prefix + ".linear_attn.out_proj"
            else:
                width = t.num_attention_heads * t.head_dim
                quant_config, params_dtype = None, torch.bfloat16
                out_prefix = prefix + ".self_attn.o_proj"
            self.attn_out_full = ReplicatedLinear(
                width,
                t.hidden_size,
                bias=False,
                params_dtype=params_dtype,
                quant_config=quant_config,
                prefix=out_prefix,
                return_bias=False,
                disable_tp=True,
            )
        qwen_cfg = cfg.additional_config.get("qwen4_exp", {})
        hc_up_tile = int(qwen_cfg.get("hc_prefill_up_tile", 0))
        hc_norm_tile = int(qwen_cfg.get("hc_prefill_norm_tile", 0))
        # Backbone layers use the hardware-aware auto policy by default; the
        # single-trace MTP draft (index >= num_hidden_layers) stays untiled (0).
        default_hc_mode: HcPrefillMode | None = (
            None if index < t.num_hidden_layers else 0
        )
        hc_full_tile = _hc_prefill_mode_arg(
            qwen_cfg, "hc_prefill_full_tile", default_hc_mode
        )
        hc_combine_tile = _hc_prefill_mode_arg(
            qwen_cfg, "hc_prefill_combine_tile", default_hc_mode
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config(t),
            prefill_up_tile=hc_up_tile,
            prefill_norm_tile=hc_norm_tile,
            prefill_full_tile=hc_full_tile,
            prefill_combine_tile=hc_combine_tile,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config(t),
            prefill_up_tile=hc_up_tile,
            prefill_norm_tile=hc_norm_tile,
            prefill_full_tile=hc_full_tile,
            prefill_combine_tile=hc_combine_tile,
        )

    def forward(
        self,
        hidden,
        positions,
        input_ids,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
        ple_raw_embeddings=None,
        sequence_parallel=False,
        sp_pad=0,
        gdn_step_metadata_cache=None,
        replicated_token_shard=False,
        sp_microbatch=None,
        combine_from=None,
        defer_combine=False,
        qsa_plan=None,
        ple_combined_raw=None,
    ):
        """``sequence_parallel``: ``hidden`` and the result are this TP rank's
        token shard; the token-indexed inputs still cover the whole step.
        ``sp_microbatch``: the step's ``sequence_parallel.MicroBatchPlan``
        (VLLM_TPU_SP_MICROBATCH_OVERLAP); the attention side runs in its token
        halves (``_attention_in_halves``).
        ``sp_pad``: the shard's HC streams are padded to a multiple of this many
        rows; only the real rows enter collectives, attention and the MoE.
        ``replicated_token_shard``: the replicated prefill graph of
        VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD; QSA runs the
        token-sharded indexer.
        ``combine_from``: the previous layer's deferred mlp combine,
        ``(hc, block_output, residuals)``, in place of ``hidden``; it runs as
        ``hc.combine_mix`` into this layer's attn mix (a layer without PLE).
        ``defer_combine``: return this layer's mlp combine inputs,
        ``(block_output, residuals)``, instead of its output."""
        num_tokens = input_ids.shape[0] if sequence_parallel else None
        rows = (
            num_tokens // sp.tp_world_size()
            if sp_pad and num_tokens is not None
            else None
        )
        if combine_from is not None:
            assert self.ple is None and not sequence_parallel
            prev_hc, prev_output, prev_residual = combine_from
            block, residual = prev_hc.combine_mix(
                prev_output,
                prev_residual,
                self.attn_hyper_connection,
                prefill_fused=False,
                prefill_fold=envs.TPU_QWEN4_HC_PREFILL_FOLD,
            )
        else:
            hidden = self.apply_ple(
                hidden,
                input_ids,
                query_start_loc,
                ngram_context,
                state_slots,
                context_lens,
                ple_raw_embeddings,
                sequence_parallel=sequence_parallel,
                sp_pad=sp_pad,
                ple_combined_raw=ple_combined_raw,
            )
            block, residual = self.attn_hyper_connection.mix(hidden)
        if sp_pad:
            block = sp.unpad(block, rows)
        if sequence_parallel and sp_microbatch is not None:
            block = self._attention_in_halves(
                block,
                positions,
                QSAMetadata(
                    query_start_loc,
                    context_lens,
                    state_slots,
                    main_block_table,
                    compressed_block_table,
                ),
                sp_microbatch,
                gdn_step_metadata_cache,
            )
        else:
            # QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL: project after the exchange.
            exit_all_to_all = sequence_parallel and self.attn_out_full is not None
            unprojected = {"output_projection": False} if exit_all_to_all else {}
            if sequence_parallel:
                block = sp.gather_attention_input(block, num_tokens)
            if self.layer_type == "linear_attention":
                block = self.linear_attn(block, gdn_step_metadata_cache, **unprojected)
            else:
                block = self.self_attn.forward_with_indices(
                    block,
                    positions,
                    QSAMetadata(
                        query_start_loc,
                        context_lens,
                        state_slots,
                        main_block_table,
                        compressed_block_table,
                    ),
                    reduce=False,
                    token_shard=(
                        (
                            sequence_parallel
                            and bool(plan.value("VLLM_TPU_QSA_INDEXER_TOKEN_SHARD"))
                        )
                        or (
                            replicated_token_shard
                            and self.self_attn.replicated_token_shard
                        )
                    ),
                    decode_token_shard=(
                        not sequence_parallel and self.self_attn.decode_token_shard
                    ),
                    **unprojected,
                    **({"qsa_plan": qsa_plan} if qsa_plan is not None else {}),
                )[0]
            if exit_all_to_all:
                block = self.attn_out_full(sp.heads_to_token_owners(block))
            else:
                block = sp.reduce(block, sequence_parallel)
        block, residual = self.attn_hyper_connection.combine_mix(
            sp.pad_shard(block, sp_pad), residual, self.mlp_hyper_connection
        )
        # GDN may leave padded rows unwritten; MoE dispatch requires finite inputs.
        if sequence_parallel:
            valid_tokens = sp.shard(valid_tokens[:, None])[:, 0]
        if sp_pad:
            block = sp.unpad(block, rows)
        from vllm_torchtpu.models.qwen4_exp.experimental.moe_decode import (
            kernel_masks_padding,
        )

        # FUSED_MOE_DECODE_KERNEL_PADDING_MASK: the armed MoE op zeroes the
        # rows past the padding mask's real-row count itself.
        if sequence_parallel or not kernel_masks_padding(self.mlp):
            block = torch.where(valid_tokens[:, None], block, 0)
        if sequence_parallel:
            moe = self._sequence_parallel_moe(block, num_tokens, valid_tokens)
        else:
            moe = self.mlp(block)
        if defer_combine:
            return sp.pad_shard(moe, sp_pad), residual
        return self.mlp_hyper_connection.combine(sp.pad_shard(moe, sp_pad), residual)

    def apply_ple(
        self,
        hidden,
        input_ids,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        ple_raw_embeddings=None,
        sequence_parallel=False,
        sp_pad=0,
        ple_combined_raw=None,
        uniform_windows=False,
    ):
        """``hidden`` plus this layer's per-layer embedding (unchanged without PLE).

        ``ple_combined_raw``: this layer's raw n-gram rows already combined across
        ranks (the megakernel's merged head embedding).

        ``sequence_parallel``: ``hidden`` is this TP rank's token shard, padded
        to a multiple of ``sp_pad`` rows when that is set (see ``pad_shard``).
        """
        if self.ple is None:
            return hidden
        ple_slots = state_slots
        speculative = None
        prefill_ckpt = None
        if self.pooled:
            per_layer = cast(
                dict[str, AttentionMetadata], get_forward_context().attn_metadata
            )
            ple_metadata = per_layer[self.ple.prefix]
            ple_slots = mamba_state_of(ple_metadata)
            assert ple_slots is not None
            speculative = ple_speculative_state(ple_metadata)
            # VLLM_TPU_MAMBA_TAIL_FOLD: this PLE group's checkpoint blocks.
            prefill_ckpt = prefill_checkpoint_of(ple_metadata, ple_slots.shape[0])
        source = hidden
        if sp_pad:
            source = sp.unpad(hidden, input_ids.shape[0] // sp.tp_world_size())
        addend = self.ple.forward_with_history(
            source,
            PLEInputs(input_ids, query_start_loc, ngram_context),
            ple_slots,
            context_lens > 0,
            query_start_loc[-1:],
            ple_raw_embeddings,
            speculative,
            sequence_parallel=sequence_parallel,
            prefill_ckpt=prefill_ckpt,
            combined_raw=ple_combined_raw,
            uniform_windows=uniform_windows,
        )
        return hidden + sp.pad_shard(addend, sp_pad)

    def _attention_in_halves(
        self, block, positions, metadata, plan, gdn_step_metadata_cache
    ):
        """The attention side of a sequence-parallel layer, token half by token
        half (VLLM_TPU_SP_MICROBATCH_OVERLAP): this rank's rows of the summed
        attention output, as ``sp.reduce`` of the whole step's would give.

        ``block`` is this rank's (unpadded) shard, rows of half A then half B
        (``sequence_parallel``). Half ``g``'s all-gather depends only on its
        own rows and half A's reduce-scatter only on A's output, so the
        SparseCore can gather B and reduce A while the TensorCore computes the
        other half. Every all-gather is issued before the first core. The
        cores run in token order: B's GDN resumes from the state A wrote, and
        B's queries attend the keys A wrote (``sp.MicroBatchPlan``).
        """
        gathered = [
            sp.all_gather_rows(part) for part in sp.group_rows(block, plan.groups)
        ]
        outputs, selections = [], []
        for g, rows in enumerate(gathered):
            if self.layer_type == "linear_attention":
                partial_out = self.linear_attn(
                    rows, gdn_step_metadata_cache, sp_half=(plan, g)
                )
            else:
                starts, context = plan.qsa(
                    metadata.query_start_loc, metadata.context_lens, g
                )
                partial_out, selected = self.self_attn.forward_with_indices(
                    rows,
                    plan.positions(positions, g),
                    QSAMetadata(
                        starts,
                        context,
                        metadata.state_slots,
                        metadata.main_block_table,
                        metadata.compressed_block_table,
                    ),
                    reduce=False,
                    replicated_indexer=envs.VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP,
                    token_shard=envs.VLLM_TPU_QSA_INDEXER_TOKEN_SHARD,
                    write_sink=False,
                )
                selections.append(selected)
            outputs.append(sp.reduce_scatter_rows(partial_out))
        if selections and getattr(self.self_attn, "_selection_sink", None) is not None:
            self.self_attn.write_selection_sink(torch.cat(selections))
        return torch.cat(outputs)

    def _sequence_parallel_moe(self, block, num_tokens, valid_tokens):
        """The MoE block's output at this rank's rows of a sharded step.

        With a token-sharded adaptive EP op (plan QWEN4_EXP_PREFILL_SP_MOE) the
        routed experts take this rank's rows directly and the TP-sliced
        shared expert's partial sum is reduce-scattered: the same terms
        MoERunner adds, (all-reduced shared) + (routed). Otherwise the block
        runs on the gathered rows (its EP kernel takes replicated rows and
        returns them reduced) and this rank keeps its rows.

        ``valid_tokens`` marks this rank's real rows; the padding rows of
        ``block`` are zero.
        """
        mlp = self.mlp
        routed = getattr(getattr(mlp, "experts", None), "routed_experts", None)
        method = getattr(routed, "quant_method", None)
        shared_expert = getattr(mlp, "shared_expert", None)
        if (
            not plan.value("QWEN4_EXP_PREFILL_SP_MOE")
            or routed is None
            or getattr(method, moe_method.SEQUENCE_PARALLEL_OP_ATTR, None) is None
            or shared_expert is None
            or getattr(mlp, "replicate_shared_expert", True)
        ):
            return sp.shard(mlp(sp.gather(block, num_tokens)))
        from .kernels.adaptive_fused_moe import vllm_adapter as adaptive_moe

        router_logits, _ = mlp.gate(block)
        if envs.MOE_ADAPTIVE_SKIP_UNROUTED and envs.TPU_MOE_SKIP_PADDED_TOKENS:
            # Zeroed padding rows tie on every logit and would all route to the
            # same experts of one rank; NaN logits route them nowhere (the gate
            # and mask of VllmFp8MoEMethodTPU.apply_monolithic, on this rank's rows).
            router_logits = torch.where(
                valid_tokens[:, None], router_logits, float("nan")
            )
        w1_scale, w2_scale = adaptive_moe.runtime_channel_scales(
            routed, routed.w13_weight_scale_inv, routed.w2_weight_scale_inv
        )
        output = adaptive_moe.run_adaptive_fused_moe(
            method,
            block,
            routed.w13_weight,
            routed.w2_weight,
            w1_scale,
            w2_scale,
            router_logits,
            attr=moe_method.SEQUENCE_PARALLEL_OP_ATTR,
        )
        local = getattr(mlp, "shared_expert_local", None)
        if local is not None:
            # This rank's rows through the replicated shared expert: no gather, no
            # reduce.
            return local(block) + output
        shared = sp.reduce(shared_expert(sp.gather(block, num_tokens)), True)
        return shared + output

    def forward_rows(
        self,
        hidden,
        positions,
        rows,
        query_start_loc,
        state_slots,
        context_lens,
        main_block_table,
        compressed_block_table,
    ):
        """``forward`` evaluated at token ``rows`` only (-1: an empty row).

        Attention still writes its caches for every token. Everything else
        in the layer is row-wise, so the attention output, both
        hyper-connection combines and the MoE run on the selected rows.
        Returns [len(rows), hc*H].
        """
        if self.ple is not None or self.layer_type == "linear_attention":
            raise NotImplementedError("Row selection needs a QSA layer without PLE")
        block, (hyper_input, normed) = self.attn_hyper_connection.mix(hidden)
        block = self.self_attn.forward_with_indices(
            block,
            positions,
            QSAMetadata(
                query_start_loc,
                context_lens,
                state_slots,
                main_block_table,
                compressed_block_table,
            ),
            rows=rows,
        )[0]
        picked = rows.clamp_min(0)
        block, residual = self.attn_hyper_connection.combine_mix(
            block, (hyper_input[picked], normed[picked]), self.mlp_hyper_connection
        )
        block = torch.where((rows >= 0)[:, None], block, 0)
        return self.mlp_hyper_connection.combine(self.mlp(block), residual)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "intermediate_tensors": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpBackbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.prefix = "model"
        t = cfg.model_config.hf_text_config
        self.hc_count = t.hc_count
        # The MTP draft consumes the pre-final-mixer multi-stream hidden state
        # [T, hc_count * H]; it is returned as the second (aux) output.
        self.emit_mtp_hidden = num_speculative_tokens(cfg) > 0
        # Row multiple the sequence-parallel graph pads its HC streams to;
        # set by Qwen4ExpForCausalLM with QWEN4_EXP_PREFILL_SP_PAD_HC.
        self.sp_pad_rows = 0
        # Pipeline stages: this worker builds only its own decoder layers
        # (the rest are PPMissingLayer placeholders, so every layer keeps its
        # global index and name); the first stage embeds, the last mixes.
        self.stage = stage_layers(cfg)
        self.first_stage, self.last_stage = is_first_stage(cfg), is_last_stage(cfg)
        embed_cls = (
            _ReplicatedTargetEmbedding
            if envs.VLLM_TPU_TARGET_EMBED_REPL
            and VocabParallelEmbedding is _VLLM_VOCAB_PARALLEL_EMBEDDING
            else VocabParallelEmbedding
        )
        self.embed_tokens = (
            embed_cls(t.vocab_size, t.hidden_size)
            if self.first_stage
            else PPMissingLayer()
        )
        self.layers = nn.ModuleList(
            [
                Qwen4ExpDecoderLayer(cfg, i, f"model.layers.{i}")
                if i in self.stage
                else PPMissingLayer()
                for i in range(t.num_hidden_layers)
            ]
        )
        self.host_ple_index = next(
            (
                i
                for i in self.stage
                if (ple := cast(Qwen4ExpDecoderLayer, self.layers[i]).ple) is not None
                and ple.cpu_offload
            ),
            None,
        )
        # All QSA layers in this model use the same position/rotation config.
        # Share the immutable device buffer so XLA can reuse position gathers;
        # request-owned KV, ring and tags remain separate for every layer.
        attentions = [
            layer.self_attn
            for layer in (
                cast(Qwen4ExpDecoderLayer, self.layers[i]) for i in self.stage
            )
            if layer.layer_type == "full_attention"
        ]
        for attention in attentions[1:]:
            attention.rope_cache = attentions[0].rope_cache
        # VLLM_TPU_QSA_STEP_PLAN (default off): index of the first target QSA
        # layer in this PP stage that builds the step plan for row-shard graphs.
        self._step_plan_layer = next(
            (
                i
                for i in self.stage
                for layer in (cast(Qwen4ExpDecoderLayer, self.layers[i]),)
                if getattr(layer, "layer_type", None) == "full_attention"
                and getattr(layer.self_attn, "step_plan_enabled", False)
            ),
            None,
        )
        qwen_cfg = cfg.additional_config.get("qwen4_exp", {})
        hc_up_tile = int(qwen_cfg.get("hc_prefill_up_tile", 0))
        hc_norm_tile = int(qwen_cfg.get("hc_prefill_norm_tile", 0))
        hc_full_tile = _hc_prefill_mode_arg(qwen_cfg, "hc_prefill_full_tile", None)
        self.hyper_connection_mixer = (
            GatedResidual(
                hc_config(t),
                use_combine=False,
                prefill_up_tile=hc_up_tile,
                prefill_norm_tile=hc_norm_tile,
                prefill_full_tile=hc_full_tile,
            )
            if self.last_stage
            else PPMissingLayer()
        )
        self.hidden_width = self.hc_count * t.hidden_size

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embed_tokens
        table = getattr(emb, "_q38_repl_table", None)
        if table is not None:
            return replicated_lookup(table, input_ids)
        if (
            envs.VLLM_TPU_MTP_FAST_STEP
            and tp_ar_decode._ARMED is not None
            and int(getattr(emb, "tp_size", 1)) > 1
            and getattr(emb, "reduce_results", True) is True
            and getattr(emb, "parallel_group", None) is None
            and not getattr(emb, "use_fused_embedding", False)
            and (
                getattr(emb, "_tpu_partial", None) is not None
                or (hasattr(emb, "shard_indices") and hasattr(emb, "quant_method"))
            )
        ):
            tpu_partial = getattr(emb, "_tpu_partial", None)
            if tpu_partial is not None:
                part = tpu_partial(input_ids)
            else:
                masked, mask = get_masked_input_and_mask(
                    input_ids,
                    getattr(
                        emb,
                        "org_vocab_start_index",
                        emb.shard_indices.org_vocab_start_index,
                    ),
                    getattr(
                        emb,
                        "org_vocab_end_index",
                        emb.shard_indices.org_vocab_end_index,
                    ),
                    getattr(
                        emb,
                        "num_org_vocab_padding",
                        emb.shard_indices.num_org_vocab_padding,
                    ),
                    getattr(
                        emb,
                        "added_vocab_start_index",
                        emb.shard_indices.added_vocab_start_index,
                    ),
                    getattr(
                        emb,
                        "added_vocab_end_index",
                        emb.shard_indices.added_vocab_end_index,
                    ),
                )
                part = emb.quant_method.embedding(emb, masked.long())
                part = part.masked_fill(mask.unsqueeze(-1), 0)
            if tp_ar_decode.use_kernel(part):
                return tp_ar_decode.kernel_all_reduce(part)
            return tensor_model_parallel_all_reduce(part)
        return emb(input_ids)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        # The multi-stream hidden state [T, hc_count * H] crosses stages
        # before the final mixer collapses it. The TPU hand-off sends
        # hidden_states + residual as one tensor and hands the next stage a
        # zero residual; this model has no separate residual, so it rides as
        # zeros and the sum is exact.
        return IntermediateTensors(
            {
                key: torch.zeros(
                    (batch_size, self.hidden_width), dtype=dtype, device=device
                )
                for key in ("hidden_states", "residual")
            }
        )

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        intermediate_tensors: IntermediateTensors | None = None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        """The replicated-TP backbone; sequence-parallel steps go to
        ``Qwen4ExpBackboneSP``, a separate compiled graph over the same layers."""
        return Qwen4ExpBackbone._forward_impl(
            self,
            input_ids,
            positions,
            inputs_embeds,
            sequence_parallel=False,
            intermediate_tensors=intermediate_tensors,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
        )

    def _forward_impl(
        self,
        input_ids,
        positions,
        inputs_embeds,
        *,
        sequence_parallel: bool,
        intermediate_tensors: IntermediateTensors | None = None,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
        replicated_token_shard: bool = False,
    ):
        # Resolve host lookup before any decoder work so shape arithmetic
        # stays in the main graph and model preparation precedes the D2H wait.
        ple_raw_embeddings = None
        ple_token = None
        ple: Any = None
        ple_inputs: Any = None
        stage = getattr(self, "stage", range(len(self.layers)))
        first_stage = getattr(self, "first_stage", True)
        last_stage = getattr(self, "last_stage", True)
        if self.host_ple_index is not None:
            ple = cast(Qwen4ExpDecoderLayer, self.layers[self.host_ple_index]).ple
            assert ple is not None
            ple_inputs = PLEInputs(input_ids, query_start_loc, ngram_context)
            if (
                plan.value("VLLM_TPU_PLE_HOST_OVERLAP")
                and self.host_ple_index > stage.start
                and not sequence_parallel
                # The replicated prefill graph's token-shard all-gathers keep
                # the single boundary too.
                and not replicated_token_shard
            ):
                # Start the ids' copy now; finish it just before the PLE layer
                # so the earlier layers run on the device meanwhile. The
                # sequence-parallel prefill graph keeps the single boundary: a
                # split between its sharded layers leaves the SP all-gather
                # with a symbolic size that the TPU compiler rejects, and its
                # steps are long enough that the host lookup barely shows.
                ple_token = ple.lookup_start(ple_inputs, query_start_loc[-1:])
            else:
                ple_raw_embeddings = ple.lookup_for_model(
                    ple_inputs, query_start_loc[-1:]
                )
        num_tokens = input_ids.shape[0]
        sp_pad = self.sp_pad_rows if sequence_parallel else 0
        stage_list = list(stage)
        ple_combined_by_layer: dict[int, torch.Tensor] = {}
        if (
            envs.VLLM_TPU_PLE_FAST_DMA_PREFETCH
            and self.host_ple_index is None
            and not sequence_parallel
            and not replicated_token_shard
        ):
            prefetch_inputs = PLEInputs(
                input_ids.to(torch.int64), query_start_loc, ngram_context
            )
            prefetch_valid = query_start_loc[-1:]
            for idx in stage_list[1:]:
                layer_ple = getattr(self.layers[idx], "ple", None)
                if layer_ple is not None and not getattr(
                    layer_ple, "cpu_offload", False
                ):
                    ple_combined_by_layer[idx] = layer_ple.parallel.combine(
                        layer_ple.lookup_partial(prefetch_inputs, prefetch_valid)
                    )
        # VLLM_TPU_SP_MICROBATCH_OVERLAP: the step's token halves.
        sp_microbatch = None
        if first_stage:
            hidden = inputs_embeds
            if hidden is None and not (sequence_parallel and self._sp_embed_rs()):
                hidden = self._embed_tokens(input_ids)
            if sequence_parallel:
                sp.check_divisible(num_tokens)
                if sp.microbatch_groups() > 1:
                    sp_microbatch = sp.MicroBatchPlan(
                        num_tokens, sp.microbatch_groups(), sp.fold_align_grid()
                    )
                    sp.check_divisible(num_tokens, sp_microbatch.groups)
                hidden = (
                    self._sp_embed_shard(input_ids)
                    if hidden is None
                    else sp.shard(hidden)
                )
            rows = hidden.shape[0]
            hidden = sp.pad_shard(hidden.repeat(1, self.hc_count), sp_pad)
        else:
            # A later stage resumes from the previous stage's streams (TP1
            # stages: no sequence-parallel sharding to undo).
            assert intermediate_tensors is not None and not sequence_parallel
            hidden = intermediate_tensors["hidden_states"]
            rows = hidden.shape[0]
        # One step-metadata memo for every GDN layer of this forward.
        gdn_step_metadata_cache = (
            GdnStepMetadataCache()
            if plan.value("VLLM_TPU_GDN_HOIST_METADATA")
            or envs.VLLM_TPU_GDN_STEP_KERNEL_METADATA
            else None
        )
        fold = (
            envs.TPU_QWEN4_HC_DECODE_FOLD or envs.TPU_QWEN4_HC_PREFILL_FOLD
        ) and not sequence_parallel
        pending = None
        # VLLM_TPU_QSA_STEP_PLAN: one step plan for every QSA layer's row-shard
        # op (None off row-shard graphs).
        qsa_plan = None
        if (
            getattr(self, "_step_plan_layer", None) is not None
            and not sequence_parallel
        ):
            plan_attn = cast(
                Qwen4ExpDecoderLayer, self.layers[self._step_plan_layer]
            ).self_attn
            plan_metadata = QSAMetadata(
                query_start_loc,
                context_lens,
                state_slots,
                main_block_table,
                compressed_block_table,
            )
            plan_attn.step_plan_touch(positions, plan_metadata)
            qsa_plan = plan_attn.qsa_step_plan(
                num_tokens, positions.to(torch.int64), plan_metadata
            )
        for position, index in enumerate(stage_list):
            layer = self.layers[index]
            if ple_token is not None and index == self.host_ple_index:
                ple_raw_embeddings = ple.lookup_finish(ple_token, ple_inputs, hidden)
            if position + 1 < len(stage_list):
                following = cast(
                    Qwen4ExpDecoderLayer, self.layers[stage_list[position + 1]]
                )
                defer = fold and following.ple is None
            else:
                defer = fold and last_stage
            layer_kwargs: dict[str, Any] = dict(
                sequence_parallel=sequence_parallel,
                sp_pad=sp_pad,
                gdn_step_metadata_cache=gdn_step_metadata_cache,
                replicated_token_shard=replicated_token_shard,
                sp_microbatch=sp_microbatch,
            )
            if pending is not None or defer:
                layer_kwargs["combine_from"] = pending
                layer_kwargs["defer_combine"] = defer
            if qsa_plan is not None:
                layer_kwargs["qsa_plan"] = qsa_plan
            if index in ple_combined_by_layer:
                layer_kwargs["ple_combined_raw"] = ple_combined_by_layer[index]
            output = layer(
                hidden,
                positions.to(torch.int64),
                input_ids.to(torch.int64),
                query_start_loc,
                ngram_context,
                state_slots,
                context_lens,
                valid_tokens,
                main_block_table,
                compressed_block_table,
                ple_raw_embeddings,
                **layer_kwargs,
            )
            if defer:
                pending, hidden = (layer.mlp_hyper_connection, *output), None
            else:
                pending, hidden = None, output
        if not last_stage:
            no_residual = (
                shared_envs.VLLM_TPU_QWEN4_PP_NO_RESIDUAL  # experimental-env-read: pp
            )
            if no_residual:
                return IntermediateTensors({"hidden_states": hidden})
            return IntermediateTensors(
                {"hidden_states": hidden, "residual": torch.zeros_like(hidden)}
            )
        if pending is not None:
            last_hc, last_output, last_residual = pending
            mixed, (hidden, _) = last_hc.combine_mix(
                last_output,
                last_residual,
                self.hyper_connection_mixer,
                prefill_fused=False,
                prefill_fold=envs.TPU_QWEN4_HC_PREFILL_FOLD,
            )
        else:
            mixed = self.hyper_connection_mixer.mix(hidden)[0]
        if sp_pad:
            mixed, hidden = sp.unpad(mixed, rows), sp.unpad(hidden, rows)
        if sequence_parallel:
            mixed = sp.gather(mixed, num_tokens)
            if self.emit_mtp_hidden:
                hidden = sp.gather(hidden, num_tokens)
        if self.emit_mtp_hidden:
            return mixed, hidden
        return mixed

    def _sp_embed_rs(self) -> bool:
        """VLLM_TPU_QWEN4_EXP_SP_EMBED_RS, where the embedding layout allows it: a
        BF16 vocab-parallel table over the TP group whose forward would mask
        and all-reduce (the layout ``_sp_embed_shard`` reproduces)."""
        emb = self.embed_tokens
        return bool(
            envs.VLLM_TPU_QWEN4_EXP_SP_EMBED_RS
            and getattr(emb, "_q38_repl_table", None) is None
            and getattr(emb, "tp_size", 1) > 1
            # The pinned vLLM's VocabParallelEmbedding has no `reduce_results`
            # field; its forward always all-reduces.
            and getattr(emb, "reduce_results", True) is True
            and getattr(emb, "parallel_group", None) is None
            and not getattr(emb, "use_fused_embedding", False)
            and emb.weight.dtype == torch.bfloat16
        )

    def _sp_embed_shard(self, input_ids):
        """This rank's rows of the token embedding on a sequence-parallel step.

        The vocab-parallel lookup is masked exactly as the embedding's forward
        masks it, then reduce-scattered to the rank's rows (in the layout of
        ``sp.shard``, token halves included) instead of all-reduced whole and
        sliced. Each element has exactly one non-zero owner, so the sum is the
        owner's value in any order: bitwise equal, at half the collective bytes.
        """
        emb = self.embed_tokens
        masked, mask = get_masked_input_and_mask(
            input_ids,
            emb.shard_indices.org_vocab_start_index,
            emb.shard_indices.org_vocab_end_index,
            emb.shard_indices.num_org_vocab_padding,
            emb.shard_indices.added_vocab_start_index,
            emb.shard_indices.added_vocab_end_index,
        )
        part = emb.quant_method.embedding(emb, masked.long())
        part = part.masked_fill(mask.unsqueeze(-1), 0)
        return sp.reduce(part, True)

    def _megakernel_host_ple(self, input_ids, query_start_loc, ngram_context):
        """With PLE CPU offload, the per-layer embedding rows of the megakernel
        programs'
        PLE layer, looked up on the host as ``_forward_impl`` does (None with the table
        on HBM). The kernels never read the PLE table: apply_ple runs before the head
        group that starts at the PLE layer, so the host rows go in there."""
        if self.host_ple_index is None:
            return None
        from .megakernel import envs as mk_envs

        if not mk_envs.VLLM_TPU_MK_HOST_PLE:
            raise AssertionError(
                "segments need the PLE table on HBM (or VLLM_TPU_MK_HOST_PLE=1)"
            )
        ple = cast(Qwen4ExpDecoderLayer, self.layers[self.host_ple_index]).ple
        assert ple is not None
        return ple.lookup_for_model(
            PLEInputs(input_ids, query_start_loc, ngram_context), query_start_loc[-1:]
        )

    def _merged_head_embed(
        self, input_ids, ids64, query_start_loc, ngram_context, groups
    ):
        """VLLM_TPU_MK_PLE_TRIM: the token embedding and the resident PLE raw rows of
        the head groups ``groups`` (lists of layer ids) reduced by ONE all-reduce
        (``merged_embed_all_reduce``); ``(embedding, {layer: combined raw})``, or
        None where the layout does not allow it (the separate collectives then run).
        """
        from .megakernel import envs as mk_envs

        emb = self.embed_tokens
        if (
            not mk_envs.VLLM_TPU_MK_PLE_TRIM
            or getattr(emb, "_q38_repl_table", None) is not None
            or emb.tp_size == 1
            # The pinned vLLM's VocabParallelEmbedding has no `reduce_results` field
            # (newer releases do): its forward always all-reduces, so a missing field
            # means True. A direct read raised inside the whole-step trace (za8d).
            or getattr(emb, "reduce_results", True) is not True
            or getattr(emb, "parallel_group", None) is not None
            or getattr(emb, "use_fused_embedding", False)
            or emb.weight.dtype != torch.bfloat16
            # Measured (v7x, 8 ranks): one merged all-reduce wins at 4 rows
            # (19 -> 11 us) and loses from 16 rows on (36 -> 45 us).
            or input_ids.shape[0] > 8
        ):
            return None
        layers = cast(Sequence[Qwen4ExpDecoderLayer], self.layers)
        tp = get_tp_group()
        ples = [
            (group[0], layers[group[0]].ple)
            for group in groups
            if layers[group[0]].ple is not None
        ]
        if not ples or any(
            p.cpu_offload or p.parallel.across_dp or p.parallel.group is not tp
            for _, p in ples
        ):
            return None
        masked, mask = get_masked_input_and_mask(
            input_ids,
            emb.shard_indices.org_vocab_start_index,
            emb.shard_indices.org_vocab_end_index,
            emb.shard_indices.num_org_vocab_padding,
            emb.shard_indices.added_vocab_start_index,
            emb.shard_indices.added_vocab_end_index,
        )
        part = emb.quant_method.embedding(emb, masked.long())
        part = part.masked_fill(mask.unsqueeze(-1), 0)
        inputs = PLEInputs(ids64, query_start_loc, ngram_context)
        raws = [p.lookup_partial(inputs, query_start_loc[-1:]) for _, p in ples]
        embedding, combined = merged_embed_all_reduce(
            part, raws, tensor_model_parallel_all_reduce
        )
        return embedding, {i: raw for (i, _), raw in zip(ples, combined, strict=True)}

    def forward_segments(
        self,
        input_ids,
        positions,
        segment_call,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        """``forward`` with the layers between QSA attention cores in megakernels.

        Layers before the first QSA layer run as in ``forward``. For each QSA
        layer ``l`` this runs its attention hyper-connection mix and attention
        core (cache writes, indexer, sparse attention), then
        ``segment_call(s, hidden, attention)`` returns the residual after the
        layers that follow, up to the next QSA attention core: ``l``'s output
        projection and MoE, then the linear-attention layers until the next QSA
        layer (the last segment ends after ``l``'s MoE).
        """
        ple_raw = self._megakernel_host_ple(input_ids, query_start_loc, ngram_context)
        positions64 = positions.to(torch.int64)
        ids64 = input_ids.to(torch.int64)
        head_groups = getattr(segment_call, "head_groups", None)
        head_set = getattr(segment_call, "mk_head_set", None)
        merged = (
            self._merged_head_embed(
                input_ids,
                ids64,
                query_start_loc,
                ngram_context,
                [
                    g
                    for h, g in enumerate(head_groups)
                    if head_set is None or h in head_set
                ],
            )
            if head_groups
            else None
        )
        combined = {} if merged is None else merged[1]
        embedding = self._embed_tokens(input_ids) if merged is None else merged[0]
        hidden = embedding.repeat(1, self.hc_count)
        layers = cast(Sequence[Qwen4ExpDecoderLayer], self.layers)
        qsa_layers = [
            i for i, layer in enumerate(layers) if layer.layer_type == "full_attention"
        ]
        if head_groups:
            # Layers before the first QSA layer: one kernel call per group, the
            # per-layer embedding added before the group that starts at its layer.
            for h, group in enumerate(head_groups):
                if head_set is not None and h not in head_set:
                    for stock in layers[group[0] : group[-1] + 1]:
                        hidden = stock(
                            hidden,
                            positions64,
                            ids64,
                            query_start_loc,
                            ngram_context,
                            state_slots,
                            context_lens,
                            valid_tokens,
                            main_block_table,
                            compressed_block_table,
                        )
                    continue
                # Megakernel steps are uniform verify windows (the driver's gate),
                # so the PLE conv may take the bounded op (PLE_DECODE_BOUNDED).
                hidden = layers[group[0]].apply_ple(
                    hidden,
                    ids64,
                    query_start_loc,
                    ngram_context,
                    state_slots,
                    context_lens,
                    ple_raw if group[0] == self.host_ple_index else None,
                    ple_combined_raw=combined.get(group[0]),
                    uniform_windows=True,
                )
                hidden = segment_call.head(h, hidden)
        else:
            for layer in layers[: qsa_layers[0]]:
                hidden = layer(
                    hidden,
                    positions64,
                    ids64,
                    query_start_loc,
                    ngram_context,
                    state_slots,
                    context_lens,
                    valid_tokens,
                    main_block_table,
                    compressed_block_table,
                )
        metadata = QSAMetadata(
            query_start_loc,
            context_lens,
            state_slots,
            main_block_table,
            compressed_block_table,
        )
        # Small buckets run the QSA sparse attention inside the segment kernel:
        # the stock op then stops after the indexer (`select_for_kernel`).
        # Only read the token count when enabled: a branch on it in a traced
        # graph is rejected, so the default (0) must not touch it.
        cap = getattr(segment_call, "attention_rows", 0)
        in_kernel = bool(cap) and int(hidden.shape[0]) <= cap
        # `mk_segments`: segments from this index on run their stock layers
        # (a config int, not a shape; for bisecting the served program).
        n_mk = getattr(segment_call, "mk_segments", None)
        n_mk = len(qsa_layers) if n_mk is None else int(n_mk)
        # `mk_segment_set`: only these segments run their kernel (bisection).
        mk_set = getattr(segment_call, "mk_segment_set", None)
        ends = qsa_layers[1:] + [len(layers)]
        stop_last = bool(getattr(segment_call, "stop_before_last", False))
        for s, i in enumerate(qsa_layers):
            if stop_last and s == len(qsa_layers) - 1:
                # `wholecheck` cut reference: the residual entering the last QSA layer,
                # before its cache-writing attention core.
                return hidden
            layer = layers[i]
            if s >= n_mk or (mk_set is not None and s not in mk_set):
                for stock in layers[i : ends[s]]:
                    hidden = stock(
                        hidden,
                        positions64,
                        ids64,
                        query_start_loc,
                        ngram_context,
                        state_slots,
                        context_lens,
                        valid_tokens,
                        main_block_table,
                        compressed_block_table,
                    )
                continue
            block, _ = layer.attn_hyper_connection.mix(hidden, small_rows=True)
            if in_kernel:
                attention = layer.self_attn.select_for_kernel(
                    block, positions64, metadata
                )
            else:
                attention = layer.self_attn.attend(
                    block, positions64, metadata, request_shard=False
                )
            hidden = segment_call(s, hidden, attention)
        mixed = self.hyper_connection_mixer.mix(hidden, small_rows=True)[0]
        if self.emit_mtp_hidden:
            return mixed, hidden
        return mixed

    def forward_wholestep(
        self,
        input_ids,
        positions,
        segment_call,
        whole,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
        with_pre_last=False,
        defer_head: bool | None = None,
        small_whole: bool = False,
    ):
        """``forward_segments`` with layers ``whole``'s first .. last-1 in ONE
        whole-step
        megakernel call (attention, indexer and cache writes in-kernel / in-call).

        Head groups as in ``forward_segments``; then ``whole`` (layers 3..46); the last
        QSA
        layer keeps its stock attention core and the segment kernel for the rest.
        """
        ple_raw = self._megakernel_host_ple(input_ids, query_start_loc, ngram_context)
        ids64 = input_ids.to(torch.int64)
        positions64 = positions.to(torch.int64)
        merged = self._merged_head_embed(
            input_ids, ids64, query_start_loc, ngram_context, segment_call.head_groups
        )
        combined = {} if merged is None else merged[1]
        embedding = self._embed_tokens(input_ids) if merged is None else merged[0]
        hidden = embedding.repeat(1, self.hc_count)
        layers = cast(Sequence[Qwen4ExpDecoderLayer], self.layers)
        use_defer_head = bool(
            (
                defer_head
                if defer_head is not None
                else bool(getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST", False))
            )
            and getattr(segment_call, "can_defer_head_scatter", lambda: False)()
            and getattr(whole, "supports_deferred_head_ckpts", lambda _n: False)(
                len(segment_call.head_groups)
            )
        )
        deferred_ckpts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = (
            [] if use_defer_head else None
        )
        for h, group in enumerate(segment_call.head_groups):
            # Uniform verify windows, as in `forward_segments`.
            hidden = layers[group[0]].apply_ple(
                hidden,
                ids64,
                query_start_loc,
                ngram_context,
                state_slots,
                context_lens,
                ple_raw if group[0] == self.host_ple_index else None,
                ple_combined_raw=combined.get(group[0]),
                uniform_windows=True,
            )
            if deferred_ckpts is not None:
                hidden, ck = segment_call.head_deferred(h, hidden)
                deferred_ckpts.append(ck)
            else:
                hidden = segment_call.head(h, hidden)
        if deferred_ckpts is not None:
            hidden = whole(
                hidden,
                positions,
                query_start_loc,
                context_lens,
                deferred_head_ckpts=deferred_ckpts,
            )
        elif small_whole:
            hidden = whole(
                hidden,
                positions,
                query_start_loc,
                context_lens,
                small_whole=True,
            )
        else:
            hidden = whole(hidden, positions, query_start_loc, context_lens)
        if getattr(whole, "tail", False) or getattr(whole, "l47f", False):
            # VLLM_TPU_MK_WHOLE_L47 / _WHOLE_L45 / _L47_FOLD: L47 ran in the call.
            assert not with_pre_last, "wholecheck needs the stock last QSA layer"
            mixed = self.hyper_connection_mixer.mix(hidden, small_rows=True)[0]
            if self.emit_mtp_hidden:
                return mixed, hidden
            return mixed
        pre_last = hidden
        qsa_layers = [
            i for i, layer in enumerate(layers) if layer.layer_type == "full_attention"
        ]
        last = layers[qsa_layers[-1]]
        n_mk = getattr(segment_call, "n_seg", len(qsa_layers))
        if len(qsa_layers) - 1 >= n_mk:
            hidden = last(
                hidden,
                positions64,
                ids64,
                query_start_loc,
                ngram_context,
                state_slots,
                context_lens,
                valid_tokens,
                main_block_table,
                compressed_block_table,
            )
        else:
            metadata = QSAMetadata(
                query_start_loc,
                context_lens,
                state_slots,
                main_block_table,
                compressed_block_table,
            )
            cap = getattr(segment_call, "attention_rows", 0)  # as forward_segments
            in_kernel = bool(cap) and int(hidden.shape[0]) <= cap
            block, _ = last.attn_hyper_connection.mix(hidden, small_rows=True)
            if in_kernel:
                attention = last.self_attn.select_for_kernel(
                    block, positions64, metadata
                )
            else:
                attention = last.self_attn.attend(
                    block, positions64, metadata, request_shard=False
                )
            hidden = segment_call(len(qsa_layers) - 1, hidden, attention)
        mixed = self.hyper_connection_mixer.mix(hidden, small_rows=True)[0]
        if (
            with_pre_last
        ):  # `wholecheck` shadow: also the residual entering the last QSA layer
            return mixed, pre_last
        if self.emit_mtp_hidden:
            return mixed, hidden
        return mixed


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpSegmentModel(nn.Module):
    """A second compiled program: the backbone with segment megakernels.

    Runs ``Qwen4ExpBackbone.forward_segments`` over the same weights and
    caches as the main program; ``segments`` supplies the per-segment call
    and owns the packed kernel operands as buffers.
    """

    def __init__(self, *, vllm_config, prefix: str = "", backbone, segments) -> None:
        super().__init__()
        self.prefix = prefix
        self.backbone = backbone
        self.segments = segments

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        return type(self.backbone).forward_segments(
            self.backbone,
            input_ids,
            positions,
            self.segments,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpBackboneSP(nn.Module):
    """The backbone's sequence-parallel graph (QWEN4_EXP_PREFILL_SP).

    A compiled module of its own over the backbone's layers and parameters:
    it holds the backbone without registering it, so parameters, loading and
    state dicts see one copy. The runner-side router sends it only the
    sequence-parallel buckets, and each module compiles only its own buckets
    (compilation/bucket_filter), so neither graph branches on the token count.
    """

    _backbone: Any

    def __init__(self, *, vllm_config: Any = None, backbone):
        super().__init__()
        object.__setattr__(self, "_backbone", backbone)

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        return self._backbone._forward_impl(
            input_ids,
            positions,
            inputs_embeds,
            sequence_parallel=True,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpBackboneRP(nn.Module):
    """The replicated backbone's prefill graph with the token-sharded QSA
    indexer (VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD).

    Like ``Qwen4ExpBackboneSP``: a compiled module of its own over the
    backbone's layers, holding the backbone without registering it. The
    router sends it the non-sequence-parallel buckets that
    ``sequence_parallel.replicated_token_shard_eligible`` admits; the layers
    run as in ``Qwen4ExpBackbone`` except that each QSA layer indexes this
    rank's 1/TP of the step's rows and all-gathers the selection, so the
    graph holds an all-gather the decode buckets must not pay.
    """

    _backbone: Any

    def __init__(self, *, vllm_config: Any = None, backbone):
        super().__init__()
        object.__setattr__(self, "_backbone", backbone)

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        return self._backbone._forward_impl(
            input_ids,
            positions,
            inputs_embeds,
            sequence_parallel=False,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
            replicated_token_shard=True,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpWholeStepModel(nn.Module):
    """A third compiled program: the backbone with the whole-step megakernel.

    Its own class (not a ``Qwen4ExpSegmentModel`` instance): two instances of one
    ``support_torch_compile`` class over the same backbone share one compiled graph.
    """

    def __init__(
        self,
        *,
        vllm_config,
        prefix: str = "",
        backbone,
        segments,
        whole,
        defer_head: bool | None = None,
        small_whole: bool = False,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.backbone = backbone
        self.segments = segments
        self.whole = whole
        self.defer_head = defer_head
        self.small_whole = small_whole

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        return type(self.backbone).forward_wholestep(
            self.backbone,
            input_ids,
            positions,
            self.segments,
            self.whole,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
            defer_head=self.defer_head,
            small_whole=self.small_whole,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpWholeStepDeferHeadModel(nn.Module):
    """Small-bucket (<= 8 rows) whole-step program with deferred head checkpoints.

    Its own ``support_torch_compile`` class and ``forward``: a second
    ``Qwen4ExpWholeStepModel`` instance over the same backbone would share one
    compiled graph.
    """

    def __init__(
        self,
        *,
        vllm_config,
        prefix: str = "",
        backbone,
        segments,
        whole,
        defer_head: bool = True,
        small_whole: bool = True,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.backbone = backbone
        self.segments = segments
        self.whole = whole
        self.defer_head = defer_head
        self.small_whole = small_whole

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        return type(self.backbone).forward_wholestep(
            self.backbone,
            input_ids,
            positions,
            self.segments,
            self.whole,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
            defer_head=self.defer_head,
            small_whole=self.small_whole,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpWholeStepShadowModel(nn.Module):
    """`wholecheck`: the whole-step program built over write-free kernels, returning the
    output and the residual entering the last QSA layer. Its own class and forward: a
    second ``Qwen4ExpWholeStepModel`` instance would share the served program's
    compiled graph."""

    def __init__(
        self, *, vllm_config, prefix: str = "", backbone, segments, whole
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.backbone = backbone
        self.segments = segments
        self.whole = whole

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        backbone = self.backbone
        return type(backbone).forward_wholestep(
            backbone,
            input_ids,
            positions,
            self.segments,
            self.whole,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
            with_pre_last=True,
            defer_head=False,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpSegmentShadowModel(nn.Module):
    """`check=N`: the segment program over write-free kernels. Its own class and
    forward: a second ``Qwen4ExpSegmentModel`` instance would share the served
    program's compiled graph."""

    def __init__(self, *, vllm_config, prefix: str = "", backbone, segments) -> None:
        super().__init__()
        self.prefix = prefix
        self.backbone = backbone
        self.segments = segments

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        shadow_backbone = self.backbone
        return type(shadow_backbone).forward_segments(
            shadow_backbone,
            input_ids,
            positions,
            self.segments,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "valid_tokens": 0,
    }
)
class Qwen4ExpSegmentCutModel(nn.Module):
    """`wholecheck` reference: the segment program over write-free kernels, stopped
    at the residual entering the last QSA layer (``segments.stop_before_last``)."""

    def __init__(self, *, vllm_config, prefix: str = "", backbone, segments) -> None:
        super().__init__()
        self.prefix = prefix
        self.backbone = backbone
        self.segments = segments

    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        *,
        query_start_loc,
        ngram_context,
        state_slots,
        context_lens,
        valid_tokens,
        main_block_table,
        compressed_block_table,
    ):
        backbone = self.backbone
        return type(backbone).forward_segments(
            backbone,
            input_ids,
            positions,
            self.segments,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            state_slots=state_slots,
            context_lens=context_lens,
            valid_tokens=valid_tokens,
            main_block_table=main_block_table,
            compressed_block_table=compressed_block_table,
        )


class Qwen4ExpForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsPP):
    requires_raw_input_tokens = True
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        # This worker's model plan (and the kernel options it sets).
        plan.bind(vllm_config)
        # Only PD peers compare weight fingerprints; host offload stays local.
        self._pd_weight_identity_enabled = pd_transfer_enabled(vllm_config)
        self.pd_loaded_weight_identity: str | None = None
        self.pd_loaded_ple_identity: str | None = None
        self.pd_loaded_weight_records: dict | None = None
        self.pd_gdn_qk_pair_layout = (
            shared_envs.TPU_GDN_CONV_QK_PAIR_LAYOUT  # experimental-env-read: layout
        )
        self.config = vllm_config.model_config.hf_text_config
        self.model = Qwen4ExpBackbone(vllm_config)
        self.model_sp = None
        self.model_rp = None
        tp_size = sp.tp_world_size()
        sp_eligible = None
        if sp.enabled(tp_size):
            self.model_sp = Qwen4ExpBackboneSP(
                vllm_config=vllm_config, backbone=self.model
            )
            rows = sp.shard_rows(
                hc.sp_tile_alignment
                for hc in self.model.modules()
                if isinstance(hc, GatedResidual)
            )
            if sp.pad_hc_enabled():
                # The shard is padded to the HC tile instead of required to
                # divide it, so every row-aligned bucket takes this graph.
                if rows > sp.ROW_ALIGNMENT:
                    self.model.sp_pad_rows = rows
                rows = sp.ROW_ALIGNMENT
            rows = self._sp_microbatch_rows(vllm_config, tp_size, rows)
            eligible = partial(
                sp.sequence_parallel_eligible, tp_size=tp_size, rows=rows
            )
            sp_eligible = eligible
        scheduler_cfg = getattr(vllm_config, "scheduler_config", None)
        max_num_seqs = int(getattr(scheduler_cfg, "max_num_seqs", 0) or 0)
        rows_per_request = num_speculative_tokens(vllm_config) + 1
        decode_req_shard = sp.decode_req_shard_enabled() and tp_size > 1
        rp_eligible = None
        if (
            sp.replicated_token_shard_eligible(1 << 30, tp_size, max_num_seqs)
            or decode_req_shard
        ):
            # VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD: a third graph for
            # the replicated prefill buckets, with the token-sharded indexer.
            # VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD sends it the large decode /
            # verify buckets too.
            self.model_rp = Qwen4ExpBackboneRP(
                vllm_config=vllm_config, backbone=self.model
            )
            in_sp = sp_eligible or (lambda n: False)

            def in_rp(n, in_sp=in_sp):
                return not in_sp(n) and (
                    sp.replicated_token_shard_eligible(n, tp_size, max_num_seqs)
                    or sp.decode_req_shard_eligible(n, tp_size, rows_per_request)
                )

            rp_eligible = in_rp
            if decode_req_shard:
                logger.info_once(
                    "QSA request-sharded decode indexer on "
                    "(VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD): decode buckets of >= %d "
                    "rows outside the SP graph, divisible by TP %d x %d rows per "
                    "request, take the token-sharded replicated graph",
                    envs.VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD_MIN_ROWS,
                    tp_size,
                    rows_per_request,
                )
            logger.info_once(
                "QSA token-sharded replicated prefill graph on "
                "(VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD): buckets of >= %d "
                "rows outside the SP graph, divisible by TP %d, > %d rows per rank",
                envs.VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD_MIN_TOKENS,
                tp_size,
                max_num_seqs,
            )
        if self.model_sp is not None or self.model_rp is not None:
            # One rule for the router, the bucket filters and retraces.
            model_sp, model_rp, model = self.model_sp, self.model_rp, self.model

            def route(n):
                if sp_eligible is not None and sp_eligible(n):
                    return model_sp
                if rp_eligible is not None and rp_eligible(n):
                    return model_rp
                return model

            bucket_filter.assign(
                route, [m for m in (model, model_sp, model_rp) if m is not None]
            )
        self.lm_head = (
            ParallelLMHead(
                self.config.vocab_size, self.config.hidden_size, prefix="lm_head"
            )
            if self.model.last_stage
            else PPMissingLayer()
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        if pipeline_size(vllm_config) > 1 and self.model_sp is not None:
            raise NotImplementedError("Qwen4Exp pipeline stages run TP1, without SP")

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    @staticmethod
    def _sp_microbatch_rows(vllm_config, tp_size, rows):
        """Decide VLLM_TPU_SP_MICROBATCH_OVERLAP before any trace, and the row
        multiple of a shard under it: each half of the shard stays a whole
        number of sublane tiles. Blocks the split when the leading
        decode/verify rows of the smallest sequence-parallel bucket may not
        fit in its first half (GDN runs that segment in half A only)."""
        if not envs.VLLM_TPU_SP_MICROBATCH_OVERLAP:
            return rows
        scheduler_cfg = getattr(vllm_config, "scheduler_config", None)
        max_num_seqs = int(getattr(scheduler_cfg, "max_num_seqs", 0) or 0)
        decode_rows = max_num_seqs * (num_speculative_tokens(vllm_config) + 1)
        groups = sp.MICROBATCH_GROUPS
        mb_rows = math.lcm(rows, groups * sp.ROW_ALIGNMENT)
        first_half = sp.min_tokens(tp_size, mb_rows) // groups
        if decode_rows > first_half:
            sp.block_microbatch(
                f"up to {decode_rows} decode/verify rows do not fit in the first "
                f"half ({first_half} rows) of the smallest sequence-parallel bucket"
            )
        prefix_rows = sp.fold_prefix_rows(sp.fold_align_grid())
        if prefix_rows > first_half:
            # VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN: half B's GDN call takes the
            # last rows of half A in front of its own.
            sp.block_microbatch(
                f"half B's {prefix_rows} GDN prefix rows exceed the first half "
                f"({first_half} rows) of the smallest sequence-parallel bucket"
            )
        if not sp.microbatch_enabled():
            return rows
        return mb_rows

    def get_model_all_reduce(self):
        """tpu_communicator.SupportsModelAllReduce: the served reference's
        one-shot TP all-reduce (VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS), else None."""
        from .oneshot_all_reduce import model_all_reduce

        return model_all_reduce()

    def forward(self, input_ids, positions, inputs_embeds=None, **kwargs):
        # The route reads the padded bucket size outside both compiled graphs.
        if self.model_sp is None and self.model_rp is None:
            return self.model(input_ids, positions, inputs_embeds, **kwargs)
        size = input_ids.shape[0]
        if self.model_sp is not None and bucket_filter.module_serves(
            self.model_sp, size
        ):
            with bucket_filter.serving(self.model_sp), set_model_tag("backbone_sp"):
                return self.model_sp(input_ids, positions, inputs_embeds, **kwargs)
        if self.model_rp is not None and bucket_filter.module_serves(
            self.model_rp, size
        ):
            logger.info_once(
                "QSA token-sharded replicated prefill graph serving a %d-row "
                "bucket (backbone_rp)",
                int(size),
            )
            if int(size) < int(
                envs.VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD_MIN_TOKENS
            ):
                logger.info_once(
                    "QSA request-sharded decode indexer serving a %d-row "
                    "bucket (backbone_rp)",
                    int(size),
                )
            with bucket_filter.serving(self.model_rp), set_model_tag("backbone_rp"):
                return self.model_rp(input_ids, positions, inputs_embeds, **kwargs)
        with bucket_filter.serving(self.model):
            return self.model(input_ids, positions, inputs_embeds, **kwargs)

    def embed_input_ids(self, input_ids):
        return self.model._embed_tokens(input_ids)

    # compute_logits is exactly lm_head + logits_processor, so the
    # vocabulary-parallel greedy argmax (TPU_GREEDY_TOP_TOKENS) reproduces it.
    plain_compute_logits = True

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, cfg):
        return gdn_cache_spec(cfg).dtypes

    @classmethod
    # TPU convolution state has an extra singleton axis absent from IsHybrid.
    # pyrefly: ignore[bad-override]
    def get_mamba_state_shape_from_config(
        cls, vllm_config
    ) -> tuple[tuple[int, ...], ...]:
        return gdn_cache_spec(vllm_config).shapes

    @classmethod
    def get_ple_mamba_state_dtype_from_config(cls, cfg):
        return (torch.bfloat16,)

    @classmethod
    def get_ple_mamba_state_shape_from_config(cls, cfg):
        return (ple_state_shape(cfg.model_config.hf_text_config),)

    @classmethod
    def get_mamba_specs_from_config(cls, cfg):
        return (
            MambaSpec(
                block_size=-1,
                shapes=cls.get_mamba_state_shape_from_config(cfg),
                dtypes=cls.get_mamba_state_dtype_from_config(cfg),
            ),
            MambaSpec(
                block_size=-1,
                shapes=cls.get_ple_mamba_state_shape_from_config(cfg),
                dtypes=(torch.bfloat16,),
                tp_replicated=True,
            ),
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        from vllm.model_executor.layers.mamba.mamba_utils import (
            MambaStateCopyFuncCalculator,
        )

        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types) -> MambaStateCopyFuncsByType:
        from vllm.model_executor.layers.mamba.mamba_utils import (
            MambaStateCopyFuncCalculator,
        )
        from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

        functions: MambaStateCopyFuncsByType = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        return {kind: functions[kind] for kind in mamba_types}

    def is_unused_checkpoint_weight(self, weight_name: str) -> bool:
        """Checkpoint tensors this rank does not load, skipped before their
        bytes are read: other EP ranks' routed-expert FP8 block scales.

        When PD weight identity is enabled, observe every checkpoint tensor so
        producer and consumer agree on the exact checkpoint fingerprint.
        """
        if getattr(self, "_pd_weight_identity_enabled", False):
            return False
        if not weight_name.endswith(".weight_scale_inv"):
            return False
        # Called once per checkpoint tensor: resolve this rank's experts once.
        if "_unused_check_local_ids" not in self.__dict__:
            layers = cast(Sequence[Qwen4ExpDecoderLayer], self.model.layers)
            stage = getattr(self.model, "stage", range(len(layers)))
            self._unused_check_local_ids = (
                local_expert_ids(layers[stage.start].mlp) if len(stage) else None
            )
        return is_remote_expert_block_scale(weight_name, self._unused_check_local_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.pd_loaded_weight_identity = None
        self.pd_loaded_ple_identity = None
        self.pd_loaded_weight_records = None
        identity = LoadedWeightIdentity() if self._pd_weight_identity_enabled else None
        if identity is not None:
            weights = identity.observe(weights)
        parameters = dict(self.named_parameters())
        loaded, source = set(), set()
        moe_mapper = moe_weights_mapper()
        layers = cast(Sequence[Qwen4ExpDecoderLayer], self.model.layers)
        stage = getattr(self.model, "stage", range(len(layers)))
        moe_loaders = {i: AutoWeightsLoader(layers[i].mlp) for i in stage}
        local_ids = (
            local_expert_ids(layers[stage.start].mlp) if len(stage) else None
        )
        # Exactly the Qwen3.5 checkpoint projection mapping. HC remains
        # separate checkpoint-native parameters (no NVIDIA packed-HC mapper).
        gdn_map = {
            "in_proj_qkv.weight": ("in_proj_qkvz.weight", (0, 1, 2)),
            "in_proj_z.weight": ("in_proj_qkvz.weight", 3),
            "in_proj_b.weight": ("in_proj_ba.weight", 0),
            "in_proj_a.weight": ("in_proj_ba.weight", 1),
        }

        def _classified_weights():
            """(("mlp", layer), item) for MLP tensors, (None, item) otherwise,
            so consecutive tensors of one layer's MLP load as one batch."""
            for original, weight in weights:
                if original.startswith(("model.visual.", "mtp.")):
                    continue
                mapped = self.hf_to_vllm_mapper._map_name(original)
                name = original if mapped is None else mapped
                if is_pp_missing_parameter(name, self):
                    continue
                if name in source:
                    raise ValueError(f"Duplicate checkpoint tensor {original}")
                source.add(name)
                if name.startswith("model.layers."):
                    _, _, idx, family, relative = name.split(".", 4)
                    if family == "mlp":
                        # Another EP rank's expert: counted as present, not loaded.
                        if not is_remote_expert(relative, local_ids):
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
                        layers[layer_idx].mlp,
                        ((relative, weight) for _, (_, _, relative, weight) in group),
                        moe_mapper,
                        layer_idx,
                    )
                )
                continue
            for _, (original, name, _, weight) in group:
                if name.startswith("model.layers."):
                    _, _, idx, family, relative = name.split(".", 4)
                    layer = layers[int(idx)]
                    if family == "ple":
                        assert layer.ple is not None
                        layer.ple.load_checkpoint([(relative, weight)])
                        continue
                    out_full = _attn_out_full_name(layer, family, relative)
                    if out_full is not None:
                        # The same tensor, unsliced, into the replicated copy.
                        target = f"model.layers.{idx}.{out_full}"
                        param = parameters[target]
                        loader = getattr(param, "weight_loader", default_weight_loader)
                        loader(param, weight)
                        loaded.add(target)
                    if family == "self_attn":
                        layer.self_attn.load_weights([(relative, weight)])
                        continue
                    if family == "linear_attn" and relative in gdn_map:
                        mapped, shard = gdn_map[relative]
                        target = f"model.layers.{idx}.linear_attn.{mapped}"
                        param = parameters[target]
                        cast(BasevLLMParameter, param).weight_loader(
                            param, weight, shard
                        )
                        loaded.add(target)
                        continue
                if name not in parameters:
                    raise ValueError(f"Unknown Qwen4Exp checkpoint tensor {original}")
                param = parameters[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, weight)
                loaded.add(name)
        for i in stage:
            layer = layers[i]
            verify_moe_checkpoint(
                layer.mlp, f"model.layers.{i}.mlp.", source, moe_mapper, f"layer{i}"
            )
            if hasattr(layer.mlp, "shared_expert_local"):
                verify_shared_expert_replica(layer.mlp, get_tp_group(), f"layer{i}")
            if getattr(layer, "attn_out_full", None) is not None:
                verify_attn_out_full_replica(layer, get_tp_group(), f"layer{i}")
            if layer.ple is not None:
                layer.ple.finalize_weights()
            if layer.layer_type == "full_attention":
                layer.self_attn.finalize_weights()
            else:
                base = f"model.layers.{i}.linear_attn."
                if {base + n for n in gdn_map} - source:
                    raise ValueError(f"Incomplete layer{i} GDN projection checkpoint")
        ordinary = {
            n
            for n in parameters
            if not any(
                marker in n for marker in (".mlp.experts.", ".ple.", ".self_attn.")
            )
        }
        # Quantization methods may register names for the same scale storage.
        loaded_storage = {
            _parameter_storage_key(parameters[name])
            for name in loaded & parameters.keys()
        }
        missing = {
            name
            for name in ordinary - loaded
            if _parameter_storage_key(parameters[name]) not in loaded_storage
        }
        if missing:
            raise ValueError(f"Incomplete Qwen4Exp checkpoint: {sorted(missing)}")
        for module in self.modules():
            if isinstance(module, GatedResidual) and module.use_mix:
                module.transpose_up_weight()
        if identity is not None:
            self.pd_loaded_weight_identity = identity.finish()
            self.pd_loaded_ple_identity = identity.finish(name_fragment=".ple.")
            self.pd_loaded_weight_records = identity.records()
        return set(dict(self.named_parameters()))
