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
"""Checkpoint-native text backbone with explicit TPU state/input ownership."""

import math
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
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

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.attention_metadata import mamba_ckpt_of, mamba_state_of
from vllm_torchtpu.compilation import bucket_filter
from vllm_torchtpu.core.mamba_tail_fold import prefill_checkpoint_targets
from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_policy import HcPrefillMode
from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
    GdnStepMetadataCache,
)
from vllm_torchtpu.layers.adapter.custom_ops.rows_update_op import update_rows_
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.model_loader_patches import expert_mapping_cache_stats

from . import sequence_parallel as sp
from .config import (
    gdn_cache_spec,
    num_speculative_tokens,
    pd_transfer_enabled,
    use_unified_pool,
)
from .gdn import Qwen4ExpGatedDeltaNetAttention
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .layer_digest import digest as layer_digest
from .parallel import PLEParallel
from .pd_identity import LoadedWeightIdentity
from .ple import PLEInputs, merged_embed_all_reduce
from vllm_torchtpu.megakernel_runtime.qwen38_io_lean import io_lean
from .ple_geometry import ple_state_shape
from .ple_host import shared_ple_options
from .ple_storage import SharedPLEOptions
from .pool_layout import POOLED_GDN_CONV_STATE_DTYPE
from .pooled_ple import Qwen4ExpPooledPLE
from .pp import is_first_stage, is_last_stage, pipeline_size, stage_layers
from .qsa import QSAMetadata, Qwen4ExpQSA

logger = init_logger(__name__)


def _hc_prefill_mode_arg(
    qwen_cfg: dict[str, object],
    key: str,
    default: HcPrefillMode | None,
) -> HcPrefillMode | None:
    if key not in qwen_cfg or qwen_cfg[key] is None:
        return default
    if default is None and envs.VLLM_TPU_HC_PREFILL_TILE is not None:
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


logger = init_logger(__name__)


class _LoadTimes:
    """Wall time of one load_weights pass by tensor family, logged per rank."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.seconds: Counter[str] = Counter()
        self.tensors: Counter[str] = Counter()
        self.read_bytes = 0

    def read(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Yields ``weights``, adding the time spent producing them."""
        source = iter(weights)
        while True:
            start = time.perf_counter()
            item = next(source, None)
            self.seconds["read"] += time.perf_counter() - start
            if item is None:
                return
            self.read_bytes += item[1].numel() * item[1].element_size()
            yield item

    def add(self, family: str, start: float) -> None:
        self.seconds[family] += time.perf_counter() - start
        self.tensors[family] += 1

    def log(self, identity: LoadedWeightIdentity | None) -> None:
        families = ", ".join(
            f"{family} {self.seconds[family]:.1f} s ({count})"
            for family, count in sorted(self.tensors.items())
        )
        logger.info(
            "Qwen4Exp load_weights took %.1f s: reading %.1f s (%.1f GiB, "
            "waiting for digests %.1f s), %s, finalize %.1f s; expert "
            "mappings %s",
            time.perf_counter() - self.start,
            self.seconds["read"],
            self.read_bytes / 2**30,
            0.0 if identity is None else identity.wait_seconds,
            families,
            self.seconds["finalize"],
            expert_mapping_cache_stats(),
        )


def moe_weights_mapper():
    """Checkpoint shared-expert projections into the packed TPU module."""
    return WeightsMapper(
        orig_to_new_stacked={
            "shared_expert.gate_proj": ("shared_expert.gate_up_proj", 0),
            "shared_expert.up_proj": ("shared_expert.gate_up_proj", 1),
        }
    )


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
    read_ids = torch.gather(ckpt, 1, offset[:, None]).squeeze(1)
    rows = torch.arange(ckpt.shape[0], device=ckpt.device)
    windowed = rows < distribution[0].to(rows.dtype)
    return read_ids, ckpt, windowed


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
        engram = cfg.additional_config.get("qwen4_exp", {}).get("engram_config", {})
        has_ple = index < t.num_hidden_layers and index + 1 in t.ple_layer_ids
        shared = (
            shared_ple_options(
                cfg.model_config, prefix + ".ple", tp.rank_in_group, tp.world_size
            )
            if has_ple and engram.get("dp_shared_memory", False)
            else None
        )
        if shared is not None:
            shared = SharedPLEOptions(
                directory=Path(shared["directory"]),
                key=shared["key"],
                identity=shared["identity"],
                participants=shared["participants"],
            )
        self.pooled = use_unified_pool()
        self.ple = (
            Qwen4ExpPooledPLE(
                config=t,
                ple_layer_index=sorted(set(t.ple_layer_ids)).index(index + 1),
                quant_config=cfg.quant_config,
                table_group=get_ep_group()
                if engram.get("embedding_across_dp", False)
                else tp,
                parallel=PLEParallel(
                    tp,
                    get_dp_group(),
                    embedding_across_dp=engram.get("embedding_across_dp", False),
                ),
                prefix=prefix + ".ple",
                cpu_offload=engram.get("cpu_offload", False),
                shared=shared,
            )
            if has_ple
            else None
        )
        if self.ple is not None and engram.get("cpu_offload", False):
            cfg.compilation_config.static_forward_context[prefix + ".ple"] = self.ple
        raw_layer_type = layer_type or t.layer_types[index]
        self.layer_type = (
            "linear_attention"
            if raw_layer_type == "linear_attention"
            else "full_attention"
        )
        self.layer_index = index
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
                and sp.pcp_world_size() <= 1
            ):
                from .quant import enable_fp8_projection

                # Quantize in_proj_qkvz & out_proj; leave in_proj_ba BF16 for GDN decay-gate precision.
                for _proj in (
                    getattr(self.linear_attn, "in_proj_qkvz", None),
                    out_proj,
                ):
                    if _proj is not None:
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
        if (
            envs.QWEN4_EXP_PREFILL_SP_SHARED_LOCAL
            and index
            < t.num_hidden_layers  # backbone only: the MTP draft never takes SP
            and envs.QWEN4_EXP_PREFILL_SP_MOE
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
                    if _proj is not None:
                        enable_fp8_projection(_proj)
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
        combine_from=None,
        defer_combine=False,
        pre_mixed=None,
        gdn_step_metadata_cache=None,
        replicated_token_shard=False,
        sp_microbatch=None,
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
        if pre_mixed is not None:
            assert self.ple is None and not sequence_parallel
            block, residual = pre_mixed
        elif combine_from is not None:
            assert self.ple is None and not sequence_parallel
            prev_hc, prev_output, prev_residual = combine_from
            block, residual = prev_hc.combine_mix(
                prev_output,
                prev_residual,
                self.attn_hyper_connection,
                prefill_fused=getattr(envs, "TPU_QWEN4_HC_PREFILL_COMPARE", False),
                prefill_fold=getattr(envs, "TPU_QWEN4_HC_PREFILL_FOLD", False),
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
            )
            block, residual = self.attn_hyper_connection.mix(hidden)
        if sp_pad:
            block = sp.unpad(block, rows)
        # VLLM_TPU_LAYER_DIGEST (debug, layer_digest.py): one digest per point.
        digest_buf = getattr(self, "_layer_digest", None)
        digests = None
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
            if digest_buf is not None:
                digests = [layer_digest(block)]
            block, residual = self.attn_hyper_connection.combine_mix(
                sp.pad_shard(block, sp_pad), residual, self.mlp_hyper_connection
            )
        else:
            if sequence_parallel:
                block = sp.gather(block, num_tokens)
            digests = [layer_digest(block)] if digest_buf is not None else None
            from vllm_torchtpu.layers.adapter import fused_oproj_ar_hc as _foah

            if (
                not replicated_token_shard
                and _foah.can_run_fused(
                    self,
                    residual,
                    sequence_parallel=sequence_parallel,
                    sp_pad=sp_pad,
                    digests=digests,
                )
            ):
                if self.layer_type == "linear_attention":
                    attn_out = self.linear_attn(
                        block, gdn_step_metadata_cache, skip_out_proj=True
                    )
                else:
                    attn_out = self.self_attn.attend_with_indices(
                        block,
                        positions,
                        QSAMetadata(
                            query_start_loc,
                            context_lens,
                            state_slots,
                            main_block_table,
                            compressed_block_table,
                        ),
                        project_shares=getattr(self.self_attn, "_proj_merge", False),
                        decode_token_shard=getattr(
                            self.self_attn, "decode_token_shard", False
                        ),
                    )[0]
                block, residual = _foah.run_fused(self, attn_out, residual)
            else:
                if self.layer_type == "linear_attention":
                    block = sp.reduce(
                        self.linear_attn(block, gdn_step_metadata_cache),
                        sequence_parallel,
                    )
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
                        replicated_indexer=(
                            sequence_parallel and envs.VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP
                        ),
                        token_shard=(
                            (sequence_parallel and envs.VLLM_TPU_QSA_INDEXER_TOKEN_SHARD)
                            or (
                                replicated_token_shard
                                and getattr(
                                    self.self_attn, "replicated_token_shard", False
                                )
                            )
                        ),
                        decode_token_shard=(
                            not sequence_parallel
                            and getattr(self.self_attn, "decode_token_shard", False)
                        ),
                    )[0]
                    block = sp.reduce(block, sequence_parallel)
                if digests is not None:
                    digests.append(layer_digest(block))
                block, residual = self.attn_hyper_connection.combine_mix(
                    sp.pad_shard(block, sp_pad), residual, self.mlp_hyper_connection
                )
        # GDN may leave padded rows unwritten; MoE dispatch requires finite inputs.
        if sequence_parallel:
            valid_tokens = sp.shard(valid_tokens[:, None])[:, 0]
        if sp_pad:
            block = sp.unpad(block, rows)
        from vllm_torchtpu.layers.adapter.fused_moe_decode import (
            fused_moe_decode_hc,
            fused_moe_decode_hc_mode,
            kernel_masks_padding,
        )

        # FUSED_MOE_DECODE_KERNEL_PADDING_MASK: the armed MoE op zeroes the
        # rows past the padding mask's real-row count itself.
        if sequence_parallel or not kernel_masks_padding(self.mlp):
            block = torch.where(valid_tokens[:, None], block, 0)
        hc_mode = (
            fused_moe_decode_hc_mode(self)
            if (
                not sequence_parallel
                and not sp_pad
                and digests is None
                and (sp.pcp_world_size() == 1 or self._moe_owns_pcp)
            )
            else None
        )
        if (
            hc_mode is not None
            and isinstance(residual, tuple)
            and len(residual) == 2
            and residual[1] is not None
            and residual[1].shape[-1] == self.mlp_hyper_connection.hc_count
            and residual[1].dtype == torch.float32
            and block.dtype == torch.bfloat16
            and residual[0].dtype == torch.bfloat16
        ):
            return fused_moe_decode_hc(self, block, residual[0], residual[1])
        if sequence_parallel:
            moe = self._sequence_parallel_moe(block, num_tokens)
        elif sp.pcp_world_size() > 1 and not self._moe_owns_pcp:
            # PCP: experts are split over the group, whose MoE runner takes
            # each rank's own rows (sequence_parallel.pcp_shard). A fused EP
            # kernel instead takes the replicated step, as under TP (its
            # token replica groups span the PCP group, ep_mesh).
            moe = sp.pcp_gather(self.mlp(sp.pcp_shard(block)), block.shape[0])
        else:
            moe = self.mlp(block)
        if defer_combine:
            if digests is not None:
                digests += [layer_digest(moe), layer_digest(residual)]
                update_rows_(digest_buf, torch.stack(digests))
            return sp.pad_shard(moe, sp_pad), residual
        out = self.mlp_hyper_connection.combine(sp.pad_shard(moe, sp_pad), residual)
        if digests is not None:
            digests += [layer_digest(moe), layer_digest(out)]
            update_rows_(digest_buf, torch.stack(digests))
        return out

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
        lean=False,
        unified_decode=False,
    ):
        """``hidden`` plus this layer's per-layer embedding (unchanged without PLE).

        ``ple_combined_raw``: this layer's raw n-gram rows already combined across
        ranks (``Qwen4ExpBackbone._merged_head_embed``).

        ``lean`` (VLLM_TPU_MK_IO_LEAN=ple, megakernel programs): the same values
        from fewer index ops. ``context_lens`` is compared in int32 (lengths are
        < 2**31, so the sign of the narrowed value is the sign of the original),
        which leaves only the low word of the int64 operand in use.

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
            ckpt = getattr(ple_metadata, "mamba_prefill_ckpt", None)
            if ckpt is not None:
                # VLLM_TPU_MAMBA_TAIL_FOLD: this PLE group's checkpoint blocks.
                prefill_ckpt = prefill_checkpoint_targets(
                    ckpt, ple_metadata.block_tables, ple_slots.shape[0]
                )
        source = hidden
        if sp_pad:
            source = sp.unpad(hidden, input_ids.shape[0] // sp.tp_world_size())
        addend = self.ple.forward_with_history(
            source,
            PLEInputs(input_ids, query_start_loc, ngram_context),
            ple_slots,
            (context_lens.to(torch.int32) if lean else context_lens) > 0,
            query_start_loc[-1:],
            ple_raw_embeddings,
            speculative,
            sequence_parallel=sequence_parallel,
            prefill_ckpt=prefill_ckpt,
            combined_raw=ple_combined_raw,
            lean=lean,
            unified_decode=unified_decode,
        )
        return hidden + sp.pad_shard(addend, sp_pad)

    @property
    def _moe_owns_pcp(self) -> bool:
        """Whether this layer's routed experts run a fused EP kernel (armed
        per layer at weight loading), which takes the step replicated over
        the PCP group and owns the exchange; vLLM's runner then skips its
        explicit PCP all-gather / reduce-scatter."""
        routed = getattr(getattr(self.mlp, "experts", None), "routed_experts", None)
        method = getattr(routed, "quant_method", None)
        if method is None:
            return False
        from vllm_torchtpu.kernels.experimental.adaptive_fused_moe.vllm_adapter import (
            adaptive_fused_moe_supported,
        )
        from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

        return fused_moe_ep_supported(method) or adaptive_fused_moe_supported(method)

    def _attention_in_halves(
        self, block, positions, metadata, plan, gdn_step_metadata_cache
    ):
        """The attention side of a sequence-parallel layer, token half by token
        half (VLLM_TPU_SP_MICROBATCH_OVERLAP)."""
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

    def _sequence_parallel_moe(self, block, num_tokens):
        """The MoE block's output at this rank's rows of a sharded step.

        With a token-sharded adaptive EP op (QWEN4_EXP_PREFILL_SP_MOE=1) the
        routed experts take this rank's rows directly and the TP-sliced
        shared expert's partial sum is reduce-scattered: the same terms
        MoERunner adds, (all-reduced shared) + (routed). Otherwise the block
        runs on the gathered rows (its EP kernel takes replicated rows and
        returns them reduced) and this rank keeps its rows.
        """
        mlp = self.mlp
        routed = getattr(getattr(mlp, "experts", None), "routed_experts", None)
        method = getattr(routed, "quant_method", None)
        shared_expert = getattr(mlp, "shared_expert", None)
        if (
            not envs.QWEN4_EXP_PREFILL_SP_MOE
            or routed is None
            or getattr(method, "_adaptive_fused_moe_op_sp", None) is None
            or shared_expert is None
            or getattr(mlp, "replicate_shared_expert", True)
        ):
            return sp.shard(mlp(sp.gather(block, num_tokens)))
        from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
            vllm_adapter as adaptive_moe,
        )

        router_logits, _ = mlp.gate(block)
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
            attr="_adaptive_fused_moe_op_sp",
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
        self.embed_tokens = (
            VocabParallelEmbedding(t.vocab_size, t.hidden_size)
            if self.first_stage
            else PPMissingLayer()
        )
        if self.first_stage and io_lean("ple"):
            # VLLM_TPU_MK_IO_LEAN=ple: the embedding's shard bounds in int32, read by
            # the megakernel programs' lookup (`_embed_part`). A buffer, so every TP
            # rank compiles the same program.
            si = self.embed_tokens.shard_indices
            self.register_buffer(
                "embed_bounds_i32",
                torch.tensor(
                    [
                        si.org_vocab_start_index,
                        si.org_vocab_end_index,
                        si.num_org_vocab_padding,
                        si.added_vocab_start_index,
                        si.added_vocab_end_index,
                    ],
                    dtype=torch.int32,
                ),
                persistent=False,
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
            for layer in (cast(Qwen4ExpDecoderLayer, self.layers[i]) for i in self.stage)
            if layer.layer_type == "full_attention"
        ]
        for attention in attentions[1:]:
            attention.rope_cache = attentions[0].rope_cache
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
        if getattr(envs, "TPU_QWEN4_HC_PREFILL_FOLD", False):
            # Engagement line (static counts only): layers whose mlp combine
            # runs as the next layer's attn-mix prologue at whole-tile prefill
            # steps. The last layer's combine stays separate (stage hand-off,
            # or the final mixer, which has no injection gate).
            stage = list(self.stage)
            folded = [
                index
                for index, following in zip(stage, stage[1:])
                if cast(Qwen4ExpDecoderLayer, self.layers[following]).ple is None
            ]
            logger.info(
                "q38 HC PREFILL FOLD: on; stage layers %s; mlp combines folded "
                "after layers %s (%d)",
                stage,
                folded,
                len(folded),
            )

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        # The multi-stream hidden state [T, hc_count * H] crosses stages
        # before the final mixer collapses it. The TPU hand-off
        # (distributed/pp_wave.py) sends hidden_states + residual as one
        # tensor and hands the next stage a zero residual; this model has no
        # separate residual, so it rides as zeros and the sum is exact.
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
        if self.host_ple_index is not None:
            ple = cast(Qwen4ExpDecoderLayer, self.layers[self.host_ple_index]).ple
            assert ple is not None
            ple_inputs = PLEInputs(input_ids, query_start_loc, ngram_context)
            if (
                envs.VLLM_TPU_PLE_HOST_OVERLAP
                and self.host_ple_index > self.stage.start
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
        # VLLM_TPU_SP_MICROBATCH_OVERLAP: the step's token halves.
        sp_microbatch = None
        if self.first_stage:
            hidden = inputs_embeds
            if hidden is None and not (sequence_parallel and self._sp_embed_rs()):
                hidden = self.embed_tokens(input_ids)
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
            assert hidden is not None
            rows = hidden.shape[0]
            hidden = sp.pad_shard(hidden.repeat(1, self.hc_count), sp_pad)
        else:
            # A later stage resumes from the previous stage's streams (TP1
            # stages: no sequence-parallel sharding to undo).
            assert intermediate_tensors is not None and not sequence_parallel
            hidden = intermediate_tensors["hidden_states"]
            rows = hidden.shape[0]
        # TPU_QWEN4_HC_DECODE_FOLD / TPU_QWEN4_HC_PREFILL_COMPARE /
        # TPU_QWEN4_HC_PREFILL_FOLD (q38 PSTEP-HC L3): a layer hands its mlp
        # combine to the next attn mix (or the final mixer) unless the next
        # layer adds its PLE embedding to the combined streams first.
        fold = (
            getattr(envs, "TPU_QWEN4_HC_DECODE_FOLD", False)
            or getattr(envs, "TPU_QWEN4_HC_PREFILL_COMPARE", False)
            or getattr(envs, "TPU_QWEN4_HC_PREFILL_FOLD", False)
        ) and not sequence_parallel
        from vllm_torchtpu.layers.adapter.fused_moe_decode import (
            fused_moe_decode_hc_mode,
        )

        # One step-metadata memo for every GDN layer of this forward.
        gdn_step_metadata_cache = (
            GdnStepMetadataCache()
            if envs.VLLM_TPU_GDN_HOIST_METADATA
            or envs.VLLM_TPU_GDN_STEP_KERNEL_METADATA
            else None
        )
        stage = list(self.stage)
        pending = None
        pre_mixed = None
        for position, index in enumerate(stage):
            layer = self.layers[index]
            if ple_token is not None and index == self.host_ple_index:
                ple_raw_embeddings = ple.lookup_finish(ple_token, ple_inputs, hidden)
            if position + 1 < len(stage):
                following = cast(Qwen4ExpDecoderLayer, self.layers[stage[position + 1]])
                defer = fold and following.ple is None
            else:
                defer = fold and self.last_stage
            layer_hc_mode = (
                fused_moe_decode_hc_mode(layer)
                if (not sequence_parallel and not sp_pad)
                else None
            )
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
                sequence_parallel=sequence_parallel,
                sp_pad=sp_pad,
                combine_from=pending,
                defer_combine=defer,
                pre_mixed=pre_mixed,
                gdn_step_metadata_cache=gdn_step_metadata_cache,
                replicated_token_shard=replicated_token_shard,
                sp_microbatch=sp_microbatch,
            )
            if layer_hc_mode == "combine_mix" and isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], tuple):
                # FUSED_MOE_DECODE_FUSE_HC already ran mlp_hc.combine + next_hc.mix:
                # output is (next_mixed, (h_next, next_inj)).
                pre_mixed, pending, hidden = output, None, None
            elif layer_hc_mode == "combine_only" and not isinstance(output, tuple):
                pre_mixed, pending, hidden = None, None, output
            elif defer:
                pre_mixed, pending, hidden = None, (layer.mlp_hyper_connection, *output), None
            else:
                pre_mixed, pending, hidden = None, None, output
        if not self.last_stage:
            return IntermediateTensors(
                {"hidden_states": hidden, "residual": torch.zeros_like(hidden)}
            )
        if pre_mixed is not None:
            mixed, (hidden, _) = pre_mixed
        elif pending is not None:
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

    def _megakernel_host_ple(self, input_ids, query_start_loc, ngram_context):
        """With PLE CPU offload, the per-layer embedding rows of the megakernel programs'
        PLE layer, looked up on the host as ``_forward_impl`` does (None with the table
        on HBM). The kernels never read the PLE table: apply_ple runs before the head
        group that starts at the PLE layer, so the host rows go in there."""
        if self.host_ple_index is None:
            return None
        if not envs.VLLM_TPU_MK_HOST_PLE:
            raise AssertionError("segments need the PLE table on HBM (or VLLM_TPU_MK_HOST_PLE=1)")
        ple = cast(Qwen4ExpDecoderLayer, self.layers[self.host_ple_index]).ple
        assert ple is not None
        return ple.lookup_for_model(
            PLEInputs(input_ids, query_start_loc, ngram_context), query_start_loc[-1:]
        )

    def _sp_embed_rs(self) -> bool:
        """VLLM_TPU_QWEN4_EXP_SP_EMBED_RS, where the embedding layout allows it: a
        BF16 vocab-parallel table over the TP group whose forward would mask
        and all-reduce (the layout ``_sp_embed_shard`` reproduces)."""
        emb = self.embed_tokens
        return bool(
            envs.VLLM_TPU_QWEN4_EXP_SP_EMBED_RS
            and getattr(emb, "tp_size", 1) > 1
            # The pinned vLLM's VocabParallelEmbedding has no `reduce_results`
            # field; its forward always all-reduces (see _merged_head_embed).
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

    def _embed_layout_plain(self) -> bool:
        """A vocab-parallel BF16 table over the TP group whose forward masks and
        all-reduces (the layout ``_embed_part`` reproduces)."""
        emb = self.embed_tokens
        return bool(
            getattr(emb, "tp_size", 1) > 1
            # The pinned vLLM's VocabParallelEmbedding has no `reduce_results` field
            # (newer releases do): its forward always all-reduces, so a missing field
            # means True. A direct read raised inside the whole-step trace (za8d).
            and getattr(emb, "reduce_results", True) is True
            and getattr(emb, "parallel_group", None) is None
            and not getattr(emb, "use_fused_embedding", False)
            and emb.weight.dtype == torch.bfloat16
        )

    def _embed_part(self, input_ids, lean=False):
        """This rank's masked vocab-parallel embedding rows before the all-reduce, as
        the embedding's forward computes them.

        The shard bounds are the module's buffers (one compiled program for every TP
        rank), not the per-rank ints. With ``lean`` (VLLM_TPU_MK_IO_LEAN=ple) they are
        the int32 copy ``embed_bounds_i32``: the masking already runs in the ids'
        int32 (a 0-d int64 bound does not promote an int32 tensor), and every bound is
        a vocabulary index < 2**31, so the values are the same and no int64 scalar
        operand is split per step.
        """
        emb = self.embed_tokens
        bounds = getattr(self, "embed_bounds_i32", None) if lean else None
        if bounds is not None:
            start, end, padding, added_start, added_end = bounds.unbind(0)
        else:
            si = emb.shard_indices
            start, end, padding, added_start, added_end = (
                getattr(emb, name, getattr(si, name))
                for name in (
                    "org_vocab_start_index",
                    "org_vocab_end_index",
                    "num_org_vocab_padding",
                    "added_vocab_start_index",
                    "added_vocab_end_index",
                )
            )
        masked, mask = get_masked_input_and_mask(
            input_ids, start, end, padding, added_start, added_end
        )
        part = emb.quant_method.embedding(emb, masked.long())
        return part.masked_fill(mask.unsqueeze(-1), 0)

    def _mk_embed(self, input_ids, lean=False):
        """The token embedding of a megakernel program: ``embed_tokens`` unless ``lean``
        and the layout allows the int32-bound lookup (``_embed_part``), then the same
        all-reduce of the same rows."""
        if lean and self._embed_layout_plain():
            return tensor_model_parallel_all_reduce(self._embed_part(input_ids, lean=True))
        return self.embed_tokens(input_ids)

    def _merged_head_embed(
        self, input_ids, ids64, query_start_loc, ngram_context, groups, lean=False
    ):
        """VLLM_TPU_MK_PLE_TRIM: the token embedding and the resident PLE raw rows of
        the head groups ``groups`` (lists of layer ids) reduced by ONE all-reduce
        (``merged_embed_all_reduce``); ``(embedding, {layer: combined raw})``, or
        None where the layout does not allow it (the separate collectives then run).

        Every bucket takes the same path: the decision reads only the configuration,
        never the token count. (The first version merged steps of <= 8 tokens only,
        as BF16 lanes that doubled the raw bytes; its traced `shape[0] > 8` froze at
        the first traced bucket and failed the others, za9g c32 bucket 32.) The int32
        words carry the same bytes as the two separate collectives.
        """
        if not envs.VLLM_TPU_MK_PLE_TRIM or not self._embed_layout_plain():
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
        part = self._embed_part(input_ids, lean=lean)
        inputs = PLEInputs(ids64, query_start_loc, ngram_context)
        raws = [p.lookup_partial(inputs, query_start_loc[-1:], lean=lean) for _, p in ples]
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
        # The segment megakernels walk every decoder layer in one program.
        assert len(self.stage) == len(self.layers), "megakernels need PP1"
        lean = io_lean("ple")
        head_groups = getattr(segment_call, "head_groups", None)
        head_set = getattr(segment_call, "mk_head_set", None)
        merged = (
            self._merged_head_embed(
                input_ids, ids64, query_start_loc, ngram_context,
                [g for h, g in enumerate(head_groups) if head_set is None or h in head_set],
                lean=lean,
            )
            if head_groups
            else None
        )
        combined = {} if merged is None else merged[1]
        embedding = self._mk_embed(input_ids, lean) if merged is None else merged[0]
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
                hidden = layers[group[0]].apply_ple(
                    hidden, ids64, query_start_loc, ngram_context, state_slots, context_lens,
                    ple_raw if group[0] == self.host_ple_index else None,
                    ple_combined_raw=combined.get(group[0]),
                    lean=lean,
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
                attention = layer.self_attn.attend(block, positions64, metadata)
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
        # The segment megakernels walk every decoder layer in one program.
        assert len(self.stage) == len(self.layers), "megakernels need PP1"
        lean = io_lean("ple")
        merged = self._merged_head_embed(
            input_ids, ids64, query_start_loc, ngram_context, segment_call.head_groups,
            lean=lean,
        )
        combined = {} if merged is None else merged[1]
        embedding = self._mk_embed(input_ids, lean) if merged is None else merged[0]
        hidden = embedding.repeat(1, self.hc_count)
        layers = cast(Sequence[Qwen4ExpDecoderLayer], self.layers)
        # When whole_program covers buckets up to 128 (wholerows>=128 / MK_PHASE_ALIAS=1),
        # avoid <128 / >=128 tile guards in PLE, layer 47 HC, and the final mixer so a trace
        # at B=16 does not emit s<=127 and reject whole_b128.
        unified_hc = bool(getattr(whole, "buckets", ())) and max(whole.buckets) >= 128
        first_whole = int(getattr(whole, "first_layer", 3))
        for h, group in enumerate(segment_call.head_groups):
            hidden = layers[group[0]].apply_ple(
                hidden,
                ids64,
                query_start_loc,
                ngram_context,
                state_slots,
                context_lens,
                ple_raw if group[0] == self.host_ple_index else None,
                ple_combined_raw=combined.get(group[0]),
                lean=lean,
                unified_decode=unified_hc,
            )
            if group[0] < first_whole:
                hidden = segment_call.head(h, hidden)
        hidden = whole(hidden, positions, query_start_loc, context_lens)
        if getattr(whole, "tail", False):  # VLLM_TPU_MK_WHOLE_L47: L47 ran in the call
            assert not with_pre_last, "wholecheck needs the stock last QSA layer"
            mixed = self.hyper_connection_mixer.mix(
                hidden, small_rows=True, unified_decode=unified_hc
            )[0]
            if self.emit_mtp_hidden:
                return mixed, hidden
            return mixed
        pre_last = hidden
        qsa_layers = [i for i, layer in enumerate(layers) if layer.layer_type == "full_attention"]
        last = layers[qsa_layers[-1]]
        metadata = QSAMetadata(
            query_start_loc,
            context_lens,
            state_slots,
            main_block_table,
            compressed_block_table,
        )
        cap = getattr(segment_call, "attention_rows", 0)  # as forward_segments
        in_kernel = bool(cap) and int(hidden.shape[0]) <= cap
        block, _ = last.attn_hyper_connection.mix(
            hidden, small_rows=True, unified_decode=unified_hc
        )
        if in_kernel:
            attention = last.self_attn.select_for_kernel(block, positions64, metadata)
        else:
            attention = last.self_attn.attend(block, positions64, metadata)
        hidden = segment_call(len(qsa_layers) - 1, hidden, attention)
        mixed = self.hyper_connection_mixer.mix(
            hidden, small_rows=True, unified_decode=unified_hc
        )[0]
        if with_pre_last:  # `wholecheck` shadow: also the residual entering the last QSA layer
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
    """The replicated backbone's prefill / req-sharded decode graph with the
    token-sharded QSA indexer (VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD /
    VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD).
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
    output and the residual entering the last QSA layer. Its own class and forward: a second
    ``Qwen4ExpWholeStepModel`` instance would share the served program's compiled graph."""

    def __init__(self, *, vllm_config, prefix: str = "", backbone, segments, whole) -> None:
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
    """`check=N`: the segment program over write-free kernels. Its own class and forward: a
    second ``Qwen4ExpSegmentModel`` instance would share the served program's compiled graph."""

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
    """`wholecheck` reference: the segment program over write-free kernels, stopped at the
    residual entering the last QSA layer (``segments.stop_before_last``)."""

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
        # Only PD peers compare weight fingerprints; host offload stays local.
        self._pd_weight_identity_enabled = pd_transfer_enabled(vllm_config)
        self.pd_loaded_weight_identity: str | None = None
        self.pd_loaded_ple_identity: str | None = None
        self.pd_loaded_weight_records: dict | None = None
        self.pd_gdn_qk_pair_layout = envs.TPU_GDN_CONV_QK_PAIR_LAYOUT
        self.config = vllm_config.model_config.hf_text_config
        self.model = Qwen4ExpBackbone(vllm_config)
        self.model_sp = None
        self.model_rp = None
        tp_size = sp.tp_world_size()
        sp_eligible = None
        if sp.enabled(tp_size):
            self.model_sp = Qwen4ExpBackboneSP(backbone=self.model)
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
            # One rule for the router, both bucket filters and retraces.
            bucket_filter.assign(self.model_sp, eligible)
            bucket_filter.assign(self.model, lambda n: not eligible(n))
            sp_eligible = eligible
        scheduler_cfg = getattr(vllm_config, "scheduler_config", None)
        max_num_seqs = int(getattr(scheduler_cfg, "max_num_seqs", 0) or 0)
        rows_per_request = num_speculative_tokens(vllm_config) + 1
        decode_req_shard = sp.decode_req_shard_enabled() and tp_size > 1
        if (
            sp.replicated_token_shard_eligible(1 << 30, tp_size, max_num_seqs)
            or decode_req_shard
        ):
            self.model_rp = Qwen4ExpBackboneRP(
                vllm_config=vllm_config, backbone=self.model
            )
            in_sp = sp_eligible or (lambda n: False)

            def in_rp(n, in_sp=in_sp):
                return not in_sp(n) and (
                    sp.replicated_token_shard_eligible(n, tp_size, max_num_seqs)
                    or sp.decode_req_shard_eligible(n, tp_size, rows_per_request)
                )

            bucket_filter.assign(self.model_rp, in_rp)
            bucket_filter.assign(
                self.model, lambda n, in_sp=in_sp: not in_sp(n) and not in_rp(n)
            )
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
            if sp.replicated_token_shard_enabled():
                logger.info_once(
                    "QSA token-sharded replicated prefill graph on "
                    "(VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD): buckets of >= %d "
                    "rows outside the SP graph take the token-sharded replicated graph",
                    envs.VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD_MIN_TOKENS,
                )
        self.lm_head = (
            ParallelLMHead(
                self.config.vocab_size, self.config.hidden_size, prefix="lm_head"
            )
            if self.model.last_stage
            else PPMissingLayer()
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self._pp_size = pipeline_size(vllm_config)
        if self._pp_size > 1 and self.model_sp is not None:
            raise NotImplementedError("Qwen4Exp pipeline stages run TP1, without SP")

    def _call_backbone(self, input_ids, positions, inputs_embeds, **kwargs):
        if (
            envs.VLLM_TPU_MODEL_DIRECT_EXEC
            and self._pp_size == 1
            and self.model.host_ple_index is None
        ):
            direct = self.__dict__.get("_backbone_direct_exec")
            if direct is None:
                from vllm_torchtpu.compilation.direct_exec import DirectExec

                direct = DirectExec(
                    self.model,
                    "qwen4_backbone",
                    snapshot=envs.VLLM_TPU_DIRECT_EXEC_SNAPSHOT,
                )
                self.__dict__["_backbone_direct_exec"] = direct
            return direct(input_ids, positions, inputs_embeds, **kwargs)
        return self.model(input_ids, positions, inputs_embeds, **kwargs)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    @staticmethod
    def _sp_microbatch_rows(vllm_config, tp_size, rows):
        """Decide VLLM_TPU_SP_MICROBATCH_OVERLAP before any trace, and the row
        multiple of a shard under it."""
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
        if not sp.microbatch_enabled():
            return rows
        return mb_rows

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

    def forward(self, input_ids, positions, inputs_embeds=None, **kwargs):
        # The route reads the padded bucket size outside both compiled graphs.
        if self.model_sp is None and self.model_rp is None:
            return self._call_backbone(input_ids, positions, inputs_embeds, **kwargs)
        if self.model_sp is not None:
            serves_sp = bucket_filter.assigned(self.model_sp)
            assert serves_sp is not None
            if serves_sp(input_ids.shape[0]):
                with bucket_filter.serving(serves_sp), set_model_tag("backbone_sp"):
                    return self.model_sp(input_ids, positions, inputs_embeds, **kwargs)
        if self.model_rp is not None:
            serves_rp = bucket_filter.assigned(self.model_rp)
            assert serves_rp is not None
            if serves_rp(input_ids.shape[0]):
                logger.info_once(
                    "QSA token-sharded replicated prefill graph serving a %d-row "
                    "bucket (backbone_rp)",
                    int(input_ids.shape[0]),
                )
                if int(input_ids.shape[0]) < int(
                    envs.VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD_MIN_TOKENS
                ):
                    logger.info_once(
                        "QSA request-sharded decode indexer serving a %d-row "
                        "bucket (backbone_rp)",
                        int(input_ids.shape[0]),
                    )
                with bucket_filter.serving(serves_rp), set_model_tag("backbone_rp"):
                    return self.model_rp(input_ids, positions, inputs_embeds, **kwargs)
        serves_main = bucket_filter.assigned(self.model)
        assert serves_main is not None
        with bucket_filter.serving(serves_main):
            return self._call_backbone(input_ids, positions, inputs_embeds, **kwargs)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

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

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.pd_loaded_weight_identity = None
        self.pd_loaded_ple_identity = None
        self.pd_loaded_weight_records = None
        times = _LoadTimes()
        identity = LoadedWeightIdentity() if self._pd_weight_identity_enabled else None
        if identity is not None:
            weights = identity.observe(weights)
        parameters = dict(self.named_parameters())
        loaded, source = set(), set()
        moe_mapper = moe_weights_mapper()
        local_mapper = WeightsMapper(
            orig_to_new_stacked={
                "shared_expert_local.gate_proj": (
                    "shared_expert_local.gate_up_proj",
                    0,
                ),
                "shared_expert_local.up_proj": ("shared_expert_local.gate_up_proj", 1),
            }
        )
        layers = cast(Sequence[Qwen4ExpDecoderLayer], self.model.layers)
        moe_loaders = {i: AutoWeightsLoader(layers[i].mlp) for i in self.model.stage}
        # Exactly the Qwen3.5 checkpoint projection mapping. HC remains
        # separate checkpoint-native parameters (no NVIDIA packed-HC mapper).
        gdn_map = {
            "in_proj_qkv.weight": ("in_proj_qkvz.weight", (0, 1, 2)),
            "in_proj_z.weight": ("in_proj_qkvz.weight", 3),
            "in_proj_b.weight": ("in_proj_ba.weight", 0),
            "in_proj_a.weight": ("in_proj_ba.weight", 1),
        }

        def load_one(original: str, weight: torch.Tensor) -> str:
            """Loads one checkpoint tensor; returns its family for load timing."""
            if original.startswith(("model.visual.", "mtp.")):
                return "skipped"
            name = next(iter(self.hf_to_vllm_mapper.apply([(original, weight)])))[0]
            if name in source:
                raise ValueError(f"Duplicate checkpoint tensor {original}")
            # Another pipeline stage's layer, embedding, mixer or LM head.
            if is_pp_missing_parameter(name, self):
                return "skipped"
            source.add(name)
            if name.startswith("model.layers."):
                _, _, idx, family, relative = name.split(".", 4)
                layer = layers[int(idx)]
                if family == "mlp":
                    targets = moe_loaders[int(idx)].load_weights(
                        iter([(relative, weight)]), mapper=moe_mapper
                    )
                    loaded.update(
                        f"model.layers.{idx}.mlp.{target}" for target in targets
                    )
                    if relative.startswith("shared_expert.") and hasattr(
                        layer.mlp, "shared_expert_local"
                    ):
                        # The same tensor, unsliced, into the replicated copy.
                        local = "shared_expert_local." + relative.split(".", 1)[1]
                        targets = moe_loaders[int(idx)].load_weights(
                            iter([(local, weight)]), mapper=local_mapper
                        )
                        loaded.update(
                            f"model.layers.{idx}.mlp.{target}" for target in targets
                        )
                    return "experts" if relative.startswith("experts.") else "mlp"
                if family == "ple":
                    assert layer.ple is not None
                    layer.ple.load_checkpoint([(relative, weight)])
                    return "ple"
                if family == "self_attn":
                    layer.self_attn.load_weights([(relative, weight)])
                    return "attention"
                if family == "linear_attn" and relative in gdn_map:
                    mapped, shard = gdn_map[relative]
                    target = f"model.layers.{idx}.linear_attn.{mapped}"
                    param = parameters[target]
                    cast(BasevLLMParameter, param).weight_loader(param, weight, shard)
                    loaded.add(target)
                    return "gdn"
            if name not in parameters:
                raise ValueError(f"Unknown Qwen4Exp checkpoint tensor {original}")
            param = parameters[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
            loaded.add(name)
            return "other"

        for original, weight in times.read(weights):
            start = time.perf_counter()
            times.add(load_one(original, weight), start)
        finalize_start = time.perf_counter()
        for i in self.model.stage:
            layer = layers[i]
            verify_moe_checkpoint(
                layer.mlp, f"model.layers.{i}.mlp.", source, moe_mapper, f"layer{i}"
            )
            if hasattr(layer.mlp, "shared_expert_local"):
                verify_shared_expert_replica(layer.mlp, get_tp_group(), f"layer{i}")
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
        if identity is not None:
            self.pd_loaded_weight_identity = identity.finish()
            self.pd_loaded_ple_identity = identity.finish(name_fragment=".ple.")
            self.pd_loaded_weight_records = identity.records()
        times.seconds["finalize"] += time.perf_counter() - finalize_start
        times.log(identity)
        for module in self.modules():
            if isinstance(module, GatedResidual) and module.use_mix:
                module.transpose_up_weight()
        return set(dict(self.named_parameters()))
