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
"""MiniMax M3 (text) on TPU."""

import contextlib
import functools
from collections.abc import Callable, Iterable, Iterator
from typing import NamedTuple

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    is_pp_missing_parameter,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors

from vllm_torchtpu import envs  # experimental-env-read: shared lever (envs.py)
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.core import partitioned_block_pool
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.megablox import tc_combine
from vllm_torchtpu.layers.adapter import moe_permutation, token_padding
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import (
    dp_plan,
    mega_moe,
    norm_hoist,
    pp,
    quant,
    residual_ar,
    sp_ag_qkv,
    sp_o_proj,
)
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.attention import (
    MiniMaxM3SparseAttention,
)
from vllm_torchtpu.models.minimax_m3.experimental.index_reuse import is_decode_step
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_lse,
    sp_norm,
)
from vllm_torchtpu.models.minimax_m3.experimental.moe import (
    GatherRoute,
    MiniMaxM3MLP,
    MiniMaxM3MoE,
)
from vllm_torchtpu.models.minimax_m3.experimental.ops import msa_dp as msa_dp_ops
from vllm_torchtpu.models.minimax_m3.experimental.ops.sp_norm import (
    get_add_norm_quant_op,
    get_fp4_words_op,
)
from vllm_torchtpu.models.minimax_m3.experimental.quant import (
    CT_TO_MODELOPT_EXPERT_SUFFIX,
)

logger = init_logger(__name__)


class _RoutedRows(NamedTuple):
    """An SP step's gathered e4m3 rows and their routing, made before the
    gather (`MiniMaxM3MoE.route_before_gather`)."""

    rows: tuple[torch.Tensor, torch.Tensor]
    route: GatherRoute


class MiniMaxM3DecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.self_attn = MiniMaxM3SparseAttention(
            config,
            quant_config,
            vllm_config.cache_config,
            prefix=f"{prefix}.self_attn",
            layer_id=layer_id,
        )
        # Dense layers name their FFN `mlp`, MoE layers `block_sparse_moe`.
        self.is_moe_layer = bool(config.moe_layer_freq[layer_id])
        if self.is_moe_layer:
            self.block_sparse_moe = MiniMaxM3MoE(
                config, quant_config, prefix=f"{prefix}.block_sparse_moe"
            )
        else:
            self.mlp = MiniMaxM3MLP(
                config,
                config.dense_intermediate_size,
                quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.tp_size = get_tensor_model_parallel_world_size()
        if model_plan.value("sp_fused_norm") and (
            self.tp_size > 1 or model_plan.value("local_e4m3_rows")
        ):
            eps = config.rms_norm_eps
            # The gathered rows' call writes only what the all-gather sends, so
            # the gather starts sooner; a second call writes the residual (and
            # the router's rows) while it runs: nothing reads them before.
            # On TP=1 with local_e4m3_rows, `_add_norm_quant` fuses residual
            # add + Gemma RMSNorm + per-row e4m3 quant in one Pallas pass.
            self._add_norm_quant = get_add_norm_quant_op(eps)
            if self.tp_size > 1:
                self._add_norm_rows = get_add_norm_quant_op(eps, res=False)
                self._add_res = get_add_norm_quant_op(eps, rows=False)
                if self.is_moe_layer:
                    self._add_norm_quant_words = get_add_norm_quant_op(eps, words=True)
                    if model_plan.value("sp_fp4_gather"):
                        self._add_norm_fp4 = get_add_norm_quant_op(
                            eps, fp4=True, res=False, rows=False
                        )
                        self._fp4_words = get_fp4_words_op()

    @contextlib.contextmanager
    def _layer_owned_reductions(self) -> Iterator[None]:
        """While tracing a sequence-parallel step, o_proj and the FFN return
        per-rank partial sums and the layer reduces them; every other trace
        keeps their own all-reduces, so decode programs are unchanged."""
        o_proj = self.self_attn.o_proj
        if self.is_moe_layer:
            cfg = self.block_sparse_moe.experts.moe_config
            saved = (o_proj.reduce_results, cfg.skip_final_all_reduce)
            o_proj.reduce_results, cfg.skip_final_all_reduce = False, True
        else:
            down = self.mlp.down_proj
            saved = (o_proj.reduce_results, down.reduce_results)
            o_proj.reduce_results = down.reduce_results = False
        try:
            yield
        finally:
            if self.is_moe_layer:
                o_proj.reduce_results, cfg.skip_final_all_reduce = saved
            else:
                o_proj.reduce_results, down.reduce_results = saved

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        index_reuse: dict | None = None,
        attn_rs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Residual-deferred layer. `index_reuse` (MSA index reuse on) is the
        step's shared selection dict (`MiniMaxM3SparseAttention.forward`);
        ``attn_rs`` (large steps, sp_mode=attn) reduce-scatters
        the attention output instead of all-reducing it."""
        num_tokens = hidden_states.shape[0]
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif model_plan.value("fp8_cast_norm") and quant.fp8_norm_applies(
            self.self_attn.qkv_proj, hidden_states.shape[0]
        ):
            hidden_states, residual = quant.fused_add_rms_norm_e4m3(
                hidden_states,
                residual,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            )
        elif (
            not attn_rs
            and not mega_moe.applies(self, num_tokens)
            and quant.widen_norm_applies(
                getattr(self.self_attn, "qkv_proj", None), num_tokens
            )
        ):
            # fp8_widen_linears: qkv_proj's kernel normalizes.
            hidden_states, residual = quant.add_norm_deferred(
                hidden_states, residual, self.input_layernorm
            )
        elif (
            not attn_rs
            and not mega_moe.applies(self, num_tokens)
            and self._local_e4m3(hidden_states)
            and model_plan.value("sp_fused_norm")
            and hasattr(self, "_add_norm_quant")
            and num_tokens >= 8
            and num_tokens % 8 == 0
            and _fits_sp_norm(hidden_states)
        ):
            residual, q, scale = self._add_norm_quant(
                residual,
                hidden_states,
                norm_hoist.gemma_weight(self.input_layernorm),
            )
            hidden_states = (q, scale)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if attn_rs:
            with self._layer_owned_reductions():
                return self._attn_rs(positions, hidden_states, residual)
        if mega_moe.applies(self, num_tokens):
            # mega_moe_max_tokens: o_proj all-reduce through the
            # MoE output in one kernel.
            return mega_moe.forward(self, positions, hidden_states, residual, index_reuse)
        if isinstance(hidden_states, tuple):
            local_e4m3 = True
        else:
            local_e4m3 = self._local_e4m3(hidden_states)
            if local_e4m3:
                hidden_states = _quantize_rows(hidden_states)
        if index_reuse is None:
            hidden_states = self.self_attn(positions, hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states, index_reuse)
        if (
            local_e4m3
            and model_plan.value("sp_fused_norm")
            and hasattr(self, "_add_norm_quant")
            and hidden_states.shape[0] >= 8
            and hidden_states.shape[0] % 8 == 0
            and _fits_sp_norm(hidden_states)
        ):
            residual, q, scale = self._add_norm_quant(
                residual,
                hidden_states,
                norm_hoist.gemma_weight(self.post_attention_layernorm),
            )
            hidden_states = (q, scale)
        else:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            if local_e4m3:
                hidden_states = _quantize_rows(hidden_states)
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        return ffn(hidden_states), residual

    def forward_ar_norm(
        self,
        positions: torch.Tensor,
        partial: torch.Tensor,
        residual: torch.Tensor | None,
        index_reuse: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layer once `ar_norm.arm` armed it: ``partial`` is the previous
        layer's FFN output before its TP all-reduce (the embedding, with
        ``residual`` None, for the first layer), reduced with this layer's
        residual add + input norm in one op. Returns this layer's FFN
        partial, the residual, and the reduced residual-stream entry."""
        op_stats, op_norm = self._ar_norm_ops
        attn_kwargs = {}
        if residual is None:
            entry = residual = partial
            hidden_states = self.input_layernorm(partial)
        else:
            # Both branches read their inputs in one order (shape_variants
            # hands buckets between their traces).
            weight = norm_hoist.gemma_weight(self.input_layernorm)
            rank = self._mesh_rank
            qkv_proj = self.self_attn.qkv_proj
            small_qkv_cap = getattr(self, "_ar_norm_small_qkv_max_rows", 0)
            small_qkv = (
                self._ar_norm_qkv_op is not None
                and small_qkv_cap > 0
                and partial.shape[0] <= small_qkv_cap
            )
            if not small_qkv and not quant.widen_norm_applies(
                qkv_proj, partial.shape[0]
            ):
                hidden_states, entry = op_norm(partial, residual, weight, rank)
            elif self._ar_norm_qkv_op is not None:
                # ar_norm_qkv: qkv_proj's widening kernel (or opt-in <=32
                # residual_ar kernel) runs in the all-reduce op.
                qkv, entry = self._ar_norm_qkv_op(
                    partial,
                    residual,
                    weight,
                    sp_o_proj.local_weight(qkv_proj),
                    qkv_proj.weight_scale,
                    rank,
                )
                hidden_states, attn_kwargs = None, {"qkv": qkv}
            else:
                # fp8_widen_linears: qkv_proj's kernel normalizes.
                entry, inv_rms = op_stats(partial, residual, rank)
                hidden_states = quant.NormedRows(entry, inv_rms, weight)
            residual = entry
        o_proj = self.self_attn.o_proj
        # Only the row comparisons o_proj's own `apply` makes (arming checked
        # the rest, without reading the weight here, before the heads): the
        # op picks its kernel from the static rows; a guard of its own would
        # cut a dynamically shaped trace's range (a prefill warmup's).
        normed = None
        small_o_cap = getattr(self, "_ar_norm_small_o_max_rows", 0)
        small_o = small_o_cap > 0 and partial.shape[0] <= small_o_cap
        if self._ar_norm_proj_op is not None and (
            small_o or quant.widen_norm_applies(o_proj, partial.shape[0])
        ):
            heads = self.self_attn(
                positions, hidden_states, index_reuse, project=False, **attn_kwargs
            )
            if heads.dtype == torch.bfloat16:
                # ar_norm_o_proj: o_proj's widening op runs in
                # the all-reduce op, inside its call on the rows it takes.
                normed, residual = self._ar_norm_proj_op(
                    heads,
                    sp_o_proj.local_weight(o_proj),
                    o_proj.weight_scale,
                    residual,
                    norm_hoist.gemma_weight(self.post_attention_layernorm),
                    self._mesh_rank,
                )
            else:
                attn, _ = o_proj(heads)
        else:
            attn = self.self_attn(positions, hidden_states, index_reuse, **attn_kwargs)
        if normed is None:
            normed, residual = op_norm(
                attn,
                residual,
                norm_hoist.gemma_weight(self.post_attention_layernorm),
                self._mesh_rank,
            )
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        return ffn(normed), residual, entry

    def forward_dp(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        index_reuse: dict | None,
        dp: dict,
        row_mask: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode DP attention layer over this rank's owner-major rows
        (``hidden_states``/``residual`` ``[cap, H]``): attention on the rank
        alone, then the FFN over every rank's rows (all-gather) with its
        partial sums reduce-scattered back (`_layer_owned_reductions`).
        ``row_mask`` maps the step's padding mask to the gathered rows'."""
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        attn = self.self_attn(positions, hidden_states, index_reuse, dp=dp)
        hidden_states, residual = self.post_attention_layernorm(attn, residual)
        gathered = tensor_model_parallel_all_gather(hidden_states, 0)
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        with self._layer_owned_reductions(), token_padding.padding_of_rows(row_mask):
            out = ffn(gathered)
        return tensor_model_parallel_reduce_scatter(out, 0), residual
    def _local_e4m3(self, hidden_states: torch.Tensor) -> bool:
        """local_e4m3_rows: a TP 1 step hands attention and the FFN the
        normed rows as e4m3 rows with f32 row scales (`_quantize_rows`, as
        an SP step's e4m3 gathers do). Independent of the token count, so
        every shape-variant trace reads the same subgraph inputs."""
        return (
            bool(model_plan.value("local_e4m3_rows"))
            and self.tp_size == 1
            and hidden_states.dtype == torch.bfloat16
        )

    def forward_residual_ar(
        self,
        positions: torch.Tensor,
        partial: torch.Tensor,
        residual: torch.Tensor | None,
        index_reuse: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layer once `residual_ar.arm` armed it
        (fused_residual_ar): ``partial`` is the previous
        layer's FFN output before its TP all-reduce (the embedding, with
        ``residual`` None, for the first layer). Returns this layer's FFN
        partial, the residual, and the reduced residual-stream entry
        (``x + residual`` of the layer's input)."""
        op_a, op_b = self._residual_ar_ops
        w_qkv, s_qkv, nw_in, w_o, s_o, nw_post = residual_ar.residual_ar_operands(self)
        attn = self.self_attn
        if residual is None:
            entry = partial
            heads = attn(
                positions, self.input_layernorm(partial), index_reuse, project=False
            )
        else:
            qkv, entry = op_a(partial, residual, nw_in, w_qkv, s_qkv, self._mesh_rank)
            heads = attn(positions, None, index_reuse, project=False, qkv=qkv)
        normed, residual = op_b(heads, w_o, s_o, entry, nw_post, self._mesh_rank)
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        return ffn(normed), residual, entry

    def _attn_rs(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each rank gets the new residual stream of its token shard,
        normalizes it and all-gathers it as the FFN input; the attention
        partial rides the FFN all-reduce. The returned residual is the
        pre-attention one, so the next fused add + norm sees
        ``ffn + attn + residual``."""
        attn = self.self_attn(positions, hidden_states)
        shard = _reduce_scatter_rows(attn + residual / self.tp_size)
        normed = _all_gather_rows(
            self.post_attention_layernorm(shard), model_plan.value("sp_fp8_gather")
        )
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        out = ffn(normed) + attn
        return tensor_model_parallel_all_reduce(out), residual

    def forward_sp(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        shard: torch.Tensor | None,
        update: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Sequence-parallel layer: the residual stream stays a token shard.

        ``shard`` is this rank's rows of the residual stream (None for the
        first layer, whose ``hidden_states`` is the full embedding) and
        ``update`` the previous layer's not yet added reduce-scattered FFN
        output (None when already in ``shard``). Norms run on the shard,
        all-gathers feed attention and the FFN, and their partial outputs are
        reduce-scattered back onto the shard. Returns the residual shard
        entering this layer (None for the first), the shard after attention
        and this layer's FFN update.
        """
        with self._layer_owned_reductions():
            return self._forward_sp(positions, hidden_states, shard, update)

    def _norm_gather(
        self,
        norm: GemmaRMSNorm,
        shard: torch.Tensor,
        update: torch.Tensor | None,
        fp8: bool,
        e4m3_out: bool = False,
        route: Callable[[torch.Tensor, torch.Tensor], GatherRoute | None] | None = (
            None
        ),
        words: bool = False,
        shard_rows: bool = False,
    ) -> tuple[torch.Tensor, object]:
        """(shard + update, all-gathered norm(shard + update)): fused passes
        over the shard when it feeds an e4m3 gather and an update is pending,
        the first writing only what the gather sends (`__init__`).
        ``e4m3_out`` returns the gathered e4m3 rows and their scales;
        ``route`` maps this rank's e4m3 rows and scales to their routing (or
        None), which is gathered with the scales into a `_RoutedRows`.
        ``words`` (with ``route``, `MiniMaxM3MoE.gathers_words`): those rows
        are gathered as int32 words [T, H / 4] (`sp_norm.col_words`); with
        sp_fp4_gather they travel in `fp4_rows`' 4-bit format
        and are unpacked to those words after the gather. ``shard_rows``
        (with ``fp8``) returns the e4m3 rows and scales un-gathered, as
        `sp_ag_qkv.ShardRows`, for a consumer that gathers them itself."""
        fused = model_plan.value("sp_fused_norm") and _fits_sp_norm(shard)
        if words and update is not None and fp8 and fused and e4m3_out:
            weight = norm_hoist.gemma_weight(norm)
            fp4 = model_plan.value("sp_fp4_gather") and sp_norm.fits_fp4(*shard.shape)
            if fp4:
                # The gather's rows first; the residual and the router's rows
                # (a second pass) run while it lands.
                payload, row_scale = self._add_norm_fp4(shard, update, weight)
                shard, q, scale = self._add_norm_quant(shard, update, weight)
            else:
                shard, q, scale, payload = self._add_norm_quant_words(
                    shard, update, weight
                )
                row_scale = scale
            local = route(q, scale)
            if local is None:  # declined on the layer's weights: e4m3 rows
                return shard, _gather_rows_e4m3(q, scale)
            payload, row_scale, (weights, ids) = _gather_rows_e4m3_with(
                payload, row_scale, (local.weights, local.ids)
            )
            if fp4:
                payload = self._fp4_words(payload)
            gathered = local._replace(weights=weights, ids=ids)
            return shard, _RoutedRows((payload, row_scale), gathered)
        if update is not None and fp8 and fused:
            weight = norm_hoist.gemma_weight(norm)
            q, scale = self._add_norm_rows(shard, update, weight)
            (shard,) = self._add_res(shard, update, weight)
        else:
            if update is not None:
                shard = shard + update
            normed = norm(shard)
            if not fp8:
                return shard, tensor_model_parallel_all_gather(normed, 0)
            q, scale = _quantize_rows(normed)
        if shard_rows:
            return shard, sp_ag_qkv.ShardRows(q, scale)
        local = route(q, scale) if route is not None and e4m3_out else None
        if local is not None:
            q, scale, (weights, ids) = _gather_rows_e4m3_with(
                q, scale, (local.weights, local.ids)
            )
            gathered = local._replace(weights=weights, ids=ids)
            return shard, _RoutedRows((q, scale), gathered)
        q, scale = _gather_rows_e4m3(q, scale)
        if e4m3_out:
            return shard, (q, scale)
        return shard, (q.float() * scale).to(shard.dtype)

    def _forward_sp(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        shard: torch.Tensor | None,
        update: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        layer_input, shard, update = self._attn_sp(
            positions, hidden_states, shard, update
        )
        shard, update = self._ffn_sp(shard, update)
        return layer_input, shard, update

    def forward_sp_pingpong(
        self,
        positions: torch.Tensor,
        microbatches: "list[_PingPongBatch]",
        states: list[tuple[torch.Tensor | None, torch.Tensor | None]],
    ) -> list[tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]]:
        """`forward_sp` over the microbatches of an SP ping-pong step
        (sp_pingpong): ``states`` holds each microbatch's
        (shard, update), its rows of the residual stream in the
        microbatch-major layout (`MiniMaxM3Model._forward_sp_pingpong`).
        Stages run A attention, B attention, A FFN, B FFN: nothing of B
        reads A's collectives except B's attention, which reads the KV
        that A's attention wrote, so the scheduler can run A's
        all-to-all / gathers / reduce-scatter under B's compute and B's
        under the next stage. Returns `forward_sp`'s triple per
        microbatch."""
        with self._layer_owned_reductions():
            attn = [
                self._attn_sp(
                    positions,
                    mb.hidden_states,
                    shard,
                    update,
                    microbatch=mb.metadata,
                )
                for mb, (shard, update) in zip(microbatches, states)
            ]
            out = []
            for mb, (layer_input, shard, update) in zip(microbatches, attn):
                # The MoE masks padded rows by row: give it this half's.
                with token_padding.padding_of_rows(mb.rows):
                    shard, update = self._ffn_sp(shard, update, pingpong=True)
                out.append((layer_input, shard, update))
            return out

    def _attn_sp(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        shard: torch.Tensor | None,
        update: torch.Tensor | None,
        microbatch: "_PingPongMetadata | None" = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """The attention half of `_forward_sp`: (residual shard entering the
        layer or None, shard, attention update or None). ``microbatch`` (a
        ping-pong step's microbatch, `forward_sp_pingpong`): the rows are
        that microbatch's, its attention reads its own MSA metadata, and the
        row-piece and fused AG+qkv paths stay off (`_check_pingpong`)."""
        layer_input = None
        o_proj = self.self_attn.o_proj
        attn_kwargs = {} if microbatch is None else {"microbatch": microbatch}
        if shard is None:
            normed = self.input_layernorm(hidden_states)
            if sp_o_proj.applies(o_proj):
                attn, amax = self.self_attn(
                    positions, normed, project=False, row_amax=True, **attn_kwargs
                )
                rows = sp_o_proj.local_rows(hidden_states)
                shard = sp_o_proj.sp_o_proj(o_proj, attn, row_amax=amax) + rows
            else:
                attn = self.self_attn(positions, normed, **attn_kwargs)
                shard = _reduce_scatter_rows(attn + hidden_states / self.tp_size)
        else:
            attn_pieces = microbatch is None and (
                model_plan.value("sp_attn_pieces") or _ag_pieces_on()
            )
            if attn_pieces:
                gather = self._norm_gather_pieces
            else:
                # The gather may run inside qkv_proj (`sp_ag_qkv`); not on a
                # ping-pong microbatch, whose gather must stay an async
                # collective.
                gather = functools.partial(
                    self._norm_gather,
                    shard_rows=microbatch is None
                    and sp_ag_qkv.applies(
                        self.self_attn, shard.shape[0] * self.tp_size
                    ),
                )
            shard, normed = gather(
                self.input_layernorm,
                shard,
                update,
                model_plan.value("sp_fp8_attn_gather"),
                model_plan.value("sp_e4m3_qkv"),
            )
            layer_input = shard
            if sp_o_proj.applies(o_proj):
                attn, amax = self.self_attn(
                    positions, normed, project=False, row_amax=True, **attn_kwargs
                )
                pieces = (
                    _ffn_pieces(shard.shape[0], self.tp_size)
                    if attn_pieces
                    else 1
                )
                update = sp_o_proj.sp_o_proj(o_proj, attn, pieces, row_amax=amax)
            else:
                attn = self.self_attn(positions, normed, **attn_kwargs)
                update = _reduce_scatter_rows(attn)
        return layer_input, shard, update

    def _ffn_sp(
        self, shard: torch.Tensor, update: torch.Tensor | None, pingpong: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(shard + update, reduce-scattered FFN(all-gathered norm of it)).
        With row pieces (`_ffn_pieces`, sp_ffn_pieces) each
        piece of the shard is normed and all-gathered on its own and the FFN
        gets the gathered pieces as a list (its row-local entry work can
        start on a piece while the next lands); it runs once over the rows in
        piece-major order and its output is reduce-scattered per piece.
        ``pingpong``: a ping-pong microbatch's FFN (`forward_sp_pingpong`):
        one piece and no fused AG + gate_up, so the gather stays an async
        collective."""
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        tp = self.tp_size
        n = (
            _ffn_pieces(shard.shape[0], tp)
            if not pingpong
            and (model_plan.value("sp_ffn_gather_pieces") or _ag_pieces_on())
            else 1
        )
        if n > 1:
            gather = self._norm_gather_pieces
        elif self.is_moe_layer and (
            model_plan.value("route_before_gather")
            or model_plan.value("sp_route_before_gather")
        ):
            gather = functools.partial(
                self._norm_gather,
                route=functools.partial(ffn.route_before_gather, tp_size=tp),
                words=ffn.gathers_words(shard.shape[0] * tp),
            )
        elif self.is_moe_layer:
            gather = self._norm_gather
        else:
            # The gather may run inside the dense gate_up_proj (`sp_ag_qkv`).
            gather = functools.partial(
                self._norm_gather,
                shard_rows=not pingpong
                and sp_ag_qkv.mlp_applies(ffn, shard.shape[0] * tp),
            )
        shard, gathered = gather(
            self.post_attention_layernorm,
            shard,
            update,
            model_plan.value("sp_fp8_gather"),
            model_plan.value("sp_e4m3_qkv"),
        )
        if isinstance(gathered, _RoutedRows):
            armed = ffn.combine_rs_armed(
                gathered.rows, gathered.route, get_tp_group().ranks
            )
            if armed is not None:  # combine and reduce-scatter as one kernel
                return shard, ffn(
                    gathered.rows, route=gathered.route, reduce_scatter=armed
                )
            pieces = _moe_rs_pieces(shard.shape[0], tp)
            if pieces > 1:
                # Output rows piece-major, combined piece by piece: piece i's
                # reduce-scatter runs while piece i + 1 is combined.
                out = ffn(
                    gathered.rows, route=gathered.route, row_pieces=(tp, pieces)
                )
                return shard, torch.cat(
                    [_reduce_scatter_rows(o) for o in out.chunk(pieces)]
                )
            out = ffn(gathered.rows, route=gathered.route)
            blocks = ffn.output_col_blocks(*out.shape)
            return shard, _reduce_scatter_col_blocks(out, blocks)
        if n == 1:
            return shard, _reduce_scatter_rows(ffn(gathered))
        # The MoE's padding mask is indexed by row: give it piece-major rows.
        tokens = shard.shape[0] * tp
        rows = functools.partial(_piece_major_rows, tokens, tp, n)
        # ffn_ag_pieces: the MoE too, so its experts on a piece
        # hide the next piece's all-gather.
        if _ag_pieces_on() or (
            model_plan.value("sp_dense_ffn_per_piece") and not self.is_moe_layer
        ):
            per = tokens // n
            out_updates = []
            for i, piece in enumerate(gathered):
                piece_rows = functools.partial(_rows_slice, rows, i * per, per)
                with token_padding.padding_of_rows(piece_rows):
                    out = ffn(piece)
                out_updates.append(_reduce_scatter_rows(out))
            return shard, torch.cat(out_updates)
        with token_padding.padding_of_rows(rows):
            out = ffn(gathered)
        return shard, torch.cat([_reduce_scatter_rows(o) for o in out.chunk(n)])

    def _norm_gather_pieces(
        self,
        norm: GemmaRMSNorm,
        shard: torch.Tensor,
        update: torch.Tensor | None,
        fp8: bool,
        e4m3_out: bool,
    ) -> tuple[torch.Tensor, object]:
        """`_norm_gather` per row piece of the shard (`_ffn_pieces`): the
        gathered pieces come as a list (piece i: every rank's i-th row block
        of its shard), so their consumer can start on a piece while the next
        lands; one piece gives `_norm_gather`'s result."""
        n = _ffn_pieces(shard.shape[0], self.tp_size)
        if n == 1:
            return self._norm_gather(norm, shard, update, fp8, e4m3_out)
        updates = (None,) * n if update is None else update.chunk(n)
        shards, gathered = [], []
        for piece, piece_update in zip(shard.chunk(n), updates):
            piece, normed = self._norm_gather(norm, piece, piece_update, fp8, e4m3_out)
            shards.append(piece)
            gathered.append(normed)
        return torch.cat(shards), gathered


def _sp_mode() -> str:
    return model_plan.value("sp_mode") if model_plan.value("sp_min_tokens") else "off"


def _sp_step(num_tokens: int, tp_size: int) -> bool:
    """Whether a step of ``num_tokens`` runs the sequence-parallel path.

    Only inside a warmup trace, which gives each side of this branch its own
    trace (compilation/shape_variants.py); eager forwards and any other trace
    keep the plain path.
    """
    return bool(
        torch.compiler.is_compiling()
        and shape_variants.aot_cache_tag()
        and _sp_tokens(num_tokens, tp_size)
    )


def _sp_tokens(num_tokens: int, tp_size: int) -> bool:
    """Whether a compiled step of ``num_tokens`` is sequence parallel."""
    return (
        num_tokens >= model_plan.value("sp_min_tokens") and num_tokens % tp_size == 0
    )


def _ffn_pieces(shard_rows: int, tp_size: int) -> int:
    """Row pieces of an SP layer's gathers (sp_ffn_pieces on
    steps of at least sp_ffn_pieces_min_tokens tokens); 1
    unless every piece keeps whole 32-row e4m3 tiles (a piece that does not
    fill whole sp_norm blocks takes the unfused norm, as such a shard does)."""
    if _ag_pieces_on():
        pieces = model_plan.value("ffn_ag_pieces")
        min_tokens = model_plan.value("ffn_ag_pieces_min_tokens")
    else:
        pieces = model_plan.value("sp_ffn_pieces")
        min_tokens = model_plan.value("sp_ffn_pieces_min_tokens")
    if (
        pieces <= 1
        or shard_rows * tp_size < min_tokens
        or shard_rows % (pieces * _PIECE_ROW_TILE)
    ):
        return 1
    return pieces


def _moe_rs_pieces(shard_rows: int, tp_size: int) -> int:
    """Row pieces of a routed SP MoE layer's output
    (moe_rs_pieces on steps of at least
    moe_rs_pieces_min_tokens tokens); 1 unless every rank's
    piece is whole combine token blocks."""
    pieces = model_plan.value("moe_rs_pieces")
    if (
        pieces <= 1
        or shard_rows * tp_size < model_plan.value("moe_rs_pieces_min_tokens")
        or shard_rows % (pieces * tc_combine.TOKEN_BLOCK)
    ):
        return 1
    return pieces


def _ag_pieces_on() -> bool:
    """ffn_ag_pieces: per-piece gathers at both SP sites and
    every FFN, MoE included, run per gathered piece."""
    return model_plan.value("ffn_ag_pieces") > 1


_PIECE_ROW_TILE = 32
# Router tensors with one row per expert, reordered with the experts
# (TPU_MOE_EXPERT_PERMUTATION).
_ROUTER_ROW_SUFFIXES = (
    ".block_sparse_moe.gate.weight",
    ".block_sparse_moe.e_score_correction_bias",
)


def _piece_major_rows(
    tokens: int, tp_size: int, pieces: int, x: torch.Tensor
) -> torch.Tensor:
    """A step-row tensor ``x`` (at least ``tokens`` rows) in the gathered
    pieces' order: piece i holds every rank's i-th row block of its shard."""
    x = x[:tokens].view(tp_size, pieces, -1, *x.shape[1:])
    return x.transpose(0, 1).flatten(0, 2)


def _rows_slice(
    rows: Callable[[torch.Tensor], torch.Tensor],
    start: int,
    length: int,
    x: torch.Tensor,
) -> torch.Tensor:
    return rows(x)[start : start + length]


def _rows_range(start: int, length: int, x: torch.Tensor) -> torch.Tensor:
    return x[start : start + length]


# ---------------------------------------------------------------- ping-pong
# sp_pingpong: a full-SP step of T >= MIN_TOKENS rows runs as
# two microbatches, A = step rows [0, T/2) and B = [T/2, T) in token order.
# Each keeps its own residual shard in the microbatch-major layout: rank r
# holds A rows [r m, (r + 1) m) and B rows [T/2 + r m, ...), m = T / (2 TP),
# so every per-microbatch gather, all-to-all and reduce-scatter spans all
# TP ranks and returns rows in that microbatch's token order. Causality is
# one-way: A's attention reads the prefix and A's own KV, B's reads those and
# its own. The step's exits (final norm, aux states) gather each half or,
# for a consumer of row shards, re-shard them to the standard layout
# (`_pingpong_join`).
_PINGPONG_MICROBATCHES = 2


# `_ordered_after`'s barrier op, built at model init (`_build_pingpong_ops`):
# building a `pallas.jax_op` inside the compiled forward fails under Dynamo.
_PAIR_BARRIER: list[Callable[..., tuple[torch.Tensor, torch.Tensor]] | None] = [None]


def _build_pingpong_ops() -> None:
    """Build the ping-pong step's ops outside the traced forward."""
    if _PAIR_BARRIER[0] is None:
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_pair_op,
        )

        _PAIR_BARRIER[0] = optimization_barrier_pair_op()


def _ordered_after(t: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """``t``, available to its consumers only once ``after`` is computed
    (an XLA optimization barrier over both; the values are unchanged)."""
    barrier = _PAIR_BARRIER[0]
    if barrier is None:
        raise RuntimeError("the ping-pong ops are built at model init")
    out, done = barrier(t.contiguous(), after.contiguous())
    # Consume the barrier's other output too (an unused output of an XLA
    # optimization barrier may be pruned, and the ordering with it): add
    # zero times one of its elements.
    zero = done.reshape(-1)[:1].float() * 0
    return out + zero.to(out.dtype)


class _CacheWrites:
    """The MSA calls of a ping-pong step in program order (layer 0's A, B,
    layer 1's A, B, ...), shared by its microbatches. Each call writes its
    rows' K/V into the caches in place (donated buffers), then reads them.
    A layer's two calls write the same caches, and a scale page shared by
    several layers (kv4_shared_scales) is also written by
    the next layer's A call. A write with no data dependence on the reads
    of the previous call (A's attention and B's write are independent)
    makes XLA keep both versions: a copy of the whole cache per call. So
    each call's write waits for the previous call's attention output:
    every in-place update then follows every read of the version it
    replaces, as in the unsplit step."""

    def __init__(self) -> None:
        self.last: torch.Tensor | None = None


class _PingPongMetadata:
    """Maps a layer's step `AttentionMetadata` to the metadata of one
    ping-pong microbatch (``index`` 0 = A, 1 = B, ``half`` = T/2 rows),
    computed in the graph from the step's tensors on first use and shared by
    every layer that reads the same step metadata object.

    A keeps the requests with a row below T/2 (``request_distribution[2]``
    cut to them); the request across T/2 ends at T/2: its ``seq_lens`` drops
    the rows of B. B drops the requests that end at or below T/2 (rows of
    the per-request arrays shifted down by their count, ``block_tables``
    included) and starts its rows at T/2: the request across T/2 keeps its
    ``seq_lens`` and its query rows from T/2. Every live request of either
    half thus has at least one query row (B has none at all when the step's
    real rows end at or below T/2). Decode / verify segments are cut alike
    (a P step has none). ``input_positions`` (not read by the MSA ops) is
    passed through unchanged."""

    def __init__(
        self, index: int, half: int, writes: _CacheWrites | None = None
    ) -> None:
        self.index, self.half = index, half
        self._writes = _CacheWrites() if writes is None else writes
        self._seen: list[tuple[AttentionMetadata, AttentionMetadata]] = []

    def write_after(self, t: torch.Tensor) -> torch.Tensor:
        """``t``, an input of this call's cache write (the MSA op's
        ``index_k``: every write path takes it, nothing reads it before),
        ordered after the previous MSA call's attention output
        (`_CacheWrites`). The K/V gathers ahead of the write do not wait."""
        last = self._writes.last
        return t if last is None else _ordered_after(t, last)

    def attended(self, out: torch.Tensor) -> None:
        """Record this MSA call's attention output (`write_after`)."""
        self._writes.last = out

    def positions_of(self, positions: torch.Tensor) -> torch.Tensor:
        """This microbatch's rows of the step's positions. The attention
        slices them where its rope first reads them, so the trace takes
        positions as an input where the unsplit trace does (after the
        layer's norm and qkv weights; vllm_torchtpu shape_variants needs
        every trace of a bucket group to take its inputs in one order)."""
        # A narrow of ``half`` rows, not a slice: the rows' count is then
        # the token count's, never the positions' own length (a slice's is
        # min(len(positions), end) - start), so no size downstream is made
        # of the positions' length, which the per-bucket compile does not
        # make concrete (an all-gather's output size of it failed the
        # compile on TPU). The full-length view before it consumes that
        # length, so the trace keeps it as an input where the unsplit
        # trace's rope does (it is never stated equal to the token count).
        full = positions.narrow(0, 0, positions.shape[0])
        return full.narrow(0, self.index * self.half, self.half)

    def __call__(
        self, metadata: AttentionMetadata, *first: torch.Tensor | None
    ) -> AttentionMetadata:
        """The microbatch's metadata. ``first``: the inputs the MSA op reads
        ahead of the metadata (the DCP rank, the caches; None skipped). They
        are consumed by real ops before the split reads the metadata, so the
        trace takes them, then the metadata, in the unsplit trace's order
        (`_microbatch_metadata`)."""
        for src, out in self._seen:
            if src is metadata:
                return out
        out = _microbatch_metadata(metadata, self.index, self.half, first)
        self._seen.append((metadata, out))
        return out


def _first_element(t: torch.Tensor) -> torch.Tensor:
    """``t``'s first element as a 0-d view (no copy of ``t``)."""
    while t.dim() > 0:
        t = t.select(0, 0)
    return t


def _microbatch_metadata(
    metadata: AttentionMetadata,
    index: int,
    half: int,
    first: tuple[torch.Tensor | None, ...] = (),
) -> AttentionMetadata:
    """`_PingPongMetadata`'s split. A graph input is lifted where an op
    first consumes it (a shape read does not), so this consumes ``first``,
    then the step tensors, each by a real op, in the MSA ops' argument
    order (the DCP rank, the caches, seq_lens, block_tables,
    query_start_loc, request_distribution): the trace lifts them in the
    unsplit order. The reads add zero to ``request_distribution``."""
    # ``first`` before any read of a step tensor (even a None check). Each is
    # read as its first element through views (select): a flatten of a
    # cache would relayout (copy) all of it on TPU.
    zero = 0
    for t in first:
        if isinstance(t, torch.Tensor):
            zero = zero + _first_element(t).to(torch.int32) * 0
    seq_lens = metadata.seq_lens
    block_tables = metadata.block_tables
    qsl = metadata.query_start_loc
    dist = metadata.request_distribution
    if seq_lens is None or block_tables is None or qsl is None or dist is None:
        raise RuntimeError(
            "sp_pingpong: the step's attention metadata lacks "
            "seq_lens / block_tables / query_start_loc / request_distribution"
        )
    for t in (seq_lens, block_tables, qsl, dist):
        zero = zero + _first_element(t).to(torch.int32) * 0
    seqs = seq_lens.shape[0]
    starts, ends = qsl[:seqs], qsl[1 : seqs + 1]
    req = torch.arange(seqs, dtype=qsl.dtype, device=qsl.device)
    live = req < dist[2]
    if index == 0:
        n = ((starts < half) & live).sum().to(dist.dtype)
        seq_out = (seq_lens - (ends - ends.clamp(max=half))).clamp(min=0)
        table_out = block_tables
        qsl_out = qsl.clamp(max=half)
        dist_out = torch.stack(
            [torch.minimum(dist[0], n), torch.minimum(dist[1], n), n]
        )
    else:
        # Requests that end in A: B's per-request rows start after them.
        done = ((ends <= half) & live).sum().to(dist.dtype)
        idx = (req + done).clamp(max=seqs - 1)
        idx1 = (
            torch.arange(seqs + 1, dtype=qsl.dtype, device=qsl.device) + done
        ).clamp(max=seqs)
        seq_out = torch.index_select(seq_lens, 0, idx)
        table_out = torch.index_select(
            block_tables.view(seqs, -1), 0, idx
        ).view(block_tables.shape)
        qsl_out = (torch.index_select(qsl, 0, idx1) - half).clamp(min=0)
        dist_out = torch.stack(
            [
                (dist[0] - done).clamp(min=0),
                (dist[1] - done).clamp(min=0),
                dist[2] - done,
            ]
        )
    # The cache reads also feed seq_lens, which the cache write takes, so
    # they are ordered ahead of the in-place write (a read the write does
    # not wait for keeps the old cache alive: a copy of all of it).
    seq_out = seq_out + zero.to(seq_out.dtype)
    dist_out = dist_out + zero.to(dist_out.dtype)
    return AttentionMetadata(
        input_positions=metadata.input_positions,
        block_tables=table_out,
        seq_lens=seq_out,
        query_start_loc=qsl_out,
        request_distribution=dist_out,
        mamba_state_indices=metadata.mamba_state_indices,
        mamba_slot_read_offsets=metadata.mamba_slot_read_offsets,
        mamba_ckpt_indices=metadata.mamba_ckpt_indices,
        mamba_request_distribution=metadata.mamba_request_distribution,
        sequence_layout_kind=metadata.sequence_layout_kind,
        sequence_layout_protocol=metadata.sequence_layout_protocol,
        sequence_layout_version=metadata.sequence_layout_version,
    )


class _PingPongBatch(NamedTuple):
    """One ping-pong microbatch: its (first layer) embeddings, its metadata
    and positions map and its row selection of step-row tensors
    (the token-padding mask)."""

    hidden_states: torch.Tensor
    metadata: _PingPongMetadata
    rows: Callable[[torch.Tensor], torch.Tensor]


def _check_pingpong() -> None:
    """Refuse sp_pingpong values this build does not run and
    its combination with the SP row-piece knobs (whose per-piece paths it
    replaces): raises at model init rather than silently picking one."""
    n = model_plan.value("sp_pingpong")
    if n <= 1:
        return
    if n != _PINGPONG_MICROBATCHES:
        raise ValueError(
            f"sp_pingpong={n}: only 1 (off) and "
            f"{_PINGPONG_MICROBATCHES} microbatches are implemented"
        )
    pieces = {
        "ffn_ag_pieces": model_plan.value("ffn_ag_pieces") > 1,
        "sp_ffn_pieces": model_plan.value("sp_ffn_pieces") > 1,
        "sp_attn_pieces": bool(model_plan.value("sp_attn_pieces")),
    }
    on = [name for name, set_ in pieces.items() if set_]
    if on:
        raise ValueError(
            "sp_pingpong=2 replaces the SP row pieces; unset "
            f"{', '.join(on)}"
        )


def _pingpong_step(num_tokens: int, tp_size: int) -> bool:
    """Whether a full-SP step of ``num_tokens`` runs as two ping-pong
    microbatches (sp_pingpong, from
    sp_pingpong_min_tokens). A step whose halves would not
    keep whole 32-row e4m3 tiles per rank, or would leave the fused SP norm's
    tiling the unsplit shard takes, runs unsplit (logged once). Compared
    while tracing."""
    if (
        model_plan.value("sp_pingpong") < _PINGPONG_MICROBATCHES
        or num_tokens < model_plan.value("sp_pingpong_min_tokens")
    ):
        return False
    # (No divmod: Dynamo does not trace it on a symbolic token count.)
    rows = num_tokens // (_PINGPONG_MICROBATCHES * tp_size)
    rem = num_tokens % (_PINGPONG_MICROBATCHES * tp_size)
    shard_rows = num_tokens // tp_size
    fits = rows <= sp_norm.BLOCK_ROWS or rows % sp_norm.BLOCK_ROWS == 0
    full_fits = shard_rows <= sp_norm.BLOCK_ROWS or shard_rows % sp_norm.BLOCK_ROWS == 0
    if rem or rows % _PIECE_ROW_TILE or (full_fits and not fits):
        _pingpong_fallback(
            f"a {num_tokens}-token SP step at TP {tp_size} does not split into "
            "whole 32-row tiles per rank"
        )
        return False
    return True


def _pingpong_fallback(reason: str) -> None:
    """Log a ping-pong fallback once, outside a Dynamo trace (a logging call
    there breaks the graph; the init log states the fallback rules)."""
    if not torch.compiler.is_compiling():
        logger.warning_once(
            "sp_pingpong: %s; the step runs unsplit", reason
        )


def _pingpong_metadata_ok() -> bool:
    """Whether the step's attention metadata can be split per microbatch:
    a dict of `AttentionMetadata` (or none bound: memory profiling, whose
    attention reads no metadata). Checks types only, reading no tensor, so
    the trace's inputs keep their order. Else the step runs unsplit (logged
    once)."""
    if not is_forward_context_available():
        return True
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return True
    if all(isinstance(m, AttentionMetadata) for m in metadata.values()):
        return True
    _pingpong_fallback(
        "the step's attention metadata is not per-layer AttentionMetadata"
    )
    return False


def _pingpong_join(
    parts: list[torch.Tensor], sharded: bool, num_tokens: int, tp: int
) -> torch.Tensor:
    """The step rows of per-microbatch shards (microbatch-major layout):
    each half all-gathered in token order; with ``sharded``, this rank's
    rows of them in the standard SP layout ([r T/TP, (r + 1) T/TP)), for a
    consumer of row shards (the same bits; one all-gather of the step rows
    more than the unsplit path, a row all-to-all would send fewer)."""
    rows = torch.cat([tensor_model_parallel_all_gather(p, 0) for p in parts])
    out = sp_o_proj.local_rows(rows) if sharded else rows
    # The rows' count as the unsplit path's (the step's token count, or one
    # TP block of it), not the sum of the halves' gathers: a consumer
    # compiled with static shapes (the runner's logits selection) reads it.
    return out.view(num_tokens // tp if sharded else num_tokens, *out.shape[1:])


def _reduce_scatter_rows(x: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter token rows over TP (rank r gets rows [r T/TP, (r + 1)
    T/TP) of the sum). sp_qrs (qar_reduce_scatter, ring payload
    sp_qrs_payload: int8 or e4m3) or sp_hier_rs (hierrs_tc) sends them
    through the armed row reduce-scatter op when it is armed for the TP group,
    as does TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES (pair_reduce_scatter)."""
    if (
        model_plan.value("sp_qrs")
        or model_plan.value("sp_hier_rs")
        or envs.TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES > 0  # experimental-env-read: shared lever (envs.py)
    ):
        out = pallas_all_reduce.reduce_scatter(get_tp_group().ranks, x)
        if out is not None:
            return out
    return tensor_model_parallel_reduce_scatter(x, 0)


def _reduce_scatter_col_blocks(x: torch.Tensor, blocks: int) -> torch.Tensor:
    """`_reduce_scatter_rows` of ``x`` per column block: a block's
    reduce-scatter needs only that block, so it overlaps the producer's
    next block (`MiniMaxM3MoE.output_col_blocks`)."""
    if blocks == 1:
        return _reduce_scatter_rows(x)
    parts = [_reduce_scatter_rows(b) for b in x.chunk(blocks, dim=1)]
    return torch.cat(parts, dim=1)


_FP8_MAX = 448.0


def _all_gather_rows(x: torch.Tensor, fp8: bool) -> torch.Tensor:
    """All-gather token rows over TP; ``fp8`` sends each bf16 row as e4m3 with
    a per-row f32 scale (gathered natively: a bitcast to a wider carrier costs
    an 8-bit relayout per call)."""
    if not fp8:
        return tensor_model_parallel_all_gather(x, 0)
    q, scale = _gather_rows_e4m3(*_quantize_rows(x))
    return (q.float() * scale).to(x.dtype)


def _fits_sp_norm(shard: torch.Tensor) -> bool:
    """Whether `sp_norm.add_norm_quant` tiles this shard's rows."""
    rows = shard.shape[0]
    return rows <= sp_norm.BLOCK_ROWS or rows % sp_norm.BLOCK_ROWS == 0


def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """e4m3 rows of ``x`` and their per-row f32 scales ``amax / 448``."""
    scale = x.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) / _FP8_MAX
    return (x.float() / scale).to(torch.float8_e4m3fn), scale


def _gather_rows_e4m3_with(
    q: torch.Tensor, scale: torch.Tensor, extra: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """`_gather_rows_e4m3` that also gathers ``extra``, per-row tensors
    [rows, k] of at most 32 bits an element, as words beside the scales in
    their gather (bit-exact; dtypes and shapes kept)."""
    cols = (scale, *extra)
    words = torch.cat([_row_words(c) for c in cols], dim=1)
    q, words = _gather_rows_e4m3(q, words)
    parts = words.split([_row_words(c).shape[1] for c in cols], dim=1)
    out = tuple(_from_row_words(w, c) for w, c in zip(parts, cols))
    return q, out[0], out[1:]


def _row_words(x: torch.Tensor) -> torch.Tensor:
    """x [rows, ...] as int32 words [rows, n]; 16-bit elements widen bit for
    bit (their int16 bits sign-extended), so NaN payloads survive too."""
    if x.element_size() == 2:
        return x.reshape(x.shape[0], -1).view(torch.int16).to(torch.int32)
    return x.reshape(x.shape[0], -1).view(torch.int32)


def _from_row_words(words: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """`_row_words`' inverse for gathered rows shaped like ``like``'s."""
    if like.element_size() == 2:
        out = words.to(torch.int16).view(like.dtype)
    else:
        out = words.contiguous().view(like.dtype)
    return out.reshape(-1, *like.shape[1:])


def _gather_rows_e4m3(
    q: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # TPU_TP_PALLAS_SMALL_ALL_GATHER: the f32 row scales (a few KiB) in one
    # Pallas call (None when it is not armed: XLA's all-gather as before).
    scales = None
    if envs.TPU_TP_PALLAS_SMALL_ALL_GATHER:  # experimental-env-read: shared lever (envs.py)
        scales = pallas_all_reduce.all_gather_small(get_tp_group().ranks, scale)
    if scales is None:
        scales = tensor_model_parallel_all_gather(scale, 0)
    return tensor_model_parallel_all_gather(q, 0), scales


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "intermediate_tensors": 0,
    }
)
class MiniMaxM3Model(nn.Module):
    sp_mode: str = "off"
    residual_ar_armed: bool = False
    ar_norm_armed: bool = False
    index_reuse: bool = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        # Keys this model's compile-artifact cache directory.
        self.prefix = prefix
        moe_permutation.model_applies_permutation()
        # Pipeline stage (`pp.StagePlan`): this rank's layers [start, end);
        # the others are PPMissingLayer placeholders, so layer indices and
        # weight names stay global.
        pp_group = get_pp_group()
        self.stage_plan = pp.stage_plan(vllm_config)
        self.pp_rank = int(pp_group.rank_in_group)
        self.is_first_stage = bool(pp_group.is_first_rank)
        self.is_last_stage = bool(pp_group.is_last_rank)
        self.start_layer, self.end_layer = self.stage_plan.bounds(self.pp_rank)
        if self.is_first_stage or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.layers = nn.ModuleList(
            MiniMaxM3DecoderLayer(vllm_config, idx, prefix=f"{prefix}.layers.{idx}")
            if self.start_layer <= idx < self.end_layer
            else PPMissingLayer()
            for idx in range(config.num_hidden_layers)
        )
        if self.is_last_stage:
            self.norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        if self.stage_plan.num_stages > 1:
            logger.info(
                "MiniMax-M3 pipeline stage %d/%d: layers [%d, %d) of split %s, "
                "DSpark carry %s (targets %s)",
                self.pp_rank,
                self.stage_plan.num_stages,
                self.start_layer,
                self.end_layer,
                list(self.stage_plan.partition),
                self.stage_plan.carry,
                list(self.stage_plan.targets),
            )
            first = self.layers[self.start_layer].self_attn
            if first.index_reuse_full is not None and not first.index_reuse_full:
                # A stage's index-reuse selection starts empty: its first
                # layer scores.
                first.index_reuse_full = True
        # carry fc_partial: this stage's fc column blocks, one per DSpark
        # target entry it produces ([n, hidden, hidden], x @ w), set by
        # `set_dspark_fc_parts` (`pp.load_fc_parts`) before the first trace.
        self.dspark_owned = (
            self.stage_plan.owned_targets(self.pp_rank)
            if self.stage_plan.carry == "fc_partial"
            else ()
        )
        self.register_buffer("dspark_fc_parts", None, persistent=False)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.sp_mode = _sp_mode() if self.tp_size > 1 else "off"
        if self.sp_mode != "off":
            _check_pingpong()
            if model_plan.value("sp_pingpong") > 1:
                _build_pingpong_ops()
                logger.info(
                    "MiniMax-M3 SP ping-pong: %d microbatches on %s SP steps "
                    "of >= %d tokens%s; a step whose halves are not whole "
                    "32-row tiles per rank, or whose attention metadata is "
                    "not per-layer AttentionMetadata, runs unsplit",
                    model_plan.value("sp_pingpong"),
                    self.sp_mode,
                    model_plan.value("sp_pingpong_min_tokens"),
                    "" if self.sp_mode == "full" else " (inert: needs SP_MODE=full)",
                )
            logger.info(
                "MiniMax-M3 sequence parallelism %s on steps of >= %d tokens "
                "(multiple of TP %d): fp8 gather %s, fp8 attn gather %s, fused "
                "norm %s, e4m3 qkv %s, a2a o_proj %s (e4m3 %s), fp4 FFN word "
                "gather %s",
                self.sp_mode,
                model_plan.value("sp_min_tokens"),
                self.tp_size,
                model_plan.value("sp_fp8_gather"),
                model_plan.value("sp_fp8_attn_gather"),
                model_plan.value("sp_fused_norm"),
                model_plan.value("sp_e4m3_qkv"),
                model_plan.value("sp_a2a_oproj"),
                model_plan.value("sp_a2a_e4m3"),
                model_plan.value("sp_fp4_gather"),
            )
            if model_plan.value("ffn_ag_pieces") > 1:
                logger.info(
                    "MiniMax-M3 SP FFN AG pieces: %d on steps of >= %d tokens "
                    "(attention + FFN gathers per piece, MoE per piece)",
                    model_plan.value("ffn_ag_pieces"),
                    model_plan.value("ffn_ag_pieces_min_tokens"),
                )
            elif model_plan.value("sp_ffn_pieces") > 1:
                logger.info(
                    "MiniMax-M3 SP row pieces: %d on steps of >= %d tokens "
                    "(FFN gather pieces %s, dense FFN per piece %s, attention "
                    "pieces %s)",
                    model_plan.value("sp_ffn_pieces"),
                    model_plan.value("sp_ffn_pieces_min_tokens"),
                    model_plan.value("sp_ffn_gather_pieces"),
                    model_plan.value("sp_dense_ffn_per_piece"),
                    model_plan.value("sp_attn_pieces"),
                )
        # Residual-stream entries of these layers (k = output of layer k-1,
        # residual added, before the next norm) are also returned; set by
        # the DSpark drafter before the first trace.
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        # Set by `shard_aux_hidden_states` (a drafter that takes row shards).
        self.aux_rows_sharded = False
        # Set by `shard_final_hidden_states` (a runner that picks its logit
        # rows from row shards).
        self.final_rows_sharded = False
        # MSA index reuse (`index_reuse`): the layers share one dict per step;
        # only when some layer's op runs it (else the calls are unchanged).
        self.index_reuse = any(
            layer.self_attn.index_reuse_full is not None
            for layer in self.layers
            if isinstance(layer, MiniMaxM3DecoderLayer)
        )
        # Set by residual_ar.arm: layers fuse their TP all-reduces.
        self.residual_ar_armed = False
        # Set by ar_norm.arm: layers add + normalize in their TP all-reduces.
        self.ar_norm_armed = False
        # Decode DP attention (additional_config kv_rank_partitions = TP,
        # `dp_plan.decode_dp_attention`): owner-major rows on every step (the
        # KV is request-owned, so no step can take the TP path).
        self.dp_attention = self.tp_size > 1 and any(
            layer.self_attn.dp for layer in self.layers
        )
        # Built here, eagerly (see `msa_dp.get_dp_plan_op`).
        self._dp_plan_op = (
            msa_dp_ops.get_dp_plan_op(
                self.tp_size,
                partitioned_block_pool.max_requests_per_partition(
                    vllm_config.scheduler_config.max_num_seqs, self.tp_size
                ),
            )
            if self.dp_attention
            else None
        )
        if self.dp_attention:
            dp_plan.check_envs(vllm_config.scheduler_config.max_num_batched_tokens)
            if self.sp_mode != "off":
                logger.warning(
                    "MiniMax-M3 decode DP attention: sequence parallelism "
                    "(sp_mode=%s) is off; every step runs "
                    "owner-major rows.",
                    self.sp_mode,
                )
                self.sp_mode = "off"
            logger.info(
                "MiniMax-M3 decode DP attention: request-owned KV over %d "
                "ranks, replicated qkv / o_proj, FFN over all-gathered rows.",
                self.tp_size,
            )

    def _forward_dp(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The decode DP attention step: step rows -> this rank's owner-major rows
        (`dp_plan`), the layers, then every rank's final rows gathered back
        into step order (the LM head and sampler see the plain step)."""
        attn0 = self.layers[0].self_attn
        metadata = get_forward_context().attn_metadata
        tokens = inputs_embeds.shape[0]
        cap = tokens // self.tp_size
        rank = attn0.dcp_rank
        if isinstance(metadata, dict) and attn0.kv_cache.kv_cache.numel():
            meta = metadata[attn0.kv_cache.prefix]
            ppr = attn0.kv_cache.kv_cache.shape[0]
            dp = self._dp_plan_op(positions, meta, ppr)
        else:
            # Memory profiling / unbound caches: contiguous row shards, the
            # attention's no-cache path (dp None).
            ar = torch.arange(tokens, dtype=torch.int32, device=positions.device)
            dp = {"row_src": ar, "row_dst": ar}
        src, dst = dp["row_src"], dp["row_dst"]
        mine = torch.index_select(
            src.view(self.tp_size, cap), 0, rank.to(torch.int64)
        ).view(cap)
        if "seq_lens" not in dp:
            dp = None

        def own(x: torch.Tensor) -> torch.Tensor:
            pad = torch.cat([x, x.new_zeros((1,) + x.shape[1:])])
            return pad[torch.clamp(mine, max=tokens).to(torch.int64)]

        def back(gathered: torch.Tensor) -> torch.Tensor:
            pad = torch.cat([gathered, gathered.new_zeros((1,) + gathered.shape[1:])])
            return pad[torch.clamp(dst, max=gathered.shape[0]).to(torch.int64)]

        def row_mask(mask: torch.Tensor) -> torch.Tensor:
            pad = torch.cat([mask[:tokens], mask.new_ones((1,))])
            return pad[torch.clamp(src, max=tokens).to(torch.int64)]

        # MSA index reuse on decode-sized steps only (as the TP path's
        # `index_reuse.is_decode_step`); other steps score in every layer.
        index_reuse = (
            {}
            if getattr(self, "index_reuse", False)
            and dp is not None
            and is_decode_step(tokens, meta.seq_lens.shape[0], attn0.decode_rows)
            else None
        )
        pos = own(positions)
        hidden, residual = own(inputs_embeds), None
        aux = []
        for idx, layer in enumerate(self.layers):
            hidden, residual = layer.forward_dp(
                pos, hidden, residual, index_reuse, dp, row_mask
            )
            if idx + 1 in self.aux_hidden_state_layers:
                aux.append(back(tensor_model_parallel_all_gather(hidden + residual, 0)))
        hidden, _ = self.norm(hidden, residual)
        return back(tensor_model_parallel_all_gather(hidden, 0)), aux

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def aux_hidden_state_rows(self, num_tokens: int) -> int:
        """Rows of each aux hidden state a warmup-compiled forward of
        ``num_tokens`` returns. With `aux_rows_sharded`, a full sequence-
        parallel step returns this rank's residual rows ([r T/TP, (r + 1) T/TP)
        on rank r) instead of all-gathering them, for a drafter that projects
        them row by row (`MiniMaxM3DSparkModel.store_context_kv`) and gathers
        its one projected state. (An eager forward never takes the SP path:
        it returns full rows, which such a drafter takes too.)"""
        if self.aux_rows_sharded:
            return self._sp_full_rows(num_tokens)
        return num_tokens

    def final_hidden_state_rows(self, num_tokens: int) -> int:
        """Rows of the final hidden states a warmup-compiled forward of
        ``num_tokens`` returns: with `final_rows_sharded`, a full sequence-
        parallel step returns this rank's normed rows (as
        `aux_hidden_state_rows`) instead of all-gathering every row for an LM
        head that reads a few of them."""
        if self.final_rows_sharded:
            return self._sp_full_rows(num_tokens)
        return num_tokens

    def _sp_full_rows(self, num_tokens: int) -> int:
        """This rank's rows of a compiled step of ``num_tokens`` under full
        sequence parallelism; ``num_tokens`` on every other path."""
        if self.sp_mode == "full" and _sp_tokens(num_tokens, self.tp_size):
            return num_tokens // self.tp_size
        return num_tokens
    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        """What a stage hands the next: hidden_states and residual, plus the
        DSpark context side tensors of `pp.StagePlan.intermediate_keys` (the
        same on every stage)."""
        hidden = self.config.hidden_size
        tensors = {
            key: torch.zeros((batch_size, hidden), dtype=dtype, device=device)
            for key in ("hidden_states", "residual")
        }
        for key in self.stage_plan.intermediate_keys():
            side_dtype = torch.float32 if key == pp.CONTEXT_PARTIAL_KEY else dtype
            tensors[key] = torch.zeros(
                (batch_size, hidden), dtype=side_dtype, device=device
            )
        return IntermediateTensors(tensors)

    def set_dspark_fc_parts(self, parts: torch.Tensor) -> None:
        """This stage's fc column blocks ``[len(dspark_owned), hidden,
        hidden]`` (carry fc_partial; `pp.load_fc_parts`)."""
        want = (
            len(self.dspark_owned),
            self.config.hidden_size,
            self.config.hidden_size,
        )
        if tuple(parts.shape) != want:
            raise ValueError(f"DSpark fc parts {tuple(parts.shape)}, expected {want}")
        self.dspark_fc_parts = parts

    def _forward_stage(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        """One pipeline stage: the plain residual-deferred layer loop over
        layers [start, end) (sequence parallelism and the fused TP paths need
        a TP group: a stage is TP 1), and the DSpark context carry."""
        plan = self.stage_plan
        side: dict[str, torch.Tensor] = {}
        if self.is_first_stage:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            hidden_states, residual = inputs_embeds, None
            rows, hidden = inputs_embeds.shape
            for key in plan.intermediate_keys():
                side_dtype = (
                    torch.float32
                    if key == pp.CONTEXT_PARTIAL_KEY
                    else inputs_embeds.dtype
                )
                side[key] = torch.zeros(
                    (rows, hidden), dtype=side_dtype, device=inputs_embeds.device
                )
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            side = {key: intermediate_tensors[key] for key in plan.intermediate_keys()}
        # Entries the DSpark context reads that this stage produces.
        entries: dict[int, torch.Tensor] = {}
        wanted = set(plan.owned_targets(self.pp_rank))
        if 0 in wanted:
            entries[0] = hidden_states
        index_reuse = {} if getattr(self, "index_reuse", False) else None
        kwargs = {} if index_reuse is None else {"index_reuse": index_reuse}
        for idx in range(self.start_layer, self.end_layer):
            hidden_states, residual = self.layers[idx](
                positions, hidden_states, residual, **kwargs
            )
            if idx + 1 in wanted:
                entries[idx + 1] = hidden_states + residual
        if plan.carry == "fc_partial" and entries:
            partial = side[pp.CONTEXT_PARTIAL_KEY]
            parts = self.dspark_fc_parts
            assert parts is not None, "DSpark fc parts not set (pp.load_fc_parts)"
            for i, entry in enumerate(self.dspark_owned):
                # bf16 product (f32 accumulation), summed in f32.
                partial = partial + torch.matmul(entries[entry], parts[i]).float()
            side[pp.CONTEXT_PARTIAL_KEY] = partial
        elif plan.carry == "aux":
            for entry, value in entries.items():
                key = f"{pp.AUX_KEY_PREFIX}{entry}"
                if key in side:
                    side[key] = value
        if not self.is_last_stage:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual, **side}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if plan.carry == "fc_partial":
            return hidden_states, [side[pp.CONTEXT_PARTIAL_KEY]]
        if plan.carry == "aux":
            aux = [side[f"{pp.AUX_KEY_PREFIX}{e}"] for e in plan.aux_slots]
            aux += [entries[e] for e in plan.targets if e not in plan.aux_slots]
            return hidden_states, aux
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if getattr(self, "stage_plan", None) is not None and (
            self.stage_plan.num_stages > 1
        ):
            return self._forward_stage(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        aux_hidden_states = []
        # Sequence parallelism (sp_mode) only on large steps,
        # MSA index reuse only on decode steps: a step takes at most one.
        sp_mode = getattr(self, "sp_mode", "off")
        sp_step = sp_mode != "off" and _sp_step(inputs_embeds.shape[0], self.tp_size)
        sp_full = sp_step and sp_mode == "full"
        # A full SP step returns this rank's rows of the aux states when
        # `aux_rows_sharded` (`aux_hidden_state_rows`), else gathers them.
        sharded_aux = sp_full and self.aux_rows_sharded
        if 0 in self.aux_hidden_state_layers:
            aux_hidden_states.append(
                sp_o_proj.local_rows(inputs_embeds) if sharded_aux else inputs_embeds
            )
        if (
            sp_full
            and _pingpong_step(inputs_embeds.shape[0], self.tp_size)
            and _pingpong_metadata_ok()
        ):
            hidden_states = self._forward_sp_pingpong(
                positions, inputs_embeds, aux_hidden_states, sharded_aux
            )
        elif sp_full:

            def aux_of(shard: torch.Tensor) -> torch.Tensor:
                if sharded_aux:
                    return shard
                return tensor_model_parallel_all_gather(shard, 0)

            shard, update = None, None
            for idx, layer in enumerate(self.layers):
                # Layer idx materializes its input residual (entry idx).
                layer_input, shard, update = layer.forward_sp(
                    positions, inputs_embeds, shard, update
                )
                if idx > 0 and idx in self.aux_hidden_state_layers:
                    aux_hidden_states.append(aux_of(layer_input))
            shard = shard + update
            if len(self.layers) in self.aux_hidden_state_layers:
                aux_hidden_states.append(aux_of(shard))
            hidden_states = self.norm(shard)
            if not self.final_rows_sharded:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        elif getattr(self, "dp_attention", False):
            hidden_states, aux = self._forward_dp(positions, inputs_embeds)
            aux_hidden_states.extend(aux)
        elif getattr(self, "residual_ar_armed", False) and not sp_step:
            # fused_residual_ar (residual_ar.arm).
            index_reuse = {} if getattr(self, "index_reuse", False) else None
            partial, residual = inputs_embeds, None
            for idx, layer in enumerate(self.layers):
                partial, residual, entry = layer.forward_residual_ar(
                    positions, partial, residual, index_reuse
                )
                if idx > 0 and idx in self.aux_hidden_state_layers:
                    aux_hidden_states.append(entry)
            hidden_states = tensor_model_parallel_all_reduce(partial)
            if len(self.layers) in self.aux_hidden_state_layers:
                aux_hidden_states.append(hidden_states + residual)
            hidden_states, _ = self.norm(hidden_states, residual)
        elif self.ar_norm_armed and not sp_step:
            # ar_norm_min_rows / _MAX_ROWS (ar_norm.arm).
            index_reuse = {} if self.index_reuse else None
            partial, residual = inputs_embeds, None
            for idx, layer in enumerate(self.layers):
                partial, residual, entry = layer.forward_ar_norm(
                    positions, partial, residual, index_reuse
                )
                if idx > 0 and idx in self.aux_hidden_state_layers:
                    aux_hidden_states.append(entry)
            _, op_norm = self._ar_norm_ops
            hidden_states, residual = op_norm(
                partial, residual, norm_hoist.gemma_weight(self.norm), self._mesh_rank
            )
            if len(self.layers) in self.aux_hidden_state_layers:
                aux_hidden_states.append(residual)
        else:
            hidden_states, residual = inputs_embeds, None
            if sp_step:
                kwargs = {"attn_rs": True}
            elif getattr(self, "index_reuse", False):
                kwargs = {"index_reuse": {}}
            else:
                kwargs = {}
            for idx, layer in enumerate(self.layers):
                hidden_states, residual = layer(
                    positions, hidden_states, residual, **kwargs
                )
                if idx + 1 in self.aux_hidden_state_layers:
                    aux_hidden_states.append(hidden_states + residual)
            hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _forward_sp_pingpong(
        self,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
        aux_hidden_states: list[torch.Tensor],
        sharded_aux: bool,
    ) -> torch.Tensor:
        """The full-SP layer loop of a ping-pong step
        (sp_pingpong, `_pingpong_step`): each layer runs
        `MiniMaxM3DecoderLayer.forward_sp_pingpong` on the two microbatches'
        residual shards; the final add, norm and aux states are row-local
        per microbatch and leave in the unsplit path's layout
        (`_pingpong_join`). Appends the aux states; returns the final hidden
        states."""
        num_tokens, tp = inputs_embeds.shape[0], self.tp_size
        half = num_tokens // _PINGPONG_MICROBATCHES
        writes = _CacheWrites()
        microbatches = [
            _PingPongBatch(
                inputs_embeds[i * half : (i + 1) * half],
                _PingPongMetadata(i, half, writes),
                functools.partial(_rows_range, i * half, half),
            )
            for i in range(_PINGPONG_MICROBATCHES)
        ]
        states: list = [(None, None)] * _PINGPONG_MICROBATCHES
        for idx, layer in enumerate(self.layers):
            out = layer.forward_sp_pingpong(positions, microbatches, states)
            states = [(shard, update) for _, shard, update in out]
            if idx > 0 and idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(
                    _pingpong_join(
                        [entry for entry, _, _ in out], sharded_aux, num_tokens, tp
                    )
                )
        finals = [shard + update for shard, update in states]
        if len(self.layers) in self.aux_hidden_state_layers:
            aux_hidden_states.append(
                _pingpong_join(finals, sharded_aux, num_tokens, tp)
            )
        # All the step's rows even with `final_rows_sharded`: the join has
        # gathered them anyway, and the runner's row-sharded logits
        # selection (row_sharded_hidden.select_rows) did not lower on the
        # ping-pong step's output (a data-dependent row block on TPU).
        return _pingpong_join(
            [self.norm(final) for final in finals], False, num_tokens, tp
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # (param, checkpoint shard, shard id). Leading dots keep `.q_proj`
        # from matching `index_q_proj`.
        stacked_params_mapping: list[tuple[str, str, int | str]] = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".qkv_proj", ".index_q_proj", "index_q"),
            (".qkv_proj", ".index_k_proj", "index_k"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_local_experts,
        )
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            name = name.replace(".weight_scale_inv", ".weight_scale")
            if is_pp_missing_parameter(name, self):
                # Another pipeline stage's layer (or embedding / norm).
                continue
            if ".experts." in name:
                for ct_suffix, modelopt_suffix in CT_TO_MODELOPT_EXPERT_SUFFIX.items():
                    name = name.replace(ct_suffix, modelopt_suffix)
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    param.weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=moe_permutation.slot(
                            name, expert_id, self.config.num_local_experts
                        ),
                    )
                    break
                else:
                    raise ValueError(f"Unexpected expert weight {name}")
            else:
                for param_name, weight_name, shard_id in stacked_params_mapping:
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    param.weight_loader(param, loaded_weight, shard_id)
                    break
                else:
                    if name.endswith(_ROUTER_ROW_SUFFIXES):
                        loaded_weight = moe_permutation.rows_to_slots(
                            name, loaded_weight
                        )
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        self._configure_max_free()
        return loaded_params

    def _configure_max_free(self) -> None:
        """msa_max_free=1: bounds every layer's MSA scores from
        the loaded q / k norms and turns the max-free softmax on under the
        kernels' limit (`msa_attention_lse.configure_max_free`). Off: no-op."""
        if not model_plan.value("msa_max_free"):
            return
        attns = [
            layer.self_attn
            for layer in self.layers
            if isinstance(getattr(layer, "self_attn", None), MiniMaxM3SparseAttention)
        ]
        if not attns:
            return
        msa_attention_lse.configure_max_free(  # logs the bounds
            max(a.score_bound() for a in attns),
            bf16_query_bound=max(a.score_bound(fp8_queries=False) for a in attns),
        )


class MiniMaxM3SparseForCausalLM(nn.Module):
    """Text-only MiniMax M3; also serves the vision-language architecture."""

    # Few-row logits calls (spec-decode verify, the DSpark draft that shares
    # this head) stream the vocab shard (layers/adapter/lm_head_stream.py).
    stream_lm_head = True
    # Pipeline parallelism (`pp.py`, pp_layer_partition): vLLM's SupportsPP.
    supports_pp = True

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj", "index_q_proj", "index_k_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.": "",
            "vision_tower.": None,
            "multi_modal_projector.": None,
            "patch_merge_mlp.": None,
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        logger.info(
            "MiniMax M3 model plan (profile %s): %s",
            model_plan.profile_name(vllm_config),
            model_plan.resolve_plan(vllm_config),
        )
        # Before any layer reads a knob (`model_plan.value`).
        model_plan.activate(vllm_config)
        # Shared hook: Raiden staging gives the 1-byte KV pages wider than 512
        # lanes a DMA form (else the whole layout falls back to XLA programs).
        if model_plan.value("raiden_wide_page_dma"):
            from vllm_torchtpu.offload.raiden_staging import enable_wide_page_dma

            enable_wide_page_dma()
        # Shared hook: bf16 TP all-reduces up to this many rows on the RH
        # kernel (the verify buckets above 384 rows otherwise take psum).
        if model_plan.value("tp_ar_rh_bf16_rows") > 0:
            pallas_all_reduce.extend_rh_bf16_rows(model_plan.value("tp_ar_rh_bf16_rows"))
        # Shared hook: an fp8 wire on the target's bf16 RH all-reduce.
        if model_plan.value("tp_ar_rh_wire") != "bf16":
            pallas_all_reduce.set_rh_wire(model_plan.value("tp_ar_rh_wire"))
        # Shared hook: the small all-reduce path ("off" = the default path).
        pallas_all_reduce.set_small_ar_path(model_plan.value("tp_ar_small_path"))
        # Shared hook: the one-shot all-reduce's row range ("" = the env var).
        pallas_all_reduce.set_oneshot_rows(model_plan.value("tp_ar_oneshot_rows"))
        # Shared hook: flat / RH all-reduce calls state their duration.
        pallas_all_reduce.set_cost_estimate(model_plan.value("tp_ar_cost_estimate"))
        # Shared hooks of the decode kernel set: measured Pallas cost hints,
        # per-bucket XLA options, the stream fold's compact levels, row-weighted
        # replica moves and the top-p search ("" / 0 / off = their env vars).
        from vllm_torchtpu.compilation import tpu_compiler
        from vllm_torchtpu.kernels import cost_hint
        from vllm_torchtpu.layers.adapter import moe_redundant
        from vllm_torchtpu.layers.adapter.sample import top_k_top_p
        from vllm_torchtpu.layers.core import fused_moe_gmm

        cost_hint.set_spec(
            model_plan.value("pallas_cost_hint"),
            model_plan.value("pallas_cost_hint_rows"),
        )
        tpu_compiler.set_bucket_options(
            model_plan.value("xla_dedup_min_bundles"),
            model_plan.value("xla_bucket_options"),
        )
        fused_moe_gmm.set_fold_compact(model_plan.value("moe_fold_compact"))
        moe_redundant.set_assign_cost(model_plan.value("moe_replica_assign_cost"))
        top_k_top_p.set_topp_search(
            model_plan.value("sampler_topp_row_chunk"),
            model_plan.value("sampler_topp_search_probes"),
        )
        # Shared hooks: the fused Pallas pack and unpack of Raiden Stage-3
        # staging rows.
        from vllm_torchtpu.offload import raiden_staging

        raiden_staging.set_staging_fused_unpack(
            model_plan.value("staging_fused_unpack")
        )
        raiden_staging.set_staging_fused_pack(model_plan.value("staging_fused_pack"))
        # Shared hook: the SP row reduce-scatter the Pallas all-reduce arms.
        pallas_all_reduce.configure_row_reduce_scatter(
            pallas_all_reduce.RowReduceScatter(
                qrs=model_plan.value("sp_qrs"),
                qrs_min_tokens=model_plan.value("sp_qrs_min_tokens"),
                qrs_parts=model_plan.value("sp_qrs_parts"),
                qrs_payload=model_plan.value("sp_qrs_payload"),
                hier_rs=model_plan.value("sp_hier_rs"),
                hier_rs_min_tokens=model_plan.value("sp_hier_rs_min_tokens"),
                combine_rs=model_plan.value("combine_rs"),
            )
        )
        config = vllm_config.model_config.hf_text_config
        self.model = MiniMaxM3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self._vllm_config = vllm_config
        if not self.model.is_last_stage:
            self.lm_head = PPMissingLayer()
            self.make_empty_intermediate_tensors = (
                self.model.make_empty_intermediate_tensors
            )
            return
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        from vllm_torchtpu import envs as tpu_envs  # experimental-env-read: shared lever (envs.py)

        if tpu_envs.TPU_FP8_LM_HEAD:  # experimental-env-read: shared lever (envs.py)
            from vllm_torchtpu.layers.adapter.quantization.fp8_lm_head import (
                Fp8LMHeadMethod,
            )

            # A head_dtype override reads lm_head.weight unscaled.
            if getattr(self.logits_processor, "head_dtype", None) not in (
                None,
                torch.bfloat16,
            ):
                raise NotImplementedError(
                    "TPU_FP8_LM_HEAD does not support a head_dtype override."
                )
            self.lm_head.quant_method = Fp8LMHeadMethod()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        num_layers = len(self.model.layers)
        invalid = [idx for idx in layers if not 0 <= idx <= num_layers]
        if invalid:
            raise ValueError(f"Invalid MiniMax M3 aux hidden-state layers: {invalid}")
        self.model.aux_hidden_state_layers = tuple(layers)

    def shard_aux_hidden_states(self) -> None:
        """Return the aux states of full SP steps row-sharded over TP."""
        self.model.aux_rows_sharded = True

    def aux_hidden_state_rows(self, num_tokens: int) -> int:
        return self.model.aux_hidden_state_rows(num_tokens)

    def shard_final_hidden_states(self) -> None:
        """Return the final hidden states of full SP steps row-sharded over
        TP."""
        self.model.final_rows_sharded = True

    def final_hidden_state_rows(self, num_tokens: int) -> int:
        return self.model.final_hidden_state_rows(num_tokens)
    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        # vLLM's SupportsPP check (config.verify_with_parallel_config) looks
        # for this on the registered class, not on the inner model.
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if intermediate_tensors is None:
            return self.model(input_ids, positions, inputs_embeds)
        return self.model(
            input_ids,
            positions,
            inputs_embeds,
            intermediate_tensors=intermediate_tensors,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def process_weights_after_loading(self) -> None:
        """Model-level post-load hook (vLLM calls it after the per-layer
        quant finalize): norm_weight_hoist,
        router_weight_bf16."""
        if model_plan.value("norm_weight_hoist"):
            norm_hoist.hoist(self.model)
        # Kernel A (`mega_moe`) reads the f32 router weight.
        if (
            model_plan.value("router_weight_bf16")
            and not model_plan.value("mega_moe_max_tokens")
        ):
            for module in self.model.modules():
                if isinstance(module, MiniMaxM3MoE):
                    module.store_router_weight_bf16()

    def arm_after_load(self) -> None:
        """Runner hook, called after load_model once the Pallas TP all-reduce
        is armed: arm the kernels that run over its mesh (mega-MoE Kernel A,
        then the fused residual all-reduce). Collective over the TP group.
        A pipeline stage carrying the DSpark context as a partial sum loads
        its fc column blocks here (`pp.load_fc_parts`)."""
        if self.model.dspark_owned:
            self.model.set_dspark_fc_parts(
                pp.load_fc_parts(
                    self._vllm_config,
                    self.model.dspark_owned,
                    next(self.model.layers[self.model.start_layer].parameters()).device,
                )
            )
        if model_plan.value("sampler_mask_row_chunk") > 0:
            # The sampler's top-k / top-p masks in row pieces (same values).
            from vllm_torchtpu.layers.adapter.sample import top_k_top_p

            top_k_top_p.arm_mask_row_chunk(model_plan.value("sampler_mask_row_chunk"))
        pallas_ar = envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0  # experimental-env-read: shared lever (envs.py)
        if pallas_ar and model_plan.value("combine_rs") and model_plan.value("sp_qrs"):
            # The op runs over the Pallas all-reduce's qrs mesh.
            from vllm_torchtpu.models.minimax_m3.experimental import moe

            moe.arm_combine_rs(self)
        if (
            pallas_ar
            and model_plan.value("sp_oproj_exchange_min_tokens") > 0
            and model_plan.value("sp_a2a_oproj") == "replicate"
        ):
            sp_o_proj.arm_exchange()
        if pallas_ar and model_plan.value("sp_ag_qkv_min_tokens") > 0:
            sp_ag_qkv.arm(self)
        if model_plan.value("mega_moe_max_tokens") > 0:
            mega_moe.arm(self)
        if model_plan.value("fused_residual_ar") > 0:
            residual_ar.arm(self, model_plan.value("fused_residual_ar"))
        if pallas_ar and model_plan.value("ar_norm_max_rows") > 0:
            # After residual_ar: it runs the armed op's RH kernel and refuses
            # a layer residual_ar armed.
            from vllm_torchtpu.models.minimax_m3.experimental import ar_norm

            ar_norm.arm(
                self,
                model_plan.value("ar_norm_min_rows"),
                model_plan.value("ar_norm_max_rows"),
            )

    def verify_logit_rows(self) -> bool:
        """Runner opt-in (model_plan `spec_verify_logit_rows`): the row-split
        full verify takes its target logits as this rank's row block, one
        all-to-all of the LM head shards, instead of all-gathering every
        verify row's full vocabulary."""
        return bool(model_plan.value("spec_verify_logit_rows"))

    def verify_bonus_rows(self) -> bool:
        """Runner opt-in (model_plan `spec_verify_bonus_rows`, on top of
        `spec_verify_logit_rows`): the bonus rows also arrive as this rank's
        row block and are sampled in the rejection-sampler program."""
        return bool(model_plan.value("spec_verify_bonus_rows"))

    def verify_row_scoped_logits(self) -> bool:
        """Runner opt-in (model_plan `spec_verify_row_scoped_logits`): the
        keyed row-split verify takes its verify and bonus logits as this
        rank's row blocks, one all-to-all of the LM head shards, instead of
        all-gathering every verify row's full vocabulary."""
        return bool(model_plan.value("spec_verify_row_scoped_logits"))

    def compute_logits_shard(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocab shard of ``compute_logits`` (pad columns
        included), without the all-gather."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
