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

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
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
    WeightsMapper,
    maybe_prefix,
)

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter import moe_permutation, token_padding
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import (
    mega_moe,
    mkb_backbone,
    mkb_c32_ep,
    norm_hoist,
    quant,
    residual_ar,
    sp_ag_qkv,
    sp_o_proj,
)
from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3SparseAttention
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, sp_norm
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MLP, MiniMaxM3MoE, Routing
from vllm_torchtpu.models.minimax_m3.ops import decode_add_norm
from vllm_torchtpu.models.minimax_m3.ops.sp_norm import get_add_norm_quant_op
from vllm_torchtpu.models.minimax_m3.quant import CT_TO_MODELOPT_EXPERT_SUFFIX

logger = init_logger(__name__)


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
        if self.tp_size > 1 and envs.TPU_MINIMAX_M3_SP_FUSED_NORM:
            ring = envs.TPU_MINIMAX_M3_SP_NORM_RING
            self._add_norm_quant = get_add_norm_quant_op(
                config.rms_norm_eps, ring=ring
            )
            if self.is_moe_layer and envs.TPU_MINIMAX_M3_SP_FFN_WORDS:
                self._add_norm_quant_words = get_add_norm_quant_op(
                    config.rms_norm_eps, words=True, ring=ring
                )
            if self.is_moe_layer and envs.TPU_MINIMAX_M3_SP_EP_MOE:
                self._add_norm_quant_ep = get_add_norm_quant_op(
                    config.rms_norm_eps, ep_rows=True, ring=ring
                )
        self._decode_add_norm = None
        if envs.TPU_MINIMAX_M3_DECODE_ADD_NORM:
            decode_add_norm.validate_spec()
            self._decode_add_norm = decode_add_norm.get_decode_add_norm_op(
                config.rms_norm_eps
            )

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
        qkv_in: bool = False,
        mkb_step: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Residual-deferred layer. `index_reuse` (MSA index reuse on) is the
        step's shared selection dict (`MiniMaxM3SparseAttention.forward`);
        ``attn_rs`` (large steps, TPU_MINIMAX_M3_SP_MODE=attn) reduce-scatters
        the attention output instead of all-reducing it. ``qkv_in``: the
        previous layer's Kernel A already ran this layer's input norm and qkv
        projection (TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn); hidden_states is this
        layer's qkv and residual the residual stream."""
        if qkv_in and mkb_step is not None and mkb_c32_ep.applies(self, mkb_step):
            # The previous layer's C32_EP op ran this layer's input norm + qkv projection (C32_EP_FORM ":q").
            with mega_moe._o_proj_partial(self):
                partial = self.self_attn(positions, None, qkv=hidden_states, mkb_step=mkb_step)
            return mkb_c32_ep.forward(self, mkb_step, partial, residual)
        if qkv_in:
            return mega_moe.forward(
                self, positions, None, residual, index_reuse, qkv=hidden_states,
                mkb_step=mkb_step,
            )
        num_tokens = hidden_states.shape[0]
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif envs.TPU_MINIMAX_M3_FP8_CAST_NORM and quant.fp8_norm_applies(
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
            and quant.widen_norm_applies(self.self_attn.qkv_proj, num_tokens)
        ):
            # TPU_MINIMAX_M3_FP8_WIDEN_LINEARS: qkv_proj's kernel normalizes.
            hidden_states, residual = quant.add_norm_deferred(
                hidden_states, residual, self.input_layernorm
            )
        else:
            hidden_states, residual = self._add_norm(
                "input_layernorm", hidden_states, residual
            )
        if attn_rs:
            with self._layer_owned_reductions():
                return self._attn_rs(positions, hidden_states, residual)
        if mega_moe.applies(self, num_tokens):
            # TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS: o_proj all-reduce through the
            # MoE output in one kernel.
            return mega_moe.forward(
                self, positions, hidden_states, residual, index_reuse, mkb_step=mkb_step
            )
        if mkb_step is not None:
            # TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn: the attention chain as one MKB call.
            if mkb_c32_ep.onecall_applies(self, mkb_step):
                # TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_ONECALL bucket: attention + o_proj + EP MoE block in one call.
                return mkb_c32_ep.forward_onecall(self, mkb_step, self.self_attn._qkv(hidden_states), residual)
            if mkb_step.get("c32ep") and mkb_c32_ep.applies(self, mkb_step):
                # TPU_MINIMAX_M3_MK_BACKBONE_C32_EP bucket: the o_proj partial into the MKB EP op (AR1 .. AR2),
                # which returns the served layer's (MoE output, residual).
                with mega_moe._o_proj_partial(self):
                    partial = self.self_attn(positions, hidden_states, mkb_step=mkb_step)
                return mkb_c32_ep.forward(self, mkb_step, partial, residual)
            hidden_states = self.self_attn(positions, hidden_states, mkb_step=mkb_step)
        elif index_reuse is None:
            hidden_states = self.self_attn(positions, hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states, index_reuse)
        hidden_states, residual = self._add_norm(
            "post_attention_layernorm", hidden_states, residual
        )
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        return ffn(hidden_states), residual

    def _add_norm(
        self, name: str, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``getattr(self, name)(x, residual)``, as one Pallas pass where
        TPU_MINIMAX_M3_DECODE_ADD_NORM picks this norm at this step's size.
        Like `_sp_step`, only inside a warmup trace, where shape_variants gives
        each side of the token-count branch its own trace."""
        norm = getattr(self, name)
        if (
            self._decode_add_norm is not None
            and x.dtype == torch.bfloat16
            and torch.compiler.is_compiling()
            and shape_variants.aot_cache_tag()
            and decode_add_norm.applies(name, x.shape[0], x.shape[-1])
        ):
            return self._decode_add_norm(x, residual, norm_hoist.gemma_weight(norm))
        return norm(x, residual)

    def forward_residual_ar(
        self,
        positions: torch.Tensor,
        partial: torch.Tensor,
        residual: torch.Tensor | None,
        index_reuse: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layer once `residual_ar.arm` armed it
        (TPU_MINIMAX_M3_FUSED_RESIDUAL_AR): ``partial`` is the previous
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
            self.post_attention_layernorm(shard), envs.TPU_MINIMAX_M3_SP_FP8_GATHER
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
        shard_rows: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | sp_ag_qkv.ShardRows,
    ]:
        """(shard + update, all-gathered norm(shard + update)): one fused pass
        over the shard when it feeds an e4m3 gather and an update is pending.
        ``e4m3_out`` returns the gathered e4m3 rows and their scales;
        ``shard_rows`` (with ``fp8``) leaves the rows un-gathered
        (`sp_ag_qkv.ShardRows`), for a consumer that gathers them itself."""
        if not fp8:
            if update is not None:
                shard = shard + update
            return shard, tensor_model_parallel_all_gather(norm(shard), 0)
        shard, q, scale = self._norm_quant(norm, shard, update)
        if shard_rows:
            if not sp_ag_qkv.local_scales(q.shape[0]):
                scale = _gather_row_scales(scale)
            return shard, sp_ag_qkv.ShardRows(q, scale)
        q, scale = _gather_rows_e4m3(q, scale)
        if e4m3_out:
            return shard, (q, scale)
        return shard, (q.float() * scale).to(shard.dtype)

    def _attn_norm_gather(
        self, shard: torch.Tensor, update: torch.Tensor | None
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | sp_ag_qkv.ShardRows,
    ]:
        """`_norm_gather` of the attention input; its e4m3 rows stay
        un-gathered where qkv_proj gathers them itself (`sp_ag_qkv`)."""
        return self._norm_gather(
            self.input_layernorm,
            shard,
            update,
            envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER,
            envs.TPU_MINIMAX_M3_SP_E4M3_QKV,
            shard_rows=sp_ag_qkv.applies(self.self_attn, shard.shape[0] * self.tp_size),
        )

    def _norm_quant(
        self, norm: GemmaRMSNorm, shard: torch.Tensor, update: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(shard + update, e4m3 rows of norm(shard + update), their per-row
        f32 scales): one fused pass over the shard when an update is pending."""
        fused = envs.TPU_MINIMAX_M3_SP_FUSED_NORM and _fits_sp_norm(shard)
        if update is not None and fused:
            return self._add_norm_quant(shard, update, norm_hoist.gemma_weight(norm))
        if update is not None:
            shard = shard + update
        q, scale = _quantize_rows(norm(shard))
        return shard, q, scale

    def _ffn_words(self, shard: torch.Tensor, update: torch.Tensor | None) -> bool:
        """Whether this SP MoE step gathers the FFN input's e4m3 rows as int32
        words (`MiniMaxM3MoE.gathers_words`): the fused norm writes them, so
        it needs that kernel and an update pending."""
        return bool(
            update is not None
            and envs.TPU_MINIMAX_M3_SP_FUSED_NORM
            and _fits_sp_norm(shard)
            and self.block_sparse_moe.gathers_words(shard.shape[0] * self.tp_size)
        )

    def _norm_gather_route(
        self, shard: torch.Tensor, update: torch.Tensor | None, words: bool = False
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        Callable[[], Routing],
    ]:
        """`_norm_gather` of the FFN input as e4m3 rows, plus the MoE's routing
        of the gathered rows (TPU_MINIMAX_M3_SP_LOCAL_ROUTE): this rank routes
        its own rows before they leave and the routing is all-gathered beside
        them, so the router runs while the rows' gather is in flight. The
        routing comes as the call that finishes it (`MiniMaxM3MoE.route_rows`):
        only the order the trace reads parameters in depends on when it runs.
        ``words`` (`MiniMaxM3MoE.gathers_words`; the fused norm with an update
        pending): the rows are gathered as the norm kernel's int32 words
        [T / 4, H], the same bytes; the routing still reads this rank's e4m3
        rows."""
        moe = self.block_sparse_moe
        if words:
            weight = norm_hoist.gemma_weight(self.post_attention_layernorm)
            shard, q, scale, q_words = self._add_norm_quant_words(shard, update, weight)
            gathered = _gather_rows_e4m3(q_words, scale)
        else:
            shard, q, scale = self._norm_quant(
                self.post_attention_layernorm, shard, update
            )
            gathered = _gather_rows_e4m3(q, scale)
        tokens = shard.shape[0] * self.tp_size
        decide = moe.route_rows((q, scale))

        def routing() -> Routing:
            with token_padding.padding_of_rows(
                lambda mask: sp_o_proj.local_rows(mask[:tokens])
            ):
                weights, ids, padding_done = decide()
            weights = pallas_all_reduce.tp_all_gather(weights, 0)
            ids = pallas_all_reduce.tp_all_gather(ids, 0)
            return weights, ids, padding_done

        return shard, gathered, routing

    def _forward_sp(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        shard: torch.Tensor | None,
        update: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        layer_input = None
        o_proj = self.self_attn.o_proj
        if shard is None:
            normed = self.input_layernorm(hidden_states)
            if sp_o_proj.applies(o_proj):
                attn = self.self_attn(positions, normed, project=False)
                rows = sp_o_proj.local_rows(hidden_states)
                shard = sp_o_proj.sp_o_proj(o_proj, attn) + rows
            else:
                attn = self.self_attn(positions, normed)
                shard = _reduce_scatter_rows(attn + hidden_states / self.tp_size)
        else:
            attn_pieces = envs.TPU_MINIMAX_M3_SP_ATTN_PIECES or _ag_pieces_on()
            if attn_pieces:
                shard, normed = self._norm_gather_pieces(
                    self.input_layernorm,
                    shard,
                    update,
                    envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER,
                    envs.TPU_MINIMAX_M3_SP_E4M3_QKV,
                )
            else:
                shard, normed = self._attn_norm_gather(shard, update)
            layer_input = shard
            if sp_o_proj.applies(o_proj):
                attn = self.self_attn(positions, normed, project=False)
                pieces = _ffn_pieces(shard.shape[0], self.tp_size) if attn_pieces else 1
                update = sp_o_proj.sp_o_proj(o_proj, attn, pieces)
            else:
                attn = self.self_attn(positions, normed)
                update = _reduce_scatter_rows(attn)
        shard, update = self._ffn_sp(shard, update)
        return layer_input, shard, update

    def _ffn_sp(
        self, shard: torch.Tensor, update: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(shard + update, reduce-scattered FFN(all-gathered norm of it)).
        With row pieces (`_ffn_pieces`, TPU_MINIMAX_M3_SP_FFN_PIECES) each
        piece of the shard is normed and all-gathered on its own and the FFN
        gets the gathered pieces as a list (its row-local entry work can
        start on a piece while the next lands); it runs once over the rows in
        piece-major order and its output is reduce-scattered per piece."""
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        tp = self.tp_size
        if self.is_moe_layer and ffn.sp_ep_applies(shard.shape[0] * tp, shard.shape[0]):
            # Each rank's own e4m3 rows in, its own rows' output back: the
            # fused EP kernel moves the rows (`MiniMaxM3MoE.sp_ep`).
            shard, q, scale, ep_rows = self._norm_rows(shard, update)
            return ffn.sp_ep(q, scale, shard, ep_rows)
        n = (
            _ffn_pieces(shard.shape[0], tp)
            if envs.TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES or _ag_pieces_on()
            else 1
        )
        if (
            n == 1
            and self.is_moe_layer
            and envs.TPU_MINIMAX_M3_SP_FP8_GATHER
            and envs.TPU_MINIMAX_M3_SP_E4M3_QKV
            and ffn.local_route_applies(shard.shape[0] * tp)
        ):
            shard, gathered, routing = self._norm_gather_route(
                shard, update, self._ffn_words(shard, update)
            )
            rows, scales = gathered
            armed = ffn.combine_rs_armed(
                scales.shape[0], rows.shape[1], get_tp_group().ranks
            )
            if armed is not None:  # combine and reduce-scatter as one kernel
                return shard, ffn(gathered, routing=routing, reduce_scatter=armed)
            return shard, _reduce_scatter_rows(ffn(gathered, routing=routing))
        gather = self._norm_gather_pieces if n > 1 else self._norm_gather
        shard, gathered = gather(
            self.post_attention_layernorm,
            shard,
            update,
            envs.TPU_MINIMAX_M3_SP_FP8_GATHER,
            envs.TPU_MINIMAX_M3_SP_E4M3_QKV,
        )
        if n == 1:
            if self.is_moe_layer:
                rows = gathered[0] if isinstance(gathered, tuple) else gathered
                armed = ffn.combine_rs_armed(*rows.shape, get_tp_group().ranks)
                if armed is not None:  # combine and reduce-scatter as one kernel
                    return shard, ffn(gathered, reduce_scatter=armed)
            return shard, _reduce_scatter_rows(ffn(gathered))
        # The MoE's padding mask is indexed by row: give it piece-major rows.
        tokens = shard.shape[0] * tp
        rows = functools.partial(_piece_major_rows, tokens, tp, n)
        # TPU_MINIMAX_M3_FFN_AG_PIECES: the MoE too, so its experts on a piece
        # hide the next piece's all-gather.
        if _ag_pieces_on() or (
            envs.TPU_MINIMAX_M3_SP_DENSE_FFN_PER_PIECE and not self.is_moe_layer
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

    def _norm_rows(
        self, shard: torch.Tensor, update: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(shard + update, the post-attention norm's e4m3 rows of it, their
        f32 scales, the rows again in `sp_norm.ep_rows_shape` for the fused
        EP kernel's all-gather), un-gathered: one fused pass writes all four
        where `_norm_quant` would fuse."""
        norm = self.post_attention_layernorm
        if (
            update is not None
            and envs.TPU_MINIMAX_M3_SP_FUSED_NORM
            and _fits_sp_norm(shard)
        ):
            return self._add_norm_quant_ep(shard, update, norm_hoist.gemma_weight(norm))
        shard, q, scale = self._norm_quant(norm, shard, update)
        return shard, q, scale, q.view(sp_norm.ep_rows_shape(*q.shape))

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
    return envs.TPU_MINIMAX_M3_SP_MODE if envs.TPU_MINIMAX_M3_SP_MIN_TOKENS else "off"


def _sp_step(num_tokens: int, tp_size: int) -> bool:
    """Whether a step of ``num_tokens`` runs the sequence-parallel path.

    Only inside a warmup trace, which gives each side of this branch its own
    trace (compilation/shape_variants.py); eager forwards and any other trace
    keep the plain path.
    """
    return bool(
        torch.compiler.is_compiling()
        and shape_variants.aot_cache_tag()
        and num_tokens >= envs.TPU_MINIMAX_M3_SP_MIN_TOKENS
        and num_tokens % tp_size == 0
    )


def _ffn_pieces(shard_rows: int, tp_size: int) -> int:
    """Row pieces of an SP layer's gathers (TPU_MINIMAX_M3_SP_FFN_PIECES on
    steps of at least TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS tokens); 1
    unless every piece keeps whole 32-row e4m3 tiles (a piece that does not
    fill whole sp_norm blocks takes the unfused norm, as such a shard does)."""
    if _ag_pieces_on():
        pieces = envs.TPU_MINIMAX_M3_FFN_AG_PIECES
        min_tokens = envs.TPU_MINIMAX_M3_FFN_AG_PIECES_MIN_TOKENS
    else:
        pieces = envs.TPU_MINIMAX_M3_SP_FFN_PIECES
        min_tokens = envs.TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS
    if (
        pieces <= 1
        or shard_rows * tp_size < min_tokens
        or shard_rows % (pieces * _PIECE_ROW_TILE)
    ):
        return 1
    return pieces


def _ag_pieces_on() -> bool:
    """TPU_MINIMAX_M3_FFN_AG_PIECES: per-piece gathers at both SP sites and
    every FFN, MoE included, run per gathered piece."""
    return envs.TPU_MINIMAX_M3_FFN_AG_PIECES > 1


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


def _reduce_scatter_rows(x: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter token rows over TP (rank r gets rows [r T/TP, (r + 1)
    T/TP) of the sum). TPU_MINIMAX_M3_SP_QRS (int8-payload
    qar_reduce_scatter) or TPU_MINIMAX_M3_SP_HIER_RS (hierrs_tc) sends them
    through the armed row reduce-scatter op when it is armed for the TP group,
    as does TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES (pair_reduce_scatter)."""
    if (
        envs.TPU_MINIMAX_M3_SP_QRS
        or envs.TPU_MINIMAX_M3_SP_HIER_RS
        or envs.TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES > 0
    ):
        out = pallas_all_reduce.reduce_scatter(get_tp_group().ranks, x)
        if out is not None:
            return out
    if not envs.TPU_MINIMAX_M3_SP_NORM_V2:
        return tensor_model_parallel_reduce_scatter(x, 0)
    # TPU_MINIMAX_M3_SP_NORM_V2: scatter over a leading TP axis.
    tp = get_tp_group().world_size
    shards = x.view(tp, x.shape[0] // tp, *x.shape[1:])
    return tensor_model_parallel_reduce_scatter(shards, 0).view(-1, *x.shape[1:])


_FP8_MAX = 448.0


def _all_gather_rows(x: torch.Tensor, fp8: bool) -> torch.Tensor:
    """All-gather token rows over TP; ``fp8`` sends each bf16 row as e4m3 with
    a per-row f32 scale (gathered natively: a bitcast to a wider carrier costs
    an 8-bit relayout per call)."""
    if not fp8:
        return tensor_model_parallel_all_gather(x, 0)
    q, scale = _gather_rows_e4m3(*_quantize_rows(x))
    return (q.float() * scale).to(x.dtype)


def _tie(
    shard: torch.Tensor, aux: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """TPU_MINIMAX_M3_SP_AUX_GATHER_LAG: ``(shard, aux)`` through one XLA
    optimization barrier, so ``aux``'s all-gather completes before ``shard``'s
    next use. Identity on the values."""
    from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
        optimization_barrier_pair,
    )

    return optimization_barrier_pair(shard, aux)


def _fits_sp_norm(shard: torch.Tensor) -> bool:
    """Whether `sp_norm.add_norm_quant` tiles this shard's rows."""
    if envs.TPU_MINIMAX_M3_SP_NORM_V2:
        return sp_norm.step_rows(shard.shape[0]) is not None
    rows = shard.shape[0]
    return rows <= sp_norm.BLOCK_ROWS or rows % sp_norm.BLOCK_ROWS == 0


def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """e4m3 rows of ``x`` and their per-row f32 scales ``amax / 448``."""
    scale = x.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) / _FP8_MAX
    return (x.float() / scale).to(torch.float8_e4m3fn), scale


def _gather_row_scales(scale: torch.Tensor) -> torch.Tensor:
    # TPU_TP_PALLAS_SMALL_ALL_GATHER: the f32 row scales (a few KiB) in one
    # Pallas call (None when it is not armed: XLA's all-gather as before).
    scales = None
    if envs.TPU_TP_PALLAS_SMALL_ALL_GATHER:
        scales = pallas_all_reduce.all_gather_small(get_tp_group().ranks, scale)
    if scales is None:
        scales = tensor_model_parallel_all_gather(scale, 0)
    return scales


def _gather_rows_e4m3(
    q: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    scales = _gather_row_scales(scale)
    return tensor_model_parallel_all_gather(q, 0), scales


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": 0, "inputs_embeds": 0}
)
class MiniMaxM3Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        # Keys this model's compile-artifact cache directory.
        self.prefix = prefix
        moe_permutation.model_applies_permutation()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        self.layers = nn.ModuleList(
            MiniMaxM3DecoderLayer(vllm_config, idx, prefix=f"{prefix}.layers.{idx}")
            for idx in range(config.num_hidden_layers)
        )
        self.norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.sp_mode = _sp_mode() if self.tp_size > 1 else "off"
        if self.sp_mode != "off":
            logger.info(
                "MiniMax-M3 sequence parallelism %s on steps of >= %d tokens "
                "(multiple of TP %d): fp8 gather %s, fp8 attn gather %s, fused "
                "norm %s, e4m3 qkv %s, a2a o_proj %s (e4m3 %s)",
                self.sp_mode,
                envs.TPU_MINIMAX_M3_SP_MIN_TOKENS,
                self.tp_size,
                envs.TPU_MINIMAX_M3_SP_FP8_GATHER,
                envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER,
                envs.TPU_MINIMAX_M3_SP_FUSED_NORM,
                envs.TPU_MINIMAX_M3_SP_E4M3_QKV,
                envs.TPU_MINIMAX_M3_SP_A2A_OPROJ,
                envs.TPU_MINIMAX_M3_SP_A2A_E4M3,
            )
            if envs.TPU_MINIMAX_M3_FFN_AG_PIECES > 1:
                logger.info(
                    "MiniMax-M3 SP FFN AG pieces: %d on steps of >= %d tokens "
                    "(attention + FFN gathers per piece, MoE per piece)",
                    envs.TPU_MINIMAX_M3_FFN_AG_PIECES,
                    envs.TPU_MINIMAX_M3_FFN_AG_PIECES_MIN_TOKENS,
                )
            elif envs.TPU_MINIMAX_M3_SP_FFN_PIECES > 1:
                logger.info(
                    "MiniMax-M3 SP row pieces: %d on steps of >= %d tokens "
                    "(FFN gather pieces %s, dense FFN per piece %s, attention "
                    "pieces %s)",
                    envs.TPU_MINIMAX_M3_SP_FFN_PIECES,
                    envs.TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS,
                    envs.TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES,
                    envs.TPU_MINIMAX_M3_SP_DENSE_FFN_PER_PIECE,
                    envs.TPU_MINIMAX_M3_SP_ATTN_PIECES,
                )
        # Residual-stream entries of these layers (k = output of layer k-1,
        # residual added, before the next norm) are also returned; set by
        # the DSpark drafter before the first trace.
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        # MSA index reuse (`index_reuse`): the layers share one dict per step;
        # only when some layer's op runs it (else the calls are unchanged).
        self.index_reuse = any(
            layer.self_attn.index_reuse_full is not None for layer in self.layers
        )
        # Set by residual_ar.arm: layers fuse their TP all-reduces.
        self.residual_ar_armed = False
        if (
            envs.TPU_MINIMAX_M3_SP_AUX_GATHER_LAG
            or envs.TPU_MINIMAX_M3_SP_OPROJ_WEIGHT_TIE
        ):
            # The barrier op of `_tie` / sp_o_proj, built outside the trace.
            from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
                build_optimization_barrier_pair,
            )

            build_optimization_barrier_pair()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def stacked_aux_hidden_states(self, num_tokens: int) -> int:
        """How many trailing aux hidden states a decode step of
        ``num_tokens`` tokens returns as views into one ``[A, T, H]`` output
        (the MODE=ws whole-step program's, `mkb_ws.forward`), 0 when each is
        its own tensor. Host side: warm-ups that take the aux states shape
        their dummies alike, since a compiled call guards on their storage
        offsets."""
        if envs.TPU_MINIMAX_M3_MK_WS_AUX_COPY:
            return 0
        plan = mkb_backbone.pick(self, num_tokens)
        if (
            plan is None
            or not mkb_backbone.ws_step(plan, num_tokens)
            or mkb_backbone.ws_pad_target(plan, num_tokens) is not None
        ):
            return 0
        return len(plan.ws_cfg["aux"])

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        aux_hidden_states = []
        if 0 in self.aux_hidden_state_layers:
            aux_hidden_states.append(inputs_embeds)
        mkb = mkb_backbone.plan_of(self)
        if mkb is not None:
            # TPU_MINIMAX_M3_MK_BACKBONE: every trace first reads the MKB layers' tensors here, in one order.
            positions = mkb_backbone.anchor(self, positions)
            # MODE=ws R3_STACKS: every trace reads the [R, 1, N] copies (no unread graph input)
            from vllm_torchtpu.models.minimax_m3 import mkb_ws

            inputs_embeds = mkb_ws.r3_touch(inputs_embeds)
        # Sequence parallelism (TPU_MINIMAX_M3_SP_MODE) only on large steps,
        # MSA index reuse only on decode steps: a step takes at most one.
        sp_mode = getattr(self, "sp_mode", "off")
        sp_step = sp_mode != "off" and _sp_step(inputs_embeds.shape[0], self.tp_size)
        if sp_step and sp_mode == "full":
            shard, update = None, None
            lag = envs.TPU_MINIMAX_M3_SP_AUX_GATHER_LAG
            due: dict[int, list[int]] = {}
            for idx, layer in enumerate(self.layers):
                for k in due.pop(idx, ()):
                    shard, aux_hidden_states[k] = _tie(shard, aux_hidden_states[k])
                # Layer idx materializes its input residual (entry idx).
                layer_input, shard, update = layer.forward_sp(
                    positions, inputs_embeds, shard, update
                )
                if idx > 0 and idx in self.aux_hidden_state_layers:
                    aux_hidden_states.append(
                        tensor_model_parallel_all_gather(layer_input, 0)
                    )
                    if lag:
                        due.setdefault(idx + lag, []).append(len(aux_hidden_states) - 1)
            shard = shard + update
            if len(self.layers) in self.aux_hidden_state_layers:
                aux_hidden_states.append(tensor_model_parallel_all_gather(shard, 0))
            hidden_states = tensor_model_parallel_all_gather(self.norm(shard), 0)
        elif getattr(self, "residual_ar_armed", False) and not sp_step:
            # TPU_MINIMAX_M3_FUSED_RESIDUAL_AR (residual_ar.arm).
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
        else:
            hidden_states, residual = inputs_embeds, None
            if sp_step:
                kwargs = {"attn_rs": True}
            elif getattr(self, "index_reuse", False):
                kwargs = {"index_reuse": {}}
            else:
                kwargs = {}
            # TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn: a layer whose Kernel A ran the
            # next layer's input norm + qkv projection returns (next qkv,
            # residual stream); the stream is then the aux hidden state.
            qkv_in = False
            # The step's MKB plan (TPU_MINIMAX_M3_MK_BACKBONE_PLANS: the main plan or an
            # extra one by T window; a static shape guard), or None (served).
            if mkb is not None and not sp_step:
                mkb = mkb_backbone.select(self, inputs_embeds.shape[0])
            else:
                mkb = None
            mkb_on = mkb is not None
            # TPU_MINIMAX_M3_MK_WS_PAD: a step of a padded WS bucket (e.g. T24) runs the backbone on `pad_to`
            # zero-padded rows (the dst bucket's c32 prologue / layers / whole-step program; rows past the
            # step's query_start_loc are padding there: no KV write, row-local everywhere else) and slices the
            # final hidden states and the aux hidden states back to its own T below.
            pad_to = mkb_backbone.ws_pad_target(mkb, inputs_embeds.shape[0]) if mkb_on else None
            if pad_to is not None:
                unpadded, aux_from = inputs_embeds, len(aux_hidden_states)
                inputs_embeds, positions = mkb_backbone.ws_pad_rows(mkb, pad_to, inputs_embeds, positions)
                hidden_states = inputs_embeds
            if mkb_on and mkb.mode == "ws" and mkb.attn_kind == "dcp4":
                # MODE=ws ATTN_KIND=dcp4 (mkb_wsd): layers < mkb.first served, the WS calls from there; T outside
                # the WS buckets served throughout (no step prologue: each call computes its own tables)
                mkb_on = mkb_backbone.ws_step(mkb, inputs_embeds.shape[0])
            elif mkb_on and mkb.mode in ("attn", "ws"):
                # Tier A: the layers stay served; their attention reads the step's MKB plan.
                # MODE=ws: a step of a WS bucket serves layers < mkb.first this way, then the
                # whole-step program runs the rest; other T stay Tier A throughout.
                kwargs["mkb_step"] = mkb_backbone.begin_step(self, positions, inputs_embeds, mkb)
                mkb_on = mkb.mode == "ws" and mkb_backbone.ws_step(mkb, inputs_embeds.shape[0])
            skip_to = -1
            for idx, layer in enumerate(self.layers):
                if idx <= skip_to:
                    continue
                if mkb_on and idx == mkb.first:
                    # The decode megakernel runs this layer and every later one.
                    # MODE=ws takes the served stream (input norm not applied), not a folded qkv.
                    assert not (qkv_in and mkb.mode == "ws"), "MODE=ws first layer reached with a folded qkv"
                    out = mkb_backbone.forward(
                        self, positions, hidden_states, residual, aux_hidden_states,
                        step=kwargs.get("mkb_step"), plan=mkb,
                    )
                    if not isinstance(out, tuple):
                        hidden_states = out
                        break
                    # TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=ka: served from mkb.last + 1
                    hidden_states, residual = out
                    skip_to, qkv_in = mkb.last, False
                    continue
                if qkv_in:
                    hidden_states, residual = layer(
                        positions, hidden_states, residual, qkv_in=True, **kwargs
                    )
                else:
                    hidden_states, residual = layer(
                        positions, hidden_states, residual, **kwargs
                    )
                qkv_in = mega_moe.folds_next_qkv(layer, hidden_states.shape[0]) or (
                    mkb_c32_ep.folds_next_qkv(layer, kwargs.get("mkb_step")))
                if idx + 1 in self.aux_hidden_state_layers:
                    aux_hidden_states.append(
                        residual if qkv_in else hidden_states + residual
                    )
            else:
                hidden_states, _ = self.norm(hidden_states, residual)
            if pad_to is not None:
                hidden_states = mkb_backbone.ws_unpad_rows(mkb, hidden_states, unpadded)
                for k in range(aux_from, len(aux_hidden_states)):
                    aux_hidden_states[k] = mkb_backbone.ws_unpad_rows(mkb, aux_hidden_states[k], unpadded)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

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
        """TPU_MINIMAX_M3_MSA_MAX_FREE=1: bounds every layer's MSA scores from
        the loaded q / k norms and turns the max-free softmax on under the
        kernels' limit (`msa_attention_lse.configure_max_free`). Off: no-op."""
        if not envs.TPU_MINIMAX_M3_MSA_MAX_FREE:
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
        config = vllm_config.model_config.hf_text_config
        self.model = MiniMaxM3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        from vllm_torchtpu import envs as tpu_envs

        if tpu_envs.TPU_FP8_LM_HEAD:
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

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if intermediate_tensors is not None:
            raise NotImplementedError("MiniMax M3 on TPU does not support PP")
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def process_weights_after_loading(self) -> None:
        """Model-level post-load hook (vLLM calls it after the per-layer
        quant finalize): TPU_MINIMAX_M3_NORM_WEIGHT_HOIST."""
        if envs.TPU_MINIMAX_M3_NORM_WEIGHT_HOIST:
            norm_hoist.hoist(self.model)

    def stacked_aux_hidden_states(self, num_tokens: int) -> int:
        return self.model.stacked_aux_hidden_states(num_tokens)

    def compute_logits_shard(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocab shard of ``compute_logits`` (pad columns
        included), without the all-gather."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
