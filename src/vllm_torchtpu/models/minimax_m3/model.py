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
    norm_hoist,
    quant,
    residual_ar,
    sp_ag_qkv,
    sp_o_proj,
)
from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3SparseAttention
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, sp_norm
from vllm_torchtpu.models.minimax_m3.moe import GatherRoute, MiniMaxM3MLP, MiniMaxM3MoE
from vllm_torchtpu.models.minimax_m3.ops import decode_add_norm
from vllm_torchtpu.models.minimax_m3.ops.sp_norm import (
    get_add_norm_quant_op,
    get_fp4_words_op,
)
from vllm_torchtpu.models.minimax_m3.quant import CT_TO_MODELOPT_EXPERT_SUFFIX

logger = init_logger(__name__)


class _RoutedRows(NamedTuple):
    """An SP step's gathered e4m3 rows and their routing, made before the
    gather (`MiniMaxM3MoE.route_before_gather`)."""

    rows: tuple[torch.Tensor, torch.Tensor]
    route: GatherRoute


# A reduce-scattered SP update, or its column blocks
# (TPU_MINIMAX_M3_MOE_RS_COL_PIECES, `_reduce_scatter_col_blocks`).
_Update = torch.Tensor | tuple[torch.Tensor, ...]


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
            eps = config.rms_norm_eps
            # The gathered rows' call writes only what the all-gather sends, so
            # the gather starts sooner; a second call writes the residual (and
            # the router's rows) while it runs: nothing reads them before.
            self._add_norm_quant = get_add_norm_quant_op(eps)
            self._add_norm_rows = get_add_norm_quant_op(eps, res=False)
            # For a consumer that gathers the rows itself (`sp_ag_qkv`).
            self._add_norm_rows_vmem = get_add_norm_quant_op(
                eps, res=False, rows_vmem=True
            )
            self._add_res = get_add_norm_quant_op(eps, rows=False)
            if envs.TPU_MINIMAX_M3_MOE_RS_COL_PIECES:
                # The attention norm's ops over an update in column blocks.
                self._add_norm_rows_blocks = get_add_norm_quant_op(
                    eps, res=False, blocks=True
                )
                self._add_norm_rows_vmem_blocks = get_add_norm_quant_op(
                    eps, res=False, blocks=True, rows_vmem=True
                )
                self._add_res_blocks = get_add_norm_quant_op(
                    eps, rows=False, blocks=True
                )
            if self.is_moe_layer:
                self._add_norm_quant_words = get_add_norm_quant_op(eps, words=True)
                if envs.TPU_MINIMAX_M3_SP_EP_MOE:
                    self._add_norm_quant_ep = get_add_norm_quant_op(eps, ep_rows=True)
                if envs.TPU_MINIMAX_M3_SP_FP4_GATHER:
                    self._add_norm_fp4 = get_add_norm_quant_op(
                        eps, fp4=True, res=False, rows=False
                    )
                    self._fp4_words = get_fp4_words_op()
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Residual-deferred layer. `index_reuse` (MSA index reuse on) is the
        step's shared selection dict (`MiniMaxM3SparseAttention.forward`);
        ``attn_rs`` (large steps, TPU_MINIMAX_M3_SP_MODE=attn) reduce-scatters
        the attention output instead of all-reducing it."""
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
            return mega_moe.forward(self, positions, hidden_states, residual, index_reuse)
        if index_reuse is None:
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
        post_weight = None
        if residual is None:
            entry = residual = partial
            hidden_states = self.input_layernorm(partial)
            post_weight = norm_hoist.gemma_weight(self.post_attention_layernorm)
        else:
            # Both branches read their inputs in one order (shape_variants
            # hands buckets between their traces): the zero-cost view lifts
            # hoisted input_layernorm weight ahead of rank even when op_stats
            # runs before qkv_proj consumes NormedRows.
            weight = norm_hoist.gemma_weight(self.input_layernorm)
            weight = weight.view(weight.shape)
            post_weight = norm_hoist.gemma_weight(self.post_attention_layernorm)
            rank = self._mesh_rank
            qkv_proj = self.self_attn.qkv_proj
            if not quant.widen_norm_applies(qkv_proj, partial.shape[0]):
                hidden_states, entry = op_norm(partial, residual, weight, rank)
            elif self._ar_norm_qkv_op is not None:
                # TPU_MINIMAX_M3_AR_NORM_QKV: qkv_proj's widening kernel runs
                # in the all-reduce op, inside its call on the rows it takes.
                qkv, entry = self._ar_norm_qkv_op(
                    partial,
                    residual,
                    weight,
                    rank,
                    sp_o_proj.local_weight(qkv_proj),
                    qkv_proj.weight_scale,
                )
                hidden_states, attn_kwargs = None, {"qkv": qkv}
            else:
                # TPU_MINIMAX_M3_FP8_WIDEN_LINEARS: qkv_proj's kernel normalizes.
                entry, inv_rms = op_stats(partial, residual, rank)
                hidden_states = quant.NormedRows(entry, inv_rms, weight)
            residual = entry
        o_proj = self.self_attn.o_proj
        # Only the row comparisons o_proj's own `apply` makes (arming checked
        # the rest, without reading the weight here, before the heads): the
        # op picks its kernel from the static rows; a guard of its own would
        # cut a dynamically shaped trace's range (a prefill warmup's).
        normed = None
        if self._ar_norm_proj_op is not None and quant.widen_norm_applies(
            o_proj, partial.shape[0]
        ):
            heads = self.self_attn(
                positions, hidden_states, index_reuse, project=False, **attn_kwargs
            )
            if heads.dtype == torch.bfloat16:
                # TPU_MINIMAX_M3_AR_NORM_O_PROJ: o_proj's widening op runs in
                # the all-reduce op, inside its call on the rows it takes.
                normed, residual = self._ar_norm_proj_op(
                    heads,
                    sp_o_proj.local_weight(o_proj),
                    o_proj.weight_scale,
                    residual,
                    post_weight,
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
                post_weight,
                self._mesh_rank,
            )
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        return ffn(normed), residual, entry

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
        update: _Update | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, _Update]:
        """Sequence-parallel layer: the residual stream stays a token shard.

        ``shard`` is this rank's rows of the residual stream (None for the
        first layer, whose ``hidden_states`` is the full embedding) and
        ``update`` the previous layer's not yet added reduce-scattered FFN
        output (None when already in ``shard``; column blocks with
        TPU_MINIMAX_M3_MOE_RS_COL_PIECES). Norms run on the shard,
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
        update: _Update | None,
        fp8: bool,
        e4m3_out: bool = False,
        route: Callable[..., GatherRoute | None] | None = None,
        words: bool = False,
        shard_rows: bool = False,
    ) -> tuple[torch.Tensor, object]:
        """(shard + update, all-gathered norm(shard + update)): fused passes
        over the shard when it feeds an e4m3 gather and an update is pending,
        the first writing only what the gather sends (`__init__`).
        ``e4m3_out`` returns the gathered e4m3 rows and their scales;
        ``route`` maps this rank's e4m3 rows and scales (and its residual
        rows, keyword ``residual``) to their routing (or None), which is
        gathered with the scales into a `_RoutedRows`; a routing that carries
        a residual (`GatherRoute.residual`) replaces the returned shard.
        ``words`` (with ``route``, `MiniMaxM3MoE.gathers_words`): those rows
        are gathered as int32 words [T, H / 4] (`sp_norm.col_words`); with
        TPU_MINIMAX_M3_SP_FP4_GATHER they travel in `fp4_rows`' 4-bit format
        and are unpacked to those words after the gather. ``shard_rows``
        (with ``fp8``) returns the e4m3 rows and scales un-gathered, as
        `sp_ag_qkv.ShardRows`, for a consumer that gathers them itself (the
        fused rows op leaves the rows in VMEM for it).
        An ``update`` in column blocks is read in place by the fused rows
        and residual ops, joined on every other path."""
        fused = envs.TPU_MINIMAX_M3_SP_FUSED_NORM and _fits_sp_norm(shard)
        if isinstance(update, tuple) and (words or not (fp8 and fused)):
            update = _joined(update)
        if words and update is not None and fp8 and fused and e4m3_out:
            weight = norm_hoist.gemma_weight(norm)
            fp4 = envs.TPU_MINIMAX_M3_SP_FP4_GATHER and sp_norm.fits_fp4(*shard.shape)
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
            local = route(q, scale, residual=shard)
            if local is None:  # declined on the layer's weights: e4m3 rows
                return shard, _gather_rows_e4m3(q, scale)
            payload, row_scale, (weights, ids) = _gather_rows_e4m3_with(
                payload, row_scale, (local.weights, local.ids)
            )
            if fp4:
                payload = self._fp4_words(payload)
            gathered, payload = local._replace(
                weights=weights, ids=ids
            ).with_local_shared(payload)
            if gathered.residual is not None:
                shard = gathered.residual
            return shard, _RoutedRows((payload, row_scale), gathered)
        if update is not None and fp8 and fused:
            weight = norm_hoist.gemma_weight(norm)
            if isinstance(update, tuple):
                blocks = list(update)
                rows_op = (
                    self._add_norm_rows_vmem_blocks
                    if shard_rows
                    else self._add_norm_rows_blocks
                )
                q, scale = rows_op(shard, blocks, weight)
                (shard,) = self._add_res_blocks(shard, blocks, weight)
            else:
                rows_op = (
                    self._add_norm_rows_vmem if shard_rows else self._add_norm_rows
                )
                q, scale = rows_op(shard, update, weight)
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
        local = (
            route(q, scale, residual=shard) if route is not None and e4m3_out else None
        )
        if local is not None:
            q, scale, (weights, ids) = _gather_rows_e4m3_with(
                q, scale, (local.weights, local.ids)
            )
            gathered, q = local._replace(weights=weights, ids=ids).with_local_shared(q)
            if gathered.residual is not None:
                shard = gathered.residual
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
        update: _Update | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, _Update]:
        layer_input = None
        o_proj = self.self_attn.o_proj
        if shard is None:
            normed = self.input_layernorm(hidden_states)
            if sp_o_proj.applies(o_proj):
                attn, amax = self.self_attn(
                    positions, normed, project=False, row_amax=True
                )
                rows = sp_o_proj.local_rows(hidden_states)
                shard = sp_o_proj.sp_o_proj(o_proj, attn, row_amax=amax) + rows
            else:
                attn = self.self_attn(positions, normed)
                shard = _reduce_scatter_rows(attn + hidden_states / self.tp_size)
        else:
            attn_pieces = envs.TPU_MINIMAX_M3_SP_ATTN_PIECES or _ag_pieces_on()
            if attn_pieces:
                gather = self._norm_gather_pieces
            else:
                # The gather may run inside qkv_proj (`sp_ag_qkv`).
                gather = functools.partial(
                    self._norm_gather,
                    shard_rows=sp_ag_qkv.applies(
                        self.self_attn, shard.shape[0] * self.tp_size
                    ),
                )
            shard, normed = gather(
                self.input_layernorm,
                shard,
                update,
                envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER,
                envs.TPU_MINIMAX_M3_SP_E4M3_QKV,
            )
            layer_input = shard
            if sp_o_proj.applies(o_proj):
                attn, amax = self.self_attn(
                    positions, normed, project=False, row_amax=True
                )
                pieces = (
                    _ffn_pieces(shard.shape[0], self.tp_size)
                    if attn_pieces
                    else 1
                )
                update = sp_o_proj.sp_o_proj(o_proj, attn, pieces, row_amax=amax)
            else:
                attn = self.self_attn(positions, normed)
                update = _reduce_scatter_rows(attn)
        shard, update = self._ffn_sp(shard, update)
        return layer_input, shard, update

    def _ffn_sp(
        self, shard: torch.Tensor, update: _Update | None
    ) -> tuple[torch.Tensor, _Update]:
        """(shard + update, reduce-scattered FFN(all-gathered norm of it)).
        With row pieces (`_ffn_pieces`, TPU_MINIMAX_M3_SP_FFN_PIECES) each
        piece of the shard is normed and all-gathered on its own and the FFN
        gets the gathered pieces as a list (its row-local entry work can
        start on a piece while the next lands); it runs once over the rows in
        piece-major order and its output is reduce-scattered per piece."""
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        tp = self.tp_size
        n = (
            _ffn_pieces(shard.shape[0], tp)
            if envs.TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES or _ag_pieces_on()
            else 1
        )
        if self.is_moe_layer and ffn.sp_ep_applies(
            shard.shape[0] * tp, shard.shape[0]
        ):
            # Each rank's own e4m3 rows in, its own rows' output back: the
            # fused EP kernel moves the rows (`MiniMaxM3MoE.sp_ep`).
            shard, q, scale, ep_rows = self._norm_rows(shard, update)
            return ffn.sp_ep(q, scale, shard, ep_rows)
        if n > 1:
            gather = self._norm_gather_pieces
        elif self.is_moe_layer:
            gather = functools.partial(
                self._norm_gather,
                route=functools.partial(ffn.route_before_gather, tp_size=tp),
                words=ffn.gathers_words(shard.shape[0] * tp),
            )
        else:
            # The gather may run inside the dense gate_up_proj (`sp_ag_qkv`).
            gather = functools.partial(
                self._norm_gather,
                shard_rows=sp_ag_qkv.mlp_applies(ffn, shard.shape[0] * tp),
            )
        shard, gathered = gather(
            self.post_attention_layernorm,
            shard,
            update,
            envs.TPU_MINIMAX_M3_SP_FP8_GATHER,
            envs.TPU_MINIMAX_M3_SP_E4M3_QKV,
        )
        if isinstance(gathered, _RoutedRows):
            if gathered.route.residual is not None:
                # TPU_MINIMAX_M3_SP_LOCAL_SHARED: the shared expert's output is
                # in ``shard`` already; the update is the routed experts'.
                out = ffn(gathered.rows, route=gathered.route)
                blocks = ffn.output_col_blocks(*out.shape)
                return shard, _reduce_scatter_col_blocks(out, blocks)
            armed = ffn.combine_rs_armed(
                gathered.rows, gathered.route, get_tp_group().ranks
            )
            if armed is not None:  # combine and reduce-scatter as one kernel
                return shard, ffn(
                    gathered.rows, route=gathered.route, reduce_scatter=armed
                )
            out = ffn(gathered.rows, route=gathered.route)
            blocks = ffn.output_col_blocks(*out.shape)
            return shard, _reduce_scatter_col_blocks(out, blocks)
        if n == 1:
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
        self, shard: torch.Tensor, update: _Update | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(shard + update, the post-attention norm's e4m3 rows of it, their
        f32 scales, the rows again in `sp_norm.ep_rows_shape` for the fused
        EP kernel's all-gather), un-gathered. One fused pass writes all four."""
        if isinstance(update, tuple):
            update = _joined(update)
        if (
            update is not None
            and envs.TPU_MINIMAX_M3_SP_FUSED_NORM
            and _fits_sp_norm(shard)
        ):
            weight = norm_hoist.gemma_weight(self.post_attention_layernorm)
            return self._add_norm_quant_ep(shard, update, weight)
        shard, rows = self._norm_gather(
            self.post_attention_layernorm, shard, update, True, shard_rows=True
        )
        n, hidden = rows.q.shape
        return shard, rows.q, rows.scale, rows.q.view(sp_norm.ep_rows_shape(n, hidden))

    def _norm_gather_pieces(
        self,
        norm: GemmaRMSNorm,
        shard: torch.Tensor,
        update: _Update | None,
        fp8: bool,
        e4m3_out: bool,
    ) -> tuple[torch.Tensor, object]:
        """`_norm_gather` per row piece of the shard (`_ffn_pieces`): the
        gathered pieces come as a list (piece i: every rank's i-th row block
        of its shard), so their consumer can start on a piece while the next
        lands; one piece gives `_norm_gather`'s result."""
        update = _joined(update)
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
        and _sp_tokens(num_tokens, tp_size)
    )


def _sp_tokens(num_tokens: int, tp_size: int) -> bool:
    """Whether a compiled step of ``num_tokens`` is sequence parallel."""
    return (
        num_tokens >= envs.TPU_MINIMAX_M3_SP_MIN_TOKENS and num_tokens % tp_size == 0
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
    return tensor_model_parallel_reduce_scatter(x, 0)


def _reduce_scatter_col_blocks(x: torch.Tensor, blocks: int) -> _Update:
    """`_reduce_scatter_rows` of ``x`` per column block: a block's
    reduce-scatter needs only that block, so it overlaps the producer's
    next block (`MiniMaxM3MoE.output_col_blocks`). The last
    TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS blocks of a step of at least
    TPU_MINIMAX_M3_MOE_RS_PAIR_MIN_TOKENS tokens take the TensorCore's Pallas
    reduce-scatter instead, beside the earlier blocks' SparseCore ones.
    With TPU_MINIMAX_M3_MOE_RS_COL_PIECES the blocks come as a tuple."""
    if blocks == 1:
        return _reduce_scatter_rows(x)
    pair_blocks = envs.TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS
    if x.shape[0] < envs.TPU_MINIMAX_M3_MOE_RS_PAIR_MIN_TOKENS:
        pair_blocks = 0
    first_pair = blocks - min(pair_blocks, blocks)
    ranks = get_tp_group().ranks
    parts = [
        pallas_all_reduce.moe_pair_reduce_scatter(ranks, b)
        if j >= first_pair
        else _reduce_scatter_rows(b)
        for j, b in enumerate(x.chunk(blocks, dim=1))
    ]
    if envs.TPU_MINIMAX_M3_MOE_RS_COL_PIECES:
        return tuple(parts)
    return torch.cat(parts, dim=1)


def _joined(update: _Update | None) -> torch.Tensor | None:
    return torch.cat(update, dim=1) if isinstance(update, tuple) else update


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
    """x [rows, ...] as int32 words [rows, n]; 16-bit floats widen to f32."""
    if x.element_size() != 4:
        x = x.float()
    return x.reshape(x.shape[0], -1).view(torch.int32)


def _from_row_words(words: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """`_row_words`' inverse for gathered rows shaped like ``like``'s."""
    wide = like.dtype if like.element_size() == 4 else torch.float32
    out = words.contiguous().view(wide).to(like.dtype)
    return out.reshape(-1, *like.shape[1:])


def _gather_rows_e4m3(
    q: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # TPU_TP_PALLAS_SMALL_ALL_GATHER: the f32 row scales (a few KiB) in one
    # Pallas call (None when it is not armed: XLA's all-gather as before).
    scales = None
    if envs.TPU_TP_PALLAS_SMALL_ALL_GATHER:
        scales = pallas_all_reduce.all_gather_small(get_tp_group().ranks, scale)
    if scales is None:
        scales = tensor_model_parallel_all_gather(scale, 0)
    return tensor_model_parallel_all_gather(q, 0), scales


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": 0, "inputs_embeds": 0}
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
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        self.layers = nn.ModuleList(
            MiniMaxM3DecoderLayer(vllm_config, idx, prefix=f"{prefix}.layers.{idx}")
            for idx in range(config.num_hidden_layers)
        )
        if envs.TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD:
            for layer, nxt in zip(self.layers, self.layers[1:]):
                layer.self_attn.exchange_ahead_with(nxt.self_attn)
        self.norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.sp_mode = _sp_mode() if self.tp_size > 1 else "off"
        if self.sp_mode != "off":
            logger.info(
                "MiniMax-M3 sequence parallelism %s on steps of >= %d tokens "
                "(multiple of TP %d): fp8 gather %s, fp8 attn gather %s, fused "
                "norm %s, e4m3 qkv %s, a2a o_proj %s (e4m3 %s), fp4 FFN word "
                "gather %s",
                self.sp_mode,
                envs.TPU_MINIMAX_M3_SP_MIN_TOKENS,
                self.tp_size,
                envs.TPU_MINIMAX_M3_SP_FP8_GATHER,
                envs.TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER,
                envs.TPU_MINIMAX_M3_SP_FUSED_NORM,
                envs.TPU_MINIMAX_M3_SP_E4M3_QKV,
                envs.TPU_MINIMAX_M3_SP_A2A_OPROJ,
                envs.TPU_MINIMAX_M3_SP_A2A_E4M3,
                envs.TPU_MINIMAX_M3_SP_FP4_GATHER,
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
        # Set by `shard_aux_hidden_states` (a drafter that takes row shards).
        self.aux_rows_sharded = False
        # Set by `shard_final_hidden_states` (a runner that picks its logit
        # rows from row shards).
        self.final_rows_sharded = False
        # MSA index reuse (`index_reuse`): the layers share one dict per step;
        # only when some layer's op runs it (else the calls are unchanged).
        self.index_reuse = any(
            layer.self_attn.index_reuse_full is not None for layer in self.layers
        )
        # Set by residual_ar.arm: layers fuse their TP all-reduces.
        self.residual_ar_armed = False
        # Set by ar_norm.arm: layers add + normalize in their TP all-reduces.
        self.ar_norm_armed = False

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
        # Sequence parallelism (TPU_MINIMAX_M3_SP_MODE) only on large steps,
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
        if sp_full:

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
            shard = shard + _joined(update)
            if len(self.layers) in self.aux_hidden_state_layers:
                aux_hidden_states.append(aux_of(shard))
            hidden_states = self.norm(shard)
            if not self.final_rows_sharded:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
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
        elif self.ar_norm_armed and not sp_step:
            # TPU_MINIMAX_M3_AR_NORM_MIN_ROWS / _MAX_ROWS (ar_norm.arm).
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
        quant finalize): TPU_MINIMAX_M3_NORM_WEIGHT_HOIST,
        TPU_MINIMAX_M3_ROUTER_WEIGHT_BF16."""
        if envs.TPU_MINIMAX_M3_NORM_WEIGHT_HOIST:
            norm_hoist.hoist(self.model)
        # Kernel A (`mega_moe`) reads the f32 router weight.
        if (
            envs.TPU_MINIMAX_M3_ROUTER_WEIGHT_BF16
            and not envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS
        ):
            for module in self.model.modules():
                if isinstance(module, MiniMaxM3MoE):
                    module.store_router_weight_bf16()

    def compute_logits_shard(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocab shard of ``compute_logits`` (pad columns
        included), without the all-gather."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
