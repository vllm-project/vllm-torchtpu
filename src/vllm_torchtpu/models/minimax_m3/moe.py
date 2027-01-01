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
"""MiniMax M3 feed-forward blocks."""

from collections.abc import Callable
from typing import NamedTuple

import jax.numpy as jnp
import torch
from torch import nn
from transformers import PreTrainedConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.activation import SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.kernels.collectives import combine_reduce_scatter as combine_rs
from vllm_torchtpu.kernels.megablox import tc_combine
from vllm_torchtpu.layers.adapter import (
    fused_moe_ep,
    moe_permute,
    moe_redundant,
    moe_route_select,
    moe_routing,
    token_padding,
)
from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
    optimization_barrier_pair_op,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    combine_col_blocks,
    route_plan_fold_tokens,
    tc_combine_min_tokens,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_ag_qkv, sp_local_shared, sp_o_proj
from vllm_torchtpu.models.minimax_m3.kernels import shared_gate_up
from vllm_torchtpu.models.minimax_m3.ops.shared_gate_up import get_words_gate_up_act_op
from vllm_torchtpu.models.minimax_m3.quant import MiniMaxM3Mxfp8LinearMethod

logger = init_logger(__name__)

# The checkpoint config may omit swiglu_beta; SwiGLU-OAI's up-bias is 1.
_DEFAULT_SWIGLU_BETA = 1.0

# An SP step's gathered rows: bf16, or e4m3 with per-row f32 scales [T, 1]. The
# e4m3 rows of a step routed before its gather may come as int32 words
# [T, H / 4] (`MiniMaxM3MoE.gathers_words`).
Rows = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def cat_rows(pieces: "Rows | list[Rows]") -> Rows:
    """One row block from an SP step's gathered row pieces
    (TPU_MINIMAX_M3_SP_FFN_PIECES); a single block passes through."""
    if not isinstance(pieces, list):
        return pieces
    if isinstance(pieces[0], tuple):
        return (torch.cat([p[0] for p in pieces]), torch.cat([p[1] for p in pieces]))
    return torch.cat(pieces)


def _dequant(x: Rows) -> torch.Tensor:
    return (x[0].float() * x[1]).to(torch.bfloat16) if isinstance(x, tuple) else x


class GatherRoute(NamedTuple):
    """`MiniMaxM3MoE.route_before_gather`'s routing of an SP step's rows: the
    picks (`moe_routing.route`'s weights [T, k] and ids [T, k]) and views of
    the shared expert's e4m3 gate_up and down_proj (weight, scale), read
    before the routing bias as the gathered-rows path reads them; or, with
    TPU_MINIMAX_M3_SP_LOCAL_SHARED, ``residual``: this rank's residual rows
    with the shared expert's output for them already added, which replace
    the caller's (the views are then None and the MoE runs the routed
    experts alone). ``local_shared`` computes that residual once the caller
    has gathered the picks and the rows (`with_local_shared`)."""

    weights: torch.Tensor
    ids: torch.Tensor
    shared_gate_up: tuple[torch.Tensor, torch.Tensor] | None
    shared_down: tuple[torch.Tensor, torch.Tensor] | None
    residual: torch.Tensor | None = None
    local_shared: (
        Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None
    ) = None

    def with_local_shared(
        self, rows: torch.Tensor
    ) -> tuple["GatherRoute", torch.Tensor]:
        """This route (its picks gathered) with ``residual`` computed by
        ``local_shared``, and the gathered ``rows`` the routed experts must
        read in its place; both unchanged without one."""
        if self.local_shared is None:
            return self, rows
        residual, rows = self.local_shared(self.ids, rows)
        return self._replace(residual=residual, local_shared=None), rows


def swiglu_params(config: PreTrainedConfig) -> tuple[float, float, float]:
    """``(limit, alpha, beta)`` of the SwiGLU-OAI activation."""
    if config.hidden_act != "swigluoai":
        raise ValueError(f"Unsupported activation {config.hidden_act!r}")
    return (
        config.swiglu_limit,
        config.swiglu_alpha,
        getattr(config, "swiglu_beta", _DEFAULT_SWIGLU_BETA),
    )


class MiniMaxM3MLP(nn.Module):
    """Dense SwiGLU-OAI MLP: ``g * sigmoid(alpha * g) * (u + beta)``."""

    def __init__(
        self,
        config: PreTrainedConfig,
        intermediate_size: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        limit, alpha, beta = swiglu_params(config)
        self.act_fn = SiluAndMulWithClamp(swiglu_limit=limit, alpha=alpha, beta=beta)
        # `words_activation`'s op: torch_tpu builds jax ops outside a trace.
        self._words_gate_up_act = get_words_gate_up_act_op(limit, alpha, beta)

    def forward(self, x: Rows | list[Rows] | sp_ag_qkv.ShardRows) -> torch.Tensor:
        """``x`` may come as e4m3 rows with per-row f32 scales (an SP step's
        e4m3 all-gather), which gate_up_proj contracts as e4m3, as a list
        of such gathered row pieces, joined in order, or as this rank's
        un-gathered e4m3 rows (`sp_ag_qkv.mlp_applies`), gathered inside the
        gate_up matmul."""
        x, _ = self.down_proj(self.activation(x))
        return x

    def e4m3_gate_up(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """`activation`'s e4m3 gate_up weight and scale as views (quant
        `e4m3_weights`), or None when it does not contract e4m3 rows as e4m3."""
        proj = self.gate_up_proj
        qm = proj.quant_method
        if (
            not isinstance(qm, MiniMaxM3Mxfp8LinearMethod)
            or proj.weight.dtype != torch.float8_e4m3fn
        ):
            return None
        return qm.e4m3_weights(proj)

    def words_activation_supported(self, num_tokens: int) -> bool:
        """Whether `words_activation` tiles ``num_tokens`` rows. Reads no
        tensor (a trace's graph inputs follow first use): the e4m3 weight
        itself is `e4m3_gate_up`'s check."""
        proj = self.gate_up_proj
        return shared_gate_up.supported(
            num_tokens, proj.input_size, proj.output_size_per_partition
        )

    def words_activation(
        self,
        rows: tuple[torch.Tensor, torch.Tensor],
        gate_up_w: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """`activation` of e4m3 rows given as int32 words [T, K / 4] with
        their f32 scales [T, 1] (`MiniMaxM3MoE.gathers_words`), as one kernel
        (`shared_gate_up`); ``gate_up_w``: `e4m3_gate_up`'s views."""
        return self._words_gate_up_act(*rows, *gate_up_w)

    def activation(
        self,
        x: Rows | list[Rows] | sp_ag_qkv.ShardRows,
        gate_up_w: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``act_fn(gate_up_proj(x))``: the down projection's input.
        ``gate_up_w``: `e4m3_gate_up`'s views, for e4m3 rows."""
        if isinstance(x, sp_ag_qkv.ShardRows):
            return self.act_fn(sp_ag_qkv.ag_gate_up(self, x))
        x = cat_rows(x)
        if gate_up_w is not None:
            assert isinstance(x, tuple)
            gate_up = self.gate_up_proj.quant_method.apply_e4m3_rows(
                self.gate_up_proj, *x, weights=gate_up_w
            )
        elif isinstance(x, tuple):
            qm = self.gate_up_proj.quant_method
            if not isinstance(qm, MiniMaxM3Mxfp8LinearMethod):
                gate_up, _ = self.gate_up_proj((x[0].float() * x[1]).to(torch.bfloat16))
            else:
                # gate_up_proj is bias-free and keeps the linear's forward = apply.
                gate_up = qm.apply_e4m3_rows(self.gate_up_proj, *x)
        else:
            rows = self.__dict__.get("_e4m3_rows")
            if rows is not None and rows[0].shape[0] == x.shape[0]:
                # Shared expert of an SP step (TPU_MINIMAX_M3_SP_E4M3_SHARED):
                # x is the bf16 dequantization of these e4m3 rows.
                return self.activation(rows)
            gate_up, _ = self.gate_up_proj(x)
        return self.act_fn(gate_up)


class MiniMaxM3MoE(nn.Module):
    """Sigmoid-routed experts plus one always-on shared expert.

    The routing bias only picks the experts; the picked sigmoid scores are
    renormalized and scaled by ``routed_scaling_factor``.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        num_experts = config.num_local_experts
        self.gate = GateLinear(
            config.hidden_size,
            num_experts,
            bias=False,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.shared_experts = MiniMaxM3MLP(
            config,
            config.shared_intermediate_size * config.n_shared_experts,
            quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=False,
        )
        limit, alpha, beta = swiglu_params(config)
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.e_score_correction_bias,
            renormalize=True,
            # w13 is [all gates; all ups], not gpt-oss's interleaved layout.
            activation="swigluoai_uninterleave",
            swiglu_limit=limit,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
            routed_scaling_factor=config.routed_scaling_factor,
            router_logits_dtype=torch.float32,
            shared_experts=self.shared_experts,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
        )
        # VLLM_TPU_MOE_EXPERT_PERMUTATION: the router emits physical expert ids.
        moe_permute.permute_router(
            self.experts,
            gate_weight=self.gate.weight,
            e_score_correction_bias=self.e_score_correction_bias,
        )
        # TPU_MINIMAX_M3_SP_LOCAL_SHARED: replicate the shared expert's
        # weights at load; `route_before_gather`'s ordering op (built here:
        # a jax op cannot be built inside the traced forward).
        sp_local_shared.mark(self.shared_experts)
        self._shared_fence = (
            optimization_barrier_pair_op() if sp_local_shared.enabled() else None
        )
        # Set by `arm_combine_rs` once this layer's fused combine
        # reduce-scatter op is built: the fewest tokens its steps take it at.
        self._combine_rs_min_tokens: int | None = None
        # Set by `arm_sp_ep`: the fused EP op SP steps run (`sp_ep`).
        self._sp_ep_op = None

    def router_logits(self, x: torch.Tensor) -> torch.Tensor:
        """f32 router logits of bf16 rows ``x``. A bf16 gate weight
        (`store_router_weight_bf16`) is widened in the dot. The dot runs at
        XLA's default precision, one bf16 MXU pass on TPU, which rounds an
        f32 weight to bf16 anyway: same logits as the f32 weight, from half
        the weight bytes. A higher default matmul precision would break that
        equality; revisit TPU_MINIMAX_M3_ROUTER_WEIGHT_BF16 with it."""
        weight = self.gate._parameters.get("weight")
        if weight is None or weight.dtype != torch.bfloat16:
            return self.gate(x)[0]
        return nn.functional.linear(x.float(), weight.float())

    def store_router_weight_bf16(self) -> None:
        """Keep the gate weight in bf16 (TPU_MINIMAX_M3_ROUTER_WEIGHT_BF16):
        each step then copies 1.5 MiB of it per layer instead of 3 MiB."""
        weight = self.gate.weight
        if weight.dtype != torch.float32:
            return
        # A fresh bf16 buffer (replace_parameter would keep the f32 storage);
        # the loader stays, so a reload still permutes the rows.
        bf16 = nn.Parameter(weight.data.to(torch.bfloat16), requires_grad=False)
        loader = weight.__dict__.get("weight_loader")
        if loader is not None:
            bf16.weight_loader = loader
        self.gate.weight = bf16
        # The decode routing kernel can then compute the router matmul from
        # this weight itself (TPU_MOE_ROUTE_SELECT_ROUTER_MAX_TOKENS).
        moe_route_select.attach_gate(self.experts.routed_experts, bf16)

    def forward(
        self,
        hidden_states: Rows | list[Rows],
        route: GatherRoute | None = None,
        reduce_scatter=None,
    ) -> torch.Tensor:
        """``hidden_states`` may come as e4m3 rows with per-row f32 scales (an
        SP step's e4m3 all-gather): the router and the experts (shared expert
        included) take them dequantized to bf16, except with ``route``, where
        the shared expert and the routed experts take them as e4m3. An SP step
        with row pieces (TPU_MINIMAX_M3_SP_FFN_PIECES) hands the gathered
        pieces as a list (`_join_pieces`). ``route``: the gathered rows' routing from
        `route_before_gather`, which replaces the router here.
        ``reduce_scatter``: `combine_rs_armed`'s record, with ``route``: the
        output is then this rank's TP reduce-scattered rows of the sum."""
        if route is not None:
            return self._forward_shared_in_combine(
                None, None, hidden_states, route, reduce_scatter
            )
        if reduce_scatter is not None:
            raise ValueError("the fused combine reduce-scatter takes routed rows")
        rows = None
        router_logits = None
        if isinstance(hidden_states, list):
            hidden_states, rows, router_logits = self._join_pieces(hidden_states)
        elif isinstance(hidden_states, tuple):
            q8, row_scale = hidden_states
            hidden_states = (q8.float() * row_scale).to(torch.bfloat16)
            if envs.TPU_MINIMAX_M3_SP_E4M3_SHARED:
                rows = (q8, row_scale)
        if router_logits is None:
            router_logits = self.router_logits(hidden_states)
        if self._shared_in_combine(hidden_states.shape[0]):
            return self._forward_shared_in_combine(hidden_states, router_logits, rows)
        if rows is None:
            return self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )
        # The shared expert runs inside the MoE runner on hidden_states; hand
        # it the e4m3 rows for the duration of this call.
        self.shared_experts.__dict__["_e4m3_rows"] = rows
        try:
            return self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )
        finally:
            self.shared_experts.__dict__.pop("_e4m3_rows", None)

    def _join_pieces(
        self, pieces: list[Rows]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor]:
        """An SP step's gathered row pieces (piece-major rows; the layer sets
        their padding mask, model.py `_ffn_sp`) as (bf16 rows, the e4m3 rows
        for TPU_MINIMAX_M3_SP_E4M3_SHARED or None, router logits). Each piece
        is dequantized and routed on its own, so that work can start on a
        piece while the next one lands; every step is row-local (same bits
        as one block). This is the hook where the whole MoE sees the pieces:
        an op that wants them separately can take ``pieces`` here."""
        rows_bf16 = [_dequant(p) for p in pieces]
        router_logits = torch.cat([self.router_logits(x) for x in rows_bf16])
        hidden_states = torch.cat(rows_bf16)
        rows = None
        if envs.TPU_MINIMAX_M3_SP_E4M3_SHARED and isinstance(pieces[0], tuple):
            rows = cat_rows(pieces)
        return hidden_states, rows, router_logits

    def route_before_gather(
        self,
        q8: torch.Tensor,
        row_scale: torch.Tensor,
        tp_size: int,
        residual: torch.Tensor | None = None,
    ) -> GatherRoute | None:
        """The routing of this rank's rows of an SP step (e4m3 ``q8`` with
        per-row scales, before the FFN all-gather): the picks `forward`
        would make for them from the gathered rows, row-local math on 1 /
        ``tp_size`` of the rows (TPU_MINIMAX_M3_ROUTE_BEFORE_GATHER). The
        caller gathers the picks with the rows and passes them to `forward`.
        None where `forward` routes the gathered rows itself. With the
        rows' ``residual`` and TPU_MINIMAX_M3_SP_LOCAL_SHARED on a step of
        at least TPU_MINIMAX_M3_SP_LOCAL_SHARED_MIN_TOKENS tokens, the shared
        expert runs on these rows once the caller has gathered the picks
        and the rows (`GatherRoute.with_local_shared`).

        Module tensors are read in the order `forward`'s shared-in-combine
        path reads them (gate weight, the `_shared_in_combine` checks, shared
        gate_up, shared down_proj, then the routing bias), so this trace
        takes its graph inputs in the order of the traces without it."""
        num_tokens = q8.shape[0] * tp_size
        if not (
            envs.TPU_MINIMAX_M3_ROUTE_BEFORE_GATHER
            and envs.TPU_MINIMAX_M3_SP_E4M3_SHARED
            and num_tokens >= envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS
        ):
            return None
        x = (q8.float() * row_scale).to(torch.bfloat16)
        router_logits = self.router_logits(x)
        if not self._shared_in_combine(num_tokens):
            return None
        routed = self.experts.routed_experts
        if (
            residual is not None
            and num_tokens >= envs.TPU_MINIMAX_M3_SP_LOCAL_SHARED_MIN_TOKENS
            and sp_local_shared.prepared(self.shared_experts)
            and routed._experts_start is not None
            and sp_local_shared.supported(self.shared_experts, q8.shape[0])
        ):
            # Every rank's blocks, for this rank's own rows: runs while the
            # rows are in flight, and the combine (expert parallel: the
            # routed-only e4m3-rows op) takes no shared expert.
            shared_w = sp_local_shared.weight_views(self.shared_experts)
            weights, ids = moe_routing.route(routed, x, router_logits)
            fence = self._shared_fence

            def local_shared(
                gathered_ids: torch.Tensor, gathered_rows: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                # After the picks' gather, before anything reads the gathered
                # rows (the routed rows' SparseCore gather too). The picks
                # gather and their sort no longer wait for the shared expert,
                # which starts and ends inside the rows' all-gather, so the
                # routed rows' gather starts as the rows land. Left to its
                # consumer (the next layer's residual add), XLA schedules it
                # after the last combine block, exposed at the layer's end.
                scale, _ = fence(row_scale, gathered_ids)
                out = sp_local_shared.shared_residual(
                    self.shared_experts, q8, scale, residual, shared_w
                )
                return fence(out, gathered_rows)

            return GatherRoute(weights, ids, None, None, local_shared=local_shared)
        gate_up = self.shared_experts.e4m3_gate_up()
        if gate_up is None:
            return None
        down = self.shared_experts.down_proj
        down_w = sp_o_proj.local_weight(down)
        shared_down = (
            down_w.view(down_w.shape),
            down.weight_scale.view(down.weight_scale.shape),
        )
        weights, ids = moe_routing.route(routed, x, router_logits)
        return GatherRoute(weights, ids, gate_up, shared_down)

    def gathers_words(self, num_tokens: int) -> bool:
        """Whether an SP step of ``num_tokens`` that `route_before_gather`
        routes gathers its e4m3 rows as int32 words [T, H / 4]
        (`sp_norm.col_words`, `sp_norm.add_norm_quant`'s ``words``;
        TPU_MINIMAX_M3_SP_GATHER_WORDS): the routed experts' SparseCore
        permute and the shared expert's `words_activation` read them as they
        land, where an e4m3 array costs the permute a relayout of every row.
        Reads no tensor (a trace's graph inputs follow first use); a step
        `route_before_gather` declines keeps the e4m3 array."""
        return (
            envs.TPU_MINIMAX_M3_SP_GATHER_WORDS
            # The routed experts read words only into fp8 x fp8 gate_up
            # (fused_moe_func `_e4m3_rows_apply`); others would relay them out.
            and envs.TPU_GMM_FP8_W8A8
            and envs.TPU_MINIMAX_M3_ROUTE_BEFORE_GATHER
            and envs.TPU_MINIMAX_M3_SP_E4M3_SHARED
            and num_tokens >= envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS
            and num_tokens % tc_combine.TOKEN_BLOCK == 0
            and self.shared_experts.words_activation_supported(num_tokens)
        )

    def arm_combine_rs(self, armed) -> bool:
        """Build this layer's fused combine reduce-scatter op over the armed
        qar_reduce_scatter record ``armed`` (`pallas_all_reduce.arm`) when the
        layer runs the shared-in-combine TensorCore combine with expert
        parallelism; returns whether it did."""
        routed = self.experts.routed_experts
        if not self._shared_in_combine_layer() or routed._experts_start is None:
            return False
        min_tokens = tc_combine_min_tokens(routed.moe_config.experts_per_token)
        if min_tokens is None:
            return False
        routed.quant_method.prebuild_shared_rs(
            routed, armed, envs.TPU_MINIMAX_M3_COMBINE_RS_PARTS
        )
        self._combine_rs_min_tokens = min_tokens
        return True

    def combine_rs_armed(self, rows: Rows, route: GatherRoute, tp_ranks):
        """The armed qar_reduce_scatter record (`pallas_all_reduce`) when this
        layer's routed SP step (gathered e4m3 ``rows`` with
        `route_before_gather`'s ``route``) can run its combine fused with
        the TP row reduce-scatter of its output (`arm_combine_rs`,
        `combine_reduce_scatter.supported`), so `forward` returns reduced
        rows; else None."""
        num_tokens, hidden = rows[1].shape[0], rows[0].shape[1]
        if rows[0].dtype == torch.int32:  # `sp_norm.col_words`
            hidden *= 4
        min_tokens = self._combine_rs_min_tokens
        if min_tokens is None or num_tokens < min_tokens:
            return None
        routed = self.experts.routed_experts
        armed = pallas_all_reduce.qrs_armed_for(tp_ranks, num_tokens, hidden)
        if armed is None:
            return None
        shared_w = route.shared_down[0]
        w_dtype = (
            jnp.float8_e4m3fn if shared_w.dtype == torch.float8_e4m3fn else jnp.bfloat16
        )
        if not combine_rs.supported(
            num_tokens,
            hidden,
            routed.moe_config.experts_per_token,
            routed.w13_weight.shape[0],
            jnp.bfloat16,
            shared_w.shape[0],
            w_dtype,
            parts=envs.TPU_MINIMAX_M3_COMBINE_RS_PARTS,
        ):
            return None
        return armed

    def arm_sp_ep(self) -> bool:
        """TPU_MINIMAX_M3_SP_EP_MOE, outside a traced forward: build the
        fused EP op `sp_ep` runs, on a layer whose shared expert
        TPU_MINIMAX_M3_SP_LOCAL_SHARED already replicated (`sp_ep` runs it
        on the rank's own rows as that path does); returns whether it did."""
        routed = self.experts.routed_experts
        # A permuted layer whose router still emits logical ids would need
        # the per-step id gather (`moe_permute.to_physical`).
        logical_router = getattr(
            routed, "_perm_logical_to_physical", None
        ) is not None and not getattr(routed, "_perm_router", False)
        if (
            not sp_local_shared.prepared(self.shared_experts)
            or not self._shared_in_combine_layer()
            or logical_router
        ):
            return False
        op = fused_moe_ep.prebuild_fused_moe_ep_sp(
            routed, routed.quant_method._tpu_activation_str
        )
        if op is None:
            return False
        if _has_replicas(routed):
            routed._sp_ep_slot_owner = _slot_owner(routed)
        self._sp_ep_op = op
        return True

    def sp_ep_applies(self, num_tokens: int, num_rows: int) -> bool:
        """Whether an SP step of ``num_tokens`` (``num_rows`` per rank) runs
        `sp_ep`. Reads no tensor."""
        return (
            self._sp_ep_op is not None
            and num_tokens >= envs.TPU_MINIMAX_M3_SP_EP_MOE_MIN_TOKENS
            and sp_local_shared.supported(self.shared_experts, num_rows)
        )

    def sp_ep(
        self,
        q8: torch.Tensor,
        row_scale: torch.Tensor,
        residual: torch.Tensor,
        ep_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(``residual`` plus the shared expert's output, the routed experts'
        sum) for this rank's own rows of an SP step, from its e4m3 rows
        ``q8`` [T / TP, H], their f32 scales [T / TP, 1] and the same rows
        as the fused EP kernel gathers them, ``ep_rows`` [T / TP, H / 128,
        128] (`sp_norm.ep_rows_shape`): the shared
        expert runs on these rows as `route_before_gather` runs it under
        TPU_MINIMAX_M3_SP_LOCAL_SHARED, and the fused EP kernel computes the
        routed sum where the experts live and returns each row to its owner,
        so no all-gather or reduce-scatter brackets the layer
        (`sp_ep_applies`).

        Module tensors are read in `route_before_gather`'s order (gate
        weight, shared gate_up, shared down_proj, routing bias), then the
        routed experts' in the order of the routed-only combine path, so
        this trace takes its graph inputs in the order of the others."""
        routed = self.experts.routed_experts
        x = (q8.float() * row_scale).to(torch.bfloat16)
        router_logits = self.router_logits(x)
        residual = sp_local_shared.shared_residual(
            self.shared_experts, q8, row_scale, residual
        )
        _, ids = moe_routing.route(routed, x, router_logits)
        num_tokens = x.shape[0] * get_tp_group().world_size
        if moe_redundant.splits(num_tokens, ids.shape[1]) and _has_replicas(routed):
            gating, slot_ids = _split_slot_routing(routed, router_logits, ids)
        else:
            gating, slot_ids = _slot_routing(routed, router_logits, ids)
        return residual, fused_moe_ep.fused_moe_ep_sp(
            self._sp_ep_op, routed, ep_rows, row_scale, gating, slot_ids
        )

    def output_col_blocks(self, num_tokens: int, hidden: int) -> int:
        """Hidden-column blocks in which the shared-in-combine combine writes
        this step's output (`combine_col_blocks`), each of which the caller
        may reduce-scatter as soon as it is written; 1 on any other path."""
        if num_tokens % tc_combine.TOKEN_BLOCK != 0 or not self._shared_in_combine(
            num_tokens
        ):
            return 1
        return combine_col_blocks(num_tokens, hidden)

    def _shared_in_combine(self, num_tokens: int) -> bool:
        """TPU_MINIMAX_M3_SHARED_IN_COMBINE on a step whose layer reduces the
        MoE output itself (SP steps or ar_norm-armed decode steps: the runner
        would return shared + routed unreduced), with the plain GMM path,
        routing weights carrying the routed scale, an e4m3 per-channel shared
        down_proj, and a token count tiled either by tc_combine (TOKEN_BLOCK)
        or by the folded decode kernel (`route_plan_fold_tokens`, 16-row align)."""
        if num_tokens < envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS:
            return False
        if num_tokens % tc_combine.TOKEN_BLOCK:
            if num_tokens % 16:
                return False
            routed = self.experts.routed_experts
            moe_cfg = routed.__dict__.get("moe_config")
            w13 = (
                routed._parameters.get("w13_weight")
                if isinstance(routed, nn.Module)
                else routed.__dict__.get("w13_weight")
            )
            if (
                moe_cfg is None
                or w13 is None
                or not route_plan_fold_tokens(
                    num_tokens,
                    moe_cfg.experts_per_token,
                    int(w13.shape[0]),
                )
            ):
                return False
        return (
            self.experts.moe_config.skip_final_all_reduce
            and self._shared_in_combine_layer()
        )

    def _shared_in_combine_layer(self) -> bool:
        """`_shared_in_combine`'s conditions that hold for the layer's life
        (skip_final_all_reduce is set only while an SP step traces)."""
        if not envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE or not envs.TPU_MOE_TC_COMBINE:
            return False
        runner = self.experts
        down = self.shared_experts.down_proj
        qm = runner.routed_experts.quant_method
        return (
            getattr(qm, "shared_in_combine_supported", None) is not None
            and qm.shared_in_combine_supported()
            and runner.routed_scaling_factor == 1.0
            and down.weight.dtype == torch.float8_e4m3fn
            and getattr(down, "weight_scale", None) is not None
            and down.weight_scale.dim() == 1
            and getattr(down, "bias", None) is None
        )

    def _forward_shared_in_combine(
        self,
        hidden_states: torch.Tensor | None,
        router_logits: torch.Tensor | None,
        rows: tuple[torch.Tensor, torch.Tensor] | None = None,
        route: GatherRoute | None = None,
        reduce_scatter=None,
    ) -> torch.Tensor:
        """The runner's unreduced shared + routed sum, with the shared
        down_proj run inside the TensorCore combine (same roundings).
        ``rows``: the e4m3 rows of TPU_MINIMAX_M3_SP_E4M3_SHARED, which the
        shared gate_up contracts as the runner's shared expert would.
        ``route``: `route_before_gather`'s, in place of ``router_logits``; the
        routed experts then take the e4m3 ``rows`` as well (``hidden_states``
        None; `fused_moe_func`'s ``hidden_scale``)."""
        routed = self.experts.routed_experts
        assert route is None or route.local_shared is None, (
            "gather the picks and run GatherRoute.with_local_shared first"
        )
        if route is not None and route.residual is not None:
            # TPU_MINIMAX_M3_SP_LOCAL_SHARED: the routed experts alone.
            q8, row_scale = rows
            return routed.quant_method.apply_monolithic_rows(
                routed, q8, row_scale, picks=(route.weights, route.ids)
            )
        if route is not None:
            if rows[0].dtype == torch.int32:
                act = self.shared_experts.words_activation(rows, route.shared_gate_up)
            else:
                act = self.shared_experts.activation(rows, route.shared_gate_up)
            q8, row_scale = rows
            return routed.quant_method.apply_monolithic_shared(
                routed,
                q8,
                None,
                act,
                *route.shared_down,
                picks=(route.weights, route.ids),
                reduce_scatter=reduce_scatter,
                x_scale=row_scale,
            )
        down = self.shared_experts.down_proj
        act = self.shared_experts.activation(hidden_states if rows is None else rows)
        # Consume the shared down_proj weight and scale here, right after the
        # shared gate_up, as the runner's shared expert does. vLLM's
        # split_graph orders a subgraph's inputs by first use; left to the
        # combine op, these two would come after the routed experts' weights,
        # and the warmup's shape-variant traces (this path only exists in the
        # >= SHARED_IN_COMBINE_MIN_TOKENS trace) would take their inputs in a
        # different order than the small-bucket trace, which refuses the
        # bucket hand-over (ShapeSpecializationError at startup). The views
        # are free.
        down_w = sp_o_proj.local_weight(down)
        shared_w = down_w.view(down_w.shape)
        shared_scale = down.weight_scale.view(down.weight_scale.shape)
        return routed.quant_method.apply_monolithic_shared(
            routed,
            hidden_states,
            router_logits,
            act,
            shared_w,
            shared_scale,
        )


def _slot_routing(
    routed: nn.Module, router_logits: torch.Tensor, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(gating [T, slots], slot ids [T, K]) for the fused EP kernel from the
    router's logits [T, E] and picks [T, K]: under redundant experts
    (`moe_redundant`) each rank's slots are its native experts then its
    replica slots; these picks go to the native copies, so the replica
    columns get -inf."""
    native = moe_redundant.native_experts(routed)
    slots = routed.w13_weight.shape[0]
    if native is None or native == slots:
        return router_logits, ids.to(torch.int32)
    tokens, experts = router_logits.shape
    ep = experts // native
    gating = nn.functional.pad(
        router_logits.view(tokens, ep, native),
        (0, slots - native),
        value=float("-inf"),
    ).view(tokens, ep * slots)
    ids = ids.to(torch.int32)
    return gating, (ids // native) * slots + ids % native


def _has_replicas(routed: nn.Module) -> bool:
    native = moe_redundant.native_experts(routed)
    return native is not None and native != routed.w13_weight.shape[0]


def _split_slot_routing(
    routed: nn.Module, router_logits: torch.Tensor, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_slot_routing` with the served replica split (`moe_redundant.splits`):
    the step's picks are gathered (16 KiB a rank at 1024 rows), every rank
    runs the same split of the hot experts' routes over their copies on all
    of them and remaps its own rows (`moe_redundant.split_rows`). A replica
    slot's gating column is its expert's logit, so the kernel's weights at
    the picks are the native ones."""
    ranks = get_tp_group().ranks
    t, k = ids.shape
    mine = pallas_all_reduce.armed_rank(ranks)
    own_ids = ids.to(torch.int32)
    # A padded row's routes count no load, as the served path's zero weights
    # make them (fused_moe_ep_sp's padding mask makes them route nowhere in
    # the kernel): -1 before the gather, in every rank's copy alike.
    if envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS:
        is_padding = token_padding.local_padding_mask(t * len(ranks))
        if is_padding is not None:
            is_padding = (
                is_padding.view(-1, t)
                .to(torch.int32)
                .index_select(0, mine.view(-1).long())
                .view(t, 1)
            )
            no_route = torch.full_like(own_ids, -1)
            own_ids = torch.where(is_padding != 0, no_route, own_ids)
    # One row of t * k picks a rank: the gather lands [ep, t * k], with no
    # [T, k] layout (k live lanes in each 128-lane row) on either side.
    row = own_ids.view(1, t * k)
    all_ids = None
    if envs.TPU_TP_PALLAS_SMALL_ALL_GATHER:
        all_ids = pallas_all_reduce.all_gather_small(ranks, row)
    if all_ids is None:
        all_ids = tensor_model_parallel_all_gather(row, 0)
    physical = moe_redundant.split_rows(routed, all_ids, own_ids, mine)
    # A padded row's -1 keeps its native slot, in range for the kernel.
    _, native_ids = _slot_routing(routed, router_logits, ids)
    slot_ids = torch.where(physical >= 0, physical.to(torch.int32), native_ids)
    owner, empty = routed._sp_ep_slot_owner
    device = router_logits.device
    gating = router_logits.index_select(1, torch.tensor(owner, device=device))
    if empty is not None:  # replica slots holding no expert
        gating = gating.masked_fill(torch.tensor(empty, device=device), float("-inf"))
    return gating, slot_ids


def _slot_owner(
    routed: nn.Module,
) -> tuple[tuple[int, ...], tuple[bool, ...] | None]:
    """(the logical expert each physical slot holds, 0 for an empty slot;
    which slots are empty, None when none is) of a layer's replica
    placement, for `_split_slot_routing`'s gating columns."""
    owner = routed._rx_plan.physical_to_logical()
    empty = tuple(e < 0 for e in owner)
    return tuple(max(e, 0) for e in owner), empty if any(empty) else None


def arm_sp_ep(model: nn.Module) -> int:
    """TPU_MINIMAX_M3_SP_EP_MOE: build every MoE layer's fused EP op for SP
    steps (`MiniMaxM3MoE.arm_sp_ep`); returns the count."""
    layers = [m for m in model.modules() if isinstance(m, MiniMaxM3MoE)]
    count = sum(layer.arm_sp_ep() for layer in layers)
    logger.info(
        "TPU_MINIMAX_M3_SP_EP_MOE: fused EP SP MoE armed on %d of %d MoE layers "
        "(steps of >= %d tokens)",
        count,
        len(layers),
        envs.TPU_MINIMAX_M3_SP_EP_MOE_MIN_TOKENS,
    )
    return count


def arm_combine_rs(model: nn.Module) -> int:
    """TPU_MINIMAX_M3_COMBINE_RS: build every qualifying MoE layer's fused
    combine reduce-scatter op (`MiniMaxM3MoE.arm_combine_rs`); returns the
    count. Needs qar_reduce_scatter armed on the TP group
    (`pallas_all_reduce.arm`, TPU_MINIMAX_M3_SP_QRS)."""
    from vllm.distributed import get_tp_group

    layers = [m for m in model.modules() if isinstance(m, MiniMaxM3MoE)]
    if not layers:
        return 0
    armed = pallas_all_reduce.armed_for(get_tp_group().ranks)
    if armed is None or armed.qrs_tab is None:
        logger.info(
            "TPU_MINIMAX_M3_COMBINE_RS not armed: qar_reduce_scatter is not armed "
            "on the TP group (TPU_MINIMAX_M3_SP_QRS)"
        )
        return 0
    count = sum(layer.arm_combine_rs(armed) for layer in layers)
    logger.info(
        "TPU_MINIMAX_M3_COMBINE_RS: fused combine reduce-scatter armed on %d of %d "
        "MoE layers",
        count,
        len(layers),
    )
    return count
