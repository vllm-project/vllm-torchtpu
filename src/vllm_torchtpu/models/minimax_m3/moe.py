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

import torch
from torch import nn
from transformers import PreTrainedConfig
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
from vllm_torchtpu.kernels.megablox import tc_combine
from vllm_torchtpu.layers.adapter import fused_moe_ep, moe_permute, moe_routing
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import sp_local_shared
from vllm_torchtpu.models.minimax_m3.kernels import e4m3_words_matmul

logger = init_logger(__name__)

# A bf16 copy of the router weight, registered on the gate by
# models/minimax_m3/mega_moe.py (TPU_MINIMAX_M3_MEGA_MOE_OPTS=gate_bf16) on the
# layers Kernel A runs on, so both of the layer's decode subgraphs read the same
# tensor.
ROUTER_BF16 = "_router_w_bf16"

# The checkpoint config may omit swiglu_beta; SwiGLU-OAI's up-bias is 1.
_DEFAULT_SWIGLU_BETA = 1.0

# An SP step's gathered rows: bf16, or e4m3 with per-row f32 scales [T, 1]. The
# e4m3 rows may come as int32 words [T / 4, H] (`MiniMaxM3MoE.gathers_words`).
Rows = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
# (weights, logical expert ids, padded rows' weights already zero)
Routing = tuple[torch.Tensor, torch.Tensor, bool]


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
        self.swiglu = swiglu_params(config)
        limit, alpha, beta = self.swiglu
        self.act_fn = SiluAndMulWithClamp(swiglu_limit=limit, alpha=alpha, beta=beta)

    def forward(self, x: Rows | list[Rows]) -> torch.Tensor:
        """``x`` may come as e4m3 rows with per-row f32 scales (an SP step's
        e4m3 all-gather), which gate_up_proj contracts as e4m3, or as a list
        of such gathered row pieces, joined in order."""
        x, _ = self.down_proj(self.activation(x))
        return x

    def activation(self, x: Rows | list[Rows]) -> torch.Tensor:
        """``act_fn(gate_up_proj(x))``: the down projection's input."""
        x = cat_rows(x)
        if isinstance(x, tuple) and x[0].dtype == torch.int32:
            # e4m3 row words (`MiniMaxM3MoE.gathers_words`).
            gate_up = self.gate_up_proj.quant_method.apply_e4m3_words(
                self.gate_up_proj, *x
            )
        elif isinstance(x, tuple):
            e4m3_apply = getattr(self.gate_up_proj.quant_method, "apply_e4m3_rows", None)
            if e4m3_apply is None:
                gate_up, _ = self.gate_up_proj((x[0].float() * x[1]).to(torch.bfloat16))
            else:
                # gate_up_proj is bias-free and keeps the linear's forward = apply.
                gate_up = e4m3_apply(self.gate_up_proj, *x)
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
        # Set by `arm_combine_rs` once this layer's fused combine
        # reduce-scatter ops are built: (local expert slots, native experts,
        # shared Ks, shared down weight dtype).
        self._combine_rs_shape: tuple | None = None
        # Set by `arm_sp_ep`: (the fused EP op SP steps run, the layer's
        # native experts and expert slots per rank) (`sp_ep`).
        self._sp_ep: tuple | None = None

    def forward(
        self,
        hidden_states: Rows | list[Rows],
        routing: Callable[[], Routing] | None = None,
        reduce_scatter=None,
    ) -> torch.Tensor:
        """``hidden_states`` may come as e4m3 rows with per-row f32 scales (an
        SP step's e4m3 all-gather): the router and the experts (shared expert
        included) take them dequantized to bf16. An SP step with row pieces
        (TPU_MINIMAX_M3_SP_FFN_PIECES) hands the gathered pieces as a list
        (`_join_pieces`). ``routing``: makes these rows' routing decision
        from `route_rows` on the rows' shards (TPU_MINIMAX_M3_SP_LOCAL_ROUTE,
        e4m3 rows on a step where `local_route_applies`); the router does not
        run on the rows. ``reduce_scatter``: `combine_rs_armed`'s record for
        this step: the output is then this rank's TP reduce-scattered rows of
        the sum (TPU_MINIMAX_M3_COMBINE_RS)."""
        if routing is not None:
            q8, row_scale = hidden_states
            return self._forward_shared_in_combine(
                # Row words (`gathers_words`) have no bf16 form; with the
                # routing made, the experts read only the rows.
                q8 if q8.dtype == torch.int32 else _dequant(hidden_states),
                None,
                (q8, row_scale) if envs.TPU_MINIMAX_M3_SP_E4M3_SHARED else None,
                (q8, row_scale) if envs.TPU_MOE_SP_E4M3_LHS else None,
                routing,
                reduce_scatter,
            )
        rows = None
        # The e4m3 rows the routed experts take (TPU_MOE_SP_E4M3_LHS).
        routed_rows = None
        router_logits = None
        if isinstance(hidden_states, list):
            hidden_states, e4m3, router_logits = self._join_pieces(hidden_states)
            if envs.TPU_MINIMAX_M3_SP_E4M3_SHARED:
                rows = e4m3
            if envs.TPU_MOE_SP_E4M3_LHS:
                routed_rows = e4m3
        elif isinstance(hidden_states, tuple):
            q8, row_scale = hidden_states
            hidden_states = (q8.float() * row_scale).to(torch.bfloat16)
            if envs.TPU_MINIMAX_M3_SP_E4M3_SHARED:
                rows = (q8, row_scale)
            if envs.TPU_MOE_SP_E4M3_LHS:
                routed_rows = (q8, row_scale)
        if router_logits is None:
            router_logits = self._router_logits(hidden_states)
        if self._shared_in_combine(hidden_states.shape[0]):
            return self._forward_shared_in_combine(
                hidden_states, router_logits, rows, routed_rows,
                reduce_scatter=reduce_scatter,
            )
        if reduce_scatter is not None:
            raise ValueError(
                "the fused combine reduce-scatter needs the shared-in-combine path"
            )
        if rows is None:
            return self.experts(hidden_states=hidden_states, router_logits=router_logits)
        # The shared expert runs inside the MoE runner on hidden_states; hand
        # it the e4m3 rows for the duration of this call.
        self.shared_experts.__dict__["_e4m3_rows"] = rows
        try:
            return self.experts(hidden_states=hidden_states, router_logits=router_logits)
        finally:
            self.shared_experts.__dict__.pop("_e4m3_rows", None)

    def local_route_applies(self, num_tokens: int) -> bool:
        """Whether a step of ``num_tokens`` gathered rows may take its routing
        from `route_rows` on the rows' shards (TPU_MINIMAX_M3_SP_LOCAL_ROUTE):
        the TensorCore-combine path, whose routed experts split the routing
        decision from its physical slot ids (route_select / route_physical:
        the NVFP4 method today; others keep routing the gathered rows)."""
        qm = self.experts.routed_experts.quant_method
        return (
            envs.TPU_MINIMAX_M3_SP_LOCAL_ROUTE
            and self._shared_in_combine(num_tokens)
            and hasattr(qm, "route_select")
        )

    def gathers_words(self, num_tokens: int) -> bool:
        """Whether a step of ``num_tokens`` that takes `route_rows` gathers its
        e4m3 rows as int32 words [T / 4, H] (TPU_MINIMAX_M3_SP_FFN_WORDS): the
        routed experts' SparseCore permute reads them without the relayout an
        8-bit array takes there, and the shared expert's gate_up reads them
        by `apply_e4m3_words`. Both must take the rows as e4m3 (the step has
        no bf16 form of them): the routed method's `e4m3_rows_ready` (layer
        conditions) and `fused_moe_gmm.e4m3_lhs_step` (step conditions, with the
        one-hot threshold's bound and the dual-layout cap counted whether or
        not the layer has one). Reads no tensor: a trace's graph inputs
        follow first use."""
        from vllm_torchtpu.layers.core import fused_moe_gmm

        gate_up = self.shared_experts.gate_up_proj
        routed = self.experts.routed_experts
        rows_ready = getattr(routed.quant_method, "e4m3_rows_ready", None)
        onehot = fused_moe_gmm.onehot_permute_threshold_bound()
        return bool(
            envs.TPU_MINIMAX_M3_SP_FFN_WORDS
            and envs.TPU_MINIMAX_M3_SP_E4M3_SHARED
            and envs.TPU_MOE_SP_E4M3_LHS
            and self.local_route_applies(num_tokens)
            and rows_ready is not None
            and rows_ready(routed, gate_up.input_size)
            and fused_moe_gmm.e4m3_lhs_step(
                num_tokens,
                self.experts.moe_config.experts_per_token,
                use_sparse_core=envs.USE_MOE_SPARSE_CORE,
                onehot_moe_permute_threshold=onehot,
                dual=True,
            )
            and hasattr(gate_up.quant_method, "apply_e4m3_words")
            and gate_up.weight.dtype == torch.float8_e4m3fn
            and e4m3_words_matmul.supported(
                num_tokens, gate_up.input_size, gate_up.output_size_per_partition
            )
        )

    def route_rows(self, rows: Rows) -> Callable[[], Routing]:
        """The routing decision of ``rows``, as `forward` makes it on the same
        rows: row-local, so routing each rank's shard and all-gathering the
        result gives the gathered rows' routing bit for bit. The router logits
        are taken now and the decision (correction bias, padding mask) when
        the returned call runs, which `_forward_shared_in_combine` does after
        the shared expert's reads: see there."""
        x = _dequant(rows)
        logits = self._router_logits(x)
        routed = self.experts.routed_experts
        return lambda: routed.quant_method.route_select(routed, x, logits)

    def _router_logits(self, x: torch.Tensor) -> torch.Tensor:
        """f32 router logits. With the bf16 router copy (ROUTER_BF16) the f32
        matmul reads it widened to f32: a TPU f32 matmul at default precision
        rounds both operands to bf16 (torch_tpu precision docs), so these are
        the bits of the f32 weight's GateLinear (tier 6: x in f32, F.linear)."""
        w16 = self.gate._buffers.get(ROUTER_BF16)
        if w16 is None:
            logits = self.gate(x)[0]
        else:
            logits = torch.nn.functional.linear(
                x.to(torch.float32), w16.to(torch.float32)
            )
        if self._sp_ep is not None:
            # TPU_MINIMAX_M3_SP_EP_MOE: the shared expert's two weight sets
            # are first read here in every trace (`sp_local_shared.order_reads`).
            logits = sp_local_shared.order_reads(self.shared_experts, logits)
        return logits

    def _join_pieces(
        self, pieces: list[Rows]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor]:
        """An SP step's gathered row pieces (piece-major rows; the layer sets
        their padding mask, model.py `_ffn_sp`) as (bf16 rows, the e4m3 rows
        for TPU_MINIMAX_M3_SP_E4M3_SHARED / TPU_MOE_SP_E4M3_LHS or None,
        router logits). Each piece
        is dequantized and routed on its own, so that work can start on a
        piece while the next one lands; every step is row-local (same bits
        as one block). This is the hook where the whole MoE sees the pieces:
        an op that wants them separately can take ``pieces`` here."""
        rows_bf16 = [_dequant(p) for p in pieces]
        router_logits = torch.cat([self._router_logits(x) for x in rows_bf16])
        hidden_states = torch.cat(rows_bf16)
        rows = None
        if (
            envs.TPU_MINIMAX_M3_SP_E4M3_SHARED or envs.TPU_MOE_SP_E4M3_LHS
        ) and isinstance(pieces[0], tuple):
            rows = cat_rows(pieces)
        return hidden_states, rows, router_logits

    def _shared_in_combine(self, num_tokens: int) -> bool:
        """TPU_MINIMAX_M3_SHARED_IN_COMBINE on a step whose layer reduces the
        MoE output itself (SP steps: the runner would return shared + routed
        unreduced), with the plain GMM path, routing weights carrying the
        routed scale, an e4m3 per-channel shared down_proj, and a token count
        the TensorCore combine tiles (other steps keep the runner's graph)."""
        if (
            num_tokens % tc_combine.TOKEN_BLOCK
            or num_tokens < envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS
        ):
            return False
        runner = self.experts
        if not runner.moe_config.skip_final_all_reduce:
            return False
        from vllm_torchtpu.layers.adapter import moe_tp_only

        if moe_tp_only.ENABLED and moe_tp_only.handles(runner.routed_experts, num_tokens,
                                                       runner.moe_config.experts_per_token):
            return False  # TPU_MOE_EXPERT_LAYOUT tp / dual decode: the TP copy (no TensorCore combine)
        return self._shared_in_combine_layer()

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
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        rows: tuple[torch.Tensor, torch.Tensor] | None = None,
        routed_rows: tuple[torch.Tensor, torch.Tensor] | None = None,
        routing: Callable[[], Routing] | None = None,
        reduce_scatter=None,
    ) -> torch.Tensor:
        """The runner's unreduced shared + routed sum, with the shared
        down_proj run inside the TensorCore combine (same roundings).
        ``rows``: the e4m3 rows of TPU_MINIMAX_M3_SP_E4M3_SHARED, which the
        shared gate_up contracts as the runner's shared expert would.
        ``routed_rows``: the same e4m3 rows for the routed experts
        (TPU_MOE_SP_E4M3_LHS); activations only, so the subgraph's
        parameter order is unchanged. ``routing``: `route_rows`' decision
        in place of ``router_logits`` (None), made by calling it."""
        from vllm_torchtpu.layers.adapter import mkb_layout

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
        shared_w, shared_scale = mkb_layout.shared_down_operands(down)
        shared_w = shared_w.view(shared_w.shape)
        shared_scale = shared_scale.view(shared_scale.shape)
        # The local routing decision reads the correction bias and the padding
        # mask: after the shared expert's operands, as the served decode trace
        # reads them (a bias read ahead of the shared gate_up weight failed
        # c48's startup with ShapeSpecializationError).
        decided = None if routing is None else routing()
        routed = self.experts.routed_experts
        return routed.quant_method.apply_monolithic_shared(
            routed,
            hidden_states,
            router_logits,
            act,
            shared_w,
            shared_scale,
            **({} if routed_rows is None else {"rows": routed_rows}),
            **({} if decided is None else {"routing": decided}),
            **({} if reduce_scatter is None else {"reduce_scatter": reduce_scatter}),
        )

    def arm_combine_rs(self, armed) -> bool:
        """Build this layer's fused combine reduce-scatter ops over the armed
        qar_reduce_scatter record ``armed`` (`pallas_all_reduce.arm`) when
        the layer runs the shared-in-combine TensorCore combine with expert
        parallelism; returns whether it did."""
        from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant

        routed = self.experts.routed_experts
        if not self._shared_in_combine_layer() or routed._experts_start is None:
            return False
        qm = routed.quant_method
        if not hasattr(qm, "prebuild_shared_rs"):
            return False
        qm.prebuild_shared_rs(routed, armed, envs.TPU_MINIMAX_M3_SP_QRS_PARTS)
        # The slot count from w13 ([E, ...], or the MK backbone's [L, E, ...]
        # stack: restacking drops routed.w13_weight).
        w13 = mkb_layout.ep_operands(routed)[0]
        shared_w, _ = mkb_layout.shared_down_operands(self.shared_experts.down_proj)
        self._combine_rs_shape = (
            int(w13.shape[-3]),
            moe_redundant.native_experts(routed),
            int(shared_w.shape[-2]),
            shared_w.dtype,
        )
        return True

    def arm_sp_ep(self) -> str | None:
        """TPU_MINIMAX_M3_SP_EP_MOE, outside a traced forward: replicate the
        shared expert (`sp_local_shared.prepare`) and build the fused EP op
        `sp_ep` runs; returns why not (the layer then keeps its SP path)."""
        from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant

        routed = self.experts.routed_experts
        if not self._shared_in_combine_layer():
            return "not a shared-in-combine layer (TPU_MINIMAX_M3_SHARED_IN_COMBINE)"
        if routed._experts_start is None:
            return "no expert parallelism"
        if getattr(routed, "_perm_logical_to_physical", None) is not None and not (
            getattr(routed, "_perm_router", False)
        ):
            # A permuted layer whose router still emits logical ids would
            # need the per-step id gather (`moe_permute.to_physical`).
            return "the router emits logical ids of a permuted layer"
        op = fused_moe_ep.prebuild_fused_moe_ep_sp(
            routed, routed.quant_method._tpu_activation_str
        )
        if op is None:
            return "prebuild_fused_moe_ep_sp refused (logged above)"
        why = sp_local_shared.prepare(self.shared_experts, self.shared_experts.swiglu)
        if why is not None:
            return f"the shared expert cannot be replicated: {why}"
        slots = int(mkb_layout.ep_operands(routed)[0].shape[-3])
        native = moe_redundant.native_experts(routed) or slots
        self._sp_ep = (op, native, slots)
        return None

    def sp_ep_applies(self, num_tokens: int, num_rows: int) -> bool:
        """Whether an SP step of ``num_tokens`` (``num_rows`` per rank) runs
        `sp_ep`. Reads no tensor."""
        return (
            self._sp_ep is not None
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
        sum) for this rank's own rows of an SP step (`sp_ep_applies`), from
        its e4m3 rows ``q8`` [T / TP, H], their f32 scales [T / TP, 1] and the
        same rows as the fused EP kernel gathers them, ``ep_rows``
        [T / TP, H / 128, 128] (`sp_norm.ep_rows_shape`). The shared expert
        runs on these rows from its replicated copy (`sp_local_shared`), and
        the fused EP kernel computes the routed sum where the experts live
        and returns each row to its owner: no FFN row all-gather, combine or
        output reduce-scatter.

        Routing is the step's own (`moe_routing.route` on these rows, as
        TPU_MINIMAX_M3_SP_LOCAL_ROUTE routes them); every pick goes to the
        expert's native slot, as `moe_redundant.to_physical` sends a step of
        more than its MAX_ROUTES routes."""
        op, native, slots = self._sp_ep
        routed = self.experts.routed_experts
        x = _dequant((q8, row_scale))
        router_logits = self._router_logits(x)
        residual = sp_local_shared.shared_residual(
            self.shared_experts, q8, row_scale, residual
        )
        _, ids = moe_routing.route(routed, x, router_logits)
        gating, slot_ids = _slot_routing(router_logits, ids, native, slots)
        return residual, fused_moe_ep.fused_moe_ep_sp(
            op, routed, ep_rows, row_scale, gating, slot_ids
        )

    def combine_rs_armed(self, num_tokens: int, hidden: int, tp_ranks):
        """The armed qar_reduce_scatter record (`pallas_all_reduce`) when this
        layer's SP step of ``num_tokens`` gathered rows runs its combine
        fused with the TP row reduce-scatter of its output (`arm_combine_rs`,
        `fused_moe_gmm.combine_rs_applies`): pass it to `forward` as
        ``reduce_scatter``, which then returns reduced rows. Else None (the
        step keeps the combine and the reduce-scatter op).

        The fused op returns what the reduce-scatter op returns for this
        step: qrs_applies holds, so that op runs qar_reduce_scatter."""
        import jax.numpy as jnp

        from vllm_torchtpu.layers.core.fused_moe_gmm import combine_rs_applies

        if self._combine_rs_shape is None or not self._shared_in_combine(num_tokens):
            return None
        armed = pallas_all_reduce.qrs_armed_for(tp_ranks, num_tokens, hidden)
        if armed is None:
            return None
        slots, native, shared_k, w_dtype = self._combine_rs_shape
        if not combine_rs_applies(
            num_tokens,
            hidden,
            self.experts.moe_config.experts_per_token,
            slots,
            native,
            shared_k,
            jnp.float8_e4m3fn if w_dtype == torch.float8_e4m3fn else jnp.bfloat16,
            envs.TPU_MINIMAX_M3_SP_QRS_PARTS,
        ):
            return None
        return armed


def _slot_routing(
    router_logits: torch.Tensor, ids: torch.Tensor, native: int, slots: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(gating [T, EP * slots], slot ids [T, K]) for the fused EP kernel from
    the router's logits [T, EP * native] and picks [T, K] (physical expert
    ids): under redundant experts (`moe_redundant`) each rank's slots are its
    native experts then its replica slots; the picks go to the native
    copies, so the replica columns get -inf."""
    ids = ids.to(torch.int32)
    if native == slots:
        return router_logits, ids
    tokens, experts = router_logits.shape
    ep = experts // native
    gating = nn.functional.pad(
        router_logits.view(tokens, ep, native),
        (0, slots - native),
        value=float("-inf"),
    ).view(tokens, ep * slots)
    return gating, (ids // native) * slots + ids % native


def _sp_ep_refusal() -> str | None:
    """Why no layer may arm the fused EP SP step, from the serve flags."""
    if not sp_local_shared.enabled():
        return "needs TPU_MINIMAX_M3_SP_LOCAL_SHARED"
    # The step quantizes the FFN rows to e4m3 for the router, the shared and
    # the routed experts: it stands in for the e4m3-gather path, which reads
    # them so too (`MiniMaxM3DecoderLayer._ffn_sp`).
    unset = [
        name
        for name, on in (
            ("TPU_MINIMAX_M3_SP_FP8_GATHER", envs.TPU_MINIMAX_M3_SP_FP8_GATHER),
            ("TPU_MINIMAX_M3_SP_E4M3_QKV", envs.TPU_MINIMAX_M3_SP_E4M3_QKV),
            ("TPU_MINIMAX_M3_SP_E4M3_SHARED", envs.TPU_MINIMAX_M3_SP_E4M3_SHARED),
        )
        if not on
    ]
    if unset:
        return f"needs the e4m3 FFN gather ({', '.join(unset)})"
    kernel_a = envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS > 0
    if kernel_a and not envs.TPU_MINIMAX_M3_MK_BACKBONE:
        # Kernel A reads the shared expert's shards without the router
        # logits' first read (`sp_local_shared.order_reads`); only the MK
        # backbone's anchor would then order the copy's buffers.
        return "Kernel A (TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS) without the MK backbone"
    return None


def arm_sp_ep(model: nn.Module) -> int:
    """TPU_MINIMAX_M3_SP_EP_MOE: arm every MoE layer's fused EP SP step
    (`MiniMaxM3MoE.arm_sp_ep`), logging why for the layers it refuses;
    returns the count armed. Needs TPU_MINIMAX_M3_SP_LOCAL_SHARED."""
    layers = [m for m in model.modules() if isinstance(m, MiniMaxM3MoE)]
    if not layers:
        return 0
    why = _sp_ep_refusal()
    if why is not None:
        logger.warning("TPU_MINIMAX_M3_SP_EP_MOE not armed: %s", why)
        return 0
    refused: dict[str, int] = {}
    for layer in layers:
        why = layer.arm_sp_ep()
        if why is not None:
            refused[why] = refused.get(why, 0) + 1
    count = len(layers) - sum(refused.values())
    if refused:
        logger.warning(
            "TPU_MINIMAX_M3_SP_EP_MOE refused on %d of %d MoE layers: %s",
            len(layers) - count,
            len(layers),
            refused,
        )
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
    combine reduce-scatter ops (`MiniMaxM3MoE.arm_combine_rs`); returns the
    count. Needs qar_reduce_scatter armed on the TP group
    (`pallas_all_reduce.arm`, TPU_MINIMAX_M3_SP_QRS)."""
    from vllm.distributed import get_tp_group

    layers = [m for m in model.modules() if isinstance(m, MiniMaxM3MoE)]
    if not layers:
        return 0
    armed = pallas_all_reduce.armed_for(get_tp_group().ranks)
    if armed is None or armed.qrs_tab is None:
        logger.warning(
            "TPU_MINIMAX_M3_COMBINE_RS not armed: qar_reduce_scatter is not armed "
            "on the TP group (TPU_MINIMAX_M3_SP_QRS)"
        )
        return 0
    count = sum(layer.arm_combine_rs(armed) for layer in layers)
    logger.info(
        "TPU_MINIMAX_M3_COMBINE_RS: fused combine reduce-scatter armed on %d of %d "
        "MoE layers (%d row parts)",
        count,
        len(layers),
        envs.TPU_MINIMAX_M3_SP_QRS_PARTS,
    )
    return count
