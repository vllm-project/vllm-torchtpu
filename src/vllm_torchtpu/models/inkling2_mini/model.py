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
"""Inkling2LoopForConditionalGeneration: thinkingmachines/Inkling-2-Mini.

Follows transformers' ``modeling_inkling2_loop.py`` numerics (non-loop
pieces: ``modeling_inkling2.py``). Per decoder layer ``i``:

    in    = h                          if i == 0
          = attn_res(blocks, h)        else (1 query; 3 on global layers:
                                             separate q / k / v inputs)
    a     = attn_sconv(attention(norm(in)))
    if i % n_layers_per_attn_res_block == 0:  blocks += [h]; partial = a
    else:                                      partial = h + a
    h'    = partial + mlp_sconv(moe(mlp_norm(attn_res(blocks, partial))))

with no RoPE: positions enter through a relative position bias, the short
convolutions of k, v and both sublayer outputs, and (global layers only) a
log scaling of q and of the relative states.

The loop: the core layers ``[core_start, core_end)`` run ``num_passes``
times with shared weights. Every pass restarts from the prelude's ``(h,
blocks)``; pass ``p >= 1`` gates the attention (q, k, v) and MoE inputs of
each core layer with messages read from the previous pass (its blocks past
the first core block, and its last hidden state). Each layer visit (48 for
Mini) owns its KV cache and conv states (``Inkling2VisitCaches``), named by
the visit index so vLLM binds one cache per visit.

Attention runs the Pallas kernel of ``kernels/rel_sink_attention.py`` (through
``ops.attention``) over the KV cache of a stock ``Attention`` layer, which only
owns that cache. Vision tower and MTP weights are skipped.
"""

from __future__ import annotations

import contextlib
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple, cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.utils import maybe_prefix
from vllm.model_executor.utils import set_weight_attrs
from vllm.v1.attention.backend import AttentionType

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import bucket_filter
from vllm_torchtpu.distributed.collectives import all_to_all
from vllm_torchtpu.distributed.ep_mesh import device_sorted_group
from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
    optimization_barrier_op,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.moe_hierarchical import expert_tp_parallel_config
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

from . import (
    expert_rebalance,
    variants,  # noqa: F401  (the supported variants)
)
from .conv_state import (
    ConvChain,
    ConvStream,
    Inkling2ConvState,
    PendingPieces,
    PieceRows,
    SortedRows,
    conv_state_shape,
    runtime_metadata,
)
from .hf_config import Inkling2LoopTextConfig
from .ops import all_reduce, attention, attn_res, head_exchange, q_rel_sink
from .ops.lm_head import Inkling2LMHeadMethod, fp32_accumulate_matmul_nt
from .quant import Inkling2Mxfp8MoEMethod, ring_replicated_experts

WeightLoader = Callable[[torch.Tensor, torch.Tensor], None]
# The message gates of a core layer, in message order (checkpoint names:
# controllers.{attn,k,v,mlp}).
MESSAGE_KINDS = ("q", "k", "v", "mlp")


def _config(vllm_config: VllmConfig) -> Inkling2LoopTextConfig:
    config = vllm_config.model_config.hf_text_config
    if not isinstance(config, Inkling2LoopTextConfig):
        raise TypeError(
            f"Inkling2 loop models need the TPU Inkling2LoopTextConfig; got "
            f"{type(config).__qualname__} (see register_inkling2_loop_hf_config)."
        )
    return config


def _local_kv_heads(config: Inkling2LoopTextConfig) -> int:
    return max(1, config.num_key_value_heads // get_tensor_model_parallel_world_size())


def _sorted_moe_rows_group() -> tuple[Any, tuple[int, ...]] | None:
    """The device-sorted TP group a sequence-parallel step's MoE gathers and
    sums its rows over (``device_sorted_group``), or None to keep rank order.

    XLA's SparseCore all-gather and reduce-scatter take their faster
    algorithms only over device-id ordered groups, and on tpu7x hosts rank
    order is not device-id order. Kept in rank order: where the two agree;
    where the TP group is not the whole world (``new_group`` is collective
    over the world, and here builds one group's copy only); and under
    TPU_MOE_SKIP_PADDED_TOKENS, whose padding mask is in rank order."""
    tp_group = get_tp_group()
    if envs.TPU_MOE_SKIP_PADDED_TOKENS or tp_group.world_size != (
        torch.distributed.get_world_size()
    ):
        return None
    device_ids = get_cp_group_layout(tp_group).device_ids
    if list(device_ids) == sorted(device_ids):
        return None
    return device_sorted_group(tp_group)


class TokenShard:
    """A sequence-parallel step: between the TP projections every rank keeps
    only its rows ``[rank * T / size, (rank + 1) * T / size)`` of the residual
    stream, so the row-wise work (attention residuals, norms, output convs)
    runs on ``1 / size`` of the rows. ``rank`` is a 1-element int32 tensor, so
    every rank traces the same graph. With ``sorted_rows`` the MoE gathers its
    rows (and routes) over that device-sorted group, so they come out in its
    block order, and sums them back over it."""

    def __init__(
        self,
        num_tokens: int | torch.SymInt,
        rank: torch.Tensor,
        size: int,
        sorted_rows: SortedRows | None = None,
    ) -> None:
        # Equal shards: the token count divides by the ranks.
        torch._check(num_tokens % size == 0)
        self.num_tokens = num_tokens
        self.rank = rank
        self.size = size
        self.sorted_rows = sorted_rows

    def split(self, x: torch.Tensor) -> torch.Tensor:
        return dense_sequence_parallel.slice_token_shard(
            x, self.num_tokens, self.rank, self.size
        )

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        return dense_sequence_parallel.all_gather_tokens(x, self.num_tokens)

    def gather_moe(self, x: torch.Tensor) -> torch.Tensor:
        """``gather`` of the MoE's rows: in ``sorted_rows``' block order when
        there is one."""
        if self.sorted_rows is None:
            return self.gather(x)
        # The narrow only carries the symbolic token count, as in `gather`.
        return self.sorted_rows.gather(x).narrow(0, 0, self.num_tokens)

    def gather_moe_packed(self, x: torch.Tensor) -> torch.Tensor:
        """``gather_moe`` of bf16 rows packed as int32 column halves
        (``ragged_gather_v2.pack_row_halves``): the SparseCore dispatch reads
        the gathered 32-bit rows in the tiling the collective leaves them in,
        where gathered bf16 rows take a relayout copy first."""
        # The layout must match ragged_gather_v2.pack_row_halves bit for bit.
        u = x.view(torch.int16).to(torch.int32)
        half = x.shape[1] // 2
        return self.gather_moe((u[:, :half] & 0xFFFF) | (u[:, half:] << 16))

    def gather_routes(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-gathers the shards' MoE routes in one collective (``gather_moe``,
        so they line up with the rows): the weights' fp32 bits ride beside the
        int32 expert ids, so both arrive exact."""
        topk = topk_ids.shape[-1]
        packed = torch.cat(
            [topk_ids.to(torch.int32), topk_weights.float().view(torch.int32)], dim=-1
        )
        packed = self.gather_moe(packed)
        weights = packed[:, topk:].contiguous().view(torch.float32)
        return weights.to(topk_weights.dtype), packed[:, :topk].contiguous()

    def exchange(self, x: torch.Tensor) -> torch.Tensor:
        """All-to-all over the ranks: block ``d`` of ``x``'s leading axis goes
        to rank ``d``, block ``r`` of the result came from rank ``r``."""
        return all_to_all(x, get_tp_group())


class PieceStep(NamedTuple):
    """A decode step whose output convs run inside the all-reduces
    (``all_reduce.PieceConvOps``) on this rank's piece starting at
    ``column`` (a ``[1]`` int32 tensor); ``pending`` the previous layer's
    new piece rows, which this layer's k|v call writes."""

    ops: all_reduce.PieceConvOps
    column: torch.Tensor
    pending: PendingPieces | None


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """transformers' Inkling2 (un)weighted RMSNorm: fp32 throughout, the
    weight applied before the cast."""
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        x = x * weight.float()
    return x.to(out_dtype)


def l2_clip(
    x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Scales each head vector (of ``x * scale``) down to L2 norm
    ``threshold``; fp32."""
    x = x.float()
    if scale is not None:
        x = x * scale.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def log_scaling_tau(
    positions: torch.Tensor, n_floor: int, alpha: float
) -> torch.Tensor:
    """``1 + alpha * log(max((position + 1) / n_floor, 1))``, fp32 ``[T]``."""
    return 1.0 + alpha * torch.log(((positions + 1).float() / n_floor).clamp(min=1.0))


def _rank_heads(rank: int, tp_size: int, total_heads: int) -> tuple[int, int]:
    """The first of rank ``rank``'s heads and their count: equal blocks, each
    head replicated over ``tp_size / total_heads`` consecutive ranks when there
    are fewer heads than ranks, as QKVParallelLinear does."""
    local = max(1, total_heads // tp_size)
    if total_heads >= tp_size:
        return rank * local, local
    return rank // (tp_size // total_heads), local


def head_shard_loader(
    total_heads: int, dim: int = 0, transform: WeightLoader | None = None
) -> WeightLoader:
    """Loads this rank's heads of a tensor whose ``dim`` is ``total_heads``
    equal blocks. Under TP above the head count each head is replicated over
    ``tp / total_heads`` consecutive ranks, as QKVParallelLinear does."""

    def load(param: torch.Tensor, loaded: torch.Tensor) -> None:
        first, local = _rank_heads(
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
            total_heads,
        )
        per_head = loaded.shape[dim] // total_heads
        shard = loaded.narrow(dim, first * per_head, local * per_head)
        if transform is not None:
            transform(param, shard)
        else:
            default_weight_loader(param, shard)

    return load


def _load_conv_taps(param: torch.Tensor, conv_weight: torch.Tensor) -> None:
    """Depthwise Conv1d weight ``[C, 1, K]`` (last tap on the current token)
    -> taps ``[K, C]`` indexed by lag."""
    default_weight_loader(param, conv_weight[:, 0, :].flip(-1).t())


def _load_query(param: torch.Tensor, query: torch.Tensor) -> None:
    """Attention-residual queries: ``[hidden]`` or ``[3, hidden]`` ->
    ``[num_queries, hidden]``."""
    default_weight_loader(param, query.reshape(param.shape))


def _rows_loader(start: int) -> WeightLoader:
    """Loads a checkpoint tensor into rows ``[start, start + len)`` of the
    parameter."""

    def load(param: torch.Tensor, loaded: torch.Tensor) -> None:
        param.data.narrow(0, start, loaded.shape[0]).copy_(loaded)

    return load


def _parameter(
    shape: tuple[int, ...], dtype: torch.dtype, loader: WeightLoader | None = None
) -> nn.Parameter:
    param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    if loader is not None:
        set_weight_attrs(param, {"weight_loader": loader})
    return param


def _load_reversed_columns(param: nn.Parameter, weight: torch.Tensor) -> None:
    default_weight_loader(param, weight.flip(-1))


def _kv_head_linear(
    input_size: int, total_heads: int, head_size: int, quant_config, prefix: str
) -> ReplicatedLinear:
    """A projection onto this rank's KV heads (replicated past TP = heads)."""
    local = max(1, total_heads // get_tensor_model_parallel_world_size())
    layer = ReplicatedLinear(
        input_size,
        local * head_size,
        bias=False,
        quant_config=quant_config,
        prefix=prefix,
    )
    # pyrefly: ignore[missing-attribute]
    layer.weight.weight_loader = head_shard_loader(total_heads)
    return layer


class Inkling2RMSNorm(nn.Module):
    """Holds an RMSNorm weight; ``rms_norm`` applies it."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps, out_dtype)


class Inkling2VisitCaches(nn.Module):
    """The paged KV cache and conv states of one layer visit.

    ``prefix`` carries the visit index as its only integer: vLLM binds a KV
    cache per layer index (``extract_layer_index``), so the passes of a core
    layer each get their own.
    """

    def __init__(self, vllm_config: VllmConfig, prefix: str, layer_id: int) -> None:
        super().__init__()
        config = _config(vllm_config)
        is_local = layer_id in config.local_layer_ids
        num_heads = (
            config.swa_num_attention_heads if is_local else config.num_attention_heads
        )
        head_dim = config.swa_head_dim if is_local else config.head_dim
        tp_size = get_tensor_model_parallel_world_size()
        num_kv_heads = _local_kv_heads(config)
        self.window = config.sliding_window_size if is_local else None
        self.conv_state = Inkling2ConvState(
            vllm_config,
            f"{prefix}.conv_state",
            kv_channels=num_kv_heads * head_dim,
            kv_heads=num_kv_heads,
            hidden_size=config.hidden_size,
            kernel_size=config.sconv_kernel_size,
        )
        # Owns the paged KV cache and its spec (sliding window or full); never
        # called, ops.attention reads and writes the cache.
        self.attn = Attention(
            num_heads // tp_size,
            head_dim,
            scale=head_dim**-0.5,
            num_kv_heads=num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            per_layer_sliding_window=self.window,
            attn_type=AttentionType.DECODER,
            prefix=f"{prefix}.attn",
        )


class _RowProjections(nn.Module):
    """Full (unsharded) copies of a layer's attention weights, for
    ``Inkling2Attention.forward_token_shard``: each rank projects its own
    rows onto every head, beside the TP shards the replicated steps use.
    ``sources`` maps each attention parameter a copy loads from to the copy.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        total_heads: int,
        total_kv_heads: int,
        head_dim: int,
        is_local: bool,
        prefix: str,
    ) -> None:
        super().__init__()
        config = _config(vllm_config)
        hidden, kernel = config.hidden_size, config.sconv_kernel_size
        self.size = get_tensor_model_parallel_world_size()
        self.total_kv_heads = total_kv_heads
        widths = {
            "wq_du": total_heads * head_dim,
            "wr_du": total_heads * config.d_rel,
            "attn_sink_proj": total_heads,
            "gate_attn": total_heads * head_dim,
            "wk_dv": total_kv_heads * head_dim,
            "wv_dv": total_kv_heads * head_dim,
        }
        if not is_local:
            widths["k_dyn_proj"] = widths["v_dyn_proj"] = total_kv_heads * kernel
        quant_config = vllm_config.quant_config

        def linear(input_size: int, output_size: int, name: str) -> ReplicatedLinear:
            return ReplicatedLinear(
                input_size,
                output_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.rows.{name}",
            )

        # One matmul each, so every output is contiguous: a view of a slice of
        # a fused output lowers to a copy of all of it.
        self.proj = nn.ModuleDict(
            {
                name: linear(hidden, width, f"proj.{name}")
                for name, width in widths.items()
            }
        )
        self.out = linear(total_heads * head_dim, hidden, "out")
        dtype = vllm_config.model_config.dtype
        self.q_scale = _parameter((total_heads, head_dim), dtype)
        self.sources = {f"{name}.weight": f"proj.{name}.weight" for name in widths}
        self.sources |= {"wo_ud.weight": "out.weight", "q_scale": "q_scale"}
        # Checkpoint tensor -> its loader into the copy, where not the default.
        self.loaders: dict[str, WeightLoader] = {}
        # The send blocks' pieces, in block order: (projection, its heads).
        pieces = (
            ("wr_du", total_heads),
            ("attn_sink_proj", total_heads),
            ("wk_dv", total_kv_heads),
            ("wv_dv", total_kv_heads),
        )
        self.send: nn.Parameter | None = None
        self.send_widths: list[int] = []
        if is_local and all(
            isinstance(self.proj[name].quant_method, UnquantizedLinearMethod)
            for name, _ in pieces
        ):
            self._stack_send(pieces, widths, hidden, dtype)

    def _stack_send(
        self,
        pieces: tuple[tuple[str, int], ...],
        widths: dict[str, int],
        hidden: int,
        dtype: torch.dtype,
    ) -> None:
        """A local layer's q, k and v inputs are one tensor, so one matmul
        with ``send`` ``[hidden, size * width]`` makes the whole all-to-all
        send buffer: block ``d`` the rel, sink, k and v columns of the heads
        rank ``d`` holds (``_rank_heads``). Separate projections left their
        outputs in layouts that took weight relayouts and a copy per piece to
        pack."""
        offset = 0
        for name, heads in pieces:
            width = widths[name] // heads * _rank_heads(0, self.size, heads)[1]
            self.loaders[f"{name}.weight"] = self._send_loader(offset, heads)
            self.sources[f"{name}.weight"] = "send"
            self.send_widths.append(width)
            offset += width
            del self.proj[name]
        self.send = _parameter((hidden, self.size * offset), dtype)

    def _send_loader(self, offset: int, total_heads: int) -> WeightLoader:
        """Loads a checkpoint projection ``[total_heads * w, hidden]`` into
        columns ``[offset, offset + len)`` of every rank's block of ``send``,
        with the heads that rank holds."""

        def load(param: torch.Tensor, loaded: torch.Tensor) -> None:
            block = param.shape[1] // self.size
            per_head = loaded.shape[0] // total_heads
            for rank in range(self.size):
                first, local = _rank_heads(rank, self.size, total_heads)
                rows = loaded.narrow(0, first * per_head, local * per_head)
                start = rank * block + offset
                param.data[:, start : start + rows.shape[0]].copy_(rows.t())

        return load

    def forward(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """``x`` ``[rows, hidden]`` projected by the full copy of ``name``."""
        y, _ = self.proj[name](x)
        return y

    def per_rank_kv(self, x: torch.Tensor) -> torch.Tensor:
        """``[rows, kv_heads * w]`` -> ``[rows, size, w']``: block ``d`` the
        KV heads rank ``d`` holds, as ``head_shard_loader`` places them."""
        rows, heads = x.shape[0], self.total_kv_heads
        if heads < self.size:
            # Each head to its size // heads ranks. Not expand: the TPU export
            # refuses its symbolic row count.
            x = x.reshape(rows, heads, 1, -1)
            x = torch.cat([x] * (self.size // heads), dim=2)
        return x.reshape(rows, self.size, -1)


class Inkling2Attention(nn.Module):
    """Relative-bias, sink and gated-output attention of one layer.

    Local layers run static short convs on k and v; global layers run dynamic
    ones (per-token taps projected from the k / v input), and log-scale q and
    the relative states by ``tau``.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        config = _config(vllm_config)
        quant_config = vllm_config.quant_config
        self.is_local = layer_id in config.local_layer_ids
        num_heads = (
            config.swa_num_attention_heads
            if self.is_local
            else config.num_attention_heads
        )
        num_kv_heads = (
            config.swa_num_key_value_heads
            if self.is_local
            else config.num_key_value_heads
        )
        self.head_dim = config.swa_head_dim if self.is_local else config.head_dim
        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = max(1, num_kv_heads // tp_size)
        self.kernel_size = config.sconv_kernel_size
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_clip = config.rel_l2_clip_threshold
        self.eps = config.rms_norm_eps
        self.scale = self.head_dim**-0.5
        hidden = config.hidden_size

        def column(output_size: int, name: str) -> ColumnParallelLinear:
            return ColumnParallelLinear(
                hidden,
                output_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.{name}",
            )

        self.wq_du = column(num_heads * self.head_dim, "wq_du")
        if self.is_local:
            # XLA folds the l2 clip's per-head norm into the local layers'
            # q matmul, which reads the weight [out, in]; flipped to
            # [in, out] it was relayouted in whole on every step.
            setattr(self.wq_du, KEEP_VLLM_LAYOUT_ATTR, True)
        self.wr_du = column(num_heads * config.d_rel, "wr_du")
        self.gate_attn = column(num_heads * self.head_dim, "gate_attn")
        self.attn_sink_proj = column(num_heads, "attn_sink_proj")
        self.wk_dv = _kv_head_linear(
            hidden, num_kv_heads, self.head_dim, quant_config, f"{prefix}.wk_dv"
        )
        self.wv_dv = _kv_head_linear(
            hidden, num_kv_heads, self.head_dim, quant_config, f"{prefix}.wv_dv"
        )
        # A local layer's k|v call (static taps) on a piece step can make its
        # x from the projections' inputs and (unquantized) weights.
        self.projects_kv_in_conv = self.is_local and all(
            isinstance(p.quant_method, UnquantizedLinearMethod)
            for p in (self.wk_dv, self.wv_dv)
        )
        # The ranks' outputs are summed in forward, inside the output conv's
        # all-reduce on a ``PieceStep``.
        self.wo_ud = RowParallelLinear(
            num_heads * self.head_dim,
            hidden,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wo_ud",
        )
        dtype = vllm_config.model_config.dtype
        self.q_scale = _parameter(
            (self.num_heads, self.head_dim), dtype, head_shard_loader(num_heads)
        )
        self.r_scale = _parameter(
            (self.num_heads, config.d_rel), dtype, head_shard_loader(num_heads)
        )
        self.rel_proj_reversed = _parameter(
            (config.d_rel, config.rel_extent), dtype, _load_reversed_columns
        )
        self.d_rel = config.d_rel
        # The decode kernel's stacked copies of the (unquantized) q, rel and
        # sink projections and scales, filled by stack_q_rel_sink.
        self.register_buffer("qrs_weight", None, persistent=False)
        self.register_buffer("qrs_scale", None, persistent=False)
        projections = (self.wq_du, self.wr_du, self.attn_sink_proj)
        self.stacks_q_rel_sink = all(
            isinstance(p.quant_method, UnquantizedLinearMethod) for p in projections
        )
        if self.stacks_q_rel_sink:
            width = q_rel_sink.stacked_columns(
                self.num_heads, self.head_dim, self.d_rel
            )[-1]
            self.qrs_weight = torch.zeros(hidden, width, dtype=dtype)
            self.qrs_scale = torch.zeros(width, dtype=torch.float32)
        kv_channels = self.num_kv_heads * self.head_dim
        taps_loader = (
            head_shard_loader(num_kv_heads, transform=_load_conv_taps)
            if self.is_local
            else head_shard_loader(num_kv_heads, dim=1)
        )
        self.k_taps = _parameter((self.kernel_size, kv_channels), dtype, taps_loader)
        self.v_taps = _parameter((self.kernel_size, kv_channels), dtype, taps_loader)
        self.k_dyn_proj = self.v_dyn_proj = None
        if not self.is_local:
            self.k_dyn_proj = _kv_head_linear(
                hidden, num_kv_heads, self.kernel_size, quant_config, f"{prefix}.k_dyn"
            )
            self.v_dyn_proj = _kv_head_linear(
                hidden, num_kv_heads, self.kernel_size, quant_config, f"{prefix}.v_dyn"
            )
        self.rows = (
            _RowProjections(
                vllm_config,
                total_heads=num_heads,
                total_kv_heads=num_kv_heads,
                head_dim=self.head_dim,
                is_local=self.is_local,
                prefix=prefix,
            )
            if sequence_parallel
            else None
        )
        # Built here, not in the traced forward: Dynamo cannot trace building
        # a jax_op.
        self.fence = optimization_barrier_op() if sequence_parallel else None

    def stack_q_rel_sink(self) -> None:
        """Builds the decode kernel's (``ops/q_rel_sink.py``) stacked copies of
        the live q, rel and sink weights (``[hidden, width]``) and scales
        (``[width]``: ``q_scale``, ``r_scale``, 1 for the sinks), at the columns
        ``stacked_columns`` gives. Run after anything writes those parameters:
        ``load_weights`` does; an in-place weight update must. Each is built
        whole and contiguous: a buffer the step reads as a view of a larger
        storage is re-materialized by a separate program on every step."""
        if not self.stacks_q_rel_sink:
            return
        starts = q_rel_sink.stacked_columns(self.num_heads, self.head_dim, self.d_rel)
        weights, scales = [], []
        with torch.no_grad():
            for proj, scale in (
                (self.wq_du, self.q_scale),
                (self.wr_du, self.r_scale),
                (self.attn_sink_proj, None),
            ):
                # [out, in] as loaded, [in, out] once the linear method flips it.
                w = proj.weight
                w = w if getattr(proj, WEIGHT_FLIPPED_ATTR, False) else w.t()
                weights.append(w)
                scales.append(
                    w.new_ones(w.shape[1], dtype=torch.float32)
                    if scale is None
                    else scale.flatten().float()
                )
            weight_cols, scale_cols = [], []
            for start, end, w, s in zip(starts[:3], starts[1:], weights, scales):
                pad = end - start - w.shape[1]
                weight_cols += [w, w.new_zeros(w.shape[0], pad)]
                scale_cols += [s, s.new_zeros(pad)]
            self.qrs_weight = torch.cat(weight_cols, dim=1).contiguous()
            self.qrs_scale = torch.cat(scale_cols).contiguous()

    def _q_rel_sink(
        self, xq: torch.Tensor, tau: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """``forward``'s q, rel and sink from the decode kernel, in the fp32
        layouts the attention kernel reads (``_attend``): q and the ``rel |
        sink`` rows (bf16 values), no separate sink."""
        q, rel_sink = q_rel_sink.q_rel_sink(
            xq,
            self.qrs_weight,
            self.qrs_scale,
            tau,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            d_rel=self.d_rel,
            qk_clip=self.qk_clip,
            rel_clip=self.rel_clip,
        )
        return q.view(xq.shape[0], self.num_heads, -1), rel_sink, None

    def _clipped_q_rel(
        self,
        q: torch.Tensor,
        rel: torch.Tensor,
        q_scale: torch.Tensor,
        r_scale: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The l2-clipped (and on global layers tau-scaled) q and rel heads of
        the projections ``q`` ``[T, H * D]`` and ``rel`` ``[T, H * R]``."""
        num_tokens, dtype = q.shape[0], q.dtype
        q = l2_clip(q.view(num_tokens, self.num_heads, -1), self.qk_clip, q_scale)
        rel = l2_clip(rel.view(num_tokens, self.num_heads, -1), self.rel_clip, r_scale)
        q, rel = q.to(dtype), rel.to(dtype)
        if tau is not None:
            q = (q.float() * tau[:, None, None]).to(dtype)
            rel = (rel.float() * tau[:, None, None]).to(dtype)
        return q, rel

    def _q_rel_sink_stacked(
        self, xq: torch.Tensor, tau: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``forward``'s q, rel and sink from one XLA matmul with the stacked
        weights, for the buckets the decode kernel does not take."""
        _, rel_start, sink_start, _ = q_rel_sink.stacked_columns(
            self.num_heads, self.head_dim, self.d_rel
        )
        q_width = self.num_heads * self.head_dim
        rel_width = self.num_heads * self.d_rel
        y = torch.matmul(xq, self.qrs_weight)
        scale = self.qrs_scale
        q, rel = self._clipped_q_rel(
            y[:, :q_width],
            y[:, rel_start : rel_start + rel_width],
            scale[:q_width].view(self.num_heads, -1),
            scale[rel_start : rel_start + rel_width].view(self.num_heads, -1),
            tau,
        )
        return q, rel, y[:, sink_start : sink_start + self.num_heads].float()

    def _q_rel_sink_unstacked(
        self, xq: torch.Tensor, tau: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``forward``'s q, rel and sink from the (quantized) projections."""
        q, _ = self.wq_du(xq)
        rel, _ = self.wr_du(xq)
        q, rel = self._clipped_q_rel(q, rel, self.q_scale, self.r_scale, tau)
        sink, _ = self.attn_sink_proj(xq)
        return q, rel, sink.float()

    def _dynamic_taps(self, proj: ReplicatedLinear, x: torch.Tensor) -> torch.Tensor:
        taps, _ = proj(x)
        return taps.float().view(x.shape[0], self.num_kv_heads, self.kernel_size)

    def _kv_projection(
        self,
        xk: torch.Tensor,
        xv: torch.Tensor,
        caches: Inkling2VisitCaches,
        pieces: PieceStep | None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """The k and v projections' inputs and ``[in, out]`` weights, from
        which a piece step's k|v call makes its x
        (``Inkling2ConvState.projects_kv``), or none. The
        decode buckets' executables are handed to the trace that serves the
        larger ones (compilation/shape_variants.py), which calls them with its
        own inputs: that trace reads the weights, then the taps, then the pool
        (its projections, the taps' concatenation, the pool's sync), and the
        projecting call takes them in that order."""
        if pieces is None or not self.projects_kv_in_conv:
            return ()
        weights = (self.wk_dv.weight, self.wv_dv.weight)
        flipped = all(
            getattr(p, WEIGHT_FLIPPED_ATTR, False) for p in (self.wk_dv, self.wv_dv)
        )
        if not (
            flipped
            and all(t.dtype == torch.bfloat16 for t in (xk, xv, *weights))
            and caches.conv_state.projects_kv(xk.shape[1])
        ):
            return ()
        return (xk, weights[0]), (xv, weights[1])

    def _conv_kv(
        self,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        dyn_taps: torch.Tensor | None,
        caches: Inkling2VisitCaches,
        chained: bool = False,
        pieces: PieceStep | None = None,
        sync: torch.Tensor | None = None,
        project: tuple[tuple[torch.Tensor, torch.Tensor], ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, ConvChain | PieceRows | None]:
        """This rank's KV heads ``[T, kv_heads * head_dim]`` of the k / v
        projections -> the attention's k and v ``[T, kv_heads, head_dim]``,
        and with ``chained`` the conv chain the attention-output conv
        continues (with ``pieces``, the output streams' piece rows). With
        ``sync`` (``Inkling2ConvState.owned_columns``) the output streams'
        pieces are summed into every pool first. With ``project``
        (``_kv_projection``) in place of k and v, the k|v call projects."""
        kv_in = None
        if not project:
            assert k is not None and v is not None
            num_tokens, dtype, k_width = k.shape[0], k.dtype, k.shape[1]
            # The key and value streams are adjacent in the conv-state pool
            # and their convs are per channel: one call convolves both.
            kv_in = torch.cat([k, v], dim=1)
            taps = torch.cat([self.k_taps, self.v_taps], dim=1)
        else:
            (x, k_weight), _ = project
            num_tokens, dtype, k_width = x.shape[0], x.dtype, k_weight.shape[1]
            # The call takes them after the weights (``_kv_projection``).
            taps = (self.k_taps, self.v_taps)
        if sync is not None:
            caches.conv_state.sync_pieces(sync)
        chain: ConvChain | PieceRows | None = None
        if pieces is not None:
            kv, chain = caches.conv_state.conv_read_pieces(
                kv_in,
                taps,
                ConvStream.KEY,
                pieces.column,
                pieces.ops.width,
                dyn_taps=dyn_taps,
                flush=pieces.pending,
                project=project,
            )
        else:
            assert kv_in is not None and isinstance(taps, torch.Tensor)
            if chained:
                kv, chain = caches.conv_state.conv_chained(
                    kv_in,
                    taps,
                    ConvStream.KEY,
                    next_stream=ConvStream.ATTN_OUT,
                    dyn_taps=dyn_taps,
                )
            else:
                kv = caches.conv_state.conv(kv_in, taps, ConvStream.KEY, dyn_taps)
        k, v = kv.split(k_width, dim=1)
        k = l2_clip(k.reshape(num_tokens, self.num_kv_heads, -1), self.qk_clip).to(
            dtype
        )
        v = rms_norm(
            v.reshape(num_tokens, self.num_kv_heads, -1), None, self.eps, dtype
        )
        return k, v, chain

    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        tau: torch.Tensor | None,
        caches: Inkling2VisitCaches,
        pieces: PieceStep | None = None,
        sync: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ConvChain | PieceRows | None]:
        """The attention output of a replicated step, and the conv chain its
        output conv continues; on a ``PieceStep``, this rank's partial sum of
        the output and the output streams' piece rows. ``sync`` as in
        ``_conv_kv``."""
        num_tokens, dtype = xq.shape[0], xq.dtype
        # Every bucket of a replicated step reads the stacked weights: the
        # decode buckets' executables are handed to the trace that serves the
        # larger ones (compilation/shape_variants.py), which calls them with
        # its own inputs, so both traces must take the same ones.
        sink: torch.Tensor | None
        if self.qrs_weight is None:
            q, rel, sink = self._q_rel_sink_unstacked(xq, tau)
        elif q_rel_sink.kernel_applies(xq, self.qrs_weight):
            q, rel, sink = self._q_rel_sink(xq, tau)
        else:
            q, rel, sink = self._q_rel_sink_stacked(xq, tau)

        project = self._kv_projection(xk, xv, caches, pieces)
        k = v = None
        if not project:
            k, _ = self.wk_dv(xk)
            v, _ = self.wv_dv(xv)
        dyn_taps = None
        if self.k_dyn_proj is not None and self.v_dyn_proj is not None:
            dyn_taps = torch.cat(
                [
                    self._dynamic_taps(self.k_dyn_proj, xk),
                    self._dynamic_taps(self.v_dyn_proj, xv),
                ],
                dim=1,
            )
        k, v, chain = self._conv_kv(
            k,
            v,
            dyn_taps,
            caches,
            chained=True,
            pieces=pieces,
            sync=sync,
            project=project,
        )
        # In q's dtype: fp32 from the kernel, rounded as the bf16 path rounds.
        out = self._attend(q, k, v, rel, sink, caches).to(dtype)
        gate, _ = self.gate_attn(xq)
        out = (out.reshape(num_tokens, -1).float() * torch.sigmoid(gate.float())).to(
            dtype
        )
        out, _ = self.wo_ud(out)
        if pieces is None:
            out = tensor_model_parallel_all_reduce(out)
        return out, chain

    def forward_token_shard(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        tau: torch.Tensor | None,
        caches: Inkling2VisitCaches,
        shard: TokenShard,
        sync: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``forward`` of a sequence-parallel step, on this rank's rows: the
        inputs and the result are this rank's token shard (``tau`` is of all
        rows). ``sync`` as in ``_conv_kv``.

        Every rank projects its own rows with the full weights; an all-to-all
        hands each head's rows to the rank that owns its KV cache, attention
        runs there over all rows, and a second all-to-all returns each row's
        head outputs for the gate and the output projection."""
        rows_proj = self.rows
        assert rows_proj is not None and self.fence is not None
        rows, dtype, size = xq.shape[0], xq.dtype, shard.size
        if rows_proj.send is not None:
            # A local layer's one input, materialized once: fused into the
            # projections' operands, its mix and norm run again per output
            # tile of each.
            xq = self.fence(xq)
        # Unfused from the gating after the exchange, so the gate's matmul can
        # run while the head outputs are in flight.
        gate = self.fence(rows_proj("gate_attn", xq))
        # [size, rows, heads * head_dim / size]: block d the heads rank d owns.
        q_proj = rows_proj.proj["wq_du"]
        if (
            isinstance(q_proj.quant_method, UnquantizedLinearMethod)
            and getattr(q_proj, WEIGHT_FLIPPED_ATTR, False)
            and head_exchange.q_send_applies(xq, q_proj.weight, size, self.head_dim)
        ):
            q = head_exchange.q_send(
                xq,
                q_proj.weight,
                rows_proj.q_scale,
                size=size,
                qk_clip=self.qk_clip,
            )
        else:
            q = q_proj(xq)[0].view(rows, -1, self.head_dim)
            q = l2_clip(q, self.qk_clip, rows_proj.q_scale).to(dtype)
            q = q.reshape(rows, size, -1).transpose(0, 1)
        # Block d of [size, rows, width]: rank d's heads' rel (clipped by the
        # head owner) and sink, then the inputs of its KV heads. q travels
        # alone, so it reaches the attention kernel contiguous: a view of it
        # out of a wider buffer is a slow relayout.
        if rows_proj.send is not None:
            # A local layer: xq, xk and xv are one tensor (a loop model's
            # message gates would make them differ; Inkling2LoopModel refuses
            # sequence parallelism there).
            send = torch.matmul(xq, rows_proj.send).view(rows, size, -1)
            send = send.transpose(0, 1)
            widths = rows_proj.send_widths
        else:
            kv_inputs = [rows_proj("wk_dv", xk), rows_proj("wv_dv", xv)]
            if not self.is_local:
                kv_inputs += [
                    rows_proj("k_dyn_proj", xk),
                    rows_proj("v_dyn_proj", xv),
                ]
            pieces = [rows_proj("wr_du", xq).reshape(rows, size, -1)]
            pieces.append(rows_proj("attn_sink_proj", xq).reshape(rows, size, -1))
            pieces += [rows_proj.per_rank_kv(x) for x in kv_inputs]
            widths = [x.shape[-1] for x in pieces]
            send = torch.cat([x.transpose(0, 1) for x in pieces], dim=-1)
        # All rows, cut to the token count as ``TokenShard.gather`` cuts them.
        num_tokens = shard.num_tokens
        q = shard.exchange(q)
        q = (
            q.flatten(0, 1)
            .narrow(0, 0, num_tokens)
            .view(num_tokens, self.num_heads, -1)
        )
        received = shard.exchange(send).flatten(0, 1).narrow(0, 0, num_tokens)
        rel, sink, k, v, *dyn = received.split(widths, dim=-1)
        rel = rel.view(num_tokens, self.num_heads, -1)
        rel = l2_clip(rel, self.rel_clip, self.r_scale).to(dtype)
        if tau is not None:
            # On all rows, as in ``forward``. ``tau``'s rows come from the
            # positions, not the token count: multiplying ties the two for the
            # TPU export, which refuses sizes it cannot reduce to numbers.
            q = (q.float() * tau[:, None, None]).to(dtype)
            rel = (rel.float() * tau[:, None, None]).to(dtype)
        dyn_taps = None
        if dyn:
            dyn_taps = torch.cat(
                [
                    t.float().view(num_tokens, self.num_kv_heads, self.kernel_size)
                    for t in dyn
                ],
                dim=1,
            )
        k, v, _ = self._conv_kv(k, v, dyn_taps, caches, sync=sync)
        out = self._attend(q, k, v, rel, sink.float(), caches)
        # [size, rows, heads * head_dim] back to the rows' owners.
        out = out.reshape(size, rows, self.num_heads * self.head_dim)
        out = shard.exchange(out)
        if isinstance(rows_proj.out.quant_method, UnquantizedLinearMethod):
            # The op does the linear's (bias-free) matmul itself, on the
            # weight in whichever layout UnquantizedLinearMethod left it.
            return head_exchange.gated_head_output(
                out,
                gate,
                rows_proj.out.weight,
                getattr(rows_proj.out, WEIGHT_FLIPPED_ATTR, False),
            )
        # The ranks' heads stacked in head order (a concatenation: the TPU
        # export refuses the reshape of a transpose at a symbolic row count).
        out = torch.cat(out.unbind(0), dim=-1)
        out = (out.float() * torch.sigmoid(gate.float())).to(dtype)
        out, _ = rows_proj.out(out)
        return out

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel: torch.Tensor,
        sink: torch.Tensor | None,
        caches: Inkling2VisitCaches,
    ) -> torch.Tensor:
        """With ``sink`` None, ``rel`` is ``_q_rel_sink``'s ``rel | sink``."""
        kv_cache = caches.attn.kv_cache
        metadata = runtime_metadata(caches.attn.layer_name)
        if metadata is None or kv_cache.numel() == 0:
            # Profile run: no KV cache yet.
            return torch.zeros_like(q)
        return attention.inkling2_attention(
            q,
            k,
            v,
            rel,
            self.rel_proj_reversed,
            sink,
            kv_cache,
            block_tables=metadata.block_tables,
            seq_lens=metadata.seq_lens,
            query_start_loc=metadata.query_start_loc,
            request_distribution=metadata.request_distribution,
            sm_scale=self.scale,
            sliding_window=caches.window,
        )


# Blocks a mix needs for ``Inkling2DecoderLayer`` to split it. At one block, a
# 512-row bench ran a global layer's split input mix slower than one call (23.4
# vs 21.9 us) and saved 1.4 us on a local one.
_MIN_PREFIX_BLOCKS = 2


def _valid_tokens(conv_metadata: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """The step's unpadded rows, int32 ``[1]``: the query start of its first
    padding request (``request_distribution[2]`` counts the real ones)."""
    _, query_start_loc, request_distribution, _ = conv_metadata
    return query_start_loc[request_distribution[2:3]].to(torch.int32)


class Inkling2MoE(nn.Module):
    """Routed experts, top-k by sigmoid score + bias (fp32 router), the
    renormalized weights scaled by ``route_scale``, and the softcapped SwiGLU
    ``softcap(g, 4) * sigmoid(g) * softcap(u, 25)`` (the GMM "situ" act).

    Under expert parallelism each expert's intermediate dimension is split
    over ``expert_tp_size`` ranks, and the experts are placed over the groups
    of them (``moe_hierarchical.expert_tp_parallel_config``). Each group also
    holds the last ``replicated_fraction`` of the previous group's experts
    (and with ``partner_replica``, its partner group's last expert), and
    every step places the routes over them (``quant.ring_replicated_experts``).
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        expert_tp_size: int = 1,
        replicated_fraction: float = 0.0,
        partner_replica: bool = False,
    ) -> None:
        super().__init__()
        config = _config(vllm_config)
        if config.n_shared_experts or not config.use_gate_bias:
            raise NotImplementedError(
                "Inkling2 on TPU supports routed experts with a gate bias and no "
                "shared expert, as in the released checkpoints."
            )
        if not (config.mlp_gate_softcap > 0 and config.mlp_up_softcap > 0):
            raise NotImplementedError(
                "Inkling2 on TPU needs positive mlp_gate_softcap and mlp_up_softcap."
            )
        self.top_k = config.num_experts_per_tok
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        e_score_correction_bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.gate.register_parameter("e_score_correction_bias", e_score_correction_bias)
        split = (
            expert_tp_parallel_config(expert_tp_size)
            if expert_tp_size > 1 and vllm_config.parallel_config.enable_expert_parallel
            else contextlib.nullcontext()
        )
        with split, ring_replicated_experts(replicated_fraction, partner_replica):
            self.experts = FusedMoEFactory(
                gate=self.gate,
                num_experts=config.n_routed_experts,
                top_k=config.num_experts_per_tok,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                renormalize=True,
                quant_config=vllm_config.quant_config,
                scoring_func="sigmoid",
                e_score_correction_bias=e_score_correction_bias,
                routed_scaling_factor=config.route_scale,
                activation="situ",
                activation_situ_beta=config.mlp_gate_softcap,
                activation_situ_linear_beta=config.mlp_up_softcap,
                router_logits_dtype=self.gate.out_dtype,
                # The decoder layer sums the ranks' outputs: an all-reduce, or
                # a reduce-scatter in a sequence-parallel step.
                reduce_results=False,
                prefix=f"{prefix}.experts",
            )
        if not self.experts.moe_config.skip_final_all_reduce:
            raise NotImplementedError(
                "Inkling2 sums the MoE output in the decoder layer, but this "
                "parallel config has vLLM reduce the MoE output itself."
            )
        # forward_token_shard runs the experts without the runner, so the
        # runner may add nothing to their output.
        assert self.experts.routed_scaling_factor == 1.0
        assert self.experts.routed_input_transform is None
        assert self.experts.routed_output_transform is None

    def forward(
        self, x: torch.Tensor, valid_tokens: torch.Tensor | None = None
    ) -> torch.Tensor:
        """This rank's partial sum of the MoE output. With ``valid_tokens``
        (int32 ``[1]``: the rows from it on pad the bucket), ring-replicated
        experts compute no padded row's routes."""
        routed = self.experts.routed_experts
        method = routed.quant_method
        if valid_tokens is None or not (
            self._takes_routes() and method.ring_replicas is not None
        ):
            # Given a gate, the runner computes the router logits from x itself.
            return self.experts(hidden_states=x, router_logits=x)
        if isinstance(method, Inkling2Mxfp8MoEMethod):
            return self._apply_router(x, valid_tokens, combined=True)
        logits, _ = self.gate(x)
        topk_weights, topk_ids = method.route(routed, x, logits)
        return method.apply_routed(
            routed, x, topk_weights, topk_ids, row_info=valid_tokens
        )

    def ring_groups(self) -> int | None:
        """The EP groups of the ring one-hot MoE that ``forward_uncombined``
        can serve, else None."""
        method = self.experts.routed_experts.quant_method
        if not (
            isinstance(method, Inkling2Mxfp8MoEMethod)
            and method.ring_replicas is not None
            and self._takes_routes()
        ):
            return None
        return method.ring_replicas[0]

    def forward_uncombined(
        self, x: torch.Tensor, valid_tokens: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        """``forward`` of a decode bucket that the ring routing kernel routes,
        left uncombined: the combine's operands ``(combine, computed, rows)``
        for a consumer that combines them (the MoE all-reduce's prologue,
        ``ops/all_reduce.py:PieceConvOps.mlp_combine``), or ``forward``'s
        combined output where the router's top-k stays its own call
        (``moe_routing.select_gather_scores``); None where neither runs here.
        Reads the parameters in ``forward``'s order."""
        routed = self.experts.routed_experts
        if self.ring_groups() is None or not routed.quant_method.routes_in_kernel(
            routed, x
        ):
            return None
        return self._apply_router(x, valid_tokens, combined=False)

    def _apply_router(
        self, x: torch.Tensor, valid_tokens: torch.Tensor, combined: bool
    ) -> Any:
        """The gate, then ``Inkling2Mxfp8MoEMethod.apply_router_logits``:
        one parameter-read order for ``forward`` and ``forward_uncombined``."""
        routed = self.experts.routed_experts
        logits, _ = self.gate(x)
        return routed.quant_method.apply_router_logits(
            routed, x, logits, valid_tokens, combined=combined
        )

    def _takes_routes(self) -> bool:
        """Whether this layer's experts run on routes computed here, apart
        from the runner, with the runner's result."""
        routed = self.experts.routed_experts
        method = routed.quant_method
        return (
            isinstance(method, VllmFp8MoEMethodTPU)
            and method.takes_routes()
            and routed.capture_fn is None
            and not self.experts.do_naive_dispatch_combine
        )

    def forward_token_shard(
        self, x: torch.Tensor, shard: TokenShard
    ) -> tuple[torch.Tensor, SortedRows | None]:
        """This rank's partial sum of the MoE output over all the step's rows,
        from its token shard ``x``, and the device-sorted group whose block
        order the rows are in (``shard.sorted_rows``; None: rank order).
        Routing is per row, so each rank routes only its shard and the routes
        are gathered beside the rows: the gate and top-k run on T / TP rows,
        and the routes need only the shard, so they can be ready before the
        rows' all-gather ends. Layers whose routes must be seen whole
        (routed-experts capture), whose runner exchanges rows between DP
        ranks, or whose experts run on another path than FP8's GMM route the
        gathered rows through the runner as before, in rank order."""
        routed = self.experts.routed_experts
        method = routed.quant_method
        if not self._takes_routes():
            return self(shard.gather(x)), None
        logits, _ = self.gate(x)
        topk_weights, topk_ids = method.route(routed, x, logits)
        expert_rebalance.count(self, topk_ids)
        topk_weights, topk_ids = shard.gather_routes(topk_weights, topk_ids)
        rows_packed = x.dtype == torch.bfloat16 and method.takes_packed_rows(routed)
        rows = shard.gather_moe_packed(x) if rows_packed else shard.gather_moe(x)
        out = method.apply_routed(
            routed, rows, topk_weights, topk_ids, rows_packed=rows_packed
        )
        return out, shard.sorted_rows


class Inkling2MessageGate(nn.Module):
    """``(1 - forget) * x + gain * message`` with ``forget, gain = tanh(W
    down(cat[rms(x), rms(message)]))``, fp32 except the bf16 down projection.

    Replicated under TP (rank ``gate_rank`` = 64). ``forget_gain`` stacks the
    forget and gain projections; their bf16 checkpoint values times the bf16
    down output sum exactly in the fp32 accumulator, as transformers' fp32
    projections compute.
    """

    def __init__(self, hidden_size: int, rank: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.down_weight = _parameter((rank, 2 * hidden_size), dtype)
        self.forget_gain = _parameter((2 * hidden_size, rank), dtype)
        set_weight_attrs(
            self.forget_gain,
            {
                "forget_loader": _rows_loader(0),
                "gain_loader": _rows_loader(hidden_size),
            },
        )

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        x, message = x.float(), message.float()
        dtype = self.down_weight.dtype
        g = torch.cat(
            [
                rms_norm(x, None, self.eps, dtype),
                rms_norm(message, None, self.eps, dtype),
            ],
            dim=-1,
        )
        g = torch.nn.functional.linear(g, self.down_weight)
        forget, gain = torch.tanh(fp32_accumulate_matmul_nt(g, self.forget_gain)).chunk(
            2, dim=-1
        )
        return (1 - forget) * x + gain * message


class Inkling2DecoderLayer(nn.Module):
    """One decoder layer's weights; its caches come per visit."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
        moe_expert_tp_size: int = 1,
        moe_replicated_fraction: float = 0.0,
        moe_partner_replica: bool = False,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        config = _config(vllm_config)
        self.is_local = layer_id in config.local_layer_ids
        self.is_block_boundary = layer_id % config.n_layers_per_attn_res_block == 0
        self.eps = config.rms_norm_eps
        hidden = config.hidden_size
        dtype = vllm_config.model_config.dtype
        self.attn = Inkling2Attention(
            vllm_config, layer_id, f"{prefix}.attn", sequence_parallel
        )
        input_norms = (
            ("attn_norm",)
            if self.is_local
            else ("q_input_norm", "k_input_norm", "v_input_norm")
        )
        self.input_norms = nn.ModuleDict(
            {name: Inkling2RMSNorm(hidden, self.eps) for name in input_norms}
        )
        self.mlp_norm = Inkling2RMSNorm(hidden, self.eps)
        # Held in fp32, the dtype the short-conv kernel uses; as bf16 they were
        # cast on every step (~0.9 us per decode layer for the attention-out taps).
        taps_shape = (config.sconv_kernel_size, hidden)
        # Read where the taps may not be: a shape read lifts the parameter.
        self.conv_kernel_size = config.sconv_kernel_size
        self.attn_taps = _parameter(taps_shape, torch.float32, _load_conv_taps)
        self.mlp_taps = _parameter(taps_shape, torch.float32, _load_conv_taps)
        self.mlp = Inkling2MoE(
            vllm_config,
            f"{prefix}.mlp",
            moe_expert_tp_size,
            moe_replicated_fraction,
            moe_partner_replica,
        )
        # Block attention-residual queries (fp32); layer 0 has no input mix.
        self.attn_query = (
            _parameter((len(input_norms), hidden), torch.float32, _load_query)
            if layer_id
            else None
        )
        self.mlp_query = _parameter((1, hidden), torch.float32, _load_query)
        self.message_gates = (
            nn.ModuleDict(
                {
                    kind: Inkling2MessageGate(
                        hidden, config.loop_gate_rank, self.eps, dtype
                    )
                    for kind in MESSAGE_KINDS
                }
            )
            if layer_id in config.loop_core_layers
            else None
        )

    def forward(
        self,
        h: torch.Tensor,
        blocks: Sequence[torch.Tensor],
        tau: torch.Tensor | None,
        caches: Inkling2VisitCaches,
        messages: Sequence[torch.Tensor] | None = None,
        shard: TokenShard | None = None,
        piece_layout: torch.Tensor | None = None,
        pending: PendingPieces | None = None,
        block_inv_rms: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, PendingPieces | None]:
        """``h`` the layer input, ``blocks`` the completed blocks so far,
        ``messages`` the (q, k, v, mlp) messages of a core layer's pass >= 1.
        ``block_inv_rms`` holds the fused kernel's inverse RMS of the
        leading blocks; the layer appends those its kernels compute, h's
        included when h completes a block.
        With ``shard``, ``h``, ``blocks`` and the result are this rank's token
        shard; attention exchanges rows with the head owners
        (``Inkling2Attention.forward_token_shard``) and the MoE runs on the
        gathered rows. ``piece_layout`` is ``Inkling2LoopModel.piece_layout``;
        on a ``PieceStep`` the layer takes the previous layer's ``pending``
        piece rows and returns its own beside its output."""
        dtype = h.dtype
        pieces = self._piece_step(h, caches, shard, piece_layout, pending)
        sync = None
        if pieces is None:
            if pending is not None:
                pending.write()
            # The columns are picked here and summed at the k|v call, where a
            # piece step reads the pool first: the decode buckets' executables
            # are handed to the trace that serves the larger ones
            # (compilation/shape_variants.py), which calls them with its own
            # inputs, so both traces must take them in the same order.
            if piece_layout is not None:
                sync = caches.conv_state.owned_columns(piece_layout)
        norms = list(self.input_norms.values())
        gates = self.message_gates
        # The fused kernel takes a mix and its norms with no gate between.
        fused = messages is None and attn_res.kernel_applies(h)
        if block_inv_rms is None:
            block_inv_rms = []
        # A sequence-parallel layer mixes its blocks ahead, where the step
        # waits on the collectives that make h and a, and adds h (and a) to
        # those mixes after them (ops/attn_res.py).
        split = (
            fused
            and shard is not None
            and len(blocks) >= _MIN_PREFIX_BLOCKS
            and attn_res.prefix_applies(h)
        )
        split_attn = split and self.attn_query is not None
        split_mlp = split and not self.is_block_boundary
        attn_prefix = mlp_prefix = None
        if split_attn or split_mlp:
            queries = [self.attn_query] if split_attn else []
            queries += [self.mlp_query] if split_mlp else []
            (mixes, lses), inv_rms = attn_res.attn_res_prefix_kernel(
                blocks, queries, self.eps, block_inv_rms
            )
            block_inv_rms += inv_rms
            num_attn = self.attn_query.shape[0] if split_attn else 0
            if split_attn:
                attn_prefix = mixes[:num_attn], lses[:num_attn]
            mlp_prefix = mixes[num_attn:], lses[num_attn:]
        if attn_prefix is not None:
            assert self.attn_query is not None
            xs, inv_rms = attn_res.attn_res_norm_prefixed_kernel(
                attn_prefix,
                [h],
                self.attn_query,
                [norm.weight for norm in norms],
                self.eps,
                last_inv_rms=self.is_block_boundary,
            )
            block_inv_rms += inv_rms
            xq, xk, xv = xs * 3 if self.is_local else xs
        elif fused and self.attn_query is not None:
            weights = [norm.weight for norm in norms]
            xs, inv_rms = attn_res.attn_res_norm_kernel(
                blocks,
                [h],
                self.attn_query,
                weights,
                self.eps,
                block_inv_rms,
                last_inv_rms=self.is_block_boundary,
            )
            block_inv_rms += inv_rms
            xq, xk, xv = xs * 3 if self.is_local else xs
        else:
            if self.attn_query is None:
                inputs = [h] * len(norms)
            else:
                inputs = list(
                    attn_res.block_attn_res(blocks, h, self.attn_query, self.eps)
                )
            if self.is_local:
                inputs, norms = inputs * 3, norms * 3
            if messages is not None:
                assert gates is not None
                inputs = [
                    gates[kind](x, m)
                    for kind, x, m in zip(MESSAGE_KINDS, inputs, messages, strict=False)
                ]
            xq, xk, xv = (norm(x, dtype) for norm, x in zip(norms, inputs, strict=True))
        if self.is_local:
            tau = None
        chain = None
        if pieces is not None:
            a, rows = self.attn(xq, xk, xv, tau, caches, pieces)
            assert isinstance(rows, PieceRows)
            a, attention_rows = pieces.ops.attention(
                a, self.attn_taps, rows.attention, *caches.conv_state.metadata()
            )
        elif shard is None:
            a, chain = self.attn(xq, xk, xv, tau, caches, sync=sync)
            a, chain = caches.conv_state.conv_chained(
                a,
                self.attn_taps,
                ConvStream.ATTN_OUT,
                chain=chain,
                next_stream=ConvStream.MLP_OUT,
            )
        else:
            a = self.attn.forward_token_shard(xq, xk, xv, tau, caches, shard, sync)
            a = caches.conv_state.conv_rows(
                a, self.attn_taps, ConvStream.ATTN_OUT, shard.rank, shard.size
            )

        if self.is_block_boundary:
            blocks = [*blocks, h]
            last, partial = [a], a.float()
        else:
            last, partial = [h, a], h.float() + a.float()
        if split_mlp:
            assert mlp_prefix is not None and a.dtype == dtype
            (mlp_in,), _ = attn_res.attn_res_norm_prefixed_kernel(
                mlp_prefix, last, self.mlp_query, [self.mlp_norm.weight], self.eps
            )
        elif fused:
            # The kernel returns last[0]'s dtype, the torch path h's.
            assert a.dtype == dtype
            (mlp_in,), inv_rms = attn_res.attn_res_norm_kernel(
                blocks,
                last,
                self.mlp_query,
                [self.mlp_norm.weight],
                self.eps,
                block_inv_rms,
            )
            block_inv_rms += inv_rms
        else:
            (mlp_in,) = attn_res.block_attn_res(
                blocks, partial, self.mlp_query, self.eps
            )
            if messages is not None:
                assert gates is not None
                mlp_in = gates["mlp"](mlp_in, messages[3])
            mlp_in = self.mlp_norm(mlp_in, dtype)
        if pieces is not None:
            # The MoE-output conv and the residual sum on this rank's piece.
            residual = last
            metadata = caches.conv_state.metadata()
            valid = _valid_tokens(metadata)
            combine_op = all_reduce.mlp_combine_op(
                pieces.ops,
                len(residual),
                self.mlp.ring_groups(),
                self.mlp.top_k,
                rows.mlp.shape[1],
                self.conv_kernel_size,
            )
            moe = (
                None
                if combine_op is None
                else self.mlp.forward_uncombined(mlp_in, valid)
            )
            if moe is None:
                moe = self.mlp(mlp_in, valid)
            if isinstance(moe, torch.Tensor):
                out, mlp_rows = pieces.ops.mlp[len(residual)](
                    moe, self.mlp_taps, rows.mlp, *metadata, *residual
                )
            else:
                # Combined inside the all-reduce, which starts the rows' copy
                # with the call and makes each half of its input as it reads it.
                out, mlp_rows = combine_op(
                    *moe, self.mlp_taps, rows.mlp, *metadata, *residual
                )
            rows = PieceRows(attention_rows, mlp_rows, rows.kv)
            return out, PendingPieces(caches.conv_state, pieces.column, rows)
        if shard is None:
            out = tensor_model_parallel_all_reduce(self.mlp(mlp_in))
            out, _ = caches.conv_state.conv_chained(
                out, self.mlp_taps, ConvStream.MLP_OUT, chain=chain
            )
        else:
            # The conv of the ranks' summed partials, on this rank's rows.
            moe_out, sorted_rows = self.mlp.forward_token_shard(mlp_in, shard)
            out = caches.conv_state.conv_token_shard(
                moe_out,
                self.mlp_taps,
                ConvStream.MLP_OUT,
                shard.rank,
                shard.size,
                sorted_rows,
            )
        return (partial + out.float()).to(dtype), None

    def _piece_step(
        self,
        h: torch.Tensor,
        caches: Inkling2VisitCaches,
        shard: TokenShard | None,
        piece_layout: torch.Tensor | None,
        pending: PendingPieces | None,
    ) -> PieceStep | None:
        """The step's ``PieceStep``, where the piece-conv all-reduces serve a
        replicated step of ``h``'s shape; decided from shapes only."""
        if shard is not None or piece_layout is None:
            return None
        ops = caches.conv_state.piece_convs(h.shape[0], h.dtype)
        if ops is None:
            return None
        return PieceStep(ops, piece_layout[:1], pending)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class Inkling2LoopModel(nn.Module):
    """The looped decoder stack; returns the final-normed hidden states."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        moe_expert_tp_size: int = 1,
        moe_replicated_fraction: float = 0.0,
        moe_partner_replica: bool = False,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        config = _config(vllm_config)
        # Keys the compile cache directory (see
        # _patch_vllm_compile_prefix_isolation).
        self.prefix = prefix
        self.config = config
        self.eps = config.rms_norm_eps
        hidden = config.hidden_size
        self.embed = VocabParallelEmbedding(
            config.padded_vocab_size,
            hidden,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.embed",
        )
        self.embed_norm = Inkling2RMSNorm(hidden, self.eps)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.sequence_parallel = sequence_parallel and self.tp_size > 1
        if self.sequence_parallel and config.loop_core_layers:
            raise NotImplementedError(
                "Inkling2 sequence-parallel steps support a plain stack only."
            )
        self.layers = nn.ModuleList(
            Inkling2DecoderLayer(
                vllm_config,
                idx,
                prefix=f"{prefix}.layers.{idx}",
                moe_expert_tp_size=moe_expert_tp_size,
                moe_replicated_fraction=moe_replicated_fraction,
                moe_partner_replica=moe_partner_replica,
                sequence_parallel=self.sequence_parallel,
            )
            for idx in range(config.num_hidden_layers)
        )
        # The decoder layer of each visit, in execution order.
        self.visit_layer_ids = tuple(config.visit_layer_ids)
        self.visits = nn.ModuleList(
            Inkling2VisitCaches(vllm_config, f"{prefix}.visits.{visit}", layer_id)
            for visit, layer_id in enumerate(self.visit_layer_ids)
        )
        self.norm = Inkling2RMSNorm(hidden, self.eps)
        self.output_query = _parameter((1, hidden), torch.float32, _load_query)
        # The (q, k, v, mlp) message queries of each core layer.
        self.message_queries = (
            _parameter(
                (len(config.loop_core_layers), len(MESSAGE_KINDS), hidden),
                torch.float32,
            )
            if config.loop_core_layers
            else None
        )
        # This rank's piece of the output convs' columns when the piece-conv
        # all-reduces are installed (``set_piece_layout``): its first column
        # and the end of the columns it owns. A tensor, as tp_rank.
        self.register_buffer(
            "piece_layout",
            torch.zeros(2, dtype=torch.int32, device=self.output_query.device),
            persistent=False,
        )
        self.moe_rows_group = None
        if self.sequence_parallel:
            # This rank's index as a tensor: slicing by a Python int would
            # give every rank its own graph.
            self.register_buffer(
                "tp_rank",
                torch.tensor(
                    [get_tensor_model_parallel_rank()],
                    dtype=torch.int32,
                    device=self.output_query.device,
                ),
                persistent=False,
            )
            sorted_tp = _sorted_moe_rows_group()
            if sorted_tp is not None:
                self.moe_rows_group, positions = sorted_tp
                self.register_buffer(
                    "moe_row_blocks",
                    torch.tensor(
                        positions, dtype=torch.int32, device=self.output_query.device
                    ),
                    persistent=False,
                )

    def set_piece_layout(self, ops: all_reduce.PieceConvOps) -> None:
        """Records this rank's piece of ``ops`` (called at load, per rank)."""
        layout = torch.tensor([ops.column, ops.owned_end], dtype=torch.int32)
        self.piece_layout.copy_(layout.to(self.piece_layout.device))

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed(input_ids)
        return self.embed_norm(embeds, embeds.dtype)

    def serves_sequence_parallel(self, num_tokens: int) -> bool:
        """Whether a step of ``num_tokens`` (a padded bucket) runs
        sequence-parallel, in ``Inkling2LoopModelSP``: a large prefill or
        mixed bucket. Arithmetic only, so the router, both modules' compile
        filters and retraces read the same rule in any context."""
        return (
            self.sequence_parallel
            and num_tokens % self.tp_size == 0
            and num_tokens // self.tp_size
            >= dense_sequence_parallel.MIN_TOKENS_PER_RANK
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_impl(input_ids, positions, inputs_embeds)

    def forward_impl(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        sequence_parallel: bool = False,
    ) -> torch.Tensor:
        """The backbone's forward; with ``sequence_parallel``, of a step whose
        residual stream stays sharded by token (``TokenShard``)."""
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        tau = None
        if self.config.log_scaling_n_floor is not None:
            tau = log_scaling_tau(
                positions,
                self.config.log_scaling_n_floor,
                self.config.log_scaling_alpha,
            )
        layers = cast(Sequence[Inkling2DecoderLayer], self.layers)
        visits = cast(Sequence[Inkling2VisitCaches], self.visits)
        core = self.config.loop_core_layers
        shard = None
        if sequence_parallel:
            sorted_rows = (
                None
                if self.moe_rows_group is None
                else SortedRows(self.moe_rows_group, self.moe_row_blocks)
            )
            shard = TokenShard(
                positions.shape[0], self.tp_rank, self.tp_size, sorted_rows
            )
            inputs_embeds = shard.split(inputs_embeds)
        h, blocks = inputs_embeds, []
        pending: PendingPieces | None = None
        # The fused kernel's inverse RMS of the leading blocks.
        block_inv_rms: list[torch.Tensor] = []
        pre_loop: tuple[torch.Tensor, list[torch.Tensor]] | None = None
        message_source: tuple[list[torch.Tensor], torch.Tensor] | None = None
        for visit, i in enumerate(self.visit_layer_ids):
            if i == core.start and core:
                if pre_loop is None:
                    pre_loop = h, blocks
                else:
                    # Pass >= 1 restarts from the prelude's output and reads
                    # the previous pass: its blocks past its first core block
                    # (whose input, the prelude's output, every pass shares)
                    # and its output.
                    message_source = blocks[len(pre_loop[1]) + 1 :], h
                    h, blocks = pre_loop
                    del block_inv_rms[len(blocks) :]
            messages = None
            if message_source is not None and i in core:
                assert self.message_queries is not None
                messages = attn_res.block_attn_res(
                    *message_source, self.message_queries[i - core.start], self.eps
                )
            out, pending = layers[i](
                h,
                blocks,
                tau,
                visits[visit],
                messages,
                shard,
                self.piece_layout,
                pending,
                block_inv_rms,
            )
            if layers[i].is_block_boundary:
                blocks = [*blocks, h]
            h = out
        if pending is not None:
            pending.write()
        if attn_res.kernel_applies(h):
            (final,), _ = attn_res.attn_res_norm_kernel(
                blocks,
                [h],
                self.output_query,
                [self.norm.weight],
                self.eps,
                block_inv_rms,
            )
        else:
            (final,) = attn_res.block_attn_res(blocks, h, self.output_query, self.eps)
            final = self.norm(final, h.dtype)
        return final if shard is None else shard.gather(final)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class Inkling2LoopModelSP(nn.Module):
    """The backbone's sequence-parallel graph: a compiled module of its own
    over the backbone's layers and parameters. It holds the backbone without
    registering it, so parameters, loading and state dicts see one copy. The
    model's forward routes the sequence-parallel buckets here and each module
    compiles only its own buckets (compilation/bucket_filter), so the graphs
    need not take the same inputs: this one reads the full-weight copies of
    ``_RowProjections`` and not the attention's TP shards."""

    _backbone: Inkling2LoopModel

    def __init__(self, *, vllm_config: VllmConfig, backbone: Inkling2LoopModel):
        super().__init__()
        object.__setattr__(self, "_backbone", backbone)
        # Keys the compile cache directory apart from the backbone's (see
        # _patch_vllm_compile_prefix_isolation).
        self.prefix = f"{backbone.prefix}_sp"

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._backbone.forward_impl(
            input_ids, positions, inputs_embeds, sequence_parallel=True
        )


class Inkling2LoopForConditionalGeneration(nn.Module, HasInnerState, IsHybrid):
    """Inkling2 loop text model; the checkpoint's vision tower and MTP draft
    are not served."""

    variant = "default"
    # Ranks each routed expert is split over under expert parallelism.
    moe_expert_tp_size = 1
    # Fraction of each EP group's experts the next group also holds.
    moe_replicated_fraction = 0.0
    # Whether each EP group's last expert also has a copy on the group half
    # the ring away (``quant.ring_replicated_experts``).
    moe_partner_replica = False
    # Whether large prefill / mixed steps keep the residual stream sharded by
    # token over the TP ranks (``TokenShard``).
    sequence_parallel = False

    # Checkpoint name pieces -> parameter name pieces, applied in order.
    _renames = (
        ("model.llm.unembed.", "lm_head."),
        ("model.llm.", "model."),
        (".q_l2_clip.scale", ".q_scale"),
        (".rel_l2_clip.scale", ".r_scale"),
        (".rel_logits_proj.proj", ".rel_proj_reversed"),
        (".k_sconv.weight_proj", ".k_dyn_proj.weight"),
        (".v_sconv.weight_proj", ".v_dyn_proj.weight"),
        (".k_sconv.weight", ".k_taps"),
        (".v_sconv.weight", ".v_taps"),
        (".k_sconv.static_w", ".k_taps"),
        (".v_sconv.static_w", ".v_taps"),
        (".attn_sconv.weight", ".attn_taps"),
        (".mlp_sconv.weight", ".mlp_taps"),
        (".attn_norm.", ".input_norms.attn_norm."),
        (".q_input_norm.", ".input_norms.q_input_norm."),
        (".k_input_norm.", ".input_norms.k_input_norm."),
        (".v_input_norm.", ".input_norms.v_input_norm."),
        (".mlp.gate.bias", ".mlp.gate.e_score_correction_bias"),
        (".mlp.experts.", ".mlp.experts.routed_experts."),
        (".controllers.attn.", ".message_gates.q."),
        (".controllers.", ".message_gates."),
        ("model.attn_res.output_query", "model.output_query"),
    )
    _attn_res_query = re.compile(r"^model\.attn_res\.(attn|mlp)_queries\.(\d+)$")
    _layer_index = re.compile(r"^model\.layers\.(\d+)\.")
    _attention_param = re.compile(r"^(model\.layers\.\d+\.attn)\.(.+)$")
    # forget_weight / gain_weight -> the rows of forget_gain they load into.
    _gate_projection = re.compile(r"\.(forget|gain)_weight$")
    # Message-query checkpoint tensors [2 * core layers, hidden]: rows 2l and
    # 2l + 1 are core layer l's queries for these messages.
    _message_queries = {
        "model.middle_cycle_cross_pass_queries": (
            MESSAGE_KINDS.index("q"),
            MESSAGE_KINDS.index("mlp"),
        ),
        "model.middle_cycle_cross_pass_kv_queries": (
            MESSAGE_KINDS.index("k"),
            MESSAGE_KINDS.index("v"),
        ),
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _config(vllm_config)
        self.config = config
        self.model = Inkling2LoopModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            moe_expert_tp_size=self.moe_expert_tp_size,
            moe_replicated_fraction=self.moe_replicated_fraction,
            moe_partner_replica=self.moe_partner_replica,
            sequence_parallel=self.sequence_parallel,
        )
        self.model_sp = None
        if self.model.sequence_parallel:
            self.model_sp = Inkling2LoopModelSP(
                vllm_config=vllm_config, backbone=self.model
            )
            model, model_sp = self.model, self.model_sp

            def route(num_tokens: int) -> nn.Module:
                return model_sp if model.serves_sequence_parallel(num_tokens) else model

            bucket_filter.assign(route, [model, model_sp])
        self.lm_head = ParallelLMHead(
            config.padded_vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.lm_head.quant_method = Inkling2LMHeadMethod()
        # Drops the padded vocabulary rows after the gather.
        self.logits_processor = LogitsProcessor(
            config.padded_vocab_size,
            org_vocab_size=config.vocab_size,
            soft_cap=config.final_logit_softcapping,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert intermediate_tensors is None, "TPUInkling2LoopConfig rejects PP"
        if self.model_sp is None:
            return self.model(input_ids, positions, inputs_embeds)
        # The route reads the padded bucket size outside both compiled graphs.
        module = (
            self.model_sp
            if bucket_filter.module_serves(self.model_sp, positions.shape[0])
            else self.model
        )
        with bucket_filter.serving(module):
            return module(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        config = _config(vllm_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        kv_heads = max(1, config.num_key_value_heads // tp_size)
        head_dim = max(config.head_dim, config.swa_head_dim)
        return (
            conv_state_shape(
                kv_channels=kv_heads * head_dim,
                hidden_size=config.hidden_size,
                kernel_size=config.sconv_kernel_size,
            ),
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype]:
        return (vllm_config.model_config.dtype,)

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()

    def checkpoint_name_to_param(self, name: str) -> str | None:
        """The parameter a text-model checkpoint tensor loads into; None for
        tensors the model does not serve (vision tower; MTP draft tensors,
        which have no ``model.llm.`` prefix; layers past
        ``num_hidden_layers``)."""
        if not name.startswith("model.llm."):
            return None
        for old, new in self._renames:
            name = name.replace(old, new)
        if name in self._message_queries:
            # A plain stack (no loop_config) serves no messages.
            return "model.message_queries" if self.config.loop_core_layers else None
        if (match := self._attn_res_query.match(name)) is not None:
            kind, index = match.group(1), int(match.group(2))
            # attn_queries.j mixes the input of layer j + 1 (layer 0 has none).
            layer = index + 1 if kind == "attn" else index
            name = f"model.layers.{layer}.{kind}_query"
        name = self._gate_projection.sub(".forget_gain", name)
        if (match := self._layer_index.match(name)) is not None and int(
            match.group(1)
        ) >= self.config.num_hidden_layers:
            return None
        return name

    def _row_copy(self, name: str) -> tuple[str, WeightLoader] | None:
        """The full-weight copy (``_RowProjections``) parameter ``name`` also
        loads into, if any, and its loader there."""
        match = self._attention_param.match(name)
        if match is None:
            return None
        rows = getattr(self.get_submodule(match.group(1)), "rows", None)
        source = match.group(2)
        if rows is None or source not in rows.sources:
            return None
        loader = rows.loaders.get(source, default_weight_loader)
        return f"{match.group(1)}.rows.{rows.sources[source]}", loader

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        # Checkpoint tensors loaded into each parameter; message_queries and
        # every forget_gain take two.
        sources: dict[str, set[str]] = {}
        for checkpoint_name, weight in weights:
            name = self.checkpoint_name_to_param(checkpoint_name)
            if name is None:
                continue
            if name not in params:
                raise ValueError(
                    f"Unexpected Inkling2 checkpoint tensor: {checkpoint_name}"
                )
            param = params[name]
            short_name = checkpoint_name.replace("model.llm.", "model.", 1)
            if (kinds := self._message_queries.get(short_name)) is not None:
                queries = weight.unflatten(0, (-1, len(kinds)))
                for j, kind in enumerate(kinds):
                    param.data[:, kind].copy_(queries[:, j])
            elif (match := self._gate_projection.search(checkpoint_name)) is not None:
                getattr(param, f"{match.group(1)}_loader")(param, weight)
            else:
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
            sources.setdefault(name, set()).add(checkpoint_name)
            if (copy := self._row_copy(name)) is not None:
                copy_name, load = copy
                load(params[copy_name], weight)
                sources.setdefault(copy_name, set()).add(checkpoint_name)
        # Checkpoint tensors each parameter takes, where more than one.
        expected = {
            name: 2
            for name in params
            if name.endswith((".message_queries", ".forget_gain"))
        }
        for prefix, module in self.named_modules():
            if isinstance(module, Inkling2Attention):
                module.stack_q_rel_sink()
            if isinstance(module, _RowProjections):
                for copy, count in Counter(module.sources.values()).items():
                    expected[f"{prefix}.{copy}"] = count
        incomplete = [
            name
            for name in params
            if len(sources.get(name, ())) < expected.get(name, 1)
        ]
        if incomplete:
            raise ValueError(f"Missing Inkling2 checkpoint tensors for {incomplete}")
        return set(sources)
