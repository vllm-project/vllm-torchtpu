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
"""Hy4-Flash attention: gated MLA with learnable sinks on TPU.

Every layer is MLA (latent 512 + RoPE 64) on TensorCore kernels:
`kernels/mla/prologue.py` turns the hidden states into the absorbed queries
and this step's latents, `kernels/mla/tensorcore_kv_write.py` quantizes the
latents into the paged caches, `hy4_flash_mla`
(`models/hy_v4_flash/kernels/mla.py`) streams the cache pages with a mask, and
`kernels/mla/gated_output.py` turns its latent output into this chip's share
of the gated o_proj output. A
sliding-window layer attends to its last `sliding_window` positions; a DSA
layer to the groups its IndexPool (`models/hy_v4_flash/kernels/indexpool.py`)
selects, passed as group bits.
Each head has a learnable sink logit `s` that joins the softmax denominator
(`exp(s - max)`) inside the kernel.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.utils import set_weight_attrs

from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    static_verify_q_len,
)
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUMLAAttention,
)
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.adapter.quantization.configs import (
    should_quantize_on_load,
)
from vllm_torchtpu.models.hy_v4_flash import sequence_parallel as seqpar
from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.models.hy_v4_flash.all_reduce import gated_output_all_reduce
from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashTextConfig
from vllm_torchtpu.models.hy_v4_flash.kernels import (
    indexpool,
    mla,
)
from vllm_torchtpu.models.hy_v4_flash.ops.attention import (
    IndexPoolOpSpec,
    flash_mla_op,
    flash_mla_sharded_op,
    indexer_projections_op,
    indexpool_op,
    indexpool_split_ops,
    mla_gated_output_op,
    mla_prologue_op,
)
from vllm_torchtpu.models.hy_v4_flash.param_bank import stacked_entries
from vllm_torchtpu.runner.model_adapters import SparseMLAKVLayout


def rope_interleaved(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    """GPT-J (interleaved pair) RoPE over the last dim of `x`.

    `x` is `[T, ..., rope_dim]`; cos/sin are rounded to `x`'s dtype like
    vLLM's rotary cache, the rotation runs in f32.
    """
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    cos = freqs.cos().to(x.dtype).to(torch.float32)
    sin = freqs.sin().to(x.dtype).to(torch.float32)
    # Broadcast over the middle dims without reading the token count, which
    # the shape-variant traces must not do (`compilation/shape_variants.py`).
    for _ in range(x.dim() - 2):
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    x = x.to(torch.float32)
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return out.flatten(-2)


def keeps_unquantized_weights(*linears: nn.Module) -> bool:
    """Whether every linear keeps its weight unquantized: neither FP8 from the
    checkpoint nor quantized on load (`QUANTIZE_ON_LOAD_PREFIXES`)."""
    return all(
        isinstance(linear.quant_method, UnquantizedLinearMethod) for linear in linears
    )


def merge_rank_outputs(
    out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, w_uv: torch.Tensor
) -> torch.Tensor:
    """This rank's heads of the up-projected attention output, from every
    rank's output over its keys (`Settings.dsa_kv_shards`).

    Each rank up-projects all heads before the reduce-scatter, which then
    moves `v_head_dim` (128) values a head instead of the 512 latents, in
    head-major order.

    Args:
        out: `[T, H, 512]` output over this rank's keys.
        lse: `[T, H]` f32, its log-sum-exp.
        sinks: `[H]` the sink logits, which count once in the denominator.
        w_uv: `[H, 512, V]` bf16 value up-projection of every head.

    Returns:
        `[T, H / n, V]`: the sum over the ranks of each up-projected output
        weighed by its share of the denominator, this rank's heads.
    """
    group = get_tp_group()
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    # The log of the ranks' sums and the sink's term, by broadcasting: the
    # shape-variant traces must read no token count (`shape_variants`).
    sink = sinks.float()[None, :]
    top = torch.maximum(lses.amax(dim=0), sink)
    total = top + torch.log(torch.exp(lses - top).sum(dim=0) + torch.exp(sink - top))
    weight = torch.exp(lse - total).transpose(0, 1).unsqueeze(-1)
    up = torch.bmm(out.transpose(0, 1), w_uv.to(out.dtype))
    weighted = (up.float() * weight).to(out.dtype)
    local = group.reduce_scatter(weighted.contiguous(), dim=0)
    return local.transpose(0, 1).contiguous()


class HyFlashMLA(VllmTPUMLAAttention, SparseMLAKVLayout):
    """TPU MLA layer whose forward is the Hy4-Flash masked MLA kernel."""

    window: int | None = None
    # The window the runner declares for this layer's KV group
    # (`Settings.window_kv`), or None for a cache over the whole context.
    kv_sliding_window: int | None = None
    # A DFly draft layer: its verify windows are the drafter's `1 + K` blocks.
    draft: bool = False
    # `Settings.dsa_kv_shards`: the ranks that split this DSA layer's cache
    # (0: every rank keeps all of it). The layer then attends all `num_heads`
    # heads; `W_UV` keeps this rank's, for the output after the merge.
    kv_shards: int = 0
    # `Settings.dsa_kv_shards`: every layer's page holds 1/n of a block, which
    # a window layer's group takes as its block (0: pages of whole blocks).
    kv_token_shards: int = 0
    # A rank's page holds the positions of one word of the selection mask, so
    # the keys of a word are all on one rank.
    kv_shard_page_tokens: int = mla.TOKENS_PER_WORD

    def process_weights_after_loading(self, *args, **kwargs) -> None:
        super().process_weights_after_loading(*args, **kwargs)
        if self.kv_shards:
            if hasattr(self, "W_UV_scale") or self.W_UV.dtype != torch.bfloat16:
                raise NotImplementedError(
                    "Hy4-Flash: dsa_kv_shards needs a bf16 value up-projection"
                )
            # The merge up-projects every head (`merge_rank_outputs`); the
            # output then reads this rank's values through an identity.
            local = self.num_heads // self.kv_shards
            v_dim = self.W_UV.shape[2]
            eye = torch.eye(v_dim, dtype=torch.bfloat16, device=self.W_UV.device)
            self.W_UV_out = nn.Parameter(
                eye.expand(local, v_dim, v_dim).contiguous(), requires_grad=False
            )
            object.__setattr__(self, "_flash_op", flash_mla_sharded_op(self))
            return
        # Build the op outside the compiled forward (Dynamo cannot trace
        # `pallas.jax_op`).
        object.__setattr__(self, "_flash_op", flash_mla_op(self, self.window))

    def absorb(self, q_nope: torch.Tensor) -> torch.Tensor:
        """`[T, heads, kv_lora_rank]` queries from `[T, heads, qk_nope_head_dim]`."""
        input_dtype = q_nope.dtype
        ql_nope = torch.bmm(q_nope.transpose(0, 1), self.W_UK_T.to(input_dtype))
        if hasattr(self, "W_UK_T_scale"):
            ql_nope = ql_nope * self.W_UK_T_scale
        return ql_nope.transpose(0, 1).to(input_dtype)

    def forward_with_sinks(
        self,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        mask_words: torch.Tensor | None,
        sinks: torch.Tensor,
        sink_col: torch.Tensor,
        kv_rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`[T, heads, kv_lora_rank]` latent attention output, or with
        `kv_shards` this rank's heads up-projected `[T, heads / n, v_head_dim]`
        (`merge_rank_outputs`); `out_w_uv` takes either to the values.

        Args:
            ql_nope: `[T, heads, kv_lora_rank]` absorbed queries.
            q_pe: `[T, heads, qk_rope_head_dim]` (RoPE applied).
            kv_c_normed: `[T, kv_lora_rank]`.
            k_pe: `[T, qk_rope_head_dim]` (RoPE applied).
            mask_words: `[T, 1, W]` int32 group bits (DSA layers), or None
                (sliding-window layers).
            sinks: `[heads, L]` f32 stack of the layers' sink logits
                (`param_bank.stacked`).
            sink_col: `[1]` int32: this layer's column of `sinks`.
            kv_rank: `[1]` int32 TP rank, with `kv_shards`.
        """
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            # Memory probe before the cache is bound.
            out = torch.ones_like(ql_nope)
            if self.kv_shards:
                return out[:, : self.out_w_uv.shape[0], : self.out_w_uv.shape[1]]
            return out
        op = self.__dict__["_flash_op"]
        nope_cache, rope_cache = kv_cache
        if self.kv_shards:
            assert mask_words is not None and kv_rank is not None
            new_nope, new_rope, out, lse = op(
                nope_cache,
                rope_cache,
                ql_nope.contiguous(),
                q_pe.contiguous(),
                kv_c_normed.contiguous(),
                k_pe.contiguous(),
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                mask_words,
                kv_rank,
            )
            nope_cache.copy_(new_nope)
            rope_cache.copy_(new_rope)
            layer_sinks = torch.index_select(sinks, 1, sink_col)[:, 0]
            return merge_rank_outputs(out, lse, layer_sinks, self.W_UV)
        args = [
            nope_cache,
            rope_cache,
            ql_nope.contiguous(),
            q_pe.contiguous(),
            kv_c_normed.contiguous(),
            k_pe.contiguous(),
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
            sinks,
            sink_col,
        ]
        if mask_words is not None:
            args.append(mask_words)
        new_nope, new_rope, out = op(*args)
        nope_cache.copy_(new_nope)
        rope_cache.copy_(new_rope)
        return out

    @property
    def out_w_uv(self) -> torch.Tensor:
        """The up-projection of `forward_with_sinks`'s output: `W_UV`, or the
        identity on the values it already holds with `kv_shards`."""
        return self.W_UV_out if self.kv_shards else self.W_UV

    def up_project(self, out: torch.Tensor) -> torch.Tensor:
        """`[T, heads * v_head_dim]` from the latent `[T, heads, kv_lora_rank]`
        attention output (the values, with `kv_shards`)."""
        input_dtype = out.dtype
        out = torch.bmm(out.transpose(0, 1), self.out_w_uv.to(input_dtype))
        if hasattr(self, "W_UV_scale"):
            out = out * self.W_UV_scale
        return out.transpose(0, 1).to(input_dtype).flatten(1)


def _load_sink(param: torch.Tensor, loaded: torch.Tensor) -> None:
    """Keep this rank's heads of the per-head sink logits (all of them in a
    layer that attends every head, `HyFlashMLA.kv_shards`)."""
    local = param.shape[0]
    start = 0 if local == loaded.shape[0] else get_tensor_model_parallel_rank() * local
    param.data.copy_(loaded[start : start + local].to(param.dtype))


class HyFlashIndexer(nn.Module):
    """IndexPool projections and its two side caches (see
    `models/hy_v4_flash/kernels/indexpool.py`)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4FlashTextConfig,
        layer_idx: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.ratio = config.compressed_indexer_compress_ratio
        self.num_heads = config.compressed_indexer_num_attention_heads
        self.group_topk = config.compressed_indexer_group_topk
        self.eps = config.rms_norm_eps
        self.theta = config.rope_theta_for_layer(layer_idx)
        dim = indexpool.DIM
        self.query_projection = ReplicatedLinear(
            config.q_lora_rank,
            self.num_heads * dim,
            bias=False,
            prefix=f"{prefix}.query_projection",
        )
        self.head_weight_projection = ReplicatedLinear(
            config.hidden_size,
            self.num_heads,
            bias=False,
            prefix=f"{prefix}.head_weight_projection",
        )
        self.token_key_projection = ReplicatedLinear(
            config.hidden_size, dim, bias=False, prefix=f"{prefix}.token_key_projection"
        )
        self.token_key_norm = RMSNorm(dim, eps=self.eps)
        self.key_value_projection = nn.Module()
        self.key_value_projection.weight = nn.Parameter(
            torch.empty(dim, dim, dtype=torch.float32), requires_grad=False
        )
        self.key_gate_projection = nn.Module()
        self.key_gate_projection.weight = nn.Parameter(
            torch.empty(dim, dim, dtype=torch.float32), requires_grad=False
        )
        self.key_norm = nn.Module()
        self.key_norm.weight = nn.Parameter(
            torch.empty(dim, dtype=torch.float32), requires_grad=False
        )
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, dim, dtype=torch.float32), requires_grad=False
        )
        # The served settings that the selection ops and the caches follow
        # (`settings.Settings`), kept here so that no traced forward looks
        # them up.
        served = settings.from_config(vllm_config)
        self._sc_share = served.indexpool_sc_share
        self._verify_pages = served.indexpool_verify_pages
        self._sc_single = served.indexpool_sc_single_buffer
        self._split_verify = served.indexpool_split_verify
        self._fp8 = served.indexpool_fp8
        # Tokens of a full verify window, or None (`static_verify_q_len`).
        self._verify_q_len = static_verify_q_len(get_current_vllm_config())
        spec = IndexPoolOpSpec(
            theta=self.theta,
            eps=self.eps,
            group_topk=self.group_topk,
            verify_q_len=self._verify_q_len,
            sc_share=self._sc_share,
            verify_pages=self._verify_pages,
            sc_single=self._sc_single,
            split_verify=self._split_verify,
            fp8=self._fp8,
        )
        self._indexpool_op = indexpool_op(spec)
        # Sequence-parallel steps: each rank selects its own rows' prefill
        # tokens, and the ranks gather them (`forward`).
        self._update_op, self._split_select_op = indexpool_split_ops(spec)
        # One kernel for the three input projections and the key norm when the
        # linears keep bf16 weights.
        projections = (
            self.query_projection,
            self.head_weight_projection,
            self.token_key_projection,
        )
        self.fused_projections = keeps_unquantized_weights(*projections) and all(
            linear.weight.dtype == torch.bfloat16 for linear in projections
        )
        if self.fused_projections:
            self._projections_op = indexer_projections_op(self.eps)
        # Set by `allocate_caches` once the MLA block count is known.
        self.tail_cache: torch.Tensor | None = None
        self.pool_cache: torch.Tensor | None = None

    def allocate_caches(self, num_blocks: int, block_size: int, device) -> None:
        fp8 = self._fp8
        tile = indexpool.FP8_TILE_GROUPS if fp8 else indexpool.TILE_GROUPS
        if block_size % (tile * indexpool.GROUP):
            raise ValueError(
                f"The KV block size must be a multiple of {tile * indexpool.GROUP}"
            )
        ring = indexpool.ring_rows(static_verify_q_len(get_current_vllm_config()))
        self.tail_cache = torch.zeros(
            (num_blocks, ring, indexpool.DIM),
            dtype=torch.bfloat16 if fp8 else torch.float32,
            device=device,
        )
        self.pool_cache = torch.zeros(
            (num_blocks, *indexpool.pool_page_shape(block_size // self.ratio, fp8)),
            dtype=torch.int8 if fp8 else torch.bfloat16,
            device=device,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor,
        attn_metadata: Any,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if attn_metadata is None or self.tail_cache is None:
            # Memory probe: the MLA layer returns before reading the mask.
            return torch.zeros(
                (num_tokens, 1, 128), dtype=torch.int32, device=hidden_states.device
            )
        if self.fused_projections:
            query, head_weights, keys = self._projections_op(
                q_c,
                hidden_states,
                self.query_projection.weight,
                self.head_weight_projection.weight,
                self.token_key_projection.weight,
                self.token_key_norm.weight,
            )
        else:
            query = self.query_projection(q_c)[0]
            head_weights = self.head_weight_projection(hidden_states)[0]
            keys = self.token_key_norm(self.token_key_projection(hidden_states)[0])
        query = query.view(num_tokens, self.num_heads, -1)
        # The layers' stacks of pooling weights (`param_bank.stacked_entries`).
        stacks, indices = stacked_entries(
            query.device,
            (self.key_value_projection, "weight"),
            (self.key_gate_projection, "weight"),
            (self, "intra_group_ape"),
            (self.key_norm, "weight"),
        )
        meta = (
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
        if seqpar.active():
            tail, pool = self._update_op(
                keys.to(torch.bfloat16),
                *meta,
                self.tail_cache,
                self.pool_cache,
                *stacks,
                indices,
            )
            self.tail_cache.copy_(tail)
            self.pool_cache.copy_(pool)
            # Each rank selects its own rows where a prefill request scores
            # its groups (past `group_topk` groups), and the ranks gather
            # them; else every rank selects every row, which costs little.
            # Prefill requests follow the verify windows where this program
            # has them (as `select_groups` takes them), else the decodes.
            q_len = self._verify_q_len
            distribution = attn_metadata.request_distribution
            seq_lens = attn_metadata.seq_lens
            slot = torch.arange(seq_lens.shape[0], device=seq_lens.device)
            prefill = (slot >= distribution[0 if q_len is None else 1]) & (
                slot < distribution[2]
            )
            scored = prefill & (seq_lens > indexpool.GROUP * self.group_topk)
            if self._split_verify and q_len is not None:
                # Long verify windows split their selection as well.
                windows = (slot >= distribution[0]) & (slot < distribution[1])
                long_windows = seq_lens >= self._split_verify
                scored = scored | (windows & long_windows)
            split = scored.any().to(torch.int32).reshape(1)
            # `0, T, 0, 0` (no tensor literal: the compiled graph lifts those
            # to inputs that it never passes).
            lane = torch.arange(4, dtype=torch.int32, device=seq_lens.device)
            every_row = (lane == 1).to(torch.int32) * num_tokens
            own = seqpar.row_ranges(num_tokens, query.device)
            words = self._split_select_op(
                query,
                head_weights,
                self.pool_cache,
                *meta,
                own * split + every_row * (1 - split),
            )
            words = seqpar.gather_selected_rows(words, split)
        else:
            words, tail, pool = self._indexpool_op(
                query,
                head_weights,
                keys.to(torch.bfloat16),
                *meta,
                self.tail_cache,
                self.pool_cache,
                *stacks,
                indices,
            )
            self.tail_cache.copy_(tail)
            self.pool_cache.copy_(pool)
        return words


class HyFlashAttention(nn.Module):
    """Gated MLA with a learnable sink, sandwich post-norm and per-type
    top-k selection (window or IndexPool).

    Without `indexer`, a DSA layer takes its selection from the caller
    (`forward`'s `words`), as the DFly draft layers do; a `draft` layer
    verifies the drafter's `1 + K` blocks, never the target's windows.
    """

    # `[rows, 1, W]` int32 buffer that keeps the selection of every token of
    # the last forward (`keep_selections`), or None.
    selection_snapshot: torch.Tensor | None
    # `[1]` int32 TP rank (`HyFlashMLA.kv_shards`), or None.
    kv_rank: torch.Tensor | None

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4FlashTextConfig,
        layer_idx: int,
        quant_for: functools.partial | Any,
        prefix: str,
        indexer: bool = True,
        draft: bool = False,
    ) -> None:
        super().__init__()
        self.is_window = config.is_window_layer(layer_idx)
        prefix_attn = prefix
        tp = get_tensor_model_parallel_world_size()
        if self.is_window:
            heads = config.swa_num_attention_heads
            nope, rope = config.swa_qk_nope_head_dim, config.swa_qk_rope_head_dim
            v_dim = config.swa_v_head_dim
        else:
            heads = config.num_attention_heads
            nope, rope, v_dim = (
                config.qk_nope_head_dim,
                config.qk_rope_head_dim,
                config.v_head_dim,
            )
        if config.kv_lora_rank != 512 or rope != 64:
            raise ValueError("The TPU sparse MLA kernel needs latent 512 + RoPE 64")
        self.num_local_heads = heads // tp
        # A DSA layer whose cache the TP ranks split by token attends every
        # head on every rank (`HyFlashMLA.kv_shards`).
        served = settings.from_config(vllm_config)
        shards = served.dsa_kv_shards if served.dsa_kv_shards > 1 else 0
        self.kv_shards = 0 if self.is_window else shards
        attn_heads = heads if self.kv_shards else self.num_local_heads
        head_linear = ReplicatedLinear if self.kv_shards else ColumnParallelLinear
        self.nope, self.rope, self.v_dim = nope, rope, v_dim
        self.qk_head_dim = nope + rope
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.window = config.sliding_window
        eps = config.rms_norm_eps
        hidden = config.hidden_size

        self.q_a_proj = ReplicatedLinear(
            hidden,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.q_a_proj"),
            prefix=f"{prefix_attn}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden,
            self.kv_lora_rank + rope,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.kv_a_proj_with_mqa"),
            prefix=f"{prefix_attn}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps)
        self.q_b_proj = head_linear(
            self.q_lora_rank,
            heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.q_b_proj"),
            prefix=f"{prefix_attn}.q_b_proj",
        )
        self.kv_b_proj = head_linear(
            self.kv_lora_rank,
            heads * (nope + v_dim),
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.kv_b_proj"),
            prefix=f"{prefix_attn}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            hidden,
            heads * v_dim,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.linear_gate"),
            prefix=f"{prefix_attn}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            heads * v_dim,
            hidden,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.o_proj"),
            reduce_results=True,
            prefix=f"{prefix_attn}.o_proj",
        )
        self.post_proj_norm = RMSNorm(hidden, eps)
        self.learnable_sink_param = nn.Parameter(
            torch.zeros(attn_heads, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(self.learnable_sink_param, {"weight_loader": _load_sink})
        theta = config.rope_theta_for_layer(layer_idx)
        self.register_buffer(
            "inv_freq",
            theta ** (-torch.arange(0, rope, 2, dtype=torch.float32) / rope),
            persistent=False,
        )
        self.compressed_indexer = (
            None
            if self.is_window or not indexer
            else HyFlashIndexer(
                vllm_config, config, layer_idx, f"{prefix}.compressed_indexer"
            )
        )
        self.register_buffer("selection_snapshot", None, persistent=False)
        self.mla_attn = HyFlashMLA(
            num_heads=attn_heads,
            scale=self.qk_head_dim**-0.5,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            v_head_dim=v_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=vllm_config.cache_config,
            quant_config=None,
            prefix=f"{prefix}.attn",
            use_sparse=True,
        )
        self.mla_attn.window = self.window if self.is_window else None
        if self.is_window and not draft and served.window_kv:
            self.mla_attn.kv_sliding_window = self.window
        self.mla_attn.draft = draft
        # `[1]` int32 TP rank of a DSA layer whose cache the ranks split.
        self.register_buffer("kv_rank", None, persistent=False)
        if shards:
            # Every layer's pages hold this rank's 1/n of a block
            # (`kv_token_shards`); the DSA layers attend over theirs.
            self.mla_attn.kv_token_shards = shards
            if not self.is_window:
                self.mla_attn.kv_shards = shards
                self.register_buffer(
                    "kv_rank",
                    torch.tensor([get_tensor_model_parallel_rank()], dtype=torch.int32),
                    persistent=False,
                )
        # One Pallas kernel runs the projections up to the MLA kernel's inputs
        # when they are bf16 (chips without an FP8 MXU); it reads the weights
        # in vLLM's [out, in] layout.
        absorbed_bf16 = not should_quantize_on_load(self.mla_attn.prefix)
        dense = (self.q_a_proj, self.kv_a_proj_with_mqa, self.q_b_proj)
        self.fused_prologue = absorbed_bf16 and keeps_unquantized_weights(*dense)
        if self.fused_prologue:
            for linear in dense:
                setattr(linear, KEEP_VLLM_LAYOUT_ATTR, True)
            # With every head on each rank (`kv_shards`), 512-token blocks of
            # the 32 heads' outputs didn't fit a v6e's VMEM next to the weights
            # (observed).
            self._prologue_op = mla_prologue_op(eps, 128 if self.kv_shards else 512)
        # Likewise one kernel runs the output stage (W_UV, the sigmoid gate and
        # o_proj) up to the all-reduce.
        gated_output = (self.linear_gate, self.o_proj)
        self.fused_output = absorbed_bf16 and keeps_unquantized_weights(*gated_output)
        if self.fused_output:
            for linear in gated_output:
                setattr(linear, KEEP_VLLM_LAYOUT_ATTR, True)
            self._output_op = mla_gated_output_op()

    @property
    def output_norm(self) -> RMSNorm:
        return self.post_proj_norm

    def _prologue(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """The MLA kernel's inputs (`q_c` too, for the indexer) from the layer's
        linears and norms."""
        q_c = self.q_a_layernorm(self.q_a_proj(hidden_states)[0])
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        kv_c = self.kv_a_layernorm(kv[:, : self.kv_lora_rank].contiguous())
        k_pe = rope_interleaved(
            kv[:, self.kv_lora_rank :], positions, self.inv_freq
        ).to(hidden_states.dtype)
        q = self.q_b_proj(q_c)[0].unflatten(1, (self.mla_attn.num_heads, -1))
        ql_nope = self.mla_attn.absorb(q[..., : self.nope])
        q_pe = rope_interleaved(q[..., self.nope :], positions, self.inv_freq).to(
            hidden_states.dtype
        )
        return q_c, ql_nope, q_pe, kv_c, k_pe

    def keep_selections(self, rows: int, width: int) -> None:
        """Keep each forward's `[T, 1, W]` selection in `selection_snapshot`
        (`[rows, 1, width]`, `rows >= T` and `width >= W`): row `t`, words
        `:W` hold token `t`'s groups."""
        assert self.compressed_indexer is not None, "only an IndexPool layer"
        self.register_buffer(
            "selection_snapshot",
            torch.zeros(
                (rows, 1, width), dtype=torch.int32, device=self.inv_freq.device
            ),
            persistent=False,
        )

    def _select(self, hidden_states: torch.Tensor, q_c: torch.Tensor) -> torch.Tensor:
        """The IndexPool's selection, kept in `selection_snapshot` if set."""
        assert self.compressed_indexer is not None
        attn_metadata, _, _, _ = get_attention_context(self.mla_attn.layer_name)
        words = self.compressed_indexer(hidden_states, q_c, attn_metadata)
        snapshot = self.selection_snapshot
        if snapshot is not None:
            snapshot[: words.shape[0], :, : words.shape[2]].copy_(words)
        return words

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        normalize: bool = True,
        words: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The block output, after `post_proj_norm` unless not `normalize`.

        `words` is a DSA layer's `[T, 1, W]` selection when it has no
        IndexPool of its own."""
        if self.fused_prologue:
            stacks, indices = stacked_entries(
                hidden_states.device,
                (self, "inv_freq"),
                (self.q_a_layernorm, "weight"),
                (self.kv_a_layernorm, "weight"),
            )
            q_c, ql_nope, q_pe, kv_c, k_pe = self._prologue_op(
                hidden_states,
                positions,
                *stacks,
                self.kv_a_proj_with_mqa.weight,
                self.q_a_proj.weight,
                self.q_b_proj.weight,
                self.mla_attn.W_UK_T,
                indices,
            )
        else:
            q_c, ql_nope, q_pe, kv_c, k_pe = self._prologue(positions, hidden_states)
        if self.compressed_indexer is not None:
            assert words is None, "an IndexPool layer selects its own groups"
            words = self._select(hidden_states, q_c)
        assert (words is None) == self.is_window, "a DSA layer needs a selection"
        (sinks,), sink_col = stacked_entries(
            hidden_states.device, (self, "learnable_sink_param")
        )
        out = self.mla_attn.forward_with_sinks(
            ql_nope, q_pe, kv_c, k_pe, words, sinks, sink_col, self.kv_rank
        )
        if self.fused_output:
            out = self._fused_gated_output(out, hidden_states)
        else:
            out = self.mla_attn.up_project(out)
            gate = self.linear_gate(hidden_states)[0]
            out = (out.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))).to(
                hidden_states.dtype
            )
            out = self.o_proj(out)[0]
            if self.o_proj.reduce_results and self.o_proj.tp_size > 1:
                out = seqpar.take(out)
        return self.post_proj_norm(out) if normalize else out

    def _fused_gated_output(
        self, out: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """`o_proj(up_project(out) * sigmoid(linear_gate(x)))` by the fused
        kernel, all-reduced if `o_proj` reduces: in the same kernel where the
        Pallas all-reduce's two-shot would reduce it, or, with split streams
        (`sequence_parallel`), reduce-scattered by the ring in the same kernel
        in steps large enough for that to pay."""
        weights = (self.mla_attn.out_w_uv, self.linear_gate.weight, self.o_proj.weight)
        if not (self.o_proj.reduce_results and self.o_proj.tp_size > 1):
            return self._output_op(out, hidden_states, *weights)
        if seqpar.active():
            reduced = seqpar.reduce_gated_output(out, hidden_states, *weights)
        else:
            reduced = gated_output_all_reduce(out, hidden_states, *weights)
        if reduced is not None:
            return reduced
        return seqpar.reduce(self._output_op(out, hidden_states, *weights))


def quant_or_none(
    quant_config: QuantizationConfig | None, skipped: frozenset[str], name: str
) -> QuantizationConfig | None:
    """`quant_config` unless the checkpoint left `name` unquantized."""
    if quant_config is None or name in skipped:
        return None
    return quant_config
