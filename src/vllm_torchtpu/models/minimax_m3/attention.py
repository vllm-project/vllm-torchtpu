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
"""MiniMax Sparse Attention layer on TPU."""

import functools
from collections.abc import Callable

import torch
from torch import nn
from transformers import PreTrainedConfig
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MinimaxM3QKVParallelLinearWithIndexer,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.owned_kv_cache import TpuOwnedKVCache
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import index_reuse as msa_index_reuse
from vllm_torchtpu.models.minimax_m3 import (
    local_index_q,
    norm_hoist,
    quant,
    sp_ag_qkv,
    sp_o_proj,
)
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4
from vllm_torchtpu.models.minimax_m3.ops.msa import (
    get_msa_dcp_op,
    get_msa_op,
    get_msa_sharded_op,
)
from vllm_torchtpu.models.minimax_m3.ops.qk_norm_rope import get_qk_norm_rope_op

logger = init_logger(__name__)


class MiniMaxM3Cache(nn.Module, TpuOwnedKVCache):
    """One row per token in the packed MLA page layout.

    Holds ``[K | V]`` rows for the attention cache and index keys for the
    indexer cache; only the MSA kernels read it, so no attention backend's
    layout is involved. With ``token_shards > 1`` a page holds only every
    ``token_shards``-th token of its block (the index-cache shard of one
    tensor-parallel rank), packed as ``[pages, S / shards / p, p, W]``.
    Under DCP a page holds whole blocks: vLLM's logical block ``j`` of
    ``dcp * S`` tokens is block ``j * dcp + r`` on DCP rank ``r``
    (`kernels.msa_dcp`); the spec is per rank and DCP-sharded, so the
    scheduler counts ``dcp`` times the tokens per page. A DCP group wider
    than a KV head's replicas stores all of its ``G`` KV heads per row,
    ``[K_0 | V_0 | ... | K_G-1 | V_G-1]``.
    """

    def __init__(
        self,
        row_width: int,
        dtype: torch.dtype,
        prefix: str,
        token_shards: int = 1,
        scales_in_page: bool = False,
    ) -> None:
        super().__init__()
        self.row_width = row_width
        # 4-bit pages that carry their per-slot f32 scales in one extra word
        # row (`kernels.msa_fp4.scales_in_page`); needs row_width == block size.
        self.scales_in_page = scales_in_page and dtype == torch.uint8
        self.dtype = dtype
        self.prefix = prefix
        self.token_shards = token_shards
        self.kv_cache = torch.tensor([])
        # TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: (kind, stack row, layers per
        # row) of this cache in its layer-major stack, set by the attention
        # layer; KVCacheManager then binds the stack itself (None: a
        # per-layer cache, e.g. flag off).
        self.kv_stack: tuple[str, int, int] | None = None
        vllm_config = get_current_vllm_config()
        self.block_size = vllm_config.cache_config.block_size
        if self.block_size % token_shards:
            raise ValueError(
                f"block size {self.block_size} is not a multiple of the "
                f"{token_shards} index-cache shards"
            )
        static_forward_context = vllm_config.compilation_config
        static_forward_context = static_forward_context.static_forward_context
        if prefix in static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_forward_context[prefix] = self

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # MLAAttentionSpec budgets one row of row_width per token; a shard
        # stores 1 / token_shards of the rows, budgeted as a narrower row.
        # A 4-bit (uint8) row takes row_width / 2 bytes.
        width = self.row_width // 2 if self.dtype == torch.uint8 else self.row_width
        if self.scales_in_page:  # + one f32 scale per token
            width += 4
        return MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=width // self.token_shards,
            dtype=self.dtype,
        )

    def kv_cache_shape(self, num_blocks: int) -> tuple[int, ...] | None:
        tokens = self.block_size // self.token_shards
        if self.dtype == torch.uint8:
            # 4-bit: 8 tokens per 32-bit word of 4 bytes (`kernels.msa_fp4`),
            # plus the scale row when the page carries its scales.
            if self.scales_in_page and self.row_width != tokens:
                raise NotImplementedError(
                    f"folded scales need a {tokens}-wide row, got {self.row_width}"
                )
            return (num_blocks, tokens // 8 + self.scales_in_page, 4, self.row_width)
        if self.token_shards == 1:
            return None
        packing = 32 // (8 * self.dtype.itemsize)
        return (num_blocks, tokens // packing, packing, self.row_width)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return PallasMLAttentionBackend


class MiniMaxM3ScaleCache(MiniMaxM3Cache):
    """Scale pages of a layer's 4-bit caches: ``[pages, R, 128]`` f32, one
    page per KV block, lanes = the block's tokens (`kernels.msa_fp4`)."""

    def __init__(self, kv_heads: int, prefix: str) -> None:
        super().__init__(msa_fp4.scale_rows(kv_heads), torch.float32, prefix)
        if self.block_size != msa_fp4.SCALE_LANES:
            raise NotImplementedError(
                f"4-bit MSA caches need block size {msa_fp4.SCALE_LANES}, "
                f"got {self.block_size}."
            )

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # R f32 per token = one [R, 128] page per block.
        return MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.row_width,
            dtype=torch.float32,
        )

    def kv_cache_shape(self, num_blocks: int) -> tuple[int, ...] | None:
        return (num_blocks, self.row_width, msa_fp4.SCALE_LANES)


def tag_kv_stack_caches(
    kv_cache: MiniMaxM3Cache,
    index_cache: MiniMaxM3Cache,
    scale_cache: MiniMaxM3Cache | None,
    layer_id: int,
    share: int,
) -> None:
    """TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: tag a layer's caches with their
    rows in the layer-major stacks for KVCacheManager.initialize_kv_cache:
    kv / index row = layer id, scale row = layer // share. Only the scale
    page owner (layer % share == 0) tags the scale cache; the other layers
    hold a reference to the owner's module."""
    kv_cache.kv_stack = ("kv", layer_id, 1)
    index_cache.kv_stack = ("index", layer_id, 1)
    if scale_cache is not None and layer_id % share == 0:
        scale_cache.kv_stack = ("scale", layer_id // share, share)


# --additional-config key: shard the MSA index-K cache over the TP group
# (`kernels.msa` index-cache sharding). Part of the compile-cache key.
SHARD_INDEX_CACHE_KEY = "minimax_shard_index_cache"


def shard_index_cache_enabled(vllm_config: VllmConfig) -> bool:
    config = vllm_config.additional_config
    if not isinstance(config, dict):
        return False
    enabled = config.get(SHARD_INDEX_CACHE_KEY, False)
    if not isinstance(enabled, bool):
        raise ValueError(f"additional_config.{SHARD_INDEX_CACHE_KEY} must be a bool")
    return enabled


@functools.cache
def _dcp_rank_tensor(rank: int, device: str) -> torch.Tensor:
    """One ``int32[1]`` rank tensor shared by every MSA layer's buffer.

    Dynamo lifts a tensor shared by several modules as one graph input, so
    XLA can CSE the rank-dependent step metadata (KV-write runs, indexer work
    list) across layers instead of recomputing it in every layer. The sharing
    holds because the model is built on the target device: a later
    ``Module.to`` would give each layer its own copy again.
    """
    return torch.tensor([rank], dtype=torch.int32, device=device)


@functools.cache
def _dcp_lane_tensor(lane: int, device: str) -> torch.Tensor:
    """The ``int32[1]`` DCP-lane tensor of every MSA layer
    (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS), shared like
    `_dcp_rank_tensor` but never the same object as the rank tensor.

    A lane from `_dcp_rank_tensor`'s cache was the rank tensor itself on the
    ranks whose lane equals their DCP rank (TP ranks 0 and 3 at TP 8 / DCP 2),
    and Dynamo lifts one tensor as one graph input: those ranks traced the
    model with one input fewer and rank and lane folded into one value, so
    their programs differed from the other ranks' programs around the same
    collectives (warmup halts starting on TP rank 3).
    """
    return torch.tensor([lane], dtype=torch.int32, device=device)


@functools.cache
def _hadamard_tensor(n: int, device: str) -> torch.Tensor:
    """The bf16 Sylvester Hadamard matrix of `msa_fp4`, shared by every MSA
    layer as `_dcp_rank_tensor` is (a module buffer: built at load time,
    outside the traced forward)."""
    return torch.tensor(msa_fp4.hadamard(n), dtype=torch.bfloat16, device=device)


def cache_dtype(cache_config: CacheConfig | None) -> torch.dtype:
    """Storage dtype of both MSA caches for ``--kv-cache-dtype``."""
    name = cache_config.cache_dtype if cache_config is not None else "auto"
    if name in ("auto", "bfloat16"):
        return torch.bfloat16
    if name in ("fp8", "fp8_e4m3"):
        return torch.float8_e4m3fn
    if name == "int4_per_token_head":
        # 4-bit caches with per-token-head scales (`kernels.msa_fp4`).
        return torch.uint8
    raise NotImplementedError(
        f"MiniMax M3 on TPU supports --kv-cache-dtype auto, bfloat16, fp8 or "
        f"int4_per_token_head, got {name!r}."
    )


def norm_rope_heads(
    qkv: torch.Tensor | list[torch.Tensor],
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    norms: tuple[GemmaRMSNorm, GemmaRMSNorm, GemmaRMSNorm, GemmaRMSNorm],
    rotary_emb: nn.Module,
    op: Callable[..., tuple[torch.Tensor, ...]],
    weight_table: torch.Tensor | None = None,
    extra: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Split ``[q | k | v | index_q | index_k]`` and norm + rotate all but v
    in one kernel, `op` (`ops.qk_norm_rope.get_qk_norm_rope_op` for these
    head counts; it also fixes q's layout).

    The four Gemma RMSNorms differ only in their weights and RoPE acts on each
    head alone, so the kernel norms every head with its row of a per-head
    ``1 + w`` table, then rotates it, with the numerics of the TPU
    ``rms_norm`` provider and the FP32 rotary embedding.
    """
    if not rotary_emb.is_neox_style or rotary_emb.head_size != head_dim:
        raise NotImplementedError("MiniMax M3 rotates NeoX-style within each head.")
    q_norm, k_norm, index_q_norm, index_k_norm = norms
    if weight_table is not None:
        weight = weight_table
    else:
        weight = (
            torch.cat(
                [
                    q_norm.weight.expand(num_heads, head_dim),
                    k_norm.weight.expand(num_kv_heads, head_dim),
                    index_q_norm.weight.expand(num_kv_heads, head_dim),
                    index_k_norm.weight.expand(1, head_dim),
                ]
            ).float()
            + 1.0
        )
    assert all(n.variance_epsilon == q_norm.variance_epsilon for n in norms)
    first = qkv[0] if isinstance(qkv, list) else qkv
    cos_sin = rotary_emb._match_cos_sin_cache_dtype(first)
    cos_sin = cos_sin.index_select(0, positions.flatten())
    if isinstance(qkv, list):
        # TPU_MINIMAX_M3_QK_NORM_ROPE_V2: an SP step's two row pieces, read in place.
        return op(*qkv, cos_sin, weight)
    if extra is not None:
        # TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: the other lanes' index heads.
        return op(qkv, cos_sin, weight, extra)
    return op(qkv, cos_sin, weight)


def _step_rows(pieces: list[torch.Tensor]) -> torch.Tensor:
    """Rows of the all-gathered pieces (piece i: every rank's i-th row block
    of its shard) back in step order."""
    tp = get_tensor_model_parallel_world_size()
    x = torch.stack(pieces)
    n, rows = x.shape[:2]
    return x.view(n, tp, rows // tp, -1).transpose(0, 1).reshape(n * rows, -1)


class MiniMaxM3SparseAttention(nn.Module):
    """GQA attention over the KV blocks the lightning indexer selects.

    One fused GEMM emits ``[q | k | v | index_q | index_k]``. All four
    projections get a per-head Gemma RMSNorm and partial NeoX RoPE. K/V rows
    live in `kv_cache`, index keys in `index_cache`.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig | None,
        prefix: str,
        layer_id: int | None = None,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        sparse_cfg = config.sparse_attention_config
        self.total_num_heads = config.num_attention_heads
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.head_dim = config.head_dim
        self.index_head_dim = sparse_cfg["sparse_index_dim"]
        assert sparse_cfg["sparse_num_index_heads"] == config.num_key_value_heads
        assert self.index_head_dim == self.head_dim
        assert sparse_cfg["sparse_score_type"] == "max", sparse_cfg
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        scaling = self.head_dim**-0.5

        self.qkv_proj = MinimaxM3QKVParallelLinearWithIndexer(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            config.num_key_value_heads,
            sparse_cfg["sparse_num_index_heads"],
            self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        sp_o_proj.mark(self.o_proj)
        eps = config.rms_norm_eps
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=eps)
        self.index_q_norm = GemmaRMSNorm(self.index_head_dim, eps=eps)
        self.index_k_norm = GemmaRMSNorm(self.index_head_dim, eps=eps)
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters={
                "rope_theta": config.rope_theta,
                "partial_rotary_factor": config.partial_rotary_factor,
            },
        )
        # With one index head per rank, each rank can keep a 1 / tp share of
        # the index keys (`kernels.msa` index-cache sharding).
        shard = shard_index_cache_enabled(get_current_vllm_config())
        self.index_shards = tp_size if shard else 1
        if self.index_shards > 1 and tp_size != config.num_key_value_heads:
            raise NotImplementedError(
                f"additional_config.{SHARD_INDEX_CACHE_KEY} needs one index head "
                f"per rank (tensor parallel size {config.num_key_value_heads}), "
                f"got {tp_size}."
            )
        # Decode context parallelism: the ranks sharing this KV head split its
        # context by whole sparse blocks (`kernels.msa_dcp`).
        vllm_config = get_current_vllm_config()
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        if self.dcp_size > 1 and self.index_shards > 1:
            raise NotImplementedError(
                f"additional_config.{SHARD_INDEX_CACHE_KEY} does not combine with "
                "--decode-context-parallel-size."
            )
        # TP ranks per KV head; a DCP group wider than that spans several KV
        # heads, and each rank stores all of their rows for its blocks.
        self.kv_head_replicas = max(1, tp_size // config.num_key_value_heads)
        self.dcp_kv_heads = max(1, self.dcp_size // self.kv_head_replicas)
        dtype = cache_dtype(cache_config)
        self.kv_cache = MiniMaxM3Cache(
            2 * self.head_dim * self.dcp_kv_heads, dtype, prefix=f"{prefix}.attn"
        )
        self.index_cache = MiniMaxM3Cache(
            self.index_head_dim,
            dtype,
            prefix=f"{prefix}.attn.index_cache",
            token_shards=self.index_shards,
            # One DMA per page in the indexer instead of a page plus a scale page.
            scales_in_page=True,
        )
        self.fp4 = dtype == torch.uint8
        # Cached keys' norm over the exact ones' (`score_bound`).
        self.key_rounding = msa_attention_lse.KEY_ROUNDING[
            "int4" if self.fp4 else "fp8" if dtype.itemsize == 1 else "bf16"
        ]
        self.scale_cache = None
        # First K/V scale row of this layer in its scale page (> 0: a page
        # shared with the layers before it, TPU_MINIMAX_M3_KV4_SHARED_SCALES).
        self.scale_row0 = 0
        if self.fp4:
            if self.index_shards > 1:
                raise NotImplementedError(
                    "--kv-cache-dtype int4_per_token_head needs an unsharded "
                    f"index cache; got {self.index_shards} index shards."
                )
            share = self._scale_page_share(layer_id)
            owner = None if layer_id is None else layer_id - layer_id % share
            if share > 1 and owner != layer_id:
                # The owner layer (built first) holds the page; keep a plain
                # reference, not a submodule, so the page is allocated once.
                key = prefix.replace(
                    f".layers.{layer_id}.", f".layers.{owner}.", 1
                ) + ".attn.scale_cache"
                static = get_current_vllm_config().compilation_config
                object.__setattr__(
                    self, "scale_cache", static.static_forward_context[key]
                )
                self.scale_row0 = (layer_id - owner) * 2 * self.dcp_kv_heads
            else:
                self.scale_cache = MiniMaxM3ScaleCache(
                    self.dcp_kv_heads, prefix=f"{prefix}.attn.scale_cache"
                )
        msa_config = (
            scaling,
            sparse_cfg["sparse_topk_blocks"],
            sparse_cfg.get("sparse_init_block", 0),
            sparse_cfg.get("sparse_local_block", 0),
        )
        # (sm_scale, top-k blocks, init blocks, local blocks): read by the MKB call site (mkb_backbone).
        self.msa_config = msa_config
        # Cross-layer reuse of the block selection on decode steps
        # (`index_reuse`, TPU_MINIMAX_M3_MSA_INDEX_REUSE_DECODE; lossy).
        plan = (
            msa_index_reuse.plan_from_env(config.num_hidden_layers)
            if layer_id is not None
            else None
        )
        if plan is not None and self.dcp_size == 1:
            logger.warning_once(
                "%s: MSA index reuse needs --decode-context-parallel-size > 1; "
                "refused, every layer stays Full.",
                msa_index_reuse.ENV,
            )
            plan = None
        # TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: this layer's caches are the
        # layer-major stacks shared by every MSA layer (kv / index [L, ...] at
        # row = decoder layer id, scale [L / share, ...] at row = id // share),
        # and the MSA ops take the row as an int32[1] operand (a buffer: a
        # graph input, so one compiled op serves every layer).
        self.kv_stack_layer: int | None = None
        stack_layer = None
        if envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK:
            if layer_id is None or self.dcp_size == 1 or not self.fp4:
                raise NotImplementedError(
                    "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK needs a decoder layer "
                    "id, --decode-context-parallel-size > 1 and "
                    "--kv-cache-dtype int4_per_token_head"
                )
            self.kv_stack_layer = int(layer_id)
            tag_kv_stack_caches(
                self.kv_cache,
                self.index_cache,
                self.scale_cache,
                self.kv_stack_layer,
                self._scale_page_share(layer_id),
            )
            stack_layer = torch.tensor(
                [layer_id], dtype=torch.int32, device=str(torch.get_default_device())
            )
        # (A buffer slot either way, as dcp_lane.)
        self.register_buffer("kv_stack_layer_t", stack_layer, persistent=False)
        spec = vllm_config.speculative_config
        # The most query rows of a decode request (`index_reuse.is_decode_step`).
        self.decode_rows = 1 + (spec.num_speculative_tokens if spec else 0)
        self.layer_id = layer_id
        if self.dcp_size > 1:
            from vllm_torchtpu.distributed.dcp import get_dcp_rank, get_dcp_world_size

            if get_dcp_world_size() != self.dcp_size:
                raise RuntimeError(
                    f"DCP group of {get_dcp_world_size()} ranks, expected "
                    f"{self.dcp_size}."
                )
            reuse_kwargs = {"index_reuse": True} if plan is not None else {}
            if self.scale_row0:
                reuse_kwargs["scale_row0"] = self.scale_row0
            if self.kv_stack_layer is not None:
                # TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: the caches are the
                # [L, ...] stacks; one op set per scale_row0 serves every layer.
                reuse_kwargs["kv_stack"] = True
                reuse_kwargs["scale_share"] = self._scale_page_share(layer_id)
            self.msa_op = get_msa_dcp_op(
                *msa_config,
                self.dcp_size,
                self.kv_head_replicas,
                fp4=self.fp4,
                decode_rows=self.decode_rows,
                **reuse_kwargs,
            )
            if plan is not None and not self.msa_op.index_reuse:
                plan = None  # refused by the op's paths (logged there)
            # A buffer, not a Python int, so the rank is a graph input and
            # every DCP rank compiles the same program (see get_msa_dcp_op).
            self.register_buffer(
                "dcp_rank",
                _dcp_rank_tensor(get_dcp_rank(), str(torch.get_default_device())),
                persistent=False,
            )
            # TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS: this rank's DCP group
            # (TP rank // DCP), its part of the split index scoring.
            # (A buffer slot either way: a plain attribute of the same name
            # would make register_buffer raise.)
            lane = None
            if self.fp4 and envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS:
                lane = _dcp_lane_tensor(
                    get_tensor_model_parallel_rank() // self.dcp_size,
                    str(torch.get_default_device()),
                )
            self.register_buffer("dcp_lane", lane, persistent=False)
            if self.fp4:  # each rank rotates its own query heads (get_msa_dcp_op)
                self.register_buffer(
                    "hadamard",
                    _hadamard_tensor(self.head_dim, str(torch.get_default_device())),
                    persistent=False,
                )
        elif self.index_shards > 1:
            self.msa_op = get_msa_sharded_op(
                *msa_config, get_tensor_model_parallel_rank(), self.index_shards
            )
        else:
            self.msa_op = get_msa_op(*msa_config, fp4=self.fp4)
        # Set only when reuse runs: whether this layer scores on decode steps.
        self.index_reuse_full = None if plan is None else plan.is_full(layer_id)
        # A DCP group over one KV head reads q head-major (`get_msa_dcp_op`).
        self.q_head_major = self.dcp_size > 1 and self.dcp_kv_heads == 1
        self.norm_rope_op = get_qk_norm_rope_op(
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            eps,
            self.q_head_major,
        )
        # TPU_MINIMAX_M3_QK_NORM_ROPE_ROTATE_Q: the steps the attention op
        # takes rotated q on (`ops.msa._get_msa_dcp_fp4_op`) get it from a
        # variant of the kernel that rotates it.
        self.takes_rotated_q = getattr(self.msa_op, "takes_rotated_q", None)
        self.norm_rope_rot_op = None
        if self.q_head_major and self.takes_rotated_q is not None:
            self.norm_rope_rot_op = get_qk_norm_rope_op(
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                eps,
                self.q_head_major,
                rotate_q=True,
            )
        # TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: qkv_proj carries the other
        # lanes' index_q heads after index_k (once `local_index_q.prepare`
        # ran); kernel variants that norm + rotate them too.
        self.norm_rope_xq_ops = None
        if self.dcp_size > 1:
            extra = local_index_q.mark(self, self.fp4, tp_size)
            if extra:
                xq_op = functools.partial(
                    get_qk_norm_rope_op,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    eps,
                    self.q_head_major,
                    extra_index_heads=extra,
                )
                # (plain, rotating q): as norm_rope_op / norm_rope_rot_op.
                self.norm_rope_xq_ops = (
                    xq_op(rotate_q=False),
                    xq_op(rotate_q=True) if self.norm_rope_rot_op is not None else None,
                )
        # TPU_MINIMAX_M3_QK_NORM_ROPE_V2: an SP step's two gathered row pieces
        # (TPU_MINIMAX_M3_SP_ATTN_PIECES) read in place by one kernel call,
        # without the step-order concat (plain q, no index-split lanes).
        self.pieces_norm_rope_op = (
            get_qk_norm_rope_op(
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                eps,
                self.q_head_major,
                piece_ranks=tp_size,
            )
            if tp_size > 1
            and envs.TPU_MINIMAX_M3_QK_NORM_ROPE_V2
            and self.norm_rope_rot_op is None
            and self.norm_rope_xq_ops is None
            else None
        )

    def _scale_page_share(self, layer_id: int | None) -> int:
        """Layers per scale page: `msa_fp4.layers_per_scale_page` with
        TPU_MINIMAX_M3_KV4_SHARED_SCALES under DCP (whose ops take the row
        offset), else 1."""
        if not envs.TPU_MINIMAX_M3_KV4_SHARED_SCALES or layer_id is None:
            return 1
        if self.dcp_size == 1:
            logger.warning_once(
                "TPU_MINIMAX_M3_KV4_SHARED_SCALES needs "
                "--decode-context-parallel-size > 1; every layer keeps its "
                "own scale page."
            )
            return 1
        share = msa_fp4.layers_per_scale_page(self.dcp_kv_heads)
        logger.info_once(
            "MiniMax M3 4-bit caches: %d layers share each scale page "
            "(TPU_MINIMAX_M3_KV4_SHARED_SCALES).",
            share,
        )
        return share

    def score_bound(self, fp8_queries: bool = True) -> float:
        """``|q . k| * head_dim**-0.5`` bound from the loaded norms (see
        `msa_attention_lse.score_bound`), times the cache's key rounding and,
        for 4-bit caches with fp8 queries ("qk8") unless `fp8_queries` is
        False (kernels that keep bf16 queries), the queries' rounding."""
        rounding = self.key_rounding
        if (
            fp8_queries
            and self.fp4
            and "qk8" in msa_attention_lse.prefill_precision_levers()
        ):
            rounding *= msa_attention_lse._QK8_ROUNDING
        return msa_attention_lse.score_bound(
            self.q_norm.weight, self.k_norm.weight, self.head_dim, rounding
        )

    def _qkv(
        self,
        hidden_states: torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | sp_ag_qkv.ShardRows,
    ) -> torch.Tensor:
        if isinstance(hidden_states, sp_ag_qkv.ShardRows):
            # Un-gathered rows: qkv_proj gathers them as it multiplies.
            return sp_ag_qkv.ag_qkv(self, hidden_states)
        if isinstance(hidden_states, quant.NormedRows):
            method = self.qkv_proj.quant_method
            return method.apply_normed_rows(self.qkv_proj, hidden_states)
        if isinstance(hidden_states, tuple):
            e4m3_apply = getattr(self.qkv_proj.quant_method, "apply_e4m3_rows", None)
            if e4m3_apply is None:
                q8, row_scale = hidden_states
                qkv, _ = self.qkv_proj((q8.float() * row_scale).to(torch.bfloat16))
                return qkv
            # qkv_proj is bias-free and keeps the linear's forward = apply.
            return e4m3_apply(self.qkv_proj, *hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        return qkv

    def _iq_ext(
        self,
        ext: nn.Module,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list,
    ) -> torch.Tensor:
        """TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: the other lanes' index_q
        columns of the rows `_qkv` contracts, by qkv_proj's quant method and
        form (`local_index_q.ExtLinear`)."""
        method = self.qkv_proj.quant_method
        if isinstance(hidden_states, list):
            return _step_rows([self._iq_ext(ext, p) for p in hidden_states])
        if isinstance(hidden_states, quant.NormedRows):
            return method.apply_normed_rows(ext, hidden_states)
        if isinstance(hidden_states, tuple):
            e4m3_apply = getattr(method, "apply_e4m3_rows", None)
            if e4m3_apply is None:
                q8, row_scale = hidden_states
                rows = (q8.float() * row_scale).to(torch.bfloat16)
                return method.apply(ext, rows)
            return e4m3_apply(ext, *hidden_states)
        return method.apply(ext, hidden_states)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list | None,
        index_reuse: dict | None = None,
        project: bool = True,
        qkv: torch.Tensor | None = None,
        mkb_step: dict | None = None,
    ) -> torch.Tensor:
        """``index_reuse`` (MSA index reuse on) is a dict the step's layers
        share: on a decode step a Full layer leaves its selection in it for
        the Shared layers after it.

        ``hidden_states`` may come as e4m3 rows with per-row f32 scales
        (an SP step's e4m3 all-gather), which qkv_proj contracts as e4m3, or
        as a list of such gathered row pieces (model.py `_norm_gather_pieces`),
        or as this rank's un-gathered e4m3 rows (`sp_ag_qkv.ShardRows`), which
        qkv_proj gathers itself. ``project=False`` returns this rank's heads
        before o_proj. ``qkv`` (with hidden_states None) is qkv_proj's output,
        already computed (TPU_MINIMAX_M3_FUSED_RESIDUAL_AR). ``mkb_step``: the
        step's MKB plan (TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn): the chain runs
        as one MKB call."""
        if mkb_step is not None:
            from vllm_torchtpu.models.minimax_m3 import mkb_backbone

            if qkv is None:
                qkv = self._qkv(hidden_states)
            return mkb_backbone.attn_forward(self, mkb_step, qkv)
        qkv_pieces = None
        if qkv is None and isinstance(hidden_states, list):
            # An SP step's gathered row pieces (TPU_MINIMAX_M3_SP_ATTN_PIECES):
            # project each as it lands, then put the rows in step order (or,
            # TPU_MINIMAX_M3_QK_NORM_ROPE_V2, read two pieces in place).
            qkv = [self._qkv(p) for p in hidden_states]
            if len(qkv) == 2 and getattr(self, "pieces_norm_rope_op", None) is not None:
                qkv_pieces, qkv = qkv, None
            else:
                qkv = _step_rows(qkv)
        elif qkv is None:
            qkv = self._qkv(hidden_states)
        norm_rope_op = self.norm_rope_op
        rot_op = getattr(self, "norm_rope_rot_op", None)
        # TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q: the other lanes' index_q
        # columns from qkv_proj's companion on the buckets whose qkv form keeps
        # a column's bits whatever the GEMM's width (`local_index_q.applies`);
        # other steps read its parameters here too (`touch`, every trace takes
        # the same inputs in the same order) and keep the group exchange.
        xq_ops = getattr(self, "norm_rope_xq_ops", None)
        ext = None if xq_ops is None else local_index_q.ext_linear(self.qkv_proj)
        xq_in = lane_touch = None
        if ext is not None:
            if hidden_states is None:
                # A folded qkv (Kernel A qkvn, T <= MEGA_MOE_MAX_TOKENS): only
                # steps in the index-split rows read the lanes (refusals()
                # keeps qkvn out of them); the others touch the companion.
                if local_index_q.split_rows(qkv.shape[0]):
                    raise RuntimeError(
                        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q needs the qkv input rows"
                    )
                lane_touch = local_index_q.touch(ext)
            elif local_index_q.applies(hidden_states):
                xq_in = self._iq_ext(ext, hidden_states)[:, : ext.heads * self.head_dim]
                norm_rope_op, rot_op = xq_ops
            else:
                lane_touch = local_index_q.touch(ext)
        if qkv_pieces is not None:
            norm_rope_op = self.pieces_norm_rope_op
        elif rot_op is not None and self.takes_rotated_q(qkv.shape[0]):
            norm_rope_op = rot_op
        q, k, v, index_q, index_k, *xq = norm_rope_heads(
            qkv if qkv_pieces is None else qkv_pieces,
            positions,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            (self.q_norm, self.k_norm, self.index_q_norm, self.index_k_norm),
            self.rotary_emb,
            norm_rope_op,
            norm_hoist.qk_table(self),
            **({} if xq_in is None else {"extra": xq_in}),
        )
        num_tokens = (
            qkv.shape[0] if qkv_pieces is None else sum(x.shape[0] for x in qkv_pieces)
        )
        if not self.q_head_major:
            q = q.view(num_tokens, self.num_heads, self.head_dim)
        metadata = get_forward_context().attn_metadata
        kv_cache = self.kv_cache.kv_cache
        if not isinstance(metadata, dict) or kv_cache.numel() == 0:
            # Memory profiling runs before the caches are bound.
            attn_output = (q.transpose(0, 1) if self.q_head_major else q).reshape(
                num_tokens, self.q_size
            )
        else:
            layer_metadata = metadata[self.kv_cache.prefix]
            assert isinstance(layer_metadata, AttentionMetadata)
            index_q = index_q.view(num_tokens, self.num_kv_heads, self.index_head_dim)
            if self.index_shards > 1:
                # Every rank scores all index heads on its share of the keys.
                index_q = get_tp_group().all_gather(index_q.contiguous(), dim=1)
            extra = {"dcp_rank": self.dcp_rank} if self.dcp_size > 1 else {}
            if self.scale_cache is not None:
                extra["scale_cache"] = self.scale_cache.kv_cache
                if self.dcp_size > 1:
                    extra["hadamard"] = self.hadamard
                    if self.dcp_lane is not None:
                        extra["dcp_lane"] = (
                            self.dcp_lane
                            if lane_touch is None
                            else self.dcp_lane + lane_touch
                        )
            if self.kv_stack_layer_t is not None:
                extra["kv_stack_layer"] = self.kv_stack_layer_t
            if (
                index_reuse is not None
                and self.index_reuse_full is not None
                and msa_index_reuse.is_decode_step(
                    num_tokens, layer_metadata.seq_lens.shape[0], self.decode_rows
                )
            ):
                extra["index_reuse"] = index_reuse
                extra["full"] = self.index_reuse_full
            if xq:
                # Every lane's index query, lane order ([T, lanes, D]): the
                # split scoring takes them instead of the group exchange.
                extra["index_q_lanes"] = local_index_q.lane_heads(
                    index_q.reshape(num_tokens, self.index_head_dim),
                    xq[0],
                    self.dcp_lane,
                    xq[0].shape[1] // self.index_head_dim + 1,
                )
            attn_output = self.msa_op(
                q,
                k.view(num_tokens, self.num_kv_heads, self.head_dim),
                v.view(num_tokens, self.num_kv_heads, self.head_dim),
                index_q,
                index_k,
                kv_cache,
                self.index_cache.kv_cache,
                layer_metadata,
                **extra,
            )
            if attn_output.numel() == num_tokens * self.q_size * self.dcp_size != (
                num_tokens * self.q_size
            ):
                # TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS: a folded decode step's
                # partials of every head of the DCP group; o_proj and the TP
                # all-reduce sum them over the DCP ranks too.
                folded = attn_output.reshape(num_tokens, self.dcp_size * self.q_size)
                if not project:
                    raise RuntimeError("a folded DCP step has no per-rank heads")
                return sp_o_proj.fold_o_proj(
                    self.o_proj, folded, self.dcp_size, self.dcp_rank
                )
            attn_output = attn_output.reshape(num_tokens, self.q_size)
        if not project:
            return attn_output
        output, _ = self.o_proj(attn_output)
        return output
