# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

import dataclasses
import functools
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Literal, cast

import jax
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from torch_tpu._internal.pallas import pallas as pallas_impl
from vllm.compilation import backends as vllm_compilation_backends
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionLayer,
    AttentionType,
    MLAAttentionImpl,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

import vllm_torchtpu.kernels.experimental.batched_rpa.wrapper as rpa_batched_wrapper
from vllm_torchtpu import envs
from vllm_torchtpu.block_major_pool import (
    BlockMajorPoolLayout,
    flat_kernel_ids,
    kernel_view,
    unified_block_major_enabled,
)
from vllm_torchtpu.distributed.dcp import (
    dcp_group_spans_kv_heads,
    get_or_create_dcp_mesh,
)
from vllm_torchtpu.distributed.dcp import get_dcp_group as _get_dcp_group
from vllm_torchtpu.dtype_utils import (
    TPU_STR_DTYPE_TO_TORCH_DTYPE as TPU_STR_DTYPE_TO_TORCH_DTYPE,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    DCP_AXIS_NAME,
    indexer_kv_layout,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    get_kv_cache_shape as _get_indexer_kv_cache_shape,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.vllm_adapter import (
    PCP_STREAMING_RPA_INPUT_PARTITION_SPECS,
    PCP_STREAMING_RPA_OUTPUT_PARTITION_SPECS,
    get_pcp_streaming_mesh,
    invoke_pcp_streaming_op,
    make_pcp_streaming_rpa_kernel,
    pcp_streaming_jax_op,
)
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.v2 import kernel as mla_v2_kernel
from vllm_torchtpu.layers.adapter import cp_mla_attention as _cp_mla_attention
from vllm_torchtpu.layers.adapter.cp_attention import (
    build_dcp_kernels as _build_dcp_kernels,
)
from vllm_torchtpu.layers.adapter.cp_attention import (
    forward_with_dcp as _forward_with_dcp,
)
from vllm_torchtpu.layers.adapter.cp_mla_attention import (
    all_gather_heads,
    all_gather_q_nope_pe_heads,
    merge_attn_lse_pair,
    merge_lse_partials_scatter_heads,
    merge_rank0_window_lse,
)
from vllm_torchtpu.layers.adapter.draft_dcp_attention import DraftDcpAttention
from vllm_torchtpu.layers.adapter.pcp_kv_gather import is_pcp_kv_gather_metadata
from vllm_torchtpu.layers.core.attention_interface import (
    attention,
    attention_bundled,
    mla_attention,
    ragged_paged_attention,
    ragged_paged_attention_batched,
    uses_seq_along_lane_kv_page,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.pcp_workspace import pcp_chunk_pages
from vllm_torchtpu.layers.core.quantization import quantize_kv
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName
from vllm_torchtpu.tpu_info import get_chip_version
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# TPU requires the head size to be a multiple of 128.
TPU_HEAD_SIZE_ALIGNMENT = 128

_SPARSE_MLA_DCP_INPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # kv_cache_nope, this rank's position shard
    P(DCP_AXIS_NAME),  # kv_cache_rope
    P(),  # ql_nope
    P(),  # q_pe
    P(),  # kv_c_normed -- no all-gather: every rank already has it
    P(),  # k_pe
    # This rank's slice of every token's global top-k, already local indices.
    # Sharded, so the global leading dim is `dcp_size * num_tokens`.
    P(DCP_AXIS_NAME),  # local_topk_indices
    P(),  # seq_lens
    P(),  # block_tables (virtual page ordinals)
    P(),  # query_start_loc
    P(),  # request_distribution
)
_SPARSE_MLA_DCP_OUTPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # updated nope cache
    P(DCP_AXIS_NAME),  # updated rope cache
    P(DCP_AXIS_NAME),  # partial attention output over this rank's KV positions
    # Matching log-sum-exps, `-inf` where this rank owns nothing.
    P(DCP_AXIS_NAME),  # partial lse
)
_SPARSE_MLA_UNIFIED_DCP_INPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # unified kv_cache, this rank's position shard
    P(),  # ql_nope
    P(),  # q_pe
    P(),  # kv_c_normed
    P(),  # k_pe
    P(DCP_AXIS_NAME),  # local_topk_indices
    P(),  # seq_lens
    P(),  # block_tables
    P(),  # query_start_loc
    P(),  # request_distribution
)
_SPARSE_MLA_UNIFIED_DCP_OUTPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # updated unified cache
    P(DCP_AXIS_NAME),  # partial attention output
    P(DCP_AXIS_NAME),  # partial lse
)
_SPARSE_MLA_UNIFIED_DCP_EXPORT_OUTPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # updated unified cache
    P(DCP_AXIS_NAME),  # partial attention output
    P(DCP_AXIS_NAME),  # partial lse
    P(DCP_AXIS_NAME),  # gathered_nope
    P(DCP_AXIS_NAME),  # gathered_rope
    P(DCP_AXIS_NAME),  # raw_kv_lens
)
_SPARSE_MLA_UNIFIED_DCP_GATHERED_INPUT_PARTITION_SPECS = (
    P(),  # ql_nope
    P(),  # q_pe
    P(DCP_AXIS_NAME),  # gathered_nope
    P(DCP_AXIS_NAME),  # gathered_rope
    P(DCP_AXIS_NAME),  # raw_kv_lens
    P(),  # query_start_loc
    P(),  # request_distribution
)
_SPARSE_MLA_UNIFIED_DCP_GATHERED_OUTPUT_PARTITION_SPECS = (
    P(DCP_AXIS_NAME),  # partial attention output
    P(DCP_AXIS_NAME),  # partial lse
)


# `--additional-config` key (bool, default true): serve the sparse MLA
# SparseCore KV gather with the DMA ring. False stands it down to the nested
# emit_pipeline gather; outputs are bit-identical either way. A debug escape
# hatch for the ring kernel: delete once the ring has shipped a release
# without needing it.
SPARSE_MLA_SC_GATHER_RING_KEY = "tpu_sparse_mla_sc_gather_ring"


_GLM_SPARSE_MODEL_TYPES = ("glm_moe_dsa", "glm_loop", "glm_loop_text", "glm_loop_mtp")


def _use_glm52_sparse_mla(config: VllmConfig | None) -> bool:
    model_config = getattr(config, "model_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    text_model_type = getattr(hf_text_config, "model_type", None)
    model_type = (
        text_model_type
        if isinstance(text_model_type, str)
        else getattr(hf_config, "model_type", None)
    )
    return (
        isinstance(model_type, str)
        and model_type in _GLM_SPARSE_MODEL_TYPES
        and envs.TPU_GLM_DENSE_INDEXER_V2
        and envs.TPU_MLA_SPARSE_SPLIT_Q is not False
    )


def sparse_mla_sc_gather_ring(vllm_config: VllmConfig | None) -> bool:
    """Returns the `tpu_sparse_mla_sc_gather_ring` setting; a non-bool raises."""
    if vllm_config is None:
        return True
    additional_config = cast("dict[str, Any]", vllm_config.additional_config)
    value = additional_config.get(SPARSE_MLA_SC_GATHER_RING_KEY, True)
    if not isinstance(value, bool):
        raise ValueError(
            f"additional_config[{SPARSE_MLA_SC_GATHER_RING_KEY!r}] must be a bool, "
            f"got {value!r}"
        )
    if not value:
        logger.info_once(
            "additional_config[%r]=false: sparse MLA SparseCore KV gather uses "
            "emit_pipeline instead of the DMA ring.",
            SPARSE_MLA_SC_GATHER_RING_KEY,
        )
    return value


def _is_fp8_kv_cache_dtype(cache_dtype_str: str) -> bool:
    """Whether the name's storage dtype is fp8, so K/V are quantized; this
    covers a name a model directory registered with an fp8 storage dtype."""
    dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE.get(cache_dtype_str.lower().strip())
    return dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def _resolve_kv_cache_dtype(cache_dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(cache_dtype, torch.dtype):
        return cache_dtype
    normalized = cache_dtype.lower().strip()
    if normalized == "auto":
        raise ValueError(
            "cache_dtype='auto' must be resolved to a concrete torch.dtype "
            "before calling get_kv_cache_shape."
        )
    dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE.get(normalized)
    if dtype is None:
        raise ValueError(f"Unsupported KV cache dtype string: {cache_dtype}")
    return dtype


def get_dtype_packing(dtype: torch.dtype, packing_bits: int = 32) -> int:
    """Return number of dtype values packed into a packing_bits lane."""
    bits = torch.empty((), dtype=dtype).element_size() * 8
    if packing_bits % bits != 0:
        raise ValueError(
            f"The bit width must divide {packing_bits}, but got {bits} for "
            f"dtype={dtype}."
        )
    return packing_bits // bits


# HND is SEQ_ALONG_LANE: head_dim, not KV heads, fills the 32-bit words, so an
# fp8 page is genuinely half a bf16 one.
KV_LAYOUT_BY_VLLM_LAYOUT: dict[VllmKVCacheLayout, batched_rpa_configs.KVLayout] = {
    VllmKVCacheLayout.LBNHC: batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE,
    VllmKVCacheLayout.BLNHC: batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE,
    VllmKVCacheLayout.LBHNC: batched_rpa_configs.KVLayout.SEQ_ALONG_LANE,
    VllmKVCacheLayout.BLHNC: batched_rpa_configs.KVLayout.SEQ_ALONG_LANE,
}


def get_tpu_min_page_size(vllm_config: VllmConfig) -> int:
    parallel = vllm_config.parallel_config
    if parallel.prefill_context_parallel_size > 1:
        # PCP streaming loads one request's page table into VMEM. The SMEM
        # bound below applies to the non-PCP batched attention page table.
        return 1
    max_num_page_per_req = (
        1024 * 1024 // 2 // vllm_config.scheduler_config.max_num_seqs // 4
    )
    # DCP partitions KV pages across ranks. Keep the SMEM page-table bound
    # using the maximum rank-local context length, rounded up for a tail.
    dcp_size = parallel.decode_context_parallel_size
    local_max_model_len = cdiv(vllm_config.model_config.max_model_len, dcp_size)
    min_page_size = cdiv(local_max_model_len, max_num_page_per_req)
    min_page_size = 1 << (min_page_size - 1).bit_length()
    return min_page_size


def kv_page_head_padding(
    pool_page: tuple[int, ...],
    native_page: tuple[int, ...],
    pool_head_dim: int,
    head_size: int,
) -> int:
    """How far to pad q/k/v so they match the head width of the KV page.

    A layer writing its own native page needs no padding: the RPA kernels align
    head_dim themselves, and the head_dim=64 page packs K and V along its last
    axis, so that axis is twice the head width. Only a page defined by another
    spec, such as a draft layer sharing the target's unified pool, needs q/k/v
    padded out to the page width.

    `native_page` comes from `PallasAttentionBackend.get_kv_cache_shape`, the
    head-along-sublane layout. A SEQ_ALONG_LANE pool (`VLLM_KV_CACHE_LAYOUT=HND`)
    never matches it, so those layers keep the width rule they had before.

    Args:
        pool_page: Trailing `(heads, packing, head_dim)` axes of the allocated
            KV pool, after the block and page-size axes.
        native_page: The same trailing axes that
            `PallasAttentionBackend.get_kv_cache_shape` would allocate for this
            layer on its own pool.
        pool_head_dim: Effective head width of `pool_page`.
        head_size: Unpadded head size of this attention layer.

    Returns:
        Elements of zero-padding to append along the head dimension of q/k/v.
    """
    if pool_page == native_page or pool_head_dim <= head_size:
        return 0
    return pool_head_dim - head_size


def _reshape_packed_kv_cache(kv_cache: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    if kv_cache.shape[-2:] == shape[-2:]:
        return kv_cache.reshape(shape)
    # Changing head width must preserve the packed sublane axis; a plain
    # reshape interleaves packed bytes and can require a full-pool copy.
    packed = kv_cache.transpose(3, 0, 1, 2, 4)
    packed_shape = (shape[3], *shape[:3], shape[4])
    return packed.reshape(packed_shape).transpose(1, 2, 3, 0, 4)


def _pallas_rpa_kernel_impl(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sinks: jax.Array | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    mesh: jax.sharding.Mesh,
    sliding_window: int | None,
    skip_kv_update: bool,
    rpa_func,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    shard: bool = True,
    kv_block_cap: int | None = None,
    use_causal_mask: bool = True,
    kv_layout: batched_rpa_configs.KVLayout | None = None,
    block_major: bool = False,
    subpage_split: int = 1,
    chunk_prefill_size: int | None = None,
    kv_update_only: bool = False,
) -> tuple[jax.Array, jax.Array]:
    pool_shape = kv_cache.shape
    # Fold the block-major pool's `(num_blocks, rows_per_block, *page)` layout so
    # the kernel indexes flat kernel blocks along dim 0. Both reshapes compile to
    # zero-copy bitcasts on the donated buffer, preserving in-place updates.
    if block_major:
        kv_cache = kernel_view(kv_cache)
    packed_pool_shape = None
    if kv_cache.ndim == 4:
        if uses_seq_along_lane_kv_page(kv_layout, query.shape[2]):
            native_shape = rpa_batched_wrapper.get_kv_cache_shape(
                total_num_pages=1,
                page_size=pool_shape[3],
                actual_num_kv_heads=key.shape[1],
                actual_head_dim=query.shape[2],
                kv_dtype=kv_cache.dtype,
                kv_layout=batched_rpa_configs.KVLayout.SEQ_ALONG_LANE,
                chip_version=get_chip_version(),
            )
        else:
            native_shape = PallasAttentionBackend.get_kv_cache_shape(
                1,
                pool_shape[1],
                key.shape[1],
                query.shape[2],
                pallas_impl.JAX_TO_TORCH_DTYPE_MAP[kv_cache.dtype],
            )
        native_page_elements = math.prod(native_shape[1:])
        # A padded pool page can span several of this layer's native pages.
        pages_per_pool_page = math.prod(pool_shape[1:]) // native_page_elements
        packing = native_shape[3]
        packed_pool_shape = (pool_shape[0], pool_shape[1], 1, packing, pool_shape[3])
        kv_cache = _reshape_packed_kv_cache(
            kv_cache.reshape(packed_pool_shape),
            (pool_shape[0] * pages_per_pool_page, *native_shape[1:]),
        )
        # A `KernelBlockTable` already holds `subpage_split` ids per pool page,
        # so only the remaining factor is applied here.
        assert pages_per_pool_page % subpage_split == 0, (
            f"pool page holds {pages_per_pool_page} native pages, not a "
            f"multiple of subpage_split ({subpage_split})"
        )
        table_scale = pages_per_pool_page // subpage_split
        if table_scale > 1:
            block_tables = block_tables * table_scale
    metadata = AttentionMetadata(
        # NOTE: vLLM applies RoPE before attention,
        # so input_positions is not consumed here.
        input_positions=None,
        block_tables=block_tables,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        request_distribution=request_distribution,
    )
    new_kv_cache, outputs = attention(
        kv_cache,
        query,
        key,
        value,
        metadata,
        mesh,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        sinks=sinks,
        attention_chunk_size=sliding_window,
        skip_kv_update=skip_kv_update,
        rpa_func=rpa_func,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        shard=shard,
        kv_block_cap=kv_block_cap,
        use_causal_mask=use_causal_mask,
        kv_layout=kv_layout,
        chunk_prefill_size=chunk_prefill_size,
        kv_update_only=kv_update_only,
    )
    if len(pool_shape) == 4:
        # A 4-D pool is never block-major, so the ndim == 4 branch set this.
        assert packed_pool_shape is not None
        new_kv_cache = _reshape_packed_kv_cache(
            new_kv_cache, packed_pool_shape
        ).reshape(pool_shape)
    if block_major:
        new_kv_cache = new_kv_cache.reshape(pool_shape)
    return new_kv_cache, outputs


def _pallas_rpa_kernel_default(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sinks: jax.Array | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    mesh: jax.sharding.Mesh,
    sliding_window: int | None,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    skip_kv_update: bool,
    use_causal_mask: bool = True,
    block_major: bool = False,
    chunk_prefill_size: int | None = None,
    kv_update_only: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Default Pallas RPA kernel entry — used by `PallasAttentionBackendImpl`.

    Full signature (not `*args, **kwargs`) is required so `pallas.jax_op` can
    introspect argument types via `_verify_signature`.
    """
    return _pallas_rpa_kernel_impl(
        kv_cache,
        query,
        key,
        value,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        sinks,
        q_scale,
        k_scale,
        v_scale,
        mesh=mesh,
        sliding_window=sliding_window,
        skip_kv_update=skip_kv_update,
        rpa_func=ragged_paged_attention,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        use_causal_mask=use_causal_mask,
        block_major=block_major,
        chunk_prefill_size=chunk_prefill_size,
        kv_update_only=kv_update_only,
    )


# KV-fetch block cap (tokens) for the tp=1 eagle3 draft's local RPA kernel.
# Capping bkv shrinks the dominant KV scratch tile; the flash kernel loops over more KV
# chunks. 1024 was validated on Llama-3.1-8B (TP=2) and Qwen3-Coder-480b(TP=8). Models
# with many KV heads or longer sequences may need a smaller value to avoid VMEM OOM.
_DRAFT_KV_BLOCK_CAP = 1024


def _pallas_rpa_kernel_local(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sinks: jax.Array | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    mesh: jax.sharding.Mesh,
    sliding_window: int | None,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    skip_kv_update: bool,
    use_causal_mask: bool = True,
    chunk_prefill_size: int | None = None,
    kv_update_only: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Local (non-shard_map) RPA entry for the tp=1 eagle3 draft.

    Identical to `_pallas_rpa_kernel_default` but invokes the kernel WITHOUT
    shard_map (`shard=False`), so the output lands on the worker's own device
    instead of a global chip-0 partition. Also caps the KV-fetch block via
    `kv_block_cap` for speculative decoding draft model.
    """
    return _pallas_rpa_kernel_impl(
        kv_cache,
        query,
        key,
        value,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        sinks,
        q_scale,
        k_scale,
        v_scale,
        mesh=mesh,
        sliding_window=sliding_window,
        skip_kv_update=skip_kv_update,
        rpa_func=ragged_paged_attention,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        shard=False,
        kv_block_cap=_DRAFT_KV_BLOCK_CAP,
        use_causal_mask=use_causal_mask,
        chunk_prefill_size=chunk_prefill_size,
        kv_update_only=kv_update_only,
    )


def _pallas_rpa_kernel_default_bundled(
    kv_cache_bundle: jax.Array,
    layer_idx: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sinks: jax.Array | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    mesh: jax.sharding.Mesh,
    sliding_window: int | None,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    use_causal_mask: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Default bundled Pallas RPA kernel entry for block-major execution.

    Invoked when `VllmModelWrapperContext.kv_cache_bundle` is set. Matches the
    standard kernel entry point interface, taking the full KV cache bundle as the
    first argument and a dynamic int32 scalar layer_idx as the second argument.
    """
    if sinks is not None:
        # Attention sinks are unsupported in the bundled block-major kernel path.
        raise NotImplementedError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: attention sinks are not supported "
            "by the bundled RPA path"
        )
    metadata = AttentionMetadata(
        input_positions=None,
        block_tables=block_tables,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        request_distribution=request_distribution,
    )
    new_bundle, outputs = attention_bundled(
        kv_cache_bundle,
        layer_idx,
        query,
        key,
        value,
        metadata,
        mesh,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        attention_chunk_size=sliding_window,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        use_causal_mask=use_causal_mask,
    )
    return new_bundle, outputs


def _pallas_rpa_kernel_batched(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sinks: jax.Array | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    mesh: jax.sharding.Mesh,
    sliding_window: int | None,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    skip_kv_update: bool,
    use_causal_mask: bool = True,
    kv_layout: batched_rpa_configs.KVLayout,
    decode_query_size: int = 1,
    block_major: bool = False,
    subpage_split: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Batched-RPA Pallas kernel entry — used by
    `PallasBatchedRPAAttentionBackendImpl`."""
    return _pallas_rpa_kernel_impl(
        kv_cache,
        query,
        key,
        value,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        sinks,
        q_scale,
        k_scale,
        v_scale,
        mesh=mesh,
        sliding_window=sliding_window,
        skip_kv_update=skip_kv_update,
        rpa_func=(
            functools.partial(
                ragged_paged_attention_batched, decode_query_size=decode_query_size
            )
            if decode_query_size > 1
            else ragged_paged_attention_batched
        ),
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        use_causal_mask=use_causal_mask,
        kv_layout=kv_layout,
        block_major=block_major,
        subpage_split=subpage_split,
    )


# ======================================================================================
# VLLM Attention Backend
# ======================================================================================


@register_backend(AttentionBackendEnum.FLASH_ATTN)
class PallasAttentionBackend(AttentionBackend):
    # Backends whose kernels do not stage full block tables into TPU RPA SMEM
    # (for example, custom compressed/paged-window kernels) may set this to
    # False so TPUModelRunner._refresh_smem_request_caps skips their KV groups.
    uses_rpa_smem_page_table: bool = True
    supported_kv_cache_dtypes = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> type["PallasAttentionBackendImpl"]:
        return PallasAttentionBackendImpl

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> tuple[int, ...]:
        padded_head_size = (
            cdiv(head_size, TPU_HEAD_SIZE_ALIGNMENT) * TPU_HEAD_SIZE_ALIGNMENT
        )
        # Two different RPA kernels have different KV cache layouts:
        # - hd64 (head_dim=64): K/V packed along head_dim
        # - v3 (head_dim!=64): K/V packed along heads
        # The Pallas kernels expect a 5D KV cache:
        # [L, S, Kx2 / kv_packing, kv_packing, H]
        # where Kx2 = num_kv_heads for hd64 and Kx2 = num_kv_heads * 2 for v3.
        use_hd64 = head_size == 64
        # vLLM's OffloadingConnectorWorker.register_kv_caches probes this
        # method without a concrete dtype to discover the num_blocks logical
        # dimension (it only reads test_shape.index(num_blocks); see
        # vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py).
        # num_blocks is at dim 0 in our layout regardless of dtype, so return
        # a placeholder shape that satisfies the probe without resolving the
        # dtype.
        if (
            isinstance(cache_dtype_str, str)
            and cache_dtype_str.lower().strip() == "auto"
        ):
            num_kv_heads_x2 = num_kv_heads if use_hd64 else num_kv_heads * 2
            return (num_blocks, block_size, num_kv_heads_x2, 1, padded_head_size)
        kv_dtype = _resolve_kv_cache_dtype(cache_dtype_str)
        kv_packing = get_dtype_packing(kv_dtype)

        num_kv_heads_x2 = num_kv_heads if use_hd64 else num_kv_heads * 2
        num_kv_heads_x2 = cdiv(num_kv_heads_x2, kv_packing) * kv_packing
        return (
            num_blocks,
            block_size,
            num_kv_heads_x2 // kv_packing,
            kv_packing,
            padded_head_size,
        )

    @classmethod
    def get_shared_pool_shape(
        cls,
        num_blocks: int,
        kernel_block_size: int,
        packing: int,
        words_per_token: int,
        head_sizes: Sequence[int],
    ) -> tuple[int, int, int, int]:
        """Return the 4D shape of a shared KV cache pool."""
        del head_sizes
        return (num_blocks, kernel_block_size, packing, words_per_token)

    @classmethod
    def get_kv_cache_page_size_bytes(
        cls,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> int:
        """Return one Pallas KV-cache page size including layout padding.

        Sized through `cls` so a subclass reports what it actually allocates.
        """
        dtype = _resolve_kv_cache_dtype(cache_dtype_str)
        shape = cls.get_kv_cache_shape(
            1,
            block_size,
            num_kv_heads,
            head_size,
            dtype,
        )
        num_elements = functools.reduce(lambda x, y: x * y, shape, 1)
        return num_elements * torch.empty((), dtype=dtype).element_size()

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: torch.Tensor,
    ) -> None:
        raise RuntimeError("swap_blocks is not used for the TPU backend.")

    # In recent TPU generations, up to v6e, the SMEM size is 1MB. The
    # block_tables within the PallasMetadata constitute almost the entire SMEM
    # requirement. Its size is max_num_seqs * num_page_per_seq * 4 (Int). Here
    # we simply make sure that the size is smaller than half of SMEM capacity.
    @staticmethod
    def get_min_page_size(vllm_config: VllmConfig) -> int:
        return get_tpu_min_page_size(vllm_config)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[VllmKVCacheLayout, ...]:
        if envs.VLLM_TPU_BLOCK_MAJOR_KV:
            return (VllmKVCacheLayout.BLNHC,)
        return (VllmKVCacheLayout.LBNHC, VllmKVCacheLayout.BLNHC)

    @classmethod
    def supports_subpage_packing(cls) -> bool:
        """Whether unequal attention pages may share one pool as sub-pages.

        Off for this backend: packing has only been measured with the
        batched-RPA kernel, and `_pallas_rpa_kernel_default` does not take
        `subpage_split`.
        """
        return False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # TPU kernels consume packed records, including head/lane padding.
        # Publish their byte geometry so vLLM computes native L/B strides
        # from the same page size as the TPU allocation.
        page_bytes = cls.get_kv_cache_page_size_bytes(
            spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype
        )
        return dataclasses.replace(
            spec, num_head_slots=1, state_content_bytes=page_bytes // spec.block_size
        )

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (1, 0, 2, 3, 4, 5)
        return (0, 1, 2, 3, 4)

    @staticmethod
    def get_max_num_seqs(model_len: int, page_size: int) -> int:
        num_page_per_req = cdiv(model_len, page_size)
        return PallasAttentionBackend.get_max_num_seqs_for_pages(num_page_per_req)

    @staticmethod
    def get_max_num_seqs_for_pages(pages_per_req: int) -> int:
        """Budget the page table actually prefetched into SMEM."""
        if pages_per_req <= 0:
            raise ValueError("pages_per_req must be positive")
        return 1024 * 1024 // 2 // pages_per_req // 4

    # TPU has limited SREGs (scalar registers), if page_size is too small, we
    # can spill SREGs easily which leads to bad performance. Up to 8192 tokens
    # we split max-model-len into 16 pages to make the spill less likely, and
    # keep the page size in [16, 256].
    @staticmethod
    def get_page_size(vllm_config: VllmConfig) -> int:
        # Longer contexts use 128-token pages. KV offload moves one page of one
        # layer per transfer, so smaller pages multiply the transfer count. The
        # RPA kernels size their VMEM blocks in tokens (bkv_sz) and only align
        # them to the page size, so the page size does not set VMEM use. 128 is
        # the smallest page the CUSTOM backend supports, which keeps both
        # backends on the same page size and prefix-cache granularity.
        # TpuPlatform.update_block_size_for_backend still raises the page size
        # to get_min_page_size when the block table would not fit in SMEM.
        if vllm_config.model_config.max_model_len > 8192:
            return 128
        page_size = next_power_of_2(vllm_config.model_config.max_model_len) // 16
        if page_size <= 16:
            return 16
        if page_size >= 256:
            return 256
        return page_size


@register_backend(AttentionBackendEnum.CUSTOM)
class PallasBatchedRPAAttentionBackend(PallasAttentionBackend):
    """Pallas attention backend wired to the batched-RPA kernel.

    Registered under `AttentionBackendEnum.CUSTOM` by
    `TpuPlatform.pre_register_and_update`; user opts in via
    `--attention-backend CUSTOM`. The Impl subclass sets `use_batched_rpa=True`,
    which plumbs through `_pallas_rpa_kernel` → `attention()` →
    `sharded_ragged_paged_attention()` to pick the batched kernel function.
    Any multiple of 128 is a valid page size for this kernel;
    `get_preferred_block_size` is overridden so the auto-selected default (no
    `--block-size` given) stays at 256. Under `VLLM_KV_CACHE_LAYOUT=HND`, the
    non-PCP kernel accepts only page size 128; PCP streaming retains support
    for every multiple of 128 listed below.
    """

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type["PallasBatchedRPAAttentionBackendImpl"]:
        return PallasBatchedRPAAttentionBackendImpl

    @classmethod
    def supports_subpage_packing(cls) -> bool:
        # Sub-page packing has only been benchmarked on TPU_7X.
        return get_chip_version() == pltpu.ChipVersion.TPU_7X

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[VllmKVCacheLayout, ...]:
        return (VllmKVCacheLayout.LBNHC, VllmKVCacheLayout.LBHNC)

    @classmethod
    def get_shared_pool_shape(
        cls,
        num_blocks: int,
        kernel_block_size: int,
        packing: int,
        words_per_token: int,
        head_sizes: Sequence[int],
    ) -> tuple[int, int, int, int]:
        if not head_sizes or all(head_size == 64 for head_size in head_sizes):
            return (num_blocks, kernel_block_size, packing, words_per_token)
        kv_layout = KV_LAYOUT_BY_VLLM_LAYOUT[
            get_current_vllm_config().cache_config.get_resolved_kv_cache_layout()
        ]
        per_layer = [
            uses_seq_along_lane_kv_page(kv_layout, head_size)
            for head_size in head_sizes
        ]
        if any(per_layer) and not all(per_layer):
            raise NotImplementedError(
                "Shared 4D KV cache pools under SEQ_ALONG_LANE "
                "(VLLM_KV_CACHE_LAYOUT=HND) cannot mix head_dim==64 with "
                "other head sizes."
            )
        if all(per_layer):
            return (num_blocks, words_per_token, packing, kernel_block_size)
        return (num_blocks, kernel_block_size, packing, words_per_token)

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> tuple[int, ...]:
        is_auto = (
            isinstance(cache_dtype_str, str)
            and cache_dtype_str.lower().strip() == "auto"
        )
        # Resolve the layout last: the dtype-less probe and hd64 callers
        # do not need a current vLLM config.
        if head_size == 64 or is_auto:
            return PallasAttentionBackend.get_kv_cache_shape(
                num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str
            )
        kv_layout = KV_LAYOUT_BY_VLLM_LAYOUT[
            get_current_vllm_config().cache_config.get_resolved_kv_cache_layout()
        ]
        if not uses_seq_along_lane_kv_page(kv_layout, head_size):
            return PallasAttentionBackend.get_kv_cache_shape(
                num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str
            )
        torch_dtype = _resolve_kv_cache_dtype(cache_dtype_str)
        # Resolve the chip here rather than in the kernel: the scheduler
        # process calls this and owns no chip, so the wrapper must not query a
        # live device.
        return rpa_batched_wrapper.get_kv_cache_shape(
            total_num_pages=num_blocks,
            page_size=block_size,
            actual_num_kv_heads=num_kv_heads,
            actual_head_dim=head_size,
            kv_dtype=pallas_impl.TORCH_TO_JAX_DTYPE_MAP[torch_dtype],
            kv_layout=kv_layout,
            chip_version=get_chip_version(),
        )

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        if (
            get_current_vllm_config().cache_config.get_resolved_kv_cache_layout()
            is VllmKVCacheLayout.LBHNC
            and get_current_vllm_config().parallel_config.prefill_context_parallel_size
            > 1
        ):
            return [128, 256, 512, 1024, 2048, 4096]
        return [128, 256]


class PallasAttentionBackendImpl(AttentionImpl):
    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset(
        {PcpShardingPlanName.INTERLEAVED}
    )
    layer_idx: int
    _kernel_instance_counter = 0
    # Registry of shared custom ops keyed to avoid registering duplicate Pallas
    # kernels for layers with identical configs.
    # Mapping of (sliding_window, mesh, q_scale, k_scale, v_scale) -> custom op
    _kernel_registry: dict = {}

    # Each Impl subclass points at its own RPA kernel entry function. Wrapped
    # with `staticmethod` so attribute access through `self` doesn't bind it
    # as a method. Subclasses override this to select a different kernel.
    _kernel_entry: ClassVar[Callable[..., tuple[jax.Array, jax.Array]]] = staticmethod(
        _pallas_rpa_kernel_default
    )
    _kernel_op_prefix: ClassVar[str] = "pallas::rpa_kernel"
    decode_query_size: int = 1
    # Query tokens per request in RPA v3's fixed-length PREFILL stage. Set by a
    # speculative drafter whose forward holds exactly this many queries per
    # request (DFlash: one draft block). None leaves the stage out of the
    # kernel, and RPA v3 then skips requests routed to it.
    chunk_prefill_size: int | None = None
    # Set before initialize_kernel() by a caller that writes K/V through this
    # layer without attending (the DFlash/DSpark draft's context K/V), so the
    # kernel for forward(kv_update_only=True) is built before torch.compile
    # traces the model. `has_kv_update_only_kernel` says whether it was.
    kv_update_only_requested: bool = False
    has_kv_update_only_kernel: bool = False

    # Bundled (block-major) RPA kernel entry: accepts the full KV cache bundle
    # and a dynamic scalar layer_idx. Registered under a dedicated prefix to avoid
    # collisions with layer-major ops in the shared registry.
    _kernel_entry_bundled: ClassVar = staticmethod(_pallas_rpa_kernel_default_bundled)
    _kernel_op_prefix_bundled: ClassVar[str] = "pallas::rpa_kernel_bundled"

    # Class-level registry of bundled kernel instances. Layers sharing identical
    # configurations reuse a single custom op, emitting one shared OpOverload node
    # across the FX graph rather than duplicating JAX tracing and MLIR compilation.
    _bundled_kernel_registry: ClassVar[dict] = {}

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.sliding_window = sliding_window
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.use_causal_mask = kwargs.get("use_causal_mask", True)

        if alibi_slopes is not None:
            raise NotImplementedError("Alibi slopes is not supported.")

        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "Encoder self-attention and "
                "encoder/decoder cross-attention "
                "are not implemented for "
                "PallasAttentionBackendImpl"
            )

        self.kv_cache_quantized_dtype = None
        # Only set kv_cache_quantized_dtype for fp8 KV cache
        if _is_fp8_kv_cache_dtype(kv_cache_dtype):
            self.kv_cache_quantized_dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE[
                kv_cache_dtype.lower().strip()
            ]

        # Store sinks for attention sink optimization
        self.sinks = sinks
        if self.sinks is not None:
            assert self.sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                "heads in the layer"
            )
        # Cache the resolved config values during construction: compiled
        # forwards have no active vLLM config and must not look it up.
        vllm_config = get_current_vllm_config()
        self.kv_layout = KV_LAYOUT_BY_VLLM_LAYOUT[
            vllm_config.cache_config.get_resolved_kv_cache_layout()
        ]
        # Whether kernels consume the merged block-major unified pool via
        # `kernel_view` and block tables remapped by `flat_kernel_ids`.
        self._bm_kernel = unified_block_major_enabled(vllm_config)
        self._pool_is_seq_along_lane = (
            isinstance(self, PallasBatchedRPAAttentionBackendImpl)
            and self.kv_layout is batched_rpa_configs.KVLayout.SEQ_ALONG_LANE
        )
        self.rpa_kernel = None
        # Populated by initialize_kernel() before torch.compile traces the
        # model. Forward can then reuse the custom op without resolving a PCP
        # mesh from inside Dynamo's fullgraph capture.
        self._kernel_config_cache: dict = {}
        # Set by initialize_kernel() when PCP routes this layer to the
        # streaming kernel.
        self._pcp_streaming = False
        # DCP (Decode Context Parallelism) state. Populated by initialize_kernel()
        # when decode_context_parallel_size > 1.
        self.dcp_world_size = 1
        self.dcp_rank = 0
        # Set before initialize_kernel() to keep this layer's KV whole on every
        # DCP rank (see `kv_cache_manager.dcp_replicated_page_tokens`): it then
        # attends like a non-DCP layer, over pages of block_size * dcp tokens
        # that line up with the DCP-sharded layers' logical blocks.
        self.kv_replicated_over_dcp = False
        # Set by a drafter whose KV is DCP-sharded like the target's
        # (`enable_sharded_draft_dcp`): the drafter's implementation then
        # writes the context K/V and attends, and `initialize_kernel` builds
        # no kernel for the layer. Off by default.
        self.sharded_draft_dcp: DraftDcpAttention | None = None
        # KV heads per row of that sharded cache.
        self.sharded_draft_dcp_kv_heads = 0
        self.rpa_dcp_cache_kernel = None  # CACHE_ONLY pass, returns (out, lse)
        self.rpa_dcp_new_kernel = None  # NEW_TOKENS_ONLY pass, returns (out, lse)
        # Block-major bundled kernel and pre-allocated layer index. Initialized by
        # setup_bundled() after bundle allocation and prior to torch.compile tracing.
        # During profile_run, ctx.kv_cache_bundle is None and forward falls back to
        # standard execution.
        self.rpa_kernel_bundled = None
        self._bundle_layer_idx_tensor: torch.Tensor | None = None
        # `(pool_index, layout)` identifying this layer's region in the merged
        # block-major unified pool; populated by `set_block_major_pool()`.
        self._bm_region: tuple[int, BlockMajorPoolLayout] | None = None
        # Kernel pages per manager block for this layer in a shared 4D pool.
        self._subpage_split = 1

    def set_subpage_split(self, subpage_split: int) -> None:
        """Set how many kernel pages one of this layer's manager blocks spans."""
        assert subpage_split >= 1
        if self._subpage_split != subpage_split:
            self._subpage_split = subpage_split
            self._kernel_config_cache.clear()

    def set_block_major_pool(
        self, pool_index: int, layout: BlockMajorPoolLayout
    ) -> None:
        """Binds this layer to its region index within the merged block-major pool."""
        assert self._bm_kernel, "kernels were built for per-region pools"
        self._bm_region = (pool_index, layout)

    @classmethod
    def _allocate_kernel_instance_id(cls) -> int:
        kernel_instance_id = cls._kernel_instance_counter
        cls._kernel_instance_counter += 1
        return kernel_instance_id

    def _kernel_chunk_prefill_size(
        self, use_pcp_streaming: bool, entry_params: Mapping[str, Any]
    ) -> int | None:
        """The chunk_prefill_size the layer-major kernel gets: only RPA v3
        entries declare it (`entry_params` is the entry's signature). They
        pass it to the hd64 kernel for head_dim 64, which has the stage too."""
        if use_pcp_streaming or "chunk_prefill_size" not in entry_params:
            return None
        return self.chunk_prefill_size

    def fixed_length_stage(self, q_len: int) -> Literal["decode", "prefill"] | None:
        """The stage of the built layer-major kernel that takes requests of
        exactly `q_len` queries, or None if only MIXED does.

        A request routed to a stage the kernel lacks is skipped silently, so
        callers that route rows by stage must ask this. RPA v3 has a PREFILL
        stage of `chunk_prefill_size` queries when that is set, and so does
        the hd64 kernel that `sharded_ragged_paged_attention` runs for
        head_dim 64.
        """
        if self.rpa_kernel is None:
            return None
        entry_params = inspect.signature(self._kernel_entry).parameters
        built = self._kernel_chunk_prefill_size(self._pcp_streaming, entry_params)
        return "prefill" if built == q_len else None

    def _build_rpa_kernel(
        self,
        q_scale: float | None,
        k_scale: float | None,
        v_scale: float | None,
        skip_kv_update: bool = False,
        use_pcp_streaming: bool = False,
        cp_kv_cache_interleave_size: int = 0,
        block_major: bool = False,
        kv_update_only: bool = False,
    ):
        ctx = get_vllm_model_wrapper_context()
        vllm_config = cast("VllmConfig | None", ctx.vllm_config)
        max_model_len = (
            vllm_config.model_config.max_model_len
            if use_pcp_streaming and vllm_config is not None
            else None
        )
        pcp_kv_layout = (
            self.kv_layout
            if use_pcp_streaming
            else batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE
        )
        config_key = (
            self._kernel_op_prefix,
            self.sliding_window,
            q_scale,
            k_scale,
            v_scale,
            use_pcp_streaming,
            cp_kv_cache_interleave_size,
            max_model_len,
            pcp_kv_layout,
            self.decode_query_size,
            block_major,
            self._subpage_split,
            # The requested size: the size the kernel gets follows from it, the
            # entry, PCP streaming (both in this key) and per-layer constants.
            self._kernel_entry,
            self.chunk_prefill_size,
            kv_update_only,
        )
        existing = self._kernel_config_cache.get(config_key)
        if existing is not None:
            return existing
        entry_params = inspect.signature(self._kernel_entry).parameters
        chunk_prefill_size = self._kernel_chunk_prefill_size(
            use_pcp_streaming, entry_params
        )

        # Reuse an existing custom op if one with the same config already exists.
        # `_kernel_op_prefix` is included so subclasses (e.g. the batched RPA
        # variant) don't collide with the base impl in the shared registry.
        # `skip_kv_update` is part of the key so KV-sharing (read-only) layers
        # get their own kernel variant and never share an op with KV-owning
        # layers of an otherwise-identical config.
        mesh, op_mesh, input_partition_specs = self._select_kernel_mesh(
            ctx.mesh, use_pcp_streaming
        )
        output_partition_specs = PCP_STREAMING_RPA_OUTPUT_PARTITION_SPECS
        if use_pcp_streaming and block_major:
            # The merged pool inserts rows_per_block before the page axes.
            # Keep TP on the head axis when sizing native Pallas placeholders.
            cache_spec = cast(tuple[P, ...], input_partition_specs)[0]
            cache_spec = P(cache_spec[0], None, *cache_spec[1:])
            input_partition_specs = (
                cache_spec,
                *cast(tuple[P, ...], input_partition_specs)[1:],
            )
            output_partition_specs = (cache_spec, output_partition_specs[1])
        registry_key = (
            self._kernel_op_prefix,
            self.sliding_window,
            self.scale,
            self.logits_soft_cap,
            id(mesh),
            q_scale,
            k_scale,
            v_scale,
            skip_kv_update,
            use_pcp_streaming,
            cp_kv_cache_interleave_size,
            max_model_len,
            self.use_causal_mask,
            pcp_kv_layout,
            self.decode_query_size,
            block_major,
            self._subpage_split,
            chunk_prefill_size,
            kv_update_only,
        )
        existing = self._kernel_registry.get(registry_key)
        if existing is not None:
            self._kernel_config_cache[config_key] = existing
            return existing

        kernel_instance_id = self._allocate_kernel_instance_id()
        op_name = f"{self._kernel_op_prefix}_{kernel_instance_id}"

        pcp_make_kwargs: dict[str, Any] = {}
        if use_pcp_streaming:
            pcp_make_kwargs = dict(
                mesh=mesh,
                sliding_window=self.sliding_window,
                sm_scale=self.scale,
                soft_cap=self.logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                skip_kv_update=skip_kv_update,
                cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
                kv_layout=pcp_kv_layout,
                block_major=block_major,
            )
            wrapped_fn = make_pcp_streaming_rpa_kernel(**pcp_make_kwargs)
        else:
            entry_kwargs: dict[str, Any] = {}
            if "kv_layout" in entry_params:
                entry_kwargs["kv_layout"] = self.kv_layout
            elif self._pool_is_seq_along_lane:
                raise NotImplementedError(
                    "VLLM_KV_CACHE_LAYOUT=HND allocated SEQ_ALONG_LANE pages for this "
                    f"layer, but its kernel {self._kernel_entry.__name__} takes no "
                    "kv_layout and would read them as HEAD_ALONG_SUBLANE. The runner "
                    "binds this kernel to a tp=1 speculative draft; raise the draft's "
                    "tensor parallel size, or use VLLM_KV_CACHE_LAYOUT=NHD."
                )
            if "decode_query_size" in entry_params:
                entry_kwargs["decode_query_size"] = self.decode_query_size
            if chunk_prefill_size is not None:
                entry_kwargs["chunk_prefill_size"] = chunk_prefill_size
            if kv_update_only:
                entry_kwargs["kv_update_only"] = True
            if block_major:
                if "block_major" not in entry_params:
                    raise NotImplementedError(
                        "VLLM_TPU_BLOCK_MAJOR_KV=1: "
                        f"{type(self).__name__} overrides the RPA kernel "
                        "entry with one that cannot address the block-major "
                        "pool"
                    )
                entry_kwargs["block_major"] = True
            if self._subpage_split != 1:
                if "subpage_split" not in entry_params:
                    raise NotImplementedError(
                        f"{type(self).__name__} kernel {self._kernel_entry.__name__} "
                        "does not support sub-page packing"
                    )
                entry_kwargs["subpage_split"] = self._subpage_split
            wrapped_fn = functools.partial(
                self._kernel_entry,
                mesh=mesh,
                sliding_window=self.sliding_window,
                sm_scale=self.scale,
                soft_cap=self.logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                skip_kv_update=skip_kv_update,
                use_causal_mask=self.use_causal_mask,
                **entry_kwargs,
            )

        # Register as a custom op to mark it as an op boundary in Dynamo.
        # This prevents torch.compile from tracing into the Pallas kernel internals.
        #
        # Kernel-iteration mode runs the op eagerly between compiled pieces
        # (splitting_ops); donating kv_cache there kills the buffer that
        # rpa_kernel_impl's copy_ writes back into. Inside a compiled full
        # graph XLA rewires the alias, so donation is only safe when the op
        # is compiled.
        rpa_donate_argnums = None if envs.TPU_KERNEL_ITER_MODE else (0,)
        if use_pcp_streaming:
            rpa_kernel_op = pcp_streaming_jax_op(
                op_name,
                wrapped_fn,
                donate_argnums=rpa_donate_argnums,
                mesh=cast(jax.sharding.Mesh, op_mesh),
                input_partition_specs=cast(tuple[P, ...], input_partition_specs),
                output_partition_specs=output_partition_specs,
            )
            if envs.TPU_KERNEL_ITER_MODE:
                from vllm_torchtpu.compilation import kernel_reload

                def _rebuild_pcp_callable(
                    name=op_name,
                    make_kwargs=pcp_make_kwargs,
                    op_mesh=op_mesh,
                    specs=input_partition_specs,
                    out_specs=output_partition_specs,
                    donate=rpa_donate_argnums,
                ):
                    import importlib

                    adapter = importlib.import_module(
                        "vllm_torchtpu.kernels.experimental."
                        "pcp_streaming_rpa.vllm_adapter"
                    )
                    fn = adapter.make_pcp_streaming_rpa_kernel(**make_kwargs)
                    return adapter.build_pcp_streaming_callable(
                        name,
                        fn,
                        donate_argnums=donate,
                        mesh=op_mesh,
                        input_partition_specs=specs,
                        output_partition_specs=out_specs,
                    )

                kernel_reload.register_builder(op_name, _rebuild_pcp_callable)
        else:
            rpa_kernel_op = pallas.jax_op(
                op_name,
                wrapped_fn,
                donate_argnums=rpa_donate_argnums,
                mesh=op_mesh,
                input_partition_specs=(input_partition_specs),
            )

        # We must overwrite the default fake implementation as vLLM uses dynamic
        # dimensions for the query.
        def _fake_rpa_op(kv_cache: torch.Tensor, query: torch.Tensor, *args, **kwargs):
            return torch.empty_like(kv_cache), torch.empty_like(query)

        rpa_kernel_op.register_fake(_fake_rpa_op)

        def rpa_kernel_impl(kv_cache, *args, **kwargs):
            if use_pcp_streaming:
                new_kv_cache, output = invoke_pcp_streaming_op(
                    rpa_kernel_op, kv_cache, args, kwargs
                )
            else:
                new_kv_cache, output = rpa_kernel_op(kv_cache, *args, **kwargs)
            if new_kv_cache.shape != kv_cache.shape:
                raise RuntimeError(
                    "RPA kernel returned an incompatible KV cache shape: "
                    f"expected {tuple(kv_cache.shape)}, got "
                    f"{tuple(new_kv_cache.shape)}."
                )
            # Plain donation + copy_ writeback: XLA lifts the copy_ input
            # mutation and aliases the op output onto the donated pool, so this
            # compiles to an in-place pool update.
            kv_cache.copy_(new_kv_cache)
            return output

        self._kernel_registry[registry_key] = rpa_kernel_impl
        self._kernel_config_cache[config_key] = rpa_kernel_impl
        return rpa_kernel_impl

    def enable_sharded_draft_dcp(
        self,
        layer: AttentionLayer,
        *,
        impl: DraftDcpAttention,
        dcp: int,
        dcp_rank: int,
        kv_head_replicas: int,
    ) -> None:
        """Keep this drafter layer's KV DCP-sharded like the target's instead
        of whole on every rank; ``impl`` writes its context K/V and attends.

        The cache rows hold every KV head of the DCP group
        (``max(1, dcp // kv_head_replicas)``). The rank is a buffer of
        `layer`, so every rank traces one program.
        """
        if self.num_kv_heads != 1:
            # The group's rows hold one KV head per `kv_head_replicas` ranks;
            # several local KV heads per rank would not fit them.
            raise NotImplementedError(
                "sharded draft DCP needs one local KV head per rank, got "
                f"{self.num_kv_heads}"
            )
        # Not whole on every rank: the KV is sharded like the target's.
        self.kv_replicated_over_dcp = False
        self.sharded_draft_dcp_kv_heads = max(1, dcp // kv_head_replicas)
        cast(torch.nn.Module, layer).register_buffer(
            "draft_dcp_rank",
            torch.tensor([dcp_rank], dtype=torch.int32, device=layer._k_scale.device),
            persistent=False,
        )
        self.sharded_draft_dcp = impl

    def write_sharded_draft_kv(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> None:
        """Write the drafter's context K/V into its DCP-sharded cache."""
        assert self.sharded_draft_dcp is not None
        self.sharded_draft_dcp.write(
            cast(torch.nn.Module, layer),
            key.view(key.shape[0], self.num_kv_heads, self.head_size),
            value.view(value.shape[0], self.num_kv_heads, self.head_size),
            kv_cache,
            attn_metadata,
        )

    def _run_dcp_forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        return _forward_with_dcp(
            layer=layer,
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            sliding_window=self.sliding_window,
            sm_scale=self.scale,
            logits_soft_cap=self.logits_soft_cap,
            kv_cache_quantized_dtype=self.kv_cache_quantized_dtype,
            dcp_world_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            kv_layout=self.kv_layout,
            decode_query_size=self.decode_query_size,
        )

    def _validate_pcp_streaming_support(self, skip_kv_update: bool) -> None:
        unsupported_features = []
        if self.kv_layout is batched_rpa_configs.KVLayout.SEQ_ALONG_LANE:
            if not isinstance(self, PallasBatchedRPAAttentionBackendImpl):
                unsupported_features.append(
                    "VLLM_KV_CACHE_LAYOUT=HND with a non-CUSTOM backend"
                )
            if self.kv_cache_quantized_dtype is None:
                unsupported_features.append(
                    "VLLM_KV_CACHE_LAYOUT=HND without an FP8 KV cache"
                )
        if self.head_size == 64:
            unsupported_features.append("head_size == 64")
        if self.sliding_window is not None:
            unsupported_features.append("sliding window")
        if self.sinks is not None:
            unsupported_features.append("attention sinks")
        if self.logits_soft_cap is not None:
            unsupported_features.append("logits soft cap")
        if skip_kv_update:
            unsupported_features.append("skip_kv_update")
        # The streaming kernel has no non-causal mode; it would run causal.
        if not self.use_causal_mask:
            unsupported_features.append("non-causal attention")
        if unsupported_features:
            raise NotImplementedError(
                "PCP streaming attention does not support: "
                f"{', '.join(unsupported_features)}."
            )

    @staticmethod
    def _select_kernel_mesh(default_mesh, use_pcp_streaming: bool):
        if not use_pcp_streaming:
            return default_mesh, None, None

        pcp_mesh = get_pcp_streaming_mesh()
        return pcp_mesh, pcp_mesh, PCP_STREAMING_RPA_INPUT_PARTITION_SPECS

    def _build_bundled_kernel(
        self,
        q_scale: float | None,
        k_scale: float | None,
        v_scale: float | None,
    ):
        """Constructs and caches the bundled RPA custom op via `pallas.jax_op`.

        Uses in-place buffer donation on the full bundle (arg 0) with a dynamic
        `layer_idx` scalar. Layers sharing identical kernel configurations reuse
        the cached op via `_bundled_kernel_registry`.
        """
        # Fail closed when the layer-major kernel is overridden (e.g. subclass
        # ClassVar like batched RPA, or per-instance rebinds like single-device
        # local kernels) without a corresponding bundled counterpart, preventing
        # silent fallback to default kernels. Read via `self` to detect
        # instance overrides.
        if (
            self._kernel_entry is not PallasAttentionBackendImpl._kernel_entry
            and self._kernel_entry_bundled
            is PallasAttentionBackendImpl._kernel_entry_bundled
        ):
            raise NotImplementedError(
                "VLLM_TPU_BLOCK_MAJOR_KV=1: "
                f"{type(self).__name__} overrides the layer-major RPA "
                "kernel but has no bundled variant; refusing to fall "
                "back to the default bundled kernel."
            )
        ctx = get_vllm_model_wrapper_context()
        mesh = ctx.mesh
        registry_key = (
            self._kernel_op_prefix_bundled,
            self.sliding_window,
            self.scale,
            self.logits_soft_cap,
            id(mesh),
            q_scale,
            k_scale,
            v_scale,
            self.use_causal_mask,
        )
        existing = self._bundled_kernel_registry.get(registry_key)
        if existing is not None:
            return existing

        kernel_instance_id = self._allocate_kernel_instance_id()
        op_name = f"{self._kernel_op_prefix_bundled}_{kernel_instance_id}"
        wrapped_fn = functools.partial(
            self._kernel_entry_bundled,
            mesh=mesh,
            sliding_window=self.sliding_window,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            sm_scale=self.scale,
            soft_cap=self.logits_soft_cap,
            use_causal_mask=self.use_causal_mask,
        )

        # Eager kernel iteration mode runs without JAX tracing; omit donation
        # to prevent prematurely releasing the buffer needed for copy_ writeback.
        bundled_donate_argnums = None if envs.TPU_KERNEL_ITER_MODE else (0,)
        rpa_kernel_op = pallas.jax_op(
            op_name,
            wrapped_fn,
            donate_argnums=bundled_donate_argnums,
        )

        def _fake_rpa_op(
            kv_cache_bundle: torch.Tensor,
            layer_idx: torch.Tensor,
            query: torch.Tensor,
            *args,
            **kwargs,
        ):
            return (torch.empty_like(kv_cache_bundle), torch.empty_like(query))

        rpa_kernel_op.register_fake(_fake_rpa_op)

        def rpa_kernel_bundled_impl(kv_cache_bundle, *args, **kwargs):
            new_bundle, output = rpa_kernel_op(kv_cache_bundle, *args, **kwargs)
            if new_bundle.shape != kv_cache_bundle.shape:
                raise RuntimeError(
                    "Bundled RPA kernel returned an incompatible bundle "
                    f"shape: expected {tuple(kv_cache_bundle.shape)}, got "
                    f"{tuple(new_bundle.shape)}."
                )
            # In-place writeback: XLA aliases the donated input buffer to the op
            # output, compiling the copy_ operation into an in-place HBM update.
            kv_cache_bundle.copy_(new_bundle)
            return output

        self._bundled_kernel_registry[registry_key] = rpa_kernel_bundled_impl
        return rpa_kernel_bundled_impl

    def setup_bundled(
        self, layer_idx: int, bundle_device: torch.device, layer: "AttentionLayer"
    ) -> None:
        """Initializes the bundled kernel and pre-allocates the layer index tensor.

        Called by the TPU runner immediately after bundle allocation and BEFORE
        `torch.compile` traces `capture_model`. Mesh, sliding window, and scaling
        parameters are bound into the compiled op.
        """
        q_scale = k_scale = v_scale = None
        if self.kv_cache_quantized_dtype:
            k_scale_value = layer._k_scale_float
            v_scale_value = layer._v_scale_float
            if k_scale_value != 0.0 and v_scale_value != 0.0:
                k_scale = k_scale_value
                v_scale = v_scale_value
        # Pre-allocate layer index tensor on device to avoid per-step
        # Host-to-Device copies.
        self._bundle_layer_idx_tensor = torch.tensor(
            int(layer_idx), dtype=torch.int32, device=bundle_device
        )
        self.rpa_kernel_bundled = self._build_bundled_kernel(q_scale, k_scale, v_scale)

    def initialize_kernel(self, layer: AttentionLayer) -> None:
        """Pre-build the RPA kernel before torch.compile traces the model.

        Must be called after model weights are loaded (so scales are known)
        and after the mesh is available via the model wrapper context, but
        before forward().
        """
        self.has_kv_update_only_kernel = False
        if self.sharded_draft_dcp is not None:
            # The drafter's implementation writes and attends for this layer
            # (`enable_sharded_draft_dcp`): no RPA kernel runs for it.
            return
        q_scale = k_scale = v_scale = None
        if self.kv_cache_quantized_dtype:
            k_scale_value = layer._k_scale_float
            v_scale_value = layer._v_scale_float
            if k_scale_value != 0.0 and v_scale_value != 0.0:
                k_scale = k_scale_value
                v_scale = v_scale_value
        # KV-sharing (cross-layer) layers reuse the target layer's K/V already
        # written into the shared cache, so their kernel must attend without
        # writing. See `PallasAttentionBackendImpl.__init__` and the runner's
        # cache aliasing for how the shared cache tensor is set up.
        skip_kv_update = self.kv_sharing_target_layer_name is not None
        ctx = get_vllm_model_wrapper_context()
        vllm_config = cast("VllmConfig | None", ctx.vllm_config)
        parallel_config = None if vllm_config is None else vllm_config.parallel_config
        pcp_configured = (
            parallel_config is not None
            and parallel_config.prefill_context_parallel_size > 1
        )
        if pcp_configured:
            self._validate_pcp_streaming_support(skip_kv_update)
            self.decode_query_size = 1
            self._pcp_streaming = True
            self.rpa_kernel = self._build_rpa_kernel(
                q_scale,
                k_scale,
                v_scale,
                skip_kv_update=skip_kv_update,
                use_pcp_streaming=True,
                cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
                block_major=self._bm_kernel,
            )
            return

        dcp_configured = (
            parallel_config is not None
            and getattr(parallel_config, "decode_context_parallel_size", 1) > 1
            and not self.kv_replicated_over_dcp
        )
        if dcp_configured:
            # The DCP kernels take no causal flag, so a non-causal layer (e.g. a
            # DFlash/DSpark draft layer) would run causal attention.
            if not self.use_causal_mask:
                raise NotImplementedError(
                    "Decode context parallel attention does not support "
                    "non-causal layers such as DFlash/DSpark draft layers; "
                    "set decode_context_parallel_size to 1."
                )
            # These backends allocate NHD even when the global layout is HND.
            # Passing HND to LONGCTX would reinterpret the physical KV pool.
            if self.kv_layout is batched_rpa_configs.KVLayout.SEQ_ALONG_LANE and (
                not isinstance(self, PallasBatchedRPAAttentionBackendImpl)
                or self.head_size == 64
            ):
                raise NotImplementedError(
                    "DCP with HND requires the CUSTOM attention backend "
                    "and head_size != 64."
                )
            dcp_group = _get_dcp_group()
            if dcp_group is not None:
                assert vllm_config is not None
                if dcp_group_spans_kv_heads(vllm_config):
                    # The stock DCP kernels keep one KV head per rank.
                    raise NotImplementedError(
                        "The DCP group spans KV heads for "
                        f"{vllm_config.model_config.architectures}; a stock "
                        "attention layer would read another KV head's keys. "
                        "The model must run this layer with its own kernel."
                    )
                self.dcp_world_size = int(dcp_group.world_size)
                self.dcp_rank = int(dcp_group.rank_in_group)
                self.rpa_dcp_cache_kernel, self.rpa_dcp_new_kernel = _build_dcp_kernels(
                    sliding_window=self.sliding_window,
                    sm_scale=self.scale,
                    logits_soft_cap=self.logits_soft_cap,
                    q_scale=q_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    cp_group_size=self.dcp_world_size,
                    cp_rank=self.dcp_rank,
                    kv_layout=self.kv_layout,
                    decode_query_size=self.decode_query_size,
                )
            return

        self.rpa_kernel = self._build_rpa_kernel(
            q_scale,
            k_scale,
            v_scale,
            skip_kv_update=skip_kv_update,
            block_major=self._bm_kernel,
        )
        # Only RPA v3 entries take kv_update_only, so hd64 layers keep the full
        # call. Block-major pools (`_bm_kernel`) keep it too: forward rejects
        # the flag on the bundled block-major path, and the block-major kernel
        # variant is not built or tested with it.
        self.has_kv_update_only_kernel = (
            self.kv_update_only_requested
            and not skip_kv_update
            and not self._bm_kernel
            and self.head_size != 64
            and "kv_update_only" in inspect.signature(self._kernel_entry).parameters
        )
        if self.kv_update_only_requested and not self.has_kv_update_only_kernel:
            logger.info_once(
                "%s layers write K/V with a full attention call where a "
                "kv_update_only call was requested: the kernel has no such mode.",
                self._kernel_op_prefix,
            )
        if self.has_kv_update_only_kernel:
            self._build_rpa_kernel(
                q_scale,
                k_scale,
                v_scale,
                block_major=False,
                kv_update_only=True,
            )

    def runs_batched_rpa_schedule(self) -> bool:
        return False

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        """Process sinks after model loading - convert to float32 as required
        by RPA kernel."""
        if self.sinks is not None:
            # RPA v3 kernel requires sinks to be float32
            self.sinks = torch.nn.Parameter(
                self.sinks.to(torch.float32), requires_grad=False
            )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        kv_update_only: bool = False,
    ) -> torch.Tensor:
        """Forward pass with Pallas attention.

        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, block_size, num_kv_heads_x2 // kv_packing,
                 kv_packing, padded_head_size] (preferred)
                or a shared packed pool
                [num_blocks, block_size, kv_packing, words_per_token]
                or, under SEQ_ALONG_LANE,
                [num_blocks, num_kv_heads_x2, padded_head_size // kv_packing,
                 kv_packing, block_size]
                or a shared packed pool
                [num_blocks, words_per_token, kv_packing, block_size]
                or, on the block-major unified pool, the merged 6D pool
                [num_blocks, num_pools * split, *page] that `kernel_view`
                folds to one of the above inside the compiled op
            attn_metadata: Metadata for attention.
            output: buffer written in place, shape
                = [num_tokens, num_heads, head_size_v]
            kv_update_only: write key/value into kv_cache without attending
                (the same cache as a normal call, see RPA v3's
                `kv_update_only`); the returned output is unspecified. Needs
                `has_kv_update_only_kernel`.
        Returns:
            shape = [num_tokens, num_heads, head_size]
        """
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported"
                " for PallasAttentionBackendImpl"
            )
        if kv_update_only and not self.has_kv_update_only_kernel:
            raise NotImplementedError(
                "forward(kv_update_only=True) needs the RPA v3 kernel's "
                "kv_update_only mode: set kv_update_only_requested before "
                "initialize_kernel(), and check has_kv_update_only_kernel (it "
                "is False for hd64, batched RPA, block-major, PCP, non-draft "
                "DCP and KV-sharing layers, which must run a normal forward "
                "instead)."
            )

        # For determine_available_memory case.
        if kv_cache.numel() == 0:
            if output is None:
                output = torch.ones_like(query)
            return output

        query_dim = query.dim()
        if query_dim == 3:
            q_len = query.shape[0]
            q_compute_dim = query.shape[1] * query.shape[2]
        else:
            q_len, q_compute_dim = query.shape

        if key is None:
            # KV-shared layers get no K/V from vLLM. The kernel runs with
            # skip_kv_update and reads all K/V from the target layer's cache,
            # so zeros only fill the operand slots.
            assert value is None and self.kv_sharing_target_layer_name is not None
            key = query.new_zeros(q_len, self.num_kv_heads * self.head_size)
            value = key

        if key.dim() == 3:
            k_len = key.shape[0]
            k_compute_dim = key.shape[1] * key.shape[2]
        else:
            k_len, k_compute_dim = key.shape

        assert q_compute_dim == self.head_size * self.num_heads
        assert k_compute_dim == self.head_size * self.num_kv_heads

        query = query.view(q_len, self.num_heads, self.head_size)
        key = key.view(k_len, self.num_kv_heads, self.head_size)
        value = value.view(k_len, self.num_kv_heads, self.head_size)
        assert key.shape == value.shape
        if self.sharded_draft_dcp is not None:
            # The drafter's implementation reads its sharded cache (rows of
            # `sharded_draft_dcp_kv_heads` KV heads) itself: it gets q/k/v at
            # head_size, before the page-width padding below, which is sized
            # from this layer's own KV heads.
            outputs = self.sharded_draft_dcp.forward(
                cast(torch.nn.Module, layer),
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
            )
            if query_dim == 2:
                outputs = outputs.reshape(q_len, self.num_heads * self.head_size)
            if output is not None:
                output.copy_(outputs)
            return outputs

        # A layer whose head_size is narrower than the page it writes into —
        # a DFlash draft layer sharing the target's unified pool, whose page
        # geometry comes from whichever attention spec defined the pool (see
        # `kv_cache_materializer._pool_attention_geometry`). Pad q/k/v out to
        # the page width so the kernel's slot writes line up, and slice the
        # result back below. Zeros contribute nothing to the QK dot product,
        # `self.scale` comes from the real head_size and is passed separately,
        # and the padded V columns are dropped — so the output is unchanged.
        #
        # Only the head dim is reconciled. A layer whose `num_kv_heads`
        # disagrees with the pool's would write the wrong slots and padding
        # cannot fix that, so the two must already agree.
        # SEQ_ALONG_LANE places `page_size` on the last axis and the packed
        # `head_dim` axes at `[-3, -2]` (indexed from the end so both 5D
        # layer-major and 6D block-major pools resolve identically).
        if kv_cache.ndim == 4:
            pool_head_dim = self.head_size
        elif self._pool_is_seq_along_lane:
            pool_head_dim = kv_cache.shape[-3] * kv_cache.shape[-2]
        else:
            pool_head_dim = kv_cache.shape[-1]
        # A layer writing its own native page is never padded, even when the
        # page is wider than head_size (the head_dim=64 page packs K and V along
        # its last axis). Only a page defined by another spec is padded.
        native_page = PallasAttentionBackend.get_kv_cache_shape(
            1, 1, self.num_kv_heads, self.head_size, kv_cache.dtype
        )[2:]
        pad_size = kv_page_head_padding(
            tuple(kv_cache.shape[-3:]), native_page, pool_head_dim, self.head_size
        )
        if pad_size:
            query = torch.nn.functional.pad(query, (0, pad_size))
            key = torch.nn.functional.pad(key, (0, pad_size))
            value = torch.nn.functional.pad(value, (0, pad_size))
        if self.kv_cache_quantized_dtype:
            k_scale_value = layer._k_scale_float
            v_scale_value = layer._v_scale_float
            if k_scale_value == 0.0 or v_scale_value == 0.0:
                raise ValueError("k_scale_float and v_scale_float must be non-zero")
            key, quantized_value = quantize_kv(
                self.kv_cache_quantized_dtype, key, value, k_scale_value, v_scale_value
            )
            assert quantized_value is not None
            value = quantized_value

        sink = self.sinks
        ctx = get_vllm_model_wrapper_context()
        vllm_config = cast("VllmConfig | None", ctx.vllm_config)
        parallel_config = None if vllm_config is None else vllm_config.parallel_config

        if self.dcp_world_size > 1:
            if sink is not None or ctx.kv_cache_bundle is not None:
                raise NotImplementedError(
                    "DCP attention does not support attention sinks or "
                    "the bundled KV cache path."
                )
            outputs = self._run_dcp_forward(
                layer, query, key, value, kv_cache, attn_metadata
            )
            if outputs.shape[-1] > self.head_size:
                outputs = outputs[..., : self.head_size]
            if query_dim == 2:
                outputs = outputs.reshape(q_len, self.num_heads * self.head_size)
            if output is not None:
                output.copy_(outputs)
            return outputs

        use_pcp_streaming = attn_metadata.use_pcp_streaming
        pcp_configured = (
            parallel_config is not None
            and parallel_config.prefill_context_parallel_size > 1
        )
        if pcp_configured and not use_pcp_streaming:
            raise RuntimeError(
                "PCP is configured, but attention metadata does not use "
                "the PCP streaming sequence layout."
            )
        skip_kv_update = self.kv_sharing_target_layer_name is not None
        cp_kv_cache_interleave_size = 0
        if use_pcp_streaming:
            self._validate_pcp_streaming_support(skip_kv_update)
            assert parallel_config is not None
            cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size
        rpa_kernel = self._build_rpa_kernel(
            None,
            layer._k_scale_float if self.kv_cache_quantized_dtype else None,
            layer._v_scale_float if self.kv_cache_quantized_dtype else None,
            skip_kv_update=skip_kv_update,
            use_pcp_streaming=use_pcp_streaming,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            block_major=self._bm_kernel,
            kv_update_only=kv_update_only,
        )

        # TODO: the support of this API is pending discussion.
        # This line will only influence performance, not functionality
        # # Mark kv_cache avaliable for donation
        # pallas.set_buffer_donor_(kv_cache, True)

        # Block-major execution path: when a KV cache bundle is mounted on the context,
        # route through the bundled RPA kernel. The per-layer `kv_cache` argument
        # passed by vLLM (a strided view) is bypassed in favor of direct, in-place
        # updates to the full bundle. During profile_run, `ctx.kv_cache_bundle` is None;
        # Dynamo guards on this check trigger retracing once the bundle is initialized.
        if ctx.kv_cache_bundle is not None:
            if use_pcp_streaming or skip_kv_update or kv_update_only:
                raise NotImplementedError(
                    "VLLM_TPU_BLOCK_MAJOR_KV=1: the bundled RPA path does "
                    "not support PCP streaming, KV sharing or kv_update_only"
                )
            assert self.rpa_kernel_bundled is not None
            outputs = self.rpa_kernel_bundled(
                ctx.kv_cache_bundle,
                self._bundle_layer_idx_tensor,
                query,
                key,
                value,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                sink,
            )
        else:
            block_tables = cast(torch.Tensor, attn_metadata.block_tables)
            if self._bm_kernel:
                assert self._bm_region is not None
                pool_index, layout = self._bm_region
                block_tables = flat_kernel_ids(
                    block_tables, pool_index, layout.num_pools, layout.split
                )
            # Call the operator
            outputs = rpa_kernel(
                kv_cache,
                query,
                key,
                value,
                attn_metadata.seq_lens,
                block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                sink,
            )

        # Drop the padding added above so callers see the layer's own width.
        if outputs.shape[-1] > self.head_size:
            outputs = outputs[..., : self.head_size]
        # TODO: ideally we don't want this
        if not torch.compiler.is_compiling():
            synchronize_tensors(
                ctx.kv_cache_bundle if ctx.kv_cache_bundle is not None else kv_cache,
                wait=False,
            )

        if query_dim == 2:
            outputs = outputs.reshape(q_len, self.num_heads * self.head_size)

        if output is not None:
            output.copy_(outputs)
        return outputs


class PallasBatchedRPAAttentionBackendImpl(PallasAttentionBackendImpl):
    """Impl variant that dispatches to the batched RPA Pallas kernel."""

    _kernel_entry = staticmethod(_pallas_rpa_kernel_batched)
    _kernel_op_prefix = "pallas::rpa_kernel_batched"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        vllm_config = get_current_vllm_config_or_none()
        spec = vllm_config.speculative_config if vllm_config else None
        # Run K + 1 verify tokens in the DECODE stage.
        # head_dim 64 is rerouted to the hd64 kernel.
        if spec is not None and self.head_size != 64:
            self.decode_query_size = spec.num_speculative_tokens + 1

    def fixed_length_stage(self, q_len: int) -> Literal["decode", "prefill"] | None:
        """Batched RPA's DECODE stage takes exactly `decode_query_size` queries
        per request. The runner may rebind a replicated draft to the local RPA
        v3 entry, which falls back to the base class."""
        if self._kernel_entry is not _pallas_rpa_kernel_batched:
            return super().fixed_length_stage(q_len)
        if self.rpa_kernel is None or self.decode_query_size != q_len:
            return None
        return "decode"


@register_backend(AttentionBackendEnum.FLASH_ATTN_MLA)
class PallasMLAttentionBackend(AttentionBackend):
    """TPU attention backend utilizing customized Pallas kernels for DeepSeek MLA."""

    # Backends whose kernels do not stage full block tables into TPU RPA SMEM
    # may set this to False so TPUModelRunner._refresh_smem_request_caps skips
    # their KV groups.
    uses_rpa_smem_page_table: bool = True
    supported_kv_cache_dtypes = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
        "fp8_ds_mla",
    ]

    # DeepSeek-V4 MLA packed-cache constants (64-dim RoPE tail, 64-wide UE8M0 blocks).
    _DS_MLA_ROPE_HEAD_DIM = 64
    _DS_MLA_QUANT_BLOCK = 64

    @staticmethod
    def _ds_mla_packed_width(
        nope_dim: int, rope_head_dim: int, quant_block: int
    ) -> int:
        """Bytes per token in the packed sparse (head_dim=512) KV cache."""
        # nope fp8 (1B) + rope bf16 (2B) + UE8M0 block scale (1B)
        return nope_dim + rope_head_dim * 2 + (nope_dim // quant_block)

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN_MLA"

    @staticmethod
    def is_mla() -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["PallasMLAttentionBackendImpl"]:
        return PallasMLAttentionBackendImpl

    @staticmethod
    def _is_ds_mla_packed_cache(cache_dtype_str: str | torch.dtype) -> bool:
        # Recognizes both raw "fp8_ds_mla" string and resolved torch.uint8 dtype.
        if (
            isinstance(cache_dtype_str, str)
            and cache_dtype_str.lower().strip() == "fp8_ds_mla"
        ):
            return True
        return (
            isinstance(cache_dtype_str, torch.dtype) and cache_dtype_str == torch.uint8
        )

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
        *,
        head_size_is_packed_width: bool = False,
    ) -> tuple[int, ...]:
        """Shape of one MLA KV cache tensor.

        Set `head_size_is_packed_width` when `head_size` is already the packed
        byte width; callers passing `kv_lora_rank` leave it False.
        """
        if (
            isinstance(cache_dtype_str, str)
            and cache_dtype_str.lower().strip() == "auto"
        ):
            return (num_blocks, block_size, 1, cdiv(head_size, 128) * 128)
        if PallasMLAttentionBackend._is_ds_mla_packed_cache(cache_dtype_str):
            # Packed layout is [nope fp8 | rope bf16 | UE8M0 scales] padded to
            # 128-aligned minor dim.
            if head_size_is_packed_width:
                packed_width = head_size
            else:
                rope_head_dim = PallasMLAttentionBackend._DS_MLA_ROPE_HEAD_DIM
                quant_block = PallasMLAttentionBackend._DS_MLA_QUANT_BLOCK
                nope_dim = head_size - rope_head_dim
                packed_width = PallasMLAttentionBackend._ds_mla_packed_width(
                    nope_dim, rope_head_dim, quant_block
                )
            kv_packing = get_dtype_packing(torch.uint8)
            return mla_v2_kernel.get_kv_cache_shape(
                total_num_pages=num_blocks,
                page_size=block_size,
                kv_dim=packed_width,
                kv_dtype=None,
                kv_packing=kv_packing,
            )
        kv_dtype = _resolve_kv_cache_dtype(cache_dtype_str)
        kv_packing = get_dtype_packing(kv_dtype)
        return mla_v2_kernel.get_kv_cache_shape(
            total_num_pages=num_blocks,
            page_size=block_size,
            kv_dim=head_size,
            kv_dtype=None,
            kv_packing=kv_packing,
        )

    @staticmethod
    def use_unified_sparse_kv_cache(
        block_size: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> bool:
        """Whether sparse MLA allocates one unified 576B SparseCore cache."""
        if not envs.TPU_SPARSE_MLA_UNIFIED_CACHE:
            return False
        if (
            KVCacheLayout(envs.TPU_SPARSE_MLA_NOPE_LAYOUT)
            is not KVCacheLayout.SPARSECORE
            or KVCacheLayout(envs.TPU_SPARSE_MLA_ROPE_LAYOUT)
            is not KVCacheLayout.SPARSECORE
        ):
            return False
        rope_dim = PallasMLAttentionBackend._DS_MLA_ROPE_HEAD_DIM
        nope_dim = head_size - rope_dim
        if nope_dim != kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES:
            return False
        if rope_dim <= 0 or rope_dim % kv_cache_utils.SC_ROPE_ALIGN_BYTES != 0:
            return False
        kv_packing = get_dtype_packing(_resolve_kv_cache_dtype(cache_dtype_str))
        _, packed_page_size, kv_packing, _ = kv_cache_utils.get_kv_cache_shape(
            1, block_size, head_size, None, kv_packing
        )
        page_size = packed_page_size * kv_packing
        token_words = head_size // kv_cache_utils.WORD_BYTES
        page_words = page_size * token_words
        return (
            page_words % kv_cache_utils.TILE_LANE_BYTES == 0
            and kv_cache_utils._xla_unpadded_word_rows(
                page_words // kv_cache_utils.TILE_LANE_BYTES
            )
        )

    @staticmethod
    def get_sparse_kv_cache_specs(
        num_blocks: int,
        block_size: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> tuple[SparseMLAKVCacheSpec, ...]:
        """The cache spec(s) for one sparse-MLA layer: unified 576B or (nope, rope)."""
        rope_dim = PallasMLAttentionBackend._DS_MLA_ROPE_HEAD_DIM
        kv_packing = get_dtype_packing(_resolve_kv_cache_dtype(cache_dtype_str))
        if PallasMLAttentionBackend.use_unified_sparse_kv_cache(
            block_size, head_size, cache_dtype_str
        ):
            return (
                SparseMLAKVCacheSpec.create(
                    KVCacheType.UNIFIED,
                    KVCacheLayout.SPARSECORE,
                    num_blocks,
                    block_size,
                    head_size,
                    kv_packing,
                    rope_dim=rope_dim,
                ),
            )
        return (
            SparseMLAKVCacheSpec.create(
                KVCacheType.NOPE,
                KVCacheLayout(envs.TPU_SPARSE_MLA_NOPE_LAYOUT),
                num_blocks,
                block_size,
                head_size - rope_dim,
                kv_packing,
            ),
            SparseMLAKVCacheSpec.create(
                KVCacheType.ROPE,
                KVCacheLayout(envs.TPU_SPARSE_MLA_ROPE_LAYOUT),
                num_blocks,
                block_size,
                rope_dim,
                kv_packing,
            ),
        )

    @staticmethod
    def get_sparse_kv_cache_page_size_bytes(
        block_size: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> int:
        """Bytes per block of one sparse-MLA layer's (nope, rope) caches."""
        specs = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
            1, block_size, head_size, cache_dtype_str
        )
        return sum(math.prod(spec.shape) * spec.torch_dtype.itemsize for spec in specs)

    @staticmethod
    def get_kv_cache_page_size_bytes(
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> int:
        dtype = _resolve_kv_cache_dtype(cache_dtype_str)
        shape = PallasMLAttentionBackend.get_kv_cache_shape(
            1,
            block_size,
            num_kv_heads,
            head_size,
            dtype,
        )
        num_elements = functools.reduce(lambda x, y: x * y, shape, 1)
        return num_elements * torch.empty((), dtype=dtype).element_size()

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: torch.Tensor,
    ) -> None:
        raise RuntimeError("swap_blocks is not used for the TPU backend.")

    @staticmethod
    def get_page_size(vllm_config: VllmConfig) -> int:
        return 1024

    @staticmethod
    def get_min_page_size(vllm_config: VllmConfig) -> int:
        return get_tpu_min_page_size(vllm_config)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[VllmKVCacheLayout, ...]:
        if envs.VLLM_TPU_BLOCK_MAJOR_KV:
            return (VllmKVCacheLayout.BLNHC,)
        return (VllmKVCacheLayout.LBNHC, VllmKVCacheLayout.BLNHC)

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # TPU kernels consume packed records, including head/lane padding.
        # Publish their byte geometry so vLLM computes native L/B strides
        # from the same page size as the TPU allocation.
        page_bytes = cls.get_kv_cache_page_size_bytes(
            spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype
        )
        return dataclasses.replace(
            spec, num_head_slots=1, state_content_bytes=page_bytes // spec.block_size
        )

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (1, 0, 2, 3, 4)
        return (0, 1, 2, 3)


class VllmTPUDeepseekV32IndexerBackend(DeepseekV32IndexerBackend):
    """Indexer backend for TPU.

    Sizes and allocates the 4-D packed `uint8` indexer K cache in either
    `HEAD_ALONG_SUBLANE` (`(num_blocks, block_size // 4, 4, 256)`, 256 B/token)
    or `SEQ_ALONG_LANE` (`(num_blocks, 33, 4, block_size)`, 132 B/token) layout,
    decided once via `indexer_kv_layout(block_size, pcp_enabled=...)`.

    The page size hooks below delegate to `PallasMLAttentionBackend`. They are
    not the indexer's own page size: `cache_config.block_size` is global across
    KV cache groups, and `update_block_size_for_backend` consults whichever
    backend `Platform._find_non_ssm_backend` returns first. An indexer cache
    registers before its `mla_attn` sibling, so on a sparse-MLA model these are
    the hooks that decide the block size for the MLA latent cache too --
    hardcoding a second copy of the constant would let the two drift, and the
    effective value would silently depend on layer registration order.
    """

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> tuple[int, ...]:
        del num_kv_heads, cache_dtype_str
        parallel_config = getattr(
            get_current_vllm_config_or_none(), "parallel_config", None
        )
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
        pcp_enabled = isinstance(pcp_size, int) and pcp_size > 1
        kv_layout = indexer_kv_layout(block_size, pcp_enabled=pcp_enabled)
        return _get_indexer_kv_cache_shape(
            total_num_pages=num_blocks,
            page_size=block_size,
            actual_head_dim=head_size,
            kv_layout=kv_layout,
        )

    @classmethod
    def get_kv_cache_page_size_bytes(
        cls,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> int:
        dtype = (
            torch.uint8
            if isinstance(cache_dtype_str, str)
            and cache_dtype_str.lower().strip() == "auto"
            else _resolve_kv_cache_dtype(cache_dtype_str)
        )
        shape = cls.get_kv_cache_shape(
            1,
            block_size,
            num_kv_heads,
            head_size,
            dtype,
        )
        num_elements = functools.reduce(lambda x, y: x * y, shape, 1)
        return num_elements * torch.empty((), dtype=dtype).element_size()

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        page_bytes = cls.get_kv_cache_page_size_bytes(
            spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype
        )
        return dataclasses.replace(
            spec, num_head_slots=1, state_content_bytes=page_bytes // spec.block_size
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[VllmKVCacheLayout, ...]:
        return (VllmKVCacheLayout.LBNHC, VllmKVCacheLayout.BLNHC)

    @staticmethod
    def get_name() -> str:
        return "TPU_STREAMINDEX_INDEXER"

    @staticmethod
    def get_page_size(vllm_config: VllmConfig) -> int:
        return PallasMLAttentionBackend.get_page_size(vllm_config)

    @staticmethod
    def get_min_page_size(vllm_config: VllmConfig) -> int:
        return PallasMLAttentionBackend.get_min_page_size(vllm_config)


class PallasMLAttentionBackendImpl(MLAAttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        q_lora_rank: int | None = None,
        kv_lora_rank: int | None = None,
        qk_nope_head_dim: int | None = None,
        qk_rope_head_dim: int | None = None,
        qk_head_dim: int | None = None,
        v_head_dim: int | None = None,
        **kwargs,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = v_head_dim
        self.non_causal_multi_token_decode = bool(
            kwargs.get("non_causal_multi_token_decode", False)
        )

        parallel_config = getattr(
            get_current_vllm_config_or_none(), "parallel_config", None
        )
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1)
        self.dcp_size = dcp_size if isinstance(dcp_size, int) and dcp_size > 1 else 1
        self.dcp_interleave_size = getattr(
            parallel_config, "cp_kv_cache_interleave_size", 1
        )
        self._dcp_mesh = None

        if self.dcp_size > 1 and envs.TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER:
            logger.info_once(
                "Applied TPU patch: TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER - one "
                "all-gather of concatenated (q_nope, q_pe) whenever q is "
                "not replicated and both share a dtype (dcp=%d).",
                self.dcp_size,
            )
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
        self.pcp_kv_gather = (
            isinstance(pcp_size, int) and pcp_size > 1 and self.dcp_size > 1
        )
        self.pcp_size = pcp_size if self.pcp_kv_gather else 1
        if self.dcp_size > 1:
            if self.dcp_interleave_size % kv_cache_utils.WORD_BYTES:
                raise ValueError(
                    "DCP sparse MLA needs --cp-kv-cache-interleave-size to be "
                    f"a multiple of {kv_cache_utils.WORD_BYTES} "
                    f"(kv_cache_utils.WORD_BYTES), got "
                    f"{self.dcp_interleave_size}. It is also the best value for "
                    "top-k load balance across the shards -- coarser cycles "
                    "let a contiguous run of winners land on fewer ranks."
                )
            self._dcp_mesh = get_or_create_dcp_mesh()

    def _get_kv_scales(
        self, layer: Any
    ) -> tuple[float | None, float | None, float | None]:
        """Harvest scalar quantization scales from heterogeneous layer attributes.

        Extracting deterministic scalar float values guarantees purely static execution
        inside Pallas FX graphs without tracing dynamic tensor-shape overhead right when
        consuming heterogeneous checkpoint FP8 scales.
        """
        q_scale = getattr(layer, "_q_scale_float", None)
        if q_scale is None and hasattr(layer, "_q_scale"):
            q_scale = (
                layer._q_scale.item()
                if isinstance(layer._q_scale, torch.Tensor) and layer._q_scale.ndim == 0
                else getattr(layer._q_scale, "tolist", lambda: layer._q_scale)()
            )

        k_scale = getattr(layer, "_k_scale_float", None)
        if k_scale is None and hasattr(layer, "_k_scale"):
            k_scale = (
                layer._k_scale.item()
                if isinstance(layer._k_scale, torch.Tensor) and layer._k_scale.ndim == 0
                else getattr(layer._k_scale, "tolist", lambda: layer._k_scale)()
            )

        v_scale = getattr(layer, "_v_scale_float", None)
        if v_scale is None and hasattr(layer, "_v_scale"):
            v_scale = (
                layer._v_scale.item()
                if isinstance(layer._v_scale, torch.Tensor) and layer._v_scale.ndim == 0
                else getattr(layer._v_scale, "tolist", lambda: layer._v_scale)()
            )
        if v_scale is None:
            v_scale = k_scale

        return q_scale, k_scale, v_scale

    def _build_mla_op(
        self,
        layer: Any,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
    ):
        vllm_context = get_vllm_model_wrapper_context()

        def mla_attention_core_tpu(
            kv_cache: jax.Array,
            q_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            metadata = AttentionMetadata(
                input_positions=None,
                block_tables=block_tables,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
            )
            results = mla_attention(
                q_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache,
                metadata,
                vllm_context.mesh,
                layer.num_heads,
                layer.qk_nope_head_dim,
                sm_scale=layer.scale,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                use_causal_mask=not self.non_causal_multi_token_decode,
            )
            # mla_attention returns (kv_cache, out), and more with return_lse.
            return results[0], results[1]

        op_name = f"pallas::mla_attention_{layer.layer_name.replace('.', '_')}"
        mla_jax_op = pallas.jax_op(op_name, mla_attention_core_tpu, donate_argnums=(0,))

        def _fake_mla(kv_cache, q_nope, q_pe, kv_c_normed, k_pe, *args, **kwargs):
            num_tokens = q_nope.size(0)
            out_shape = (num_tokens, layer.num_heads, layer.kv_lora_rank)
            return torch.empty_like(kv_cache), torch.empty(
                out_shape, dtype=q_nope.dtype, device=q_nope.device
            )

        mla_jax_op.register_fake(_fake_mla)

        def mla_impl(
            kv_cache: torch.Tensor,
            q_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> torch.Tensor:
            new_kv, outputs = mla_jax_op(
                kv_cache,
                q_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )

            kv_cache.copy_(new_kv)
            return outputs

        return mla_impl

    def _build_sparse_mla_op(self, layer: Any):
        from vllm_torchtpu.layers.core.attention_interface import sparse_mla_attention

        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)

        # Per-tensor fp8 dequant scale for the packed nope cache -- the
        # same checkpoint k_scale the dense path uses.
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_unified,
        )

        # Register the unified op eagerly (outside torch.compile tracing)
        # before the dual-table op so tests that capture the last jax_op call
        # continue observing the dual-table core.
        def sparse_mla_unified_core_tpu(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            (unified_spec,) = layer.mla_kv_spec
            return sparse_mla_attention_unified(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_u,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
            )

        u_op_name = (
            f"pallas::sparse_mla_unified_attention_{layer.layer_name.replace('.', '_')}"
        )
        unified_sparse_mla_jax_op = pallas.jax_op(
            u_op_name, sparse_mla_unified_core_tpu, donate_argnums=(0,)
        )

        def _fake_sparse_mla_unified(kv_cache_u, ql_nope, *args, **kwargs):
            num_tokens = ql_nope.size(0)
            out_shape = (num_tokens, layer.num_heads, layer.kv_lora_rank)
            return (
                torch.empty_like(kv_cache_u),
                torch.empty(out_shape, dtype=ql_nope.dtype, device=ql_nope.device),
            )

        unified_sparse_mla_jax_op.register_fake(_fake_sparse_mla_unified)

        def sparse_mla_attention_core_tpu(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            nope_spec, rope_spec = layer.mla_kv_spec
            # Recorded when the KV cache is allocated, which precedes tracing.
            allow_masked_dense = getattr(layer, "allow_masked_dense", False) is True
            return sparse_mla_attention(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_nope,
                kv_cache_rope,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                nope_spec,
                rope_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                allow_masked_dense=allow_masked_dense,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
            )

        op_name = f"pallas::sparse_mla_attention_{layer.layer_name.replace('.', '_')}"
        sparse_mla_jax_op = pallas.jax_op(
            op_name, sparse_mla_attention_core_tpu, donate_argnums=(0, 1)
        )

        def _fake_sparse_mla(
            kv_cache_nope,
            kv_cache_rope,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            topk_indices,
            *args,
            **kwargs,
        ):
            num_tokens = ql_nope.size(0)
            out_shape = (num_tokens, layer.num_heads, layer.kv_lora_rank)
            return (
                torch.empty_like(kv_cache_nope),
                torch.empty_like(kv_cache_rope),
                torch.empty(out_shape, dtype=ql_nope.dtype, device=ql_nope.device),
            )

        sparse_mla_jax_op.register_fake(_fake_sparse_mla)

        def sparse_mla_impl(
            kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            topk_indices: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> torch.Tensor:
            if len(kv_cache) == 1:
                (unified_cache,) = kv_cache
                new_unified, outputs = unified_sparse_mla_jax_op(
                    unified_cache,
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    topk_indices,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                )
                unified_cache.copy_(new_unified)
                return outputs
            nope_cache, rope_cache = kv_cache
            new_nope, new_rope, outputs = sparse_mla_jax_op(
                nope_cache,
                rope_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )
            nope_cache.copy_(new_nope)
            rope_cache.copy_(new_rope)
            return outputs

        return sparse_mla_impl

    def _build_sparse_mla_dcp_op(self, layer: Any, dcp_size: int, interleave_size: int):
        """DCP variant of `_build_sparse_mla_op`: shard the KV cache only.

        In DCP the queries are replicated. `kv_c_normed`/`k_pe` in particular
        need no all-gather -- they are computed from a replicated residual
        stream, so every rank already holds every row and only its write mask
        (owner rank) differs.

        The op returns unmerged partials. Combining them is one log-sum-exp
        reduction over the DCP group, is done by the torch
        caller (`cp_mla_attention.merge_lse_partials_scatter_heads`), which
        also narrows the head axis back down.
        """
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_dcp,
        )

        mesh = self._dcp_mesh
        # Set in __init__ when dcp_size > 1, the only case that builds this op.
        assert mesh is not None
        config = cast("VllmConfig | None", get_vllm_model_wrapper_context().vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)

        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_dcp_unified,
        )

        def core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            local_topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            (unified_spec,) = layer.mla_kv_spec
            return sparse_mla_attention_dcp_unified(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_u,
                local_topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
            )

        unified_dcp_op = pcp_streaming_jax_op(
            "pallas::sparse_mla_unified_attention_dcp_"
            f"{layer.layer_name.replace('.', '_')}",
            core_u,
            donate_argnums=(0,),
            mesh=mesh,
            input_partition_specs=_SPARSE_MLA_UNIFIED_DCP_INPUT_PARTITION_SPECS,
            output_partition_specs=_SPARSE_MLA_UNIFIED_DCP_OUTPUT_PARTITION_SPECS,
        )

        def _fake_u(kv_cache_u, ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(kv_cache_u),
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        unified_dcp_op.register_fake(_fake_u)

        def sparse_mla_attention_core_tpu_dcp(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            local_topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            nope_spec, rope_spec = layer.mla_kv_spec
            return sparse_mla_attention_dcp(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_nope,
                kv_cache_rope,
                local_topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                mesh,
                nope_spec,
                rope_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
            )

        op_name = (
            f"pallas::sparse_mla_attention_dcp_{layer.layer_name.replace('.', '_')}"
        )
        sparse_mla_jax_op = pcp_streaming_jax_op(
            op_name,
            sparse_mla_attention_core_tpu_dcp,
            donate_argnums=(0, 1),
            mesh=mesh,
            input_partition_specs=_SPARSE_MLA_DCP_INPUT_PARTITION_SPECS,
            output_partition_specs=_SPARSE_MLA_DCP_OUTPUT_PARTITION_SPECS,
        )

        # We must overwrite the default fake implementation as vLLM uses
        # dynamic dimensions for the query.
        def _fake_sparse_mla_dcp(
            kv_cache_nope, kv_cache_rope, ql_nope, *rest, **kwargs
        ):
            del rest, kwargs
            return (
                torch.empty_like(kv_cache_nope),
                torch.empty_like(kv_cache_rope),
                torch.empty_like(ql_nope),
                # LSE: one f32 per (token, head).
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        sparse_mla_jax_op.register_fake(_fake_sparse_mla_dcp)

        def sparse_mla_dcp_impl(
            kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            local_topk_indices: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if len(kv_cache) == 1:
                (unified_cache,) = kv_cache
                new_unified, outputs, lse = unified_dcp_op(
                    unified_cache,
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    local_topk_indices,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                )
                unified_cache.copy_(new_unified)
                return outputs, lse
            nope_cache, rope_cache = kv_cache
            new_nope, new_rope, outputs, lse = sparse_mla_jax_op(
                nope_cache,
                rope_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                local_topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )
            nope_cache.copy_(new_nope)
            rope_cache.copy_(new_rope)
            return outputs, lse

        return sparse_mla_dcp_impl

    def _build_sparse_mla_export_gathered_op(self, layer: Any):
        """Cycle-0 unified sparse MLA op that also exports gathered NOPE/ROPE
        HBM buffers and valid Top-K counts for Cycle-1 Bank A reuse."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_unified,
        )

        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def export_core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, ...]:
            (unified_spec,) = layer.mla_kv_spec
            new_kv, out, nope_slots, rope_slots, kv_lens = sparse_mla_attention_unified(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_u,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                return_gathered_kv=True,
            )
            return new_kv, out, *nope_slots, *rope_slots, kv_lens

        op_name = (
            "pallas::sparse_mla_unified_export_gathered_"
            f"{layer.layer_name.replace('.', '_')}"
        )
        export_op = pallas.jax_op(op_name, export_core_u, donate_argnums=(0,))

        def _fake_export_u(
            kv_cache_u,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            topk_indices,
            *rest,
            **kwargs,
        ):
            del q_pe, kv_c_normed, k_pe, rest, kwargs
            num_tokens = ql_nope.size(0)
            topk = topk_indices.size(1)
            out_shape = (num_tokens, layer.num_heads, layer.kv_lora_rank)
            nope_slots = tuple(
                kv_cache_u.new_empty((num_tokens, topk // 8, 128)) for _ in range(8)
            )
            rope_slots = tuple(
                kv_cache_u.new_empty((num_tokens, topk // 32, 128)) for _ in range(8)
            )
            return (
                torch.empty_like(kv_cache_u),
                ql_nope.new_empty(out_shape),
                *nope_slots,
                *rope_slots,
                topk_indices.new_empty((num_tokens,), dtype=torch.int32),
            )

        export_op.register_fake(_fake_export_u)

        def export_impl(
            unified_cache: torch.Tensor,
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            topk_indices: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            res = export_op(
                unified_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )
            new_unified, outputs, *g_slots_and_lens = res
            unified_cache.copy_(new_unified)
            return outputs, tuple(g_slots_and_lens)

        return export_impl

    def _build_sparse_mla_dcp_export_gathered_op(
        self, layer: Any, dcp_size: int, interleave_size: int
    ):
        """DCP Cycle-0 unified sparse MLA op exporting sharded gathered KV."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_dcp_unified,
        )

        mesh = self._dcp_mesh
        assert mesh is not None
        config = cast("VllmConfig | None", get_vllm_model_wrapper_context().vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def export_core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            local_topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            (unified_spec,) = layer.mla_kv_spec
            new_kv, out, lse, g_nope, g_rope, kv_lens = (
                sparse_mla_attention_dcp_unified(
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    kv_cache_u,
                    local_topk_indices,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                    mesh,
                    unified_spec,
                    sm_scale=layer.scale,
                    k_scale=k_scale,
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                    sparsecore_gather_ring=gather_ring,
                    tune_glm52=tune_glm52,
                    return_gathered_kv=True,
                )
            )
            return new_kv, out, lse, g_nope, g_rope, kv_lens

        export_dcp_op = pcp_streaming_jax_op(
            "pallas::sparse_mla_unified_dcp_export_gathered_"
            f"{layer.layer_name.replace('.', '_')}",
            export_core_u,
            donate_argnums=(0,),
            mesh=mesh,
            input_partition_specs=_SPARSE_MLA_UNIFIED_DCP_INPUT_PARTITION_SPECS,
            output_partition_specs=_SPARSE_MLA_UNIFIED_DCP_EXPORT_OUTPUT_PARTITION_SPECS,
        )

        def _fake_dcp_export_u(
            kv_cache_u,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            local_topk_indices,
            *rest,
            **kwargs,
        ):
            del q_pe, kv_c_normed, k_pe, rest, kwargs
            num_tokens = ql_nope.size(0)
            topk = local_topk_indices.size(1)
            return (
                torch.empty_like(kv_cache_u),
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
                kv_cache_u.new_empty((num_tokens, topk, 128)),
                kv_cache_u.new_empty((num_tokens, topk // 4, 128)),
                local_topk_indices.new_empty((num_tokens,), dtype=torch.int32),
            )

        export_dcp_op.register_fake(_fake_dcp_export_u)

        def export_dcp_impl(
            unified_cache: torch.Tensor,
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            local_topk_indices: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ]:
            new_unified, outputs, lse, g_nope, g_rope, kv_lens = export_dcp_op(
                unified_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                local_topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )
            unified_cache.copy_(new_unified)
            return outputs, lse, (g_nope, g_rope, kv_lens)

        return export_dcp_impl

    def _build_sparse_mla_gathered_prefix_lse_op(self, layer: Any):
        """Cycle-1 Bank A op consuming Cycle-0's cached gathered KV buffers."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_from_gathered_kv,
        )

        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def core_u(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            gn0: jax.Array,
            gn1: jax.Array,
            gn2: jax.Array,
            gn3: jax.Array,
            gn4: jax.Array,
            gn5: jax.Array,
            gn6: jax.Array,
            gn7: jax.Array,
            gr0: jax.Array,
            gr1: jax.Array,
            gr2: jax.Array,
            gr3: jax.Array,
            gr4: jax.Array,
            gr5: jax.Array,
            gr6: jax.Array,
            gr7: jax.Array,
            raw_kv_lens: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return sparse_mla_from_gathered_kv(
                ql_nope,
                q_pe,
                (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
                (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
                raw_kv_lens,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                preserve_q=self.dcp_size == 1,
            )

        u_op = pallas.jax_op(
            "pallas::sparse_mla_gathered_prefix_lse_u_"
            f"{layer.layer_name.replace('.', '_')}",
            core_u,
            donate_argnums=None,
        )

        def _fake_u(ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        u_op.register_fake(_fake_u)
        return u_op

    def _build_sparse_mla_export_gathered_into_slot_op(
        self,
        layer: Any,
        *,
        num_slot_chunks: int,
        layer_idx: int,
        chunk_cap: int,
    ):
        """Cycle-0 unified sparse MLA op writing gathered KV in place into a
        persistent ping-pong slot (1-chunk or 8-chunk signature)."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_unified_into_slot,
        )

        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)
        (unified_spec,) = layer.mla_kv_spec

        def _run_core(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            slot_nope_bufs: tuple[jax.Array, ...],
            slot_rope_bufs: tuple[jax.Array, ...],
            slot_lens_buf: jax.Array,
        ) -> tuple[jax.Array, ...]:
            new_kv, out, new_nope, new_rope, new_lens = (
                sparse_mla_attention_unified_into_slot(
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    kv_cache_u,
                    topk_indices,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                    slot_nope_bufs,
                    slot_rope_bufs,
                    slot_lens_buf,
                    layer_idx,
                    chunk_cap,
                    vllm_context.mesh,
                    unified_spec,
                    sm_scale=layer.scale,
                    k_scale=k_scale,
                    sparsecore_gather_ring=gather_ring,
                    tune_glm52=tune_glm52,
                )
            )
            return new_kv, out, *new_nope, *new_rope, new_lens

        if num_slot_chunks == 1:

            def export_core_1(
                kv_cache_u: jax.Array,
                ql_nope: jax.Array,
                q_pe: jax.Array,
                kv_c_normed: jax.Array,
                k_pe: jax.Array,
                topk_indices: jax.Array,
                seq_lens: jax.Array,
                block_tables: jax.Array,
                query_start_loc: jax.Array,
                request_distribution: jax.Array,
                gn0: jax.Array,
                gr0: jax.Array,
                slot_lens: jax.Array,
            ) -> tuple[jax.Array, ...]:
                return _run_core(
                    kv_cache_u,
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    topk_indices,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                    (gn0,),
                    (gr0,),
                    slot_lens,
                )

            core_fn: Any = export_core_1
            donate_argnums: tuple[int, ...] = (0, 10, 11, 12)
        elif num_slot_chunks == 8:

            def export_core_8(
                kv_cache_u: jax.Array,
                ql_nope: jax.Array,
                q_pe: jax.Array,
                kv_c_normed: jax.Array,
                k_pe: jax.Array,
                topk_indices: jax.Array,
                seq_lens: jax.Array,
                block_tables: jax.Array,
                query_start_loc: jax.Array,
                request_distribution: jax.Array,
                gn0: jax.Array,
                gn1: jax.Array,
                gn2: jax.Array,
                gn3: jax.Array,
                gn4: jax.Array,
                gn5: jax.Array,
                gn6: jax.Array,
                gn7: jax.Array,
                gr0: jax.Array,
                gr1: jax.Array,
                gr2: jax.Array,
                gr3: jax.Array,
                gr4: jax.Array,
                gr5: jax.Array,
                gr6: jax.Array,
                gr7: jax.Array,
                slot_lens: jax.Array,
            ) -> tuple[jax.Array, ...]:
                return _run_core(
                    kv_cache_u,
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    topk_indices,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                    (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
                    (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
                    slot_lens,
                )

            core_fn = export_core_8
            donate_argnums = (0, *range(10, 27))
        else:
            raise ValueError(
                "Unsupported persistent gathered-KV slot chunk count: "
                f"{num_slot_chunks}"
            )

        op_name = (
            f"pallas::sparse_mla_unified_export_slot{num_slot_chunks}_"
            f"c{chunk_cap}_{layer.layer_name.replace('.', '_')}"
        )
        export_op = pallas.jax_op(op_name, core_fn, donate_argnums=donate_argnums)

        def _fake_export_slot(
            kv_cache_u,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            *slot_tensors,
        ):
            del q_pe, kv_c_normed, k_pe, topk_indices
            del seq_lens, block_tables, query_start_loc, request_distribution
            out_shape = (ql_nope.size(0), layer.num_heads, layer.kv_lora_rank)
            return (
                torch.empty_like(kv_cache_u),
                ql_nope.new_empty(out_shape),
                *(torch.empty_like(t) for t in slot_tensors),
            )

        export_op.register_fake(_fake_export_slot)

        def export_slot_impl(
            unified_cache: torch.Tensor,
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            topk_indices: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
            slot_nope_bufs: tuple[torch.Tensor, ...],
            slot_rope_bufs: tuple[torch.Tensor, ...],
            slot_lens_buf: torch.Tensor,
        ) -> torch.Tensor:
            res = export_op(
                unified_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                *slot_nope_bufs,
                *slot_rope_bufs,
                slot_lens_buf,
            )
            new_unified = res[0]
            outputs = res[1]
            new_nope = res[2 : 2 + num_slot_chunks]
            new_rope = res[2 + num_slot_chunks : 2 + 2 * num_slot_chunks]
            new_lens = res[-1]
            unified_cache.copy_(new_unified)
            for i in range(num_slot_chunks):
                slot_nope_bufs[i].copy_(new_nope[i])
            for i in range(num_slot_chunks):
                slot_rope_bufs[i].copy_(new_rope[i])
            slot_lens_buf.copy_(new_lens)
            return outputs

        return export_slot_impl

    def _build_sparse_mla_gathered_slot_prefix_lse_op(
        self,
        layer: Any,
        *,
        num_slot_chunks: int,
        layer_idx: int,
        chunk_cap: int,
    ):
        """Cycle-1 Bank A op reading directly from a persistent HBM slot."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_from_gathered_kv_slot,
        )

        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def _run_prefix(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            slot_nope_bufs: tuple[jax.Array, ...],
            slot_rope_bufs: tuple[jax.Array, ...],
            slot_lens_buf: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return sparse_mla_from_gathered_kv_slot(
                ql_nope,
                q_pe,
                slot_nope_bufs,
                slot_rope_bufs,
                slot_lens_buf,
                query_start_loc,
                request_distribution,
                layer_idx,
                chunk_cap,
                vllm_context.mesh,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                preserve_q=self.dcp_size == 1,
            )

        if num_slot_chunks == 1:

            def prefix_core_1(
                ql_nope: jax.Array,
                q_pe: jax.Array,
                query_start_loc: jax.Array,
                request_distribution: jax.Array,
                gn0: jax.Array,
                gr0: jax.Array,
                slot_lens: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return _run_prefix(
                    ql_nope,
                    q_pe,
                    query_start_loc,
                    request_distribution,
                    (gn0,),
                    (gr0,),
                    slot_lens,
                )

            core_fn: Any = prefix_core_1
        elif num_slot_chunks == 8:

            def prefix_core_8(
                ql_nope: jax.Array,
                q_pe: jax.Array,
                query_start_loc: jax.Array,
                request_distribution: jax.Array,
                gn0: jax.Array,
                gn1: jax.Array,
                gn2: jax.Array,
                gn3: jax.Array,
                gn4: jax.Array,
                gn5: jax.Array,
                gn6: jax.Array,
                gn7: jax.Array,
                gr0: jax.Array,
                gr1: jax.Array,
                gr2: jax.Array,
                gr3: jax.Array,
                gr4: jax.Array,
                gr5: jax.Array,
                gr6: jax.Array,
                gr7: jax.Array,
                slot_lens: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return _run_prefix(
                    ql_nope,
                    q_pe,
                    query_start_loc,
                    request_distribution,
                    (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
                    (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
                    slot_lens,
                )

            core_fn = prefix_core_8
        else:
            raise ValueError(
                "Unsupported persistent gathered-KV slot chunk count: "
                f"{num_slot_chunks}"
            )

        op = pallas.jax_op(
            f"pallas::sparse_mla_gathered_slot{num_slot_chunks}_"
            f"c{chunk_cap}_prefix_lse_{layer.layer_name.replace('.', '_')}",
            core_fn,
            donate_argnums=None,
        )

        def _fake_prefix_slot(ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        op.register_fake(_fake_prefix_slot)
        return op

    def _build_sparse_mla_dcp_gathered_prefix_lse_op(
        self, layer: Any, dcp_size: int, interleave_size: int
    ):
        """DCP Cycle-1 Bank A op consuming Cycle-0's cached gathered KV."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_dcp_from_gathered_kv,
        )

        mesh = self._dcp_mesh
        assert mesh is not None
        config = cast("VllmConfig | None", get_vllm_model_wrapper_context().vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def core_u(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            gathered_nope: jax.Array,
            gathered_rope: jax.Array,
            raw_kv_lens: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return sparse_mla_dcp_from_gathered_kv(
                ql_nope,
                q_pe,
                gathered_nope,
                gathered_rope,
                raw_kv_lens,
                query_start_loc,
                request_distribution,
                mesh,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
            )

        u_op = pcp_streaming_jax_op(
            "pallas::sparse_mla_dcp_gathered_prefix_lse_u_"
            f"{layer.layer_name.replace('.', '_')}",
            core_u,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=_SPARSE_MLA_UNIFIED_DCP_GATHERED_INPUT_PARTITION_SPECS,
            output_partition_specs=_SPARSE_MLA_UNIFIED_DCP_GATHERED_OUTPUT_PARTITION_SPECS,
        )

        def _fake_u(ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        u_op.register_fake(_fake_u)
        return u_op

    def _build_sparse_mla_prefix_read_lse_op(self, layer: Any):
        """Read-only Bank A op returning ``(prefix_out, prefix_lse)`` without
        mutating the paired Cycle 0 KV cache."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention,
            sparse_mla_attention_unified,
        )

        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        source_layer = layer.__dict__.get("loop_source_mla_attn") or layer
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            (unified_spec,) = source_layer.mla_kv_spec
            out, lse = sparse_mla_attention_unified(
                ql_nope,
                q_pe,
                None,
                None,
                kv_cache_u,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                skip_kv_update=True,
                return_lse=True,
            )
            return out, lse

        u_op = pallas.jax_op(
            "pallas::sparse_mla_prefix_read_lse_u_"
            f"{layer.layer_name.replace('.', '_')}",
            core_u,
            donate_argnums=None,
        )

        def _fake_u(kv_cache_u, ql_nope, *rest, **kwargs):
            del kv_cache_u, rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        u_op.register_fake(_fake_u)

        def core_split(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            topk_indices: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            nope_spec, rope_spec = source_layer.mla_kv_spec
            out, lse = sparse_mla_attention(
                ql_nope,
                q_pe,
                None,
                None,
                kv_cache_nope,
                kv_cache_rope,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                nope_spec,
                rope_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                skip_kv_update=True,
                return_lse=True,
            )
            return out, lse

        split_op = pallas.jax_op(
            f"pallas::sparse_mla_prefix_read_lse_{layer.layer_name.replace('.', '_')}",
            core_split,
            donate_argnums=None,
        )

        def _fake_split(kv_cache_nope, kv_cache_rope, ql_nope, *rest, **kwargs):
            del kv_cache_nope, kv_cache_rope, rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        split_op.register_fake(_fake_split)

        def impl_fn(
            kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            topk_indices: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if len(kv_cache) == 1:
                (unified_cache,) = kv_cache
                return u_op(
                    unified_cache,
                    ql_nope,
                    q_pe,
                    topk_indices,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                )
            nope_cache, rope_cache = kv_cache
            return split_op(
                nope_cache,
                rope_cache,
                ql_nope,
                q_pe,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )

        return impl_fn

    def _warn_if_local_head_swa_ignored(self) -> None:
        if envs.TPU_GLM_LOOP_LOCAL_HEAD_SWA and (
            self.dcp_size != 2 or self.pcp_kv_gather
        ):
            logger.warning_once(
                "TPU_GLM_LOOP_LOCAL_HEAD_SWA=1 ignored: local-head SWA merge "
                "requires dcp_size=2 and pcp_kv_gather=False "
                "(got dcp_size=%d, pcp_kv_gather=%s).",
                self.dcp_size,
                self.pcp_kv_gather,
            )

    def _build_sparse_mla_dcp_prefix_read_lse_op(
        self, layer: Any, dcp_size: int, interleave_size: int
    ):
        """DCP read-only Bank A op returning ``(partial_out, partial_lse)``."""
        self._warn_if_local_head_swa_ignored()
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_dcp,
            sparse_mla_attention_dcp_unified,
        )

        mesh = self._dcp_mesh
        assert mesh is not None
        config = cast("VllmConfig | None", get_vllm_model_wrapper_context().vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        tune_glm52 = _use_glm52_sparse_mla(config)
        source_layer = layer.__dict__.get("loop_source_mla_attn") or layer
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        sharded = P(DCP_AXIS_NAME)
        replicated = P()

        def core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            local_topk_indices: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            (unified_spec,) = source_layer.mla_kv_spec
            out, lse = sparse_mla_attention_dcp_unified(
                ql_nope,
                q_pe,
                None,
                None,
                kv_cache_u,
                local_topk_indices,
                None,
                block_tables,
                query_start_loc,
                request_distribution,
                mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                skip_kv_update=True,
            )
            return out, lse

        u_op = pcp_streaming_jax_op(
            "pallas::sparse_mla_dcp_prefix_read_lse_u_"
            f"{layer.layer_name.replace('.', '_')}",
            core_u,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=(
                sharded,
                replicated,
                replicated,
                sharded,
                replicated,
                replicated,
                replicated,
            ),
            output_partition_specs=(sharded, sharded),
        )

        def _fake_u(kv_cache_u, ql_nope, *rest, **kwargs):
            del kv_cache_u, rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        u_op.register_fake(_fake_u)

        def core_split(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            local_topk_indices: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            nope_spec, rope_spec = source_layer.mla_kv_spec
            out, lse = sparse_mla_attention_dcp(
                ql_nope,
                q_pe,
                None,
                None,
                kv_cache_nope,
                kv_cache_rope,
                local_topk_indices,
                None,
                block_tables,
                query_start_loc,
                request_distribution,
                mesh,
                nope_spec,
                rope_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                skip_kv_update=True,
            )
            return out, lse

        split_op = pcp_streaming_jax_op(
            "pallas::sparse_mla_dcp_prefix_read_lse_"
            f"{layer.layer_name.replace('.', '_')}",
            core_split,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=(
                sharded,
                sharded,
                replicated,
                replicated,
                sharded,
                replicated,
                replicated,
                replicated,
            ),
            output_partition_specs=(sharded, sharded),
        )

        def _fake_split(kv_cache_nope, kv_cache_rope, ql_nope, *rest, **kwargs):
            del kv_cache_nope, kv_cache_rope, rest, kwargs
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        split_op.register_fake(_fake_split)

        def impl_fn(
            kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            local_topk_indices: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if len(kv_cache) == 1:
                (unified_cache,) = kv_cache
                return u_op(
                    unified_cache,
                    ql_nope,
                    q_pe,
                    local_topk_indices,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                )
            nope_cache, rope_cache = kv_cache
            return split_op(
                nope_cache,
                rope_cache,
                ql_nope,
                q_pe,
                local_topk_indices,
                block_tables,
                query_start_loc,
                request_distribution,
            )

        return impl_fn

    def _build_sparse_mla_window_lse_op(self, layer: Any, window_size: int):
        """Bank B op: writes Cycle 1's replicated KV cache and attends its
        causal sliding window ``[pos, ..., pos-(W-1)]``, returning ``(out, lse)``."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention,
            sparse_mla_attention_unified,
        )

        vllm_context = get_vllm_model_wrapper_context()
        config = cast("VllmConfig | None", vllm_context.vllm_config)
        gather_ring = sparse_mla_sc_gather_ring(config)
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        # DCP can gather the same 64 heads as single-rank attention. Its
        # replicated window cache uses a different merge path.
        parallel = getattr(config, "parallel_config", None)
        model = getattr(config, "model_config", None)
        text = getattr(model, "hf_text_config", None)
        compact_window = (
            self.dcp_size == 1
            and getattr(parallel, "decode_context_parallel_size", None) == 1
            and getattr(parallel, "prefill_context_parallel_size", None) == 1
            and getattr(text, "model_type", None) in ("glm_loop", "glm_loop_text")
            and getattr(text, "loop_cycles", None) == 2
            and getattr(layer, "loop_source_layer_name", None) is not None
            and window_size == 128
            and gather_ring
            and envs.TPU_MLA_SPARSE_SPLIT_Q is not False
            and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        )

        def core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            (unified_spec,) = layer.mla_kv_spec
            new_kv, out, lse = sparse_mla_attention_unified(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_u,
                None,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=False,
                skip_kv_update=False,
                return_lse=True,
                window_size=window_size,
                allow_compact_window=compact_window,
            )
            return new_kv, out, lse

        variant = "u_compact" if compact_window else "u"
        layer_id = layer.layer_name.replace(".", "_")
        u_op = pallas.jax_op(
            f"pallas::sparse_mla_window_lse_{variant}_{layer_id}",
            core_u,
            donate_argnums=(0,),
        )

        def _fake_u(kv_cache_u, ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(kv_cache_u),
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        u_op.register_fake(_fake_u)

        def core_split(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            nope_spec, rope_spec = layer.mla_kv_spec
            new_nope, new_rope, out, lse = sparse_mla_attention(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_nope,
                kv_cache_rope,
                None,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                nope_spec,
                rope_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=False,
                skip_kv_update=False,
                return_lse=True,
                window_size=window_size,
            )
            return new_nope, new_rope, out, lse

        split_op = pallas.jax_op(
            f"pallas::sparse_mla_window_lse_{layer.layer_name.replace('.', '_')}",
            core_split,
            donate_argnums=(0, 1),
        )

        def _fake_split(kv_cache_nope, kv_cache_rope, ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(kv_cache_nope),
                torch.empty_like(kv_cache_rope),
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        split_op.register_fake(_fake_split)

        u_prior_op = None
        if self.dcp_size == 1:

            def core_u_prior(
                kv_cache_u: jax.Array,
                ql_nope: jax.Array,
                q_pe: jax.Array,
                kv_c_normed: jax.Array,
                k_pe: jax.Array,
                seq_lens: jax.Array,
                block_tables: jax.Array,
                query_start_loc: jax.Array,
                request_distribution: jax.Array,
                prior_out: jax.Array,
                prior_lse: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                (unified_spec,) = layer.mla_kv_spec
                new_kv, out = sparse_mla_attention_unified(
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    kv_cache_u,
                    None,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                    vllm_context.mesh,
                    unified_spec,
                    sm_scale=layer.scale,
                    k_scale=k_scale,
                    sparsecore_gather_ring=gather_ring,
                    tune_glm52=False,
                    skip_kv_update=False,
                    return_lse=False,
                    window_size=window_size,
                    allow_compact_window=compact_window,
                    prior=(prior_out, prior_lse),
                )
                return new_kv, out

            u_prior_op = pallas.jax_op(
                f"pallas::sparse_mla_window_prior_{variant}_{layer_id}",
                core_u_prior,
                donate_argnums=(0,),
            )

            def _fake_u_prior(kv_cache_u, ql_nope, *rest, **kwargs):
                del rest, kwargs
                return (
                    torch.empty_like(kv_cache_u),
                    torch.empty_like(ql_nope),
                )

            u_prior_op.register_fake(_fake_u_prior)

        def impl_fn(
            kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
            *,
            prior: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if len(kv_cache) == 1:
                (unified_cache,) = kv_cache
                if prior is not None and u_prior_op is not None:
                    prior_out, prior_lse = prior
                    new_u, out = u_prior_op(
                        unified_cache,
                        ql_nope,
                        q_pe,
                        kv_c_normed,
                        k_pe,
                        seq_lens,
                        block_tables,
                        query_start_loc,
                        request_distribution,
                        prior_out,
                        prior_lse,
                    )
                    unified_cache.copy_(new_u)
                    return out, None
                new_u, out, lse = u_op(
                    unified_cache,
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                )
                unified_cache.copy_(new_u)
                if prior is not None:
                    return merge_attn_lse_pair(prior[0], prior[1], out, lse)
                return out, lse
            nope_cache, rope_cache = kv_cache
            new_nope, new_rope, out, lse = split_op(
                nope_cache,
                rope_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )
            nope_cache.copy_(new_nope)
            rope_cache.copy_(new_rope)
            if prior is not None:
                return merge_attn_lse_pair(prior[0], prior[1], out, lse)
            return out, lse

        return impl_fn

    @staticmethod
    def _can_use_fused_dual_bank_decode(
        kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        seq_lens: torch.Tensor,
        window_size: int,
    ) -> bool:
        """Static trace-time eligibility check for fused Dual-Bank Decode."""
        if (
            not envs.TPU_GLM_LOOP_FUSED_DECODE_DUAL_BANK
            or len(kv_cache) != 1
            or window_size <= 0
            or window_size % 64 != 0
            or seq_lens.ndim != 1
            or seq_lens.shape[0] <= 0
            or seq_lens.shape[0] > 16
        ):
            return False
        unified = kv_cache[0]
        if unified.ndim != 3 or unified.shape[2] != 128 or unified.shape[1] % 9 != 0:
            return False
        page_size = unified.shape[1] * 8 // 9
        if page_size < window_size or page_size % 64 != 0:
            return False
        return (
            ql_nope.ndim == 3
            and q_pe.ndim == 3
            and ql_nope.shape[0] <= 64
            and ql_nope.shape[1] % 8 == 0
            and ql_nope.shape[2] == 512
            and q_pe.shape[:2] == ql_nope.shape[:2]
            and q_pe.shape[2] == 64
            and ql_nope.dtype == q_pe.dtype
        )

    def _build_sparse_mla_dual_bank_decode_op(self, layer: Any, window_size: int):
        """Fused single-kernel single-softmax Cycle-1 Decode Dual-Bank op
        (direct gathered-KV buffers, used under DCP > 1)."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_dual_bank_decode_from_gathered_kv,
        )

        vllm_context = get_vllm_model_wrapper_context()
        dcp_size = self.dcp_size
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            g_nope: jax.Array,
            g_rope: jax.Array,
            raw_kv_lens: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            include_window: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            (unified_spec,) = layer.mla_kv_spec
            return sparse_mla_dual_bank_decode_from_gathered_kv(
                kv_cache_u,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                g_nope,
                g_rope,
                raw_kv_lens,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                include_window,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                window_size=window_size,
                dcp_size=dcp_size,
            )

        layer_id = layer.layer_name.replace(".", "_")
        u_op = pallas.jax_op(
            f"pallas::sparse_mla_dual_bank_decode_u_{layer_id}",
            core_u,
            donate_argnums=(0,),
        )

        def _fake_u(kv_cache_u, ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(kv_cache_u),
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        u_op.register_fake(_fake_u)

        def impl_fn(
            unified_cache: torch.Tensor,
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            g_nope: torch.Tensor,
            g_rope: torch.Tensor,
            raw_kv_lens: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
            include_window: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            new_u, out, lse = u_op(
                unified_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                g_nope,
                g_rope,
                raw_kv_lens,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                include_window,
            )
            unified_cache.copy_(new_u)
            return out, lse

        return impl_fn

    def _build_sparse_mla_dual_bank_decode_slots_op(self, layer: Any, window_size: int):
        """Fused single-kernel single-softmax Cycle-1 Decode Dual-Bank op
        (8-slot packed gathered-KV buffers, used under DCP == 1)."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_dual_bank_decode_from_gathered_kv,
        )

        vllm_context = get_vllm_model_wrapper_context()
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        def core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            gn0: jax.Array,
            gn1: jax.Array,
            gn2: jax.Array,
            gn3: jax.Array,
            gn4: jax.Array,
            gn5: jax.Array,
            gn6: jax.Array,
            gn7: jax.Array,
            gr0: jax.Array,
            gr1: jax.Array,
            gr2: jax.Array,
            gr3: jax.Array,
            gr4: jax.Array,
            gr5: jax.Array,
            gr6: jax.Array,
            gr7: jax.Array,
            raw_kv_lens: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            include_window: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            (unified_spec,) = layer.mla_kv_spec
            return sparse_mla_dual_bank_decode_from_gathered_kv(
                kv_cache_u,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
                (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
                raw_kv_lens,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                include_window,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                window_size=window_size,
                dcp_size=1,
            )

        layer_id = layer.layer_name.replace(".", "_")
        u_op = pallas.jax_op(
            f"pallas::sparse_mla_dual_bank_decode_slots_u_{layer_id}",
            core_u,
            donate_argnums=(0,),
        )

        def _fake_u(kv_cache_u, ql_nope, *rest, **kwargs):
            del rest, kwargs
            return (
                torch.empty_like(kv_cache_u),
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )

        u_op.register_fake(_fake_u)

        def impl_fn(
            unified_cache: torch.Tensor,
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_c_normed: torch.Tensor,
            k_pe: torch.Tensor,
            *rest: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            new_u, out, lse = u_op(
                unified_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                *rest,
            )
            unified_cache.copy_(new_u)
            return out, lse

        return impl_fn

    def _build_pcp_write_split_op(self, layer: Any):
        """Write the split prefill rows; see `sparse_mla_pcp_write_split`."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_pcp_write_split,
        )

        mesh = self._dcp_mesh
        assert mesh is not None
        dcp_size = self.dcp_size
        pcp_size = self.pcp_size
        interleave_size = self.dcp_interleave_size

        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_pcp_write_split_unified,
        )

        sharded = P(DCP_AXIS_NAME)
        replicated = P()

        def pcp_write_split_core_u(
            kv_cache_u: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            restore_idx: jax.Array,
            split_seq_lens: jax.Array,
            split_block_tables: jax.Array,
            split_query_start_loc: jax.Array,
        ) -> jax.Array:
            (unified_spec,) = layer.mla_kv_spec
            return sparse_mla_pcp_write_split_unified(
                kv_cache_u,
                kv_c_normed,
                k_pe,
                restore_idx,
                split_seq_lens,
                split_block_tables,
                split_query_start_loc,
                mesh,
                unified_spec,
                dcp_size=dcp_size,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
            )

        unified_pcp_write_op = pcp_streaming_jax_op(
            f"pallas::pcp_write_split_unified_{layer.layer_name.replace('.', '_')}",
            pcp_write_split_core_u,
            donate_argnums=(0,),
            mesh=mesh,
            input_partition_specs=(
                sharded,
                sharded,
                sharded,
                replicated,
                replicated,
                replicated,
                replicated,
            ),
            output_partition_specs=(sharded,),
        )

        def _fake_u(kv_cache_u, *rest, **kwargs):
            del rest, kwargs
            return torch.empty_like(kv_cache_u)

        unified_pcp_write_op.register_fake(_fake_u)

        def pcp_write_split_core(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            restore_idx: jax.Array,
            split_seq_lens: jax.Array,
            split_block_tables: jax.Array,
            split_query_start_loc: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            nope_spec, rope_spec = layer.mla_kv_spec
            return sparse_mla_pcp_write_split(
                kv_cache_nope,
                kv_cache_rope,
                kv_c_normed,
                k_pe,
                restore_idx,
                split_seq_lens,
                split_block_tables,
                split_query_start_loc,
                mesh,
                nope_spec,
                rope_spec,
                dcp_size=dcp_size,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
            )

        op_name = f"pallas::pcp_write_split_{layer.layer_name.replace('.', '_')}"
        jax_op = pcp_streaming_jax_op(
            op_name,
            pcp_write_split_core,
            donate_argnums=(0, 1),
            mesh=mesh,
            input_partition_specs=(
                sharded,  # kv_cache_nope
                sharded,  # kv_cache_rope
                sharded,  # kv_c_normed: local rows
                sharded,  # k_pe
                replicated,  # restore_idx
                replicated,  # split_seq_lens
                replicated,  # split_block_tables
                replicated,  # split_query_start_loc
            ),
            output_partition_specs=(sharded, sharded),
        )

        def _fake(kv_cache_nope, kv_cache_rope, *rest, **kwargs):
            del rest, kwargs
            return torch.empty_like(kv_cache_nope), torch.empty_like(kv_cache_rope)

        jax_op.register_fake(_fake)

        def pcp_write_split_impl(
            kv_cache: tuple[torch.Tensor, ...], *args: torch.Tensor
        ) -> None:
            if len(kv_cache) == 1:
                (unified_cache,) = kv_cache
                new_unified = unified_pcp_write_op(unified_cache, *args)
                unified_cache.copy_(new_unified)
                return
            nope_cache, rope_cache = kv_cache
            new_nope, new_rope = jax_op(nope_cache, rope_cache, *args)
            nope_cache.copy_(new_nope)
            rope_cache.copy_(new_rope)

        return pcp_write_split_impl

    def _build_pcp_prefill_op(self, layer: Any):
        """Split-prefill attention; see `sparse_mla_attention_pcp_prefill`."""
        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_pcp_prefill,
        )

        mesh = self._dcp_mesh
        assert mesh is not None
        dcp_size = self.dcp_size
        interleave_size = self.dcp_interleave_size
        chunk_tokens = envs.TPU_PCP_KV_CHUNK_TOKENS
        gather_ring = sparse_mla_sc_gather_ring(
            cast("VllmConfig | None", get_vllm_model_wrapper_context().vllm_config)
        )
        k_scale = None
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)

        from vllm_torchtpu.layers.core.attention_interface import (
            sparse_mla_attention_pcp_prefill_unified,
        )

        sharded = P(DCP_AXIS_NAME)
        replicated = P()

        def pcp_prefill_core_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            topk_indices: jax.Array,
            split_block_tables: jax.Array,
            ws_req: jax.Array,
            ws_vpage: jax.Array,
            ws_page_offset: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            num_split_reqs: jax.Array,
            ws_used_pages: jax.Array,
        ) -> jax.Array:
            (unified_spec,) = layer.mla_kv_spec
            return sparse_mla_attention_pcp_prefill_unified(
                kv_cache_u,
                ql_nope,
                q_pe,
                topk_indices,
                split_block_tables,
                ws_req,
                ws_vpage,
                ws_page_offset,
                query_start_loc,
                request_distribution,
                num_split_reqs,
                ws_used_pages,
                mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                chunk_pages=pcp_chunk_pages(
                    chunk_tokens, unified_spec.page_size, dcp_size
                ),
                sparsecore_gather_ring=gather_ring,
            )

        unified_pcp_prefill_op = pcp_streaming_jax_op(
            f"pallas::pcp_prefill_mla_unified_{layer.layer_name.replace('.', '_')}",
            pcp_prefill_core_u,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=(
                sharded,
                sharded,
                sharded,
                sharded,
                replicated,
                replicated,
                replicated,
                sharded,
                sharded,
                sharded,
                replicated,
                replicated,
            ),
            output_partition_specs=(sharded,),
        )

        def _fake_u(kv_cache_u, ql_nope, *rest, **kwargs):
            del kv_cache_u, rest, kwargs
            return torch.empty_like(ql_nope)

        unified_pcp_prefill_op.register_fake(_fake_u)

        def pcp_prefill_core(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            topk_indices: jax.Array,
            split_block_tables: jax.Array,
            ws_req: jax.Array,
            ws_vpage: jax.Array,
            ws_page_offset: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            num_split_reqs: jax.Array,
            ws_used_pages: jax.Array,
        ) -> jax.Array:
            nope_spec, rope_spec = layer.mla_kv_spec
            return sparse_mla_attention_pcp_prefill(
                kv_cache_nope,
                kv_cache_rope,
                ql_nope,
                q_pe,
                topk_indices,
                split_block_tables,
                ws_req,
                ws_vpage,
                ws_page_offset,
                query_start_loc,
                request_distribution,
                num_split_reqs,
                ws_used_pages,
                mesh,
                nope_spec,
                rope_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                chunk_pages=pcp_chunk_pages(
                    chunk_tokens, nope_spec.page_size, dcp_size
                ),
                sparsecore_gather_ring=gather_ring,
            )

        op_name = f"pallas::pcp_prefill_mla_{layer.layer_name.replace('.', '_')}"
        jax_op = pcp_streaming_jax_op(
            op_name,
            pcp_prefill_core,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=(
                sharded,  # kv_cache_nope
                sharded,  # kv_cache_rope
                sharded,  # ql_nope: this rank's local rows, TP head slice
                sharded,  # q_pe
                sharded,  # topk_indices: local rows, global positions
                replicated,  # split_block_tables: [num_split_seqs, pages]
                replicated,  # ws_req
                replicated,  # ws_vpage
                sharded,  # ws_page_offset: per local segment
                sharded,  # query_start_loc: local
                sharded,  # request_distribution: local
                replicated,  # num_split_reqs
                replicated,  # ws_used_pages
            ),
            output_partition_specs=(sharded,),  # output
        )

        def _fake(kv_cache_nope, kv_cache_rope, ql_nope, *rest, **kwargs):
            del kv_cache_nope, kv_cache_rope, rest, kwargs
            return torch.empty_like(ql_nope)

        jax_op.register_fake(_fake)

        def pcp_prefill_impl(
            kv_cache: tuple[torch.Tensor, ...], *args: torch.Tensor
        ) -> torch.Tensor:
            if len(kv_cache) == 1:
                (unified_cache,) = kv_cache
                return unified_pcp_prefill_op(unified_cache, *args)
            nope_cache, rope_cache = kv_cache
            return jax_op(nope_cache, rope_cache, *args)

        return pcp_prefill_impl

    def _forward_pcp_kv_gather(
        self,
        layer: Any,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        md: Any,
    ) -> torch.Tensor:
        """PCP manager sparse MLA; see `pcp_kv_gather.py`.

        `topk_indices` holds rank-local DCP cache indices for the decode rows
        and global positions for the split prefill rows.
        """
        from vllm_torchtpu.layers.adapter import pcp_kv_gather as kvg

        assert getattr(layer, "pcp_prefill_op", None) is not None, (
            "PCP ops were never built; `process_weights_after_loading` must run first."
        )
        pcp = md.pcp_metadata
        assert pcp is not None
        # All cache writes precede all cache reads, so XLA never copies the
        # cache: split rows, then the decode op (writes, then reads), then the
        # read-only split prefill op.
        layer.pcp_write_split_op(
            kv_cache,
            kv_c_normed,
            k_pe,
            pcp.hidden_restore_idx,
            pcp.split_seq_lens,
            pcp.split_block_tables,
            pcp.split_query_start_loc,
        )
        partial, lse = layer.sparse_mla_dcp_op(
            kv_cache,
            all_gather_heads(kvg.take_decode_rows(ql_nope, md), spans_pcp=True),
            all_gather_heads(kvg.take_decode_rows(q_pe, md), spans_pcp=True),
            kvg.take_decode_rows(kv_c_normed, md),
            kvg.take_decode_rows(k_pe, md),
            kvg.take_decode_rows(topk_indices, md),
            pcp.rep_seq_lens,
            pcp.rep_block_tables,
            pcp.rep_query_start_loc,
            pcp.rep_request_distribution,
        )
        decode_out = merge_lse_partials_scatter_heads(partial, lse, spans_pcp=True)

        prefill_out = layer.pcp_prefill_op(
            kv_cache,
            ql_nope,
            q_pe,
            topk_indices,
            pcp.split_block_tables.view(pcp.split_seq_lens.shape[0], -1),
            pcp.ws_req,
            pcp.ws_vpage,
            pcp.ws_page_offset,
            md.query_start_loc,
            md.request_distribution,
            pcp.num_split_reqs,
            pcp.ws_used_pages,
        )
        return kvg.merge_decode_rows(prefill_out, decode_out, md)

    def _quantized_kv_latents(
        self, layer: Any, kv_c_normed: torch.Tensor, k_pe: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(kv_c_normed, k_pe)` as `forward`'s cache writes take them: quantized
        to the cache dtype when the cache is quantized (otherwise left in their
        input dtype), flattened to `[num_tokens, kv_lora_rank]` and
        `[num_tokens, qk_rope_head_dim]`.

        A writer that must store the same bytes as `forward` should call this too.
        """
        if layer.kv_cache_quantized_dtype is not None:
            _, k_scale, _ = self._get_kv_scales(layer)
            assert k_scale is not None
            kv_c_normed, _ = quantize_kv(
                layer.kv_cache_quantized_dtype, kv_c_normed, value=None, k_scale=k_scale
            )
            k_pe, _ = quantize_kv(
                layer.kv_cache_quantized_dtype, k_pe, value=None, k_scale=k_scale
            )
        return (
            kv_c_normed.view(-1, layer.kv_lora_rank),
            k_pe.view(-1, layer.qk_rope_head_dim),
        )

    def forward(
        self,
        layer: Any,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        attn_metadata: Any,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Executes complete TPU multi-head latent attention evaluation."""
        assert isinstance(q, tuple) and len(q) == 2, (
            "q must be a tuple of (q_nope, q_pe)"
        )
        q_nope, q_pe = q
        input_dtype = q_nope.dtype

        # For determine_available_memory when cache memory buffer is empty right during
        # probe (before binding, `layer.kv_cache` is the layer's default empty tensor;
        # after binding, sparse layers hold a (nope, rope) pair).
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            if output is None:
                # Preserve symbolic token dimensions during the memory probe.
                template = q_nope.flatten(1)[:, :1].expand(
                    -1, layer.num_heads * layer.v_head_dim
                )
                return torch.ones_like(template)
            output.fill_(1)
            return output

        topk_indices = kwargs.get("topk_indices")
        q_dcp_replicated = kwargs.get("q_dcp_replicated")
        # Query replication hands us the whole DCP group's heads already, so
        # the sparse DCP path below can skip its per-step q all-gather. It is
        # the only consumer, hence the `topk_indices` term.
        use_qrep = (
            q_dcp_replicated is not None
            and self.dcp_size > 1
            and topk_indices is not None
        )
        if use_qrep:
            assert layer.W_UK_T_dcp_qrep is not None, (
                "q_dcp_replicated was passed but W_UK_T_dcp_qrep was never "
                "built; `process_weights_after_loading` must run first."
            )
            q_nope, q_pe = q_dcp_replicated
            w_uk_t_src = layer.W_UK_T_dcp_qrep
            w_uk_t_scale = layer.W_UK_T_dcp_qrep_scale
        else:
            w_uk_t_src = layer.W_UK_T
            w_uk_t_scale = getattr(layer, "W_UK_T_scale", None)
        attn_heads = layer.num_heads * (self.dcp_size if use_qrep else 1)

        # Evaluate projection matrices directly across input precision
        # (`bfloat16`/`float16`/`fp8`) without dynamic `.to(torch.float32)` casting.
        # `einsum("thd,hdk->thk")` keeps `[T, H, D]` token-major and eliminates the
        # explicit `{2,1,0} <-> {0,2,1}` layout copies around `torch.bmm`.
        w_uk_t = (
            w_uk_t_src.to(q_nope.dtype)
            if w_uk_t_src.dtype != q_nope.dtype
            else w_uk_t_src
        )
        ql_nope = torch.einsum("thd,hdk->thk", q_nope, w_uk_t)
        if w_uk_t_scale is not None:
            ql_nope = ql_nope * w_uk_t_scale.transpose(0, 1)
        ql_nope = ql_nope.to(input_dtype)

        ql_nope_flat = ql_nope.view(-1, attn_heads, layer.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, layer.qk_rope_head_dim)
        kv_c_normed_flat, k_pe_flat = self._quantized_kv_latents(
            layer, kv_c_normed, k_pe
        )

        if topk_indices is not None:
            assert isinstance(kv_cache, (tuple, list)) and len(kv_cache) in (1, 2), (
                "sparse MLA layers use a unified or native (nope, rope) split "
                f"cache; got {type(kv_cache)}"
            )
            loop_source_layer_name = getattr(layer, "loop_source_layer_name", None)
            if loop_source_layer_name is not None:
                from vllm.model_executor.layers.attention.attention import (
                    get_attention_context,
                )

                source_metadata, _, source_kv_cache, _ = get_attention_context(
                    loop_source_layer_name
                )
                source_mla = layer.__dict__.get("loop_source_mla_attn")
                cached_gathered_kv = (
                    None
                    if source_mla is None
                    else source_mla.__dict__.get("_captured_loop_gathered_kv")
                )
                slot_gkv_ctx = (
                    None
                    if source_mla is None
                    else source_mla.__dict__.get("_loop_gkv_slot_ctx")
                )
                if self.dcp_size > 1:
                    assert (
                        getattr(layer, "sparse_mla_window_lse_op", None) is not None
                    ), (
                        "Dual-bank window op was never built; "
                        "`process_weights_after_loading` must run first."
                    )
                    if use_qrep:
                        ql_nope_dcp, q_pe_dcp = ql_nope_flat, q_pe_flat
                    elif (
                        envs.TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER
                        and ql_nope_flat.dtype == q_pe_flat.dtype
                        and all_gather_heads is _cp_mla_attention.all_gather_heads
                    ):
                        ql_nope_dcp, q_pe_dcp = all_gather_q_nope_pe_heads(
                            ql_nope_flat,
                            q_pe_flat,
                            layer.kv_lora_rank,
                            spans_pcp=self.pcp_kv_gather,
                        )
                    else:
                        ql_nope_dcp = all_gather_heads(
                            ql_nope_flat, spans_pcp=self.pcp_kv_gather
                        )
                        q_pe_dcp = all_gather_heads(
                            q_pe_flat, spans_pcp=self.pcp_kv_gather
                        )
                    dcp_is_rank0 = getattr(layer, "_dcp_is_rank0", None)
                    if dcp_is_rank0 is None:
                        dcp_group = _get_dcp_group()
                        dcp_is_rank0 = (
                            int(dcp_group.rank_in_group) if dcp_group is not None else 0
                        )
                    local_head_swa = (
                        envs.TPU_GLM_LOOP_LOCAL_HEAD_SWA
                        and self.dcp_size == 2
                        and not self.pcp_kv_gather
                    )
                    if (
                        envs.TPU_GLM_LOOP_LOCAL_HEAD_SWA
                        and not local_head_swa
                        and not torch.compiler.is_compiling()
                    ):
                        self._warn_if_local_head_swa_ignored()
                    if local_head_swa:
                        if not use_qrep:
                            ql_nope_win, q_pe_win = ql_nope_flat, q_pe_flat
                        elif isinstance(dcp_is_rank0, torch.Tensor):
                            h_loc = layer.num_heads
                            ql_nope_win = torch.where(
                                dcp_is_rank0,
                                ql_nope_dcp[:, :h_loc, :],
                                ql_nope_dcp[:, h_loc:, :],
                            )
                            q_pe_win = torch.where(
                                dcp_is_rank0,
                                q_pe_dcp[:, :h_loc, :],
                                q_pe_dcp[:, h_loc:, :],
                            )
                        else:
                            h_loc = layer.num_heads
                            h_off = 0 if dcp_is_rank0 == 0 else h_loc
                            ql_nope_win = ql_nope_dcp[:, h_off : h_off + h_loc, :]
                            q_pe_win = q_pe_dcp[:, h_off : h_off + h_loc, :]
                    else:
                        ql_nope_win, q_pe_win = ql_nope_dcp, q_pe_dcp

                    if (
                        cached_gathered_kv is not None
                        and not local_head_swa
                        and getattr(layer, "sparse_mla_dual_bank_decode_op", None)
                        is not None
                        and self._can_use_fused_dual_bank_decode(
                            kv_cache,
                            ql_nope_dcp,
                            q_pe_dcp,
                            attn_metadata.seq_lens,
                            int(layer.loop_swa_window or 128),
                        )
                    ):
                        g_nope, g_rope, g_kv_lens = cached_gathered_kv
                        include_window = (
                            dcp_is_rank0
                            if isinstance(dcp_is_rank0, torch.Tensor)
                            else torch.tensor(
                                int(dcp_is_rank0) == 0,
                                dtype=torch.bool,
                                device=ql_nope_dcp.device,
                            )
                        )
                        merged_partial, merged_lse = (
                            layer.sparse_mla_dual_bank_decode_op(
                                kv_cache[0],
                                ql_nope_dcp,
                                q_pe_dcp,
                                kv_c_normed_flat,
                                k_pe_flat,
                                g_nope,
                                g_rope,
                                g_kv_lens,
                                attn_metadata.seq_lens,
                                attn_metadata.block_tables,
                                attn_metadata.query_start_loc,
                                attn_metadata.request_distribution,
                                include_window,
                            )
                        )
                        outputs = merge_lse_partials_scatter_heads(
                            merged_partial,
                            merged_lse,
                            is_backbone=vllm_compilation_backends.model_tag
                            == "backbone",
                            spans_pcp=self.pcp_kv_gather,
                        )
                    else:
                        if cached_gathered_kv is not None:
                            assert (
                                getattr(
                                    layer, "sparse_mla_dcp_gathered_prefix_lse_op", None
                                )
                                is not None
                            ), (
                                "DCP dual-bank gathered prefix op was never built; "
                                "`process_weights_after_loading` must run first."
                            )
                            g_nope, g_rope, g_kv_lens = cached_gathered_kv
                            window_out, window_lse = layer.sparse_mla_window_lse_op(
                                kv_cache,
                                ql_nope_win,
                                q_pe_win,
                                kv_c_normed_flat,
                                k_pe_flat,
                                attn_metadata.seq_lens,
                                attn_metadata.block_tables,
                                attn_metadata.query_start_loc,
                                attn_metadata.request_distribution,
                            )
                            prefix_out, prefix_lse = (
                                layer.sparse_mla_dcp_gathered_prefix_lse_op(
                                    ql_nope_dcp,
                                    q_pe_dcp,
                                    g_nope,
                                    g_rope,
                                    g_kv_lens,
                                    source_metadata.query_start_loc,
                                    source_metadata.request_distribution,
                                )
                            )
                        else:
                            assert (
                                getattr(
                                    layer, "sparse_mla_dcp_prefix_read_lse_op", None
                                )
                                is not None
                            ), (
                                "DCP dual-bank prefix op was never built; "
                                "`process_weights_after_loading` must run first."
                            )
                            # When Bank B (SWA) overlays Bank A's physical backing
                            # tensor under HMA, update Bank B first so its donated
                            # write runs before the read-only Bank A gather over
                            # disjoint block IDs (avoiding XLA CopyInsertion of the
                            # entire KV pool).
                            shared_bank = (
                                len(kv_cache) == len(source_kv_cache)
                                and kv_cache[0] is source_kv_cache[0]
                            )
                            if shared_bank:
                                window_out, window_lse = layer.sparse_mla_window_lse_op(
                                    kv_cache,
                                    ql_nope_win,
                                    q_pe_win,
                                    kv_c_normed_flat,
                                    k_pe_flat,
                                    attn_metadata.seq_lens,
                                    attn_metadata.block_tables,
                                    attn_metadata.query_start_loc,
                                    attn_metadata.request_distribution,
                                )
                                prefix_out, prefix_lse = (
                                    layer.sparse_mla_dcp_prefix_read_lse_op(
                                        source_kv_cache,
                                        ql_nope_dcp,
                                        q_pe_dcp,
                                        topk_indices,
                                        source_metadata.block_tables,
                                        source_metadata.query_start_loc,
                                        source_metadata.request_distribution,
                                    )
                                )
                            else:
                                prefix_out, prefix_lse = (
                                    layer.sparse_mla_dcp_prefix_read_lse_op(
                                        source_kv_cache,
                                        ql_nope_dcp,
                                        q_pe_dcp,
                                        topk_indices,
                                        source_metadata.block_tables,
                                        source_metadata.query_start_loc,
                                        source_metadata.request_distribution,
                                    )
                                )
                                window_out, window_lse = layer.sparse_mla_window_lse_op(
                                    kv_cache,
                                    ql_nope_win,
                                    q_pe_win,
                                    kv_c_normed_flat,
                                    k_pe_flat,
                                    attn_metadata.seq_lens,
                                    attn_metadata.block_tables,
                                    attn_metadata.query_start_loc,
                                    attn_metadata.request_distribution,
                                )
                        if local_head_swa:
                            prefix_merged, prefix_merged_lse = (
                                merge_lse_partials_scatter_heads(
                                    prefix_out,
                                    prefix_lse,
                                    is_backbone=vllm_compilation_backends.model_tag
                                    == "backbone",
                                    spans_pcp=False,
                                    return_lse=True,
                                    dcp_is_rank0=dcp_is_rank0,
                                )
                            )
                            outputs, _ = merge_attn_lse_pair(
                                prefix_merged,
                                prefix_merged_lse,
                                window_out,
                                window_lse,
                            )
                        else:
                            merged_partial, merged_lse = merge_rank0_window_lse(
                                dcp_is_rank0,
                                prefix_out,
                                prefix_lse,
                                window_out,
                                window_lse,
                            )
                            outputs = merge_lse_partials_scatter_heads(
                                merged_partial,
                                merged_lse,
                                is_backbone=vllm_compilation_backends.model_tag
                                == "backbone",
                                spans_pcp=self.pcp_kv_gather,
                            )
                else:
                    if getattr(layer, "sparse_mla_window_lse_op", None) is None:
                        layer.sparse_mla_window_lse_op = (
                            self._build_sparse_mla_window_lse_op(
                                layer, int(layer.loop_swa_window)
                            )
                        )
                    if slot_gkv_ctx is not None:
                        (
                            slot_nope,
                            slot_rope,
                            slot_lens,
                            slot_layer_idx,
                            slot_chunk_cap,
                        ) = slot_gkv_ctx
                        use_chunks = len(slot_nope)
                        prefix_slot_op = (
                            getattr(
                                layer,
                                "sparse_mla_gathered_slot_prefix_lse_op_1",
                                None,
                            )
                            if use_chunks == 1
                            else getattr(
                                layer,
                                "sparse_mla_gathered_slot_prefix_lse_op_8",
                                None,
                            )
                        )
                        if prefix_slot_op is None:
                            prefix_slot_op = (
                                self._build_sparse_mla_gathered_slot_prefix_lse_op(
                                    layer,
                                    num_slot_chunks=use_chunks,
                                    layer_idx=slot_layer_idx,
                                    chunk_cap=slot_chunk_cap,
                                )
                            )
                            if use_chunks == 1:
                                layer.sparse_mla_gathered_slot_prefix_lse_op_1 = (
                                    prefix_slot_op
                                )
                            else:
                                layer.sparse_mla_gathered_slot_prefix_lse_op_8 = (
                                    prefix_slot_op
                                )
                        prefix_out, prefix_lse = prefix_slot_op(
                            ql_nope_flat,
                            q_pe_flat,
                            source_metadata.query_start_loc,
                            source_metadata.request_distribution,
                            *slot_nope,
                            *slot_rope,
                            slot_lens,
                        )
                        outputs, _ = layer.sparse_mla_window_lse_op(
                            kv_cache,
                            ql_nope_flat,
                            q_pe_flat,
                            kv_c_normed_flat,
                            k_pe_flat,
                            attn_metadata.seq_lens,
                            attn_metadata.block_tables,
                            attn_metadata.query_start_loc,
                            attn_metadata.request_distribution,
                            prior=(prefix_out, prefix_lse),
                        )
                    elif (
                        cached_gathered_kv is not None
                        and getattr(layer, "sparse_mla_dual_bank_decode_slots_op", None)
                        is not None
                        and self._can_use_fused_dual_bank_decode(
                            kv_cache,
                            ql_nope_flat,
                            q_pe_flat,
                            attn_metadata.seq_lens,
                            int(layer.loop_swa_window or 128),
                        )
                    ):
                        include_window = getattr(layer, "_always_include_window", None)
                        if include_window is None:
                            include_window = torch.tensor(
                                True, dtype=torch.bool, device=ql_nope_flat.device
                            )
                        outputs, _ = layer.sparse_mla_dual_bank_decode_slots_op(
                            kv_cache[0],
                            ql_nope_flat,
                            q_pe_flat,
                            kv_c_normed_flat,
                            k_pe_flat,
                            *cached_gathered_kv,
                            attn_metadata.seq_lens,
                            attn_metadata.block_tables,
                            attn_metadata.query_start_loc,
                            attn_metadata.request_distribution,
                            include_window,
                        )
                    elif cached_gathered_kv is not None:
                        if (
                            getattr(layer, "sparse_mla_gathered_prefix_lse_op", None)
                            is None
                        ):
                            layer.sparse_mla_gathered_prefix_lse_op = (
                                self._build_sparse_mla_gathered_prefix_lse_op(layer)
                            )
                        prefix_out, prefix_lse = (
                            layer.sparse_mla_gathered_prefix_lse_op(
                                ql_nope_flat,
                                q_pe_flat,
                                source_metadata.query_start_loc,
                                source_metadata.request_distribution,
                                *cached_gathered_kv,
                            )
                        )
                        outputs, _ = layer.sparse_mla_window_lse_op(
                            kv_cache,
                            ql_nope_flat,
                            q_pe_flat,
                            kv_c_normed_flat,
                            k_pe_flat,
                            attn_metadata.seq_lens,
                            attn_metadata.block_tables,
                            attn_metadata.query_start_loc,
                            attn_metadata.request_distribution,
                            prior=(prefix_out, prefix_lse),
                        )
                    else:
                        if (
                            getattr(layer, "sparse_mla_prefix_read_lse_op", None)
                            is None
                        ):
                            layer.sparse_mla_prefix_read_lse_op = (
                                self._build_sparse_mla_prefix_read_lse_op(layer)
                            )
                        shared_bank = (
                            len(kv_cache) == len(source_kv_cache)
                            and kv_cache[0] is source_kv_cache[0]
                        )
                        if shared_bank:
                            # Update Bank B before reading Bank A when both
                            # groups overlay the same HMA tensor: Group 0 and
                            # Group 1 block IDs are disjoint, and running the
                            # donated update first keeps live-range aliasing
                            # conflict-free (zero XLA CopyInsertion of the KV
                            # pool).
                            window_out, window_lse = layer.sparse_mla_window_lse_op(
                                kv_cache,
                                ql_nope_flat,
                                q_pe_flat,
                                kv_c_normed_flat,
                                k_pe_flat,
                                attn_metadata.seq_lens,
                                attn_metadata.block_tables,
                                attn_metadata.query_start_loc,
                                attn_metadata.request_distribution,
                            )
                            prefix_out, prefix_lse = (
                                layer.sparse_mla_prefix_read_lse_op(
                                    source_kv_cache,
                                    ql_nope_flat,
                                    q_pe_flat,
                                    topk_indices,
                                    source_metadata.seq_lens,
                                    source_metadata.block_tables,
                                    source_metadata.query_start_loc,
                                    source_metadata.request_distribution,
                                )
                            )
                            outputs, _ = merge_attn_lse_pair(
                                prefix_out, prefix_lse, window_out, window_lse
                            )
                        else:
                            prefix_out, prefix_lse = (
                                layer.sparse_mla_prefix_read_lse_op(
                                    source_kv_cache,
                                    ql_nope_flat,
                                    q_pe_flat,
                                    topk_indices,
                                    source_metadata.seq_lens,
                                    source_metadata.block_tables,
                                    source_metadata.query_start_loc,
                                    source_metadata.request_distribution,
                                )
                            )
                            outputs, _ = layer.sparse_mla_window_lse_op(
                                kv_cache,
                                ql_nope_flat,
                                q_pe_flat,
                                kv_c_normed_flat,
                                k_pe_flat,
                                attn_metadata.seq_lens,
                                attn_metadata.block_tables,
                                attn_metadata.query_start_loc,
                                attn_metadata.request_distribution,
                                prior=(prefix_out, prefix_lse),
                            )
            elif self.pcp_kv_gather and is_pcp_kv_gather_metadata(attn_metadata):
                local_topk_indices = topk_indices[: ql_nope_flat.shape[0]]
                outputs = self._forward_pcp_kv_gather(
                    layer,
                    kv_cache,
                    ql_nope_flat,
                    q_pe_flat,
                    kv_c_normed_flat,
                    k_pe_flat,
                    local_topk_indices,
                    attn_metadata,
                )
            elif self.dcp_size > 1:
                assert getattr(layer, "sparse_mla_dcp_op", None) is not None, (
                    "DCP sparse MLA op was never built; "
                    "`process_weights_after_loading` must run first."
                )
                # DCP re-spends `dcp_size` of TP's ways on positions instead of
                # heads, so attention runs at `tp // dcp` head sharding: every
                # rank attends with the whole DCP group's heads over its own
                # KV shard, and the head axis is scattered back after the
                # merge. Under qrep the group's heads are already local, so
                # the gather is the identity and is skipped outright.
                if use_qrep:
                    ql_nope_dcp, q_pe_dcp = ql_nope_flat, q_pe_flat
                elif (
                    envs.TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER
                    and ql_nope_flat.dtype == q_pe_flat.dtype
                    and all_gather_heads is _cp_mla_attention.all_gather_heads
                ):
                    ql_nope_dcp, q_pe_dcp = all_gather_q_nope_pe_heads(
                        ql_nope_flat,
                        q_pe_flat,
                        layer.kv_lora_rank,
                        spans_pcp=self.pcp_kv_gather,
                    )
                else:
                    ql_nope_dcp = all_gather_heads(
                        ql_nope_flat, spans_pcp=self.pcp_kv_gather
                    )
                    q_pe_dcp = all_gather_heads(q_pe_flat, spans_pcp=self.pcp_kv_gather)
                # `topk_indices` here is not global positions: the DCP indexer
                # already resolved each token's global top-k into this rank's
                # own local cache indices, `-1` where it owns nothing.
                capture_gkv = (
                    bool(layer.__dict__.get("_capture_loop_gathered_kv", False))
                    and len(kv_cache) == 1
                    and ql_nope_flat.shape[0] % 8 == 0
                    and topk_indices.shape[1] % 32 == 0
                )
                if capture_gkv:
                    assert (
                        getattr(layer, "sparse_mla_dcp_export_gathered_op", None)
                        is not None
                    ), (
                        "DCP sparse MLA export op was never built; "
                        "`process_weights_after_loading` must run first."
                    )
                    partial, lse, gathered_kv = layer.sparse_mla_dcp_export_gathered_op(
                        kv_cache[0],
                        ql_nope_dcp,
                        q_pe_dcp,
                        kv_c_normed_flat,
                        k_pe_flat,
                        topk_indices,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                    )
                    layer.__dict__["_captured_loop_gathered_kv"] = gathered_kv
                else:
                    partial, lse = layer.sparse_mla_dcp_op(
                        kv_cache,
                        ql_nope_dcp,
                        q_pe_dcp,
                        kv_c_normed_flat,
                        k_pe_flat,
                        topk_indices,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                    )
                # The scatter undoes the head all-gather above.
                #
                # Only the backbone may use the all-to-all merge. The merge
                # picks it by comparing the token count to
                # TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS at trace time, and only
                # the backbone is traced multiple times, once per bucket
                # group (`_precompile_backbone`). The MTP drafter (model_tag
                # "eagle_head") is traced once for every bucket: the
                # comparison would pin its graph to the first size, and the
                # large buckets fail with ShapeSpecializationError. So the
                # drafter keeps the reduce-scatter, as with the flag off.
                outputs = merge_lse_partials_scatter_heads(
                    partial,
                    lse,
                    is_backbone=vllm_compilation_backends.model_tag == "backbone",
                    spans_pcp=self.pcp_kv_gather,
                )
            else:
                slot_gkv_ctx = (
                    layer.__dict__.get("_loop_gkv_slot_ctx")
                    if len(kv_cache) == 1
                    else None
                )
                capture_gkv = (
                    slot_gkv_ctx is None
                    and bool(layer.__dict__.get("_capture_loop_gathered_kv", False))
                    and len(kv_cache) == 1
                    and ql_nope_flat.shape[0] % 8 == 0
                    and topk_indices.shape[1] % 32 == 0
                )
                if slot_gkv_ctx is not None:
                    (
                        slot_nope,
                        slot_rope,
                        slot_lens,
                        slot_layer_idx,
                        slot_chunk_cap,
                    ) = slot_gkv_ctx
                    use_chunks = len(slot_nope)
                    export_slot_op = (
                        getattr(layer, "sparse_mla_export_slot_op_1", None)
                        if use_chunks == 1
                        else getattr(layer, "sparse_mla_export_slot_op_8", None)
                    )
                    if export_slot_op is None:
                        export_slot_op = (
                            self._build_sparse_mla_export_gathered_into_slot_op(
                                layer,
                                num_slot_chunks=use_chunks,
                                layer_idx=slot_layer_idx,
                                chunk_cap=slot_chunk_cap,
                            )
                        )
                        if use_chunks == 1:
                            layer.sparse_mla_export_slot_op_1 = export_slot_op
                        else:
                            layer.sparse_mla_export_slot_op_8 = export_slot_op
                    outputs = export_slot_op(
                        kv_cache[0],
                        ql_nope_flat,
                        q_pe_flat,
                        kv_c_normed_flat,
                        k_pe_flat,
                        topk_indices,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                        slot_nope,
                        slot_rope,
                        slot_lens,
                    )
                elif capture_gkv:
                    if getattr(layer, "sparse_mla_export_gathered_op", None) is None:
                        layer.sparse_mla_export_gathered_op = (
                            self._build_sparse_mla_export_gathered_op(layer)
                        )
                    outputs, gathered_kv = layer.sparse_mla_export_gathered_op(
                        kv_cache[0],
                        ql_nope_flat,
                        q_pe_flat,
                        kv_c_normed_flat,
                        k_pe_flat,
                        topk_indices,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                    )
                    layer.__dict__["_captured_loop_gathered_kv"] = gathered_kv
                else:
                    if (
                        not hasattr(layer, "sparse_mla_op")
                        or layer.sparse_mla_op is None
                    ):
                        layer.sparse_mla_op = self._build_sparse_mla_op(layer)

                    outputs = layer.sparse_mla_op(
                        kv_cache,
                        ql_nope_flat,
                        q_pe_flat,
                        kv_c_normed_flat,
                        k_pe_flat,
                        topk_indices,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                    )
        else:
            if not hasattr(layer, "mla_op") or layer.mla_op is None:
                q_scale, k_scale, v_scale = self._get_kv_scales(layer)
                layer.mla_op = self._build_mla_op(
                    layer, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
                )

            # Only the sparse path receives a tuple of caches.
            assert isinstance(kv_cache, torch.Tensor)
            outputs = layer.mla_op(
                kv_cache,
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
            )

        outputs_3d = outputs.reshape(-1, layer.num_heads, layer.kv_lora_rank)
        w_uv = (
            layer.W_UV.to(outputs_3d.dtype)
            if layer.W_UV.dtype != outputs_3d.dtype
            else layer.W_UV
        )
        out_proj = torch.einsum("thk,hkd->thd", outputs_3d, w_uv)
        if hasattr(layer, "W_UV_scale"):
            out_proj = out_proj * layer.W_UV_scale.transpose(0, 1)
        outputs = out_proj.to(input_dtype).reshape(
            -1, layer.num_heads * layer.v_head_dim
        )

        if output is not None and outputs is not output:
            output.copy_(outputs)

        return outputs

    def forward_mha(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
        k_scale: torch.Tensor,
        output: torch.Tensor,
        # Unused; matches vLLM's forward_mha signature.
        output_scale: torch.Tensor | None = None,
    ) -> None:
        """Structural no-op. TPU Pallas MLA unifies projection and evaluation
        inside `self.forward`."""
        pass

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: AttentionMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Structural no-op. TPU Pallas MLA unifies projection and evaluation
        inside `self.forward`."""
        pass

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        skip_scale: bool = False,
    ) -> None:
        """Structural no-op. KV cache updates occur in-place during
        ragged paged attention kernel run."""
        pass
