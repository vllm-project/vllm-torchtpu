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
"""Out-of-tree (OOT) custom operator layers and wrappers for
Multi-Head Latent Attention (MLA)."""

from functools import partial
from typing import Any, ClassVar, cast

import jax
import jax.numpy as jnp
import torch
from torch.nn import Parameter
from torch.tpu import pallas
from vllm.config import CacheConfig, get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import mla_attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    DCPGroupColumnParallelLinear,
)
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.common import rotate_gptj, rotate_neox
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache, Indexer
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.backends.mla.prefill import selector

from vllm_torchtpu import envs, rope_in_graph
from vllm_torchtpu.distributed.dcp import get_dcp_group, get_or_create_dcp_mesh
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    DCP_AXIS_NAME,
    KVLayout,
    coalesced_kv_append,
    coalesced_kv_append_dcp,
    cp_rank_as_data,
    get_kv_cache_shape,
    indexer_kv_layout,
    kv_cache_append,
    streamindex_topk,
    streamindex_topk_dcp,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    config as streamidx_config,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
    select_with_glm52_prefill_window,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense import (
    FUSED_PREFILL_MIN_TOKENS,
    glm52_dense_indexer,
    glm52_dense_indexer_dcp,
    is_glm52_dense_indexer_target,
    supports_glm52_dense_indexer,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.vllm_adapter import (
    pcp_streaming_jax_op,
)
from vllm_torchtpu.kernels.mla.kv_cache_utils import OOB_PAGE, _row_positions
from vllm_torchtpu.layers.adapter import pcp_kv_gather as kvg
from vllm_torchtpu.layers.adapter.attention import (
    TPU_STR_DTYPE_TO_TORCH_DTYPE,
    PallasMLAttentionBackendImpl,
    VllmTPUDeepseekV32IndexerBackend,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization.configs import should_quantize_on_load
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.dcp_indexer_cache import scatter_indexer_k_rows
from vllm_torchtpu.layers.core.pcp_workspace import (
    pcp_prefill_topk,
    pcp_prefill_topk_partition_specs,
)
from vllm_torchtpu.layers.core.quantization import quantize_tensor
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)

# Skip indexer scoring when every sequence in the batch is shorter than
# `index_topk`, where the top-k is the identity and the scores decide nothing.
# The guard is batch-wide, so this fires during warmup and on short-context
# traffic and not at all once any request in the batch is past `index_topk`
# tokens.
STREAMIDX_ENABLE_EARLY_EXIT = True
# StreamIdx block sizes as (decode, prefill, MIXED), tuned by microbenchmark.
STREAMIDX_KV_PAGES_PER_BLOCK = (2, 2, 2)
STREAMIDX_QUERIES_PER_BLOCK = (1, 128, 128)
# MIXED-pass KV pages per block for small buckets when only the bq knob is set.
STREAMIDX_SMALL_BUCKET_DEFAULT_BKVP = 8


def _streamidx_block_sizes(
    num_tokens: int,
    small_bucket_bq: int | None,
    small_bucket_bkvp: int | None,
    small_bucket_tokens: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(num_kv_pages_per_block, num_queries_per_block) for a padded token bucket.

    MIXED-pass query blocks hold one sequence each, so an MTP request
    (q_len = gamma + 1) in a 128-row block scores ~124 padding rows. Buckets up
    to `small_bucket_tokens` take the small-bucket sizes instead.
    """
    if small_bucket_bq is None or num_tokens > small_bucket_tokens:
        return STREAMIDX_KV_PAGES_PER_BLOCK, STREAMIDX_QUERIES_PER_BLOCK
    bkvp = small_bucket_bkvp or STREAMIDX_SMALL_BUCKET_DEFAULT_BKVP
    return (
        STREAMIDX_KV_PAGES_PER_BLOCK[:2] + (bkvp,),
        STREAMIDX_QUERIES_PER_BLOCK[:2] + (small_bucket_bq,),
    )


_INDEXER_KV_CACHE_FALLBACK_LOGGED: set[tuple[str, str]] = set()
_INDEXER_KV_CACHE_INFO_LOGGED: set[tuple[str, str, str, tuple[int, ...]]] = set()


def _warn_indexer_kv_cache_fallback_once(mode: str, reason: str) -> None:
    key = (mode, reason)
    if key in _INDEXER_KV_CACHE_FALLBACK_LOGGED:
        return
    _INDEXER_KV_CACHE_FALLBACK_LOGGED.add(key)
    logger.warning(
        "VLLM_TPU_INDEXER_KV_CACHE_MODE=%r falling back to 'xla': %s",
        mode,
        reason,
    )


def _log_indexer_kv_cache_once(
    mode: str,
    writer: str,
    kv_layout: KVLayout,
    cache_shape: tuple[int, ...],
) -> None:
    layout_tag = "SAL" if kv_layout == KVLayout.SEQ_ALONG_LANE else "HAS"
    shape_tuple = tuple(int(d) for d in cache_shape)
    key = (mode, writer, layout_tag, shape_tuple)
    if key in _INDEXER_KV_CACHE_INFO_LOGGED:
        return
    _INDEXER_KV_CACHE_INFO_LOGGED.add(key)
    logger.info(
        "indexer kv cache: mode=%s writer=%s layout=%s cache_shape=%s",
        mode,
        writer,
        layout_tag,
        shape_tuple,
    )


def _unsupported_indexer_kv_cache_reason(
    cache_kv: jax.Array,
    k_packed: jax.Array,
    kv_layout: KVLayout,
) -> str | None:
    """Returns a human-readable reason if `cache_kv`/`k_packed` cannot use Pallas."""
    backend = jax.default_backend()
    if backend != "tpu":
        return f"backend={backend!r} is not 'tpu'"
    try:
        kv_cache_append.check_scatter_rows_supported(cache_kv, k_packed, kv_layout)
    except ValueError as exc:
        return str(exc)
    return None


def _resolve_indexer_kv_cache_mode(
    cache_kv: jax.Array,
    k_packed: jax.Array,
    *,
    mode: str | None = None,
    pcp_enabled: bool = False,
) -> tuple[str, KVLayout]:
    """Resolves the indexer K-cache `(writer, kv_layout)` for `cache_kv` and `k_packed`.

    Layout is decided once by
    `indexer_kv_layout(block_size, mode=..., pcp_enabled=...)` and
    validated against `get_kv_cache_shape`. `writer` is `'pallas'` for `'has'`
    and `'sal'`, or `'xla'` for `'xla'`. XLA fallback is only permitted when
    `kv_layout == KVLayout.HEAD_ALONG_SUBLANE`; `SEQ_ALONG_LANE` on a non-TPU
    backend or unsupported geometry raises `ValueError`.
    """
    raw_mode = envs.VLLM_TPU_INDEXER_KV_CACHE_MODE if mode is None else mode
    resolved = raw_mode.strip().lower()
    if resolved not in ("xla", "has", "sal"):
        raise ValueError(
            f"Invalid VLLM_TPU_INDEXER_KV_CACHE_MODE={raw_mode!r}; "
            "expected one of ('xla', 'has', 'sal')."
        )
    if cache_kv.ndim != 4:
        raise ValueError(
            f"Expected 4-D cache_kv, got {cache_kv.ndim}-D shape {cache_kv.shape}."
        )
    if k_packed.ndim != 2:
        raise ValueError(
            f"Expected 2-D k_packed, got {k_packed.ndim}-D shape {k_packed.shape}."
        )

    raw_width = int(k_packed.shape[-1])
    actual_head_dim = (
        raw_width - max(1, raw_width // 128) if raw_width % 64 != 0 else raw_width
    )
    sal_sublane_groups = ((actual_head_dim + 127) // 128) * 128 // 4 + 1
    block_size = (
        int(cache_kv.shape[3])
        if int(cache_kv.shape[1]) == sal_sublane_groups
        else int(cache_kv.shape[1]) * 4
    )
    kv_layout = indexer_kv_layout(block_size, mode=mode, pcp_enabled=pcp_enabled)
    effective_mode = (
        "has"
        if resolved == "sal" and kv_layout == KVLayout.HEAD_ALONG_SUBLANE
        else resolved
    )
    expected_shape = get_kv_cache_shape(
        int(cache_kv.shape[0]),
        block_size,
        actual_head_dim,
        kv_layout,
    )
    if tuple(int(d) for d in cache_kv.shape) != expected_shape:
        raise ValueError(
            f"cache_kv shape {tuple(cache_kv.shape)} does not match expected "
            f"{kv_layout.name} shape {expected_shape} for "
            f"VLLM_TPU_INDEXER_KV_CACHE_MODE={resolved!r}."
        )

    if effective_mode == "xla":
        _log_indexer_kv_cache_once(effective_mode, "xla", kv_layout, cache_kv.shape)
        return "xla", kv_layout

    reason = _unsupported_indexer_kv_cache_reason(cache_kv, k_packed, kv_layout)
    if reason is not None:
        if kv_layout == KVLayout.SEQ_ALONG_LANE:
            raise ValueError(
                f"VLLM_TPU_INDEXER_KV_CACHE_MODE={resolved!r} with layout "
                f"{kv_layout.name} cannot fall back to 'xla': {reason}"
            )
        _warn_indexer_kv_cache_fallback_once(effective_mode, reason)
        _log_indexer_kv_cache_once(effective_mode, "xla", kv_layout, cache_kv.shape)
        return "xla", kv_layout

    _log_indexer_kv_cache_once(effective_mode, "pallas", kv_layout, cache_kv.shape)
    return "pallas", kv_layout


def _explicit_indexer_kv_cache_mode() -> str | None:
    """`VLLM_TPU_INDEXER_KV_CACHE_MODE` when it is set, else None.

    None lets `_resolve_indexer_kv_cache_mode` pick the layout's default.
    """
    return (
        envs.VLLM_TPU_INDEXER_KV_CACHE_MODE
        if envs.is_indexer_kv_cache_mode_explicit()
        else None
    )


def _dcp_indexer_a2a_for_bucket(
    num_tokens: int, enabled: bool, min_tokens: int
) -> bool:
    """Whether the DCP indexer merge for this token bucket uses the all-to-all.

    `num_tokens` is the static padded bucket, so this picks one merge per
    compiled variant: decode-sized buckets keep the all-gather merge and
    prefill-sized ones (>= `min_tokens`) take the all-to-all.
    """
    return enabled and num_tokens >= min_tokens


def _topk_rows_update_jax(buf: jax.Array, rows: jax.Array) -> jax.Array:
    """`buf[:rows.shape[0]] = rows` as one row update of a donated buffer."""
    return jax.lax.dynamic_update_slice(buf, rows.astype(buf.dtype), (0, 0))


# The shared top-k table's row update, donating the table.
#
# `buf[:n] = rows` on the module buffer reaches XLA as a graph input that is
# mutated but not donated -- aot_autograd returns the new value and writes it
# back after the graph -- plus a view write lowered as two row updates of the
# same base. Both force a full `[max_num_batched_tokens, width]` copy of the
# table in every indexed layer. Routing the write through a donating op with a
# `copy_` writeback (the KV-cache pattern) marks the table a buffer donor, so
# XLA updates it in place. Built at import, not lazily: dynamo cannot trace the
# op's construction from inside a compiled forward.
_TOPK_ROWS_UPDATE_OP = pallas.jax_op(
    "pallas::indexer_topk_rows_update", _topk_rows_update_jax, donate_argnums=(0,)
)


# torch.compile traces the forward with fake tensors (shape and dtype, no data),
# so it can't run the JAX function to learn what this op returns. This fake
# tells it: a tensor shaped like `buf`, i.e. the whole updated table, which the
# caller copies back into `buf`. The real `_topk_rows_update_jax` runs only
# when the compiled graph executes.
def _fake_topk_rows_update(buf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    del rows
    return torch.empty_like(buf)


_TOPK_ROWS_UPDATE_OP.register_fake(_fake_topk_rows_update)


def _topk_rows(
    buf: torch.Tensor, topk_tokens: int, num_tokens: int, topk_indices: torch.Tensor
) -> torch.Tensor:
    """The `[num_tokens, buf.shape[1]]` rows the -1 fill plus partial write
    would leave at the top of `buf`: the top-k, then -1, clamped to `buf`.

    The top-k kernels return one row per query token, so only the columns
    ever need -1 padding.
    """
    num_tokens = min(num_tokens, buf.shape[0])
    rows = topk_indices[:num_tokens, :topk_tokens].to(buf.dtype)
    assert rows.shape[0] == num_tokens, (rows.shape, num_tokens)
    pad_cols = buf.shape[1] - rows.shape[1]
    if pad_cols:
        rows = torch.nn.functional.pad(rows, (0, pad_cols), value=-1)
    return rows


def indexer_k_append(
    cache_kv: jax.Array,
    k_packed: jax.Array,
    seq_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    *,
    writer: str,
    kv_layout: KVLayout,
) -> jax.Array:
    """Append this step's packed K rows to an unsharded indexer cache.

    `writer` and `kv_layout` come from `_resolve_indexer_kv_cache_mode`.
    Padded rows go to an out-of-bounds page, which the XLA scatter drops.
    """
    if writer not in ("xla", "pallas"):
        raise ValueError(f"Expected writer in ('xla', 'pallas'), got {writer!r}.")
    if writer == "xla" and kv_layout != KVLayout.HEAD_ALONG_SUBLANE:
        raise ValueError(
            f"writer='xla' only supports HEAD_ALONG_SUBLANE, got {kv_layout}."
        )
    if writer == "pallas":
        return coalesced_kv_append(
            cache_kv, k_packed, seq_lens, page_indices, cu_q_lens, kv_layout=kv_layout
        )
    _, block_size_per_kv_packing, kv_packing, lkv_dim = cache_kv.shape
    block_size = block_size_per_kv_packing * kv_packing
    # Cache rows are padded to the 128-lane HBM width; pad the packed fp8+scale
    # rows to match before scattering.
    k_packed = jnp.pad(k_packed, ((0, 0), (0, lkv_dim - k_packed.shape[-1])))

    # Insert this step's K rows into the KV cache, placing each row by the
    # rule every KV writer shares.
    _, seq_id, pos, valid = _row_positions(k_packed.shape[0], seq_lens, cu_q_lens)
    page_table = page_indices.reshape(seq_lens.shape[0], -1)
    # A padded row's `pos` is meaningless; clip so the gather stays in bounds,
    # and `valid` sends the row to the page the scatter drops.
    virtual_page = jnp.clip(pos // block_size, 0, page_table.shape[1] - 1)
    page = jnp.where(valid, page_table[seq_id, virtual_page], jnp.int32(OOB_PAGE))
    slot = pos % block_size
    return cache_kv.at[page, slot // kv_packing, slot % kv_packing].set(k_packed)


def _cp_scatter_indexer_k(
    cache_kv: jax.Array,
    k_packed: jax.Array,
    seq_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    *,
    mesh,
    cp_size: int,
    interleave_size: int,
    axis_name: str = DCP_AXIS_NAME,
    writer: str = "xla",
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE,
) -> jax.Array:
    """Scatter this step's indexer K rows into the DCP-sharded K cache.

    Each rank writes only the rows it owns, and ownership
    follows the same interleave the reader assumes -- a virtual page spans
    `page_size * cp_size` positions and rank `r` holds the `interleave_size`
    -sized chunks at offset `r * interleave_size` within each
    `cp_size * interleave_size` cycle. Rows owned by another rank are dropped
    by aiming them at an out-of-bounds page, the same trick the unsharded
    scatter uses for padding.

    `k_packed` must already be in request-major order, since the positions
    come from `cu_q_lens`/`seq_lens`.

    `axis_name`/`cp_size` name the axis the cache is split over.
    """
    if writer not in ("xla", "pallas"):
        raise ValueError(f"Expected writer in ('xla', 'pallas'), got {writer!r}.")
    if writer == "xla" and kv_layout != KVLayout.HEAD_ALONG_SUBLANE:
        raise ValueError(
            f"writer='xla' only supports HEAD_ALONG_SUBLANE, got {kv_layout}."
        )

    def _local(cache_kv, k_packed, seq_lens, page_indices, cu_q_lens):
        rank = cp_rank_as_data(axis_name, cp_size)
        if writer == "pallas":
            return coalesced_kv_append_dcp(
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                rank,
                dcp_size=cp_size,
                interleave_size=interleave_size,
                kv_layout=kv_layout,
            )
        return scatter_indexer_k_rows(
            cache_kv,
            k_packed,
            seq_lens,
            page_indices,
            cu_q_lens,
            rank,
            cp_size=cp_size,
            interleave_size=interleave_size,
        )

    replicated = jax.sharding.PartitionSpec()
    sharded = jax.sharding.PartitionSpec(axis_name)
    return jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=(sharded, replicated, replicated, replicated, replicated),
        out_specs=sharded,
        check_vma=False,
    )(cache_kv, k_packed, seq_lens, page_indices, cu_q_lens)


def _resolve_glm_dense_prefill_flags(is_glm: bool) -> tuple[bool, bool, str]:
    """Resolve `(glm_dense_v2, glm_dense_fused, glm_dense_selector)` from envs.

    Explicit non-auto, non-fused `TPU_GLM_DENSE_INDEXER_SELECTOR` overrides
    (such as `gvr_sparsecore_topk` or `streaming_topk`) take precedence over
    the default `TPU_GLM_DENSE_INDEXER_FUSED=1`.
    """
    glm_dense_v2 = is_glm and envs.TPU_GLM_DENSE_INDEXER_V2
    glm_dense_selector = envs.TPU_GLM_DENSE_INDEXER_SELECTOR
    glm_dense_fused = glm_dense_v2 and (
        glm_dense_selector == "fused"
        or (glm_dense_selector == "auto" and envs.TPU_GLM_DENSE_INDEXER_FUSED)
    )
    return glm_dense_v2, glm_dense_fused, glm_dense_selector


@SparseAttnIndexer.register_oot
class VllmTPUSparseAttnIndexer(SparseAttnIndexer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Resolved once, before the builders below read it, so every op that
        # writes this indexer's K cache picks the same writer and layout.
        self.kv_cache_mode = _explicit_indexer_kv_cache_mode()
        vllm_config = get_current_vllm_config_or_none()
        model_config = getattr(vllm_config, "model_config", None)
        hf_text_config = getattr(model_config, "hf_text_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        text_model_type = getattr(hf_text_config, "model_type", None)
        model_type = (
            text_model_type
            if isinstance(text_model_type, str)
            else getattr(hf_config, "model_type", None)
        )
        is_glm = isinstance(model_type, str) and model_type in (
            "glm_moe_dsa",
            "glm_loop",
            "glm_loop_text",
            "glm_loop_mtp",
        )
        glm_dense_v2, glm_dense_fused, glm_dense_selector = (
            _resolve_glm_dense_prefill_flags(is_glm)
        )
        parallel_config = getattr(vllm_config, "parallel_config", None)
        max_model_len = getattr(
            getattr(vllm_config, "model_config", None), "max_model_len", None
        )
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
        pcp_size = pcp_size if isinstance(pcp_size, int) else 1
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1)
        dcp_size = dcp_size if isinstance(dcp_size, int) else 1
        self.pcp_size = pcp_size
        self.dcp_size = dcp_size
        self.pcp_kv_gather = pcp_size > 1 and dcp_size > 1
        # Build eagerly: pallas.jax_op runs inspect.signature(), which Dynamo
        # cannot trace if the op is first built inside a compiled forward.
        self.topk_op = (
            self._build_streamidx_op(
                glm52_prefill=is_glm,
                glm_dense_v2=glm_dense_v2,
                glm_dense_fused=glm_dense_fused,
                glm_dense_selector=glm_dense_selector,
            )
            if is_glm
            else self._build_streamidx_op()
        )
        self.topk_op_dcp = None
        self.interleave_size = 1
        if dcp_size > 1:
            assert parallel_config is not None
            self.interleave_size = parallel_config.cp_kv_cache_interleave_size
            self.topk_op_dcp = (
                self._build_streamidx_dcp_op(
                    dcp_size,
                    self.interleave_size,
                    glm_dense_v2=glm_dense_v2,
                )
                if is_glm
                else self._build_streamidx_dcp_op(dcp_size, self.interleave_size)
            )
        if self.pcp_kv_gather:
            self.topk_op_pcp_prefill = self._build_pcp_prefill_topk_op(
                dcp_size, pcp_size, self.interleave_size, max_model_len
            )

    def _build_streamidx_op(
        self,
        *,
        glm52_prefill: bool = False,
        glm_dense_v2: bool = False,
        glm_dense_fused: bool = False,
        glm_dense_selector: str = "auto",
    ):
        pcp_enabled = self.pcp_size > 1
        topk = self.topk_tokens
        fused_explicit = envs.is_glm_dense_indexer_fused_explicit()
        # None means unchunked. The kernel falls back to a single unpipelined
        # pass when `max_num_tokens` is not a multiple of the chunk.
        chunk_tokens = envs.TPU_STREAMIDX_CHUNK_TOKENS
        small_bucket = (
            envs.TPU_STREAMIDX_SMALL_BUCKET_BQ,
            envs.TPU_STREAMIDX_SMALL_BUCKET_BKVP,
            envs.TPU_STREAMIDX_SMALL_BUCKET_TOKENS,
        )
        kv_cache_mode = self.kv_cache_mode
        op_name = f"pallas::streamidx_topk_{self.k_cache.prefix.replace('.', '_')}"
        # Each layer calls the same jitted kernel with the same shapes, so
        # without its own slot every layer after the first would reuse the
        # first one's cached trace -- and its chunked-pipeline scheduling group
        # ids. The DCP twin of a layer shares its slot: only one of the two
        # runs in a forward.
        scheduling_group_slot = streamidx_config.layer_scheduling_group_slot(
            self.k_cache.prefix
        )

        def _streamidx_topk_jax(
            q_bytes: jax.Array,  # uint8 view of fp8 q [num_tokens, H, D]
            weights: jax.Array,  # [num_tokens, H]
            # uint8 [num_blocks, block_size_per_kv_packing, kv_packing, lkv_dim]
            # where lkv_dim = D + 1 padded to a 128 multiple
            cache_kv: jax.Array,
            k_packed: jax.Array,  # uint8 [num_tokens, D + 1] fp8 k + e8m0 scale
            seq_lens: jax.Array,  # i32 [num_seqs]
            page_indices: jax.Array,  # i32 [num_seqs * pages_per_seq]
            cu_q_lens: jax.Array,  # i32 [num_seqs + 1]
            distribution: jax.Array,  # i32 [3]
        ) -> tuple[jax.Array, jax.Array]:
            writer, kv_layout = _resolve_indexer_kv_cache_mode(
                cache_kv,
                k_packed,
                mode=kv_cache_mode,
                pcp_enabled=pcp_enabled,
            )
            cache_kv = indexer_k_append(
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                writer=writer,
                kv_layout=kv_layout,
            )

            q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
            if (
                glm_dense_fused
                and not pcp_enabled
                and q.shape[0] > FUSED_PREFILL_MIN_TOKENS
                and (is_glm52_dense_indexer_target() or fused_explicit)
            ):
                if chunk_tokens is not None:
                    logger.warning_once(
                        "GLM fused dense prefill skipped because "
                        "TPU_STREAMIDX_CHUNK_TOKENS=%s is set "
                        "(tokens=%d, k=%d).",
                        chunk_tokens,
                        q.shape[0],
                        topk,
                    )
                elif supports_glm52_dense_indexer(
                    q,
                    cache_kv,
                    page_indices,
                    seq_lens,
                    k=topk,
                    kv_layout=kv_layout,
                    dcp_size=1,
                    chunk_rows=None,
                    use_fused=True,
                ):
                    topk_indices = glm52_dense_indexer(
                        q,
                        weights,
                        cache_kv,
                        seq_lens,
                        page_indices,
                        cu_q_lens,
                        distribution,
                        k=topk,
                        chunk_rows=None,
                        selector="fused",
                        scheduling_group_slot=scheduling_group_slot,
                    )
                    return cache_kv, topk_indices
                else:
                    logger.warning_once(
                        "GLM fused dense prefill skipped: unsupported "
                        "prefill shape (tokens=%d, k=%d, kv_layout=%s).",
                        q.shape[0],
                        topk,
                        kv_layout,
                    )
            if glm_dense_v2 and supports_glm52_dense_indexer(
                q,
                cache_kv,
                page_indices,
                seq_lens,
                k=topk,
                kv_layout=kv_layout,
                dcp_size=1,
                chunk_rows=chunk_tokens,
            ):
                prefill_selector = (
                    glm_dense_selector
                    if (
                        q.shape[0] > FUSED_PREFILL_MIN_TOKENS
                        and glm_dense_selector != "fused"
                    )
                    else "auto"
                )
                topk_indices = glm52_dense_indexer(
                    q,
                    weights,
                    cache_kv,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    distribution,
                    k=topk,
                    chunk_rows=chunk_tokens,
                    selector=prefill_selector,
                    scheduling_group_slot=scheduling_group_slot,
                )
                return cache_kv, topk_indices

            kv_pages_per_block, queries_per_block = _streamidx_block_sizes(
                q.shape[0], *small_bucket
            )
            select = partial(
                streamindex_topk,
                q,
                weights,
                cache_kv,
                seq_lens,
                cu_q_lens=cu_q_lens,
                distribution=distribution,
                k=topk,
                compression_ratio=1,
                num_kv_pages_per_block=kv_pages_per_block,
                num_queries_per_block=queries_per_block,
                enable_early_exit=STREAMIDX_ENABLE_EARLY_EXIT,
                kv_layout=kv_layout,
                chunk_tokens=chunk_tokens,
                scheduling_group_slot=streamidx_config.chunked_scheduling_group_slot(
                    scheduling_group_slot, q.shape[0], chunk_tokens
                ),
            )
            if (
                glm52_prefill
                and topk == 2048
                and q.shape[0] in (256, 512, 1024)
                and kv_layout == KVLayout.SEQ_ALONG_LANE
                and cache_kv.shape[-1] == 1024
                and kv_pages_per_block == STREAMIDX_KV_PAGES_PER_BLOCK
            ):
                topk_indices = select_with_glm52_prefill_window(
                    partial(select, stream_long_glm_prefill=True),
                    page_indices,
                    seq_lens,
                    distribution,
                )
            else:
                topk_indices = select(page_indices)
            return cache_kv, topk_indices

        jax_op = pallas.jax_op(op_name, _streamidx_topk_jax, donate_argnums=(2,))

        def _fake(q_bytes, weights, cache_kv, *args, **kwargs):
            return torch.empty_like(cache_kv), torch.empty(
                (q_bytes.shape[0], topk), dtype=torch.int32, device=q_bytes.device
            )

        jax_op.register_fake(_fake)

        def op(*args):
            new_cache, topk_indices = jax_op(*args)
            args[2].copy_(new_cache)
            return topk_indices

        self._streamidx_op = op
        return op

    def _build_streamidx_dcp_op(
        self,
        dcp_size: int,
        interleave_size: int,
        *,
        glm_dense_v2: bool = False,
    ):
        """The DCP twin of `_build_streamidx_op`.

        DCP shards the KV cache and leaves the *queries*
        replicated, so there is no rank-major token packing to undo. Every
        token-major input arrives already in request-major order and stays
        replicated across the op boundary. Only the cache is split.
        """
        pcp_enabled = self.pcp_size > 1
        topk = self.topk_tokens
        mesh = get_or_create_dcp_mesh(axis_name=DCP_AXIS_NAME)
        # Chunking cuts the replicated query-token axis, which is orthogonal to
        # the KV axis DCP shards, so the same knob applies here unchanged.
        chunk_tokens = envs.TPU_STREAMIDX_CHUNK_TOKENS
        a2a_merge = envs.TPU_DCP_INDEXER_A2A_MERGE
        a2a_merge_gvr = envs.TPU_DCP_INDEXER_A2A_MERGE_GVR
        a2a_min_tokens = envs.TPU_DCP_INDEXER_A2A_MIN_TOKENS
        decode_selector_cfg = envs.TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR
        small_bucket = (
            envs.TPU_STREAMIDX_SMALL_BUCKET_BQ,
            envs.TPU_STREAMIDX_SMALL_BUCKET_BKVP,
            envs.TPU_STREAMIDX_SMALL_BUCKET_TOKENS,
        )
        kv_cache_mode = self.kv_cache_mode
        op_name = f"pallas::streamidx_topk_dcp_{self.k_cache.prefix.replace('.', '_')}"
        scheduling_group_slot = streamidx_config.layer_scheduling_group_slot(
            self.k_cache.prefix
        )

        def _streamidx_topk_dcp_jax(
            q_bytes: jax.Array,  # replicated, uint8 view of fp8 q
            weights: jax.Array,  # replicated
            cache_kv: jax.Array,  # this rank's position shard
            k_packed: jax.Array,  # replicated
            seq_lens: jax.Array,
            page_indices: jax.Array,  # virtual page ordinals
            cu_q_lens: jax.Array,
            distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            writer, kv_layout = _resolve_indexer_kv_cache_mode(
                cache_kv,
                k_packed,
                mode=kv_cache_mode,
                pcp_enabled=pcp_enabled,
            )
            # `_cp_scatter_indexer_k` pads the packed fp8+scale rows out to
            # the cache's record width itself.
            cache_kv = _cp_scatter_indexer_k(
                cache_kv,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                mesh=mesh,
                cp_size=dcp_size,
                interleave_size=interleave_size,
                axis_name=DCP_AXIS_NAME,
                writer=writer,
                kv_layout=kv_layout,
            )

            q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
            if glm_dense_v2 and supports_glm52_dense_indexer(
                q,
                cache_kv,
                page_indices,
                seq_lens,
                k=topk,
                kv_layout=kv_layout,
                dcp_size=dcp_size,
                chunk_rows=chunk_tokens,
            ):
                resolved_dcp_selector = "auto"
                if decode_selector_cfg != "auto":
                    if supports_glm52_dense_indexer(
                        q,
                        cache_kv,
                        page_indices,
                        seq_lens,
                        k=topk,
                        kv_layout=kv_layout,
                        dcp_size=dcp_size,
                        chunk_rows=chunk_tokens,
                        selector=decode_selector_cfg,
                    ):
                        resolved_dcp_selector = decode_selector_cfg
                    else:
                        logger.warning_once(
                            "TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR=%s unsupported "
                            "for DCP bucket tokens=%d; falling back to auto.",
                            decode_selector_cfg,
                            q.shape[0],
                        )
                local_topk = glm52_dense_indexer_dcp(
                    q,
                    weights,
                    cache_kv,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    distribution,
                    mesh=mesh,
                    k=topk,
                    dcp_size=dcp_size,
                    interleave_size=interleave_size,
                    chunk_rows=chunk_tokens,
                    selector=resolved_dcp_selector,
                    a2a_merge=_dcp_indexer_a2a_for_bucket(
                        q.shape[0], a2a_merge, a2a_min_tokens
                    ),
                    a2a_merge_gvr=a2a_merge_gvr,
                    scheduling_group_slot=scheduling_group_slot,
                )
                return cache_kv, local_topk

            kv_pages_per_block, queries_per_block = _streamidx_block_sizes(
                q.shape[0], *small_bucket
            )
            local_topk = streamindex_topk_dcp(
                q,
                weights,
                cache_kv,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                mesh=mesh,
                k=topk,
                compression_ratio=1,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                num_kv_pages_per_block=kv_pages_per_block,
                num_queries_per_block=queries_per_block,
                kv_layout=kv_layout,
                chunk_tokens=chunk_tokens,
                a2a_merge=_dcp_indexer_a2a_for_bucket(
                    q.shape[0], a2a_merge, a2a_min_tokens
                ),
                scheduling_group_slot=streamidx_config.chunked_scheduling_group_slot(
                    scheduling_group_slot, q.shape[0], chunk_tokens
                ),
            )
            return cache_kv, local_topk

        replicated = jax.sharding.PartitionSpec()
        sharded = jax.sharding.PartitionSpec(DCP_AXIS_NAME)
        # Reuses the PCP export wrapper verbatim: nothing in it is PCP-specific
        # once the mesh and the specs are arguments, and the reason it exists --
        # `jax_placeholders` specializing the dynamic token dim while scaling
        # sharded dims to global size -- applies identically here.
        jax_op = pcp_streaming_jax_op(
            op_name,
            _streamidx_topk_dcp_jax,
            donate_argnums=(2,),
            mesh=mesh,
            input_partition_specs=(
                replicated,  # q_bytes
                replicated,  # weights
                sharded,  # cache_kv
                replicated,  # k_packed
                replicated,  # seq_lens
                replicated,  # page_indices
                replicated,  # cu_q_lens
                replicated,  # distribution
            ),
            output_partition_specs=(
                sharded,  # new cache_kv
                sharded,  # local_topk: [num_tokens, topk] per rank
            ),
        )

        # We must overwrite the default fake implementation as vLLM uses
        # dynamic dimensions for the query.
        def _fake_streamidx_topk_dcp(
            q_bytes,
            weights,
            cache_kv,
            k_packed,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            **kwargs,
        ):
            # pyrefly: ignore[unsupported-delete]
            del (
                weights,
                k_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                kwargs,
            )
            return (
                torch.empty_like(cache_kv),
                q_bytes.new_empty((q_bytes.shape[0], topk), dtype=torch.int32),
            )

        jax_op.register_fake(_fake_streamidx_topk_dcp)

        def op(*args):
            new_cache, local_topk = jax_op(*args)
            args[2].copy_(new_cache)
            return local_topk

        return op

    def _build_pcp_prefill_topk_op(
        self,
        dcp_size: int,
        pcp_size: int,
        interleave_size: int,
        max_model_len: int | None = None,
    ):
        """Split-prefill top-k: write the split rows' K, gather the K
        workspace, top-k the local queries over it (global positions).

        Each segment's page table row spans at most `max_model_len` tokens of
        the workspace, not all of it: the kernel's score buffer is
        `[num_tokens, row width]`, so a full-workspace row costs
        `num_tokens * workspace_tokens * 4` bytes of HBM."""
        topk = self.topk_tokens
        mesh = get_or_create_dcp_mesh(axis_name=DCP_AXIS_NAME)
        in_specs, out_specs = pcp_prefill_topk_partition_specs()
        chunk_tokens = envs.TPU_STREAMIDX_CHUNK_TOKENS

        def _pcp_prefill_topk_jax(
            cache_kv: jax.Array,
            q_bytes: jax.Array,
            weights: jax.Array,
            k_packed: jax.Array,
            restore_idx: jax.Array,
            split_seq_lens: jax.Array,
            split_page_indices: jax.Array,
            split_cu_q_lens: jax.Array,
            ws_req: jax.Array,
            ws_vpage: jax.Array,
            ws_page_offset: jax.Array,
            seq_lens: jax.Array,
            cu_q_lens: jax.Array,
            distribution: jax.Array,
            num_split_reqs: jax.Array,
            ws_used_pages: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return pcp_prefill_topk(
                cache_kv,
                q_bytes,
                weights,
                k_packed,
                restore_idx,
                split_seq_lens,
                split_page_indices,
                split_cu_q_lens,
                ws_req,
                ws_vpage,
                ws_page_offset,
                seq_lens,
                cu_q_lens,
                distribution,
                num_split_reqs,
                ws_used_pages,
                mesh=mesh,
                topk=topk,
                dcp_size=dcp_size,
                pcp_size=pcp_size,
                interleave_size=interleave_size,
                num_queries_per_block=STREAMIDX_QUERIES_PER_BLOCK,
                enable_early_exit=STREAMIDX_ENABLE_EARLY_EXIT,
                max_model_len=max_model_len,
                chunk_tokens=chunk_tokens,
            )

        op_name = f"pallas::pcp_prefill_topk_{self.k_cache.prefix.replace('.', '_')}"
        jax_op = pcp_streaming_jax_op(
            op_name,
            _pcp_prefill_topk_jax,
            donate_argnums=(0,),
            mesh=mesh,
            input_partition_specs=in_specs,
            output_partition_specs=out_specs,
        )

        def _fake(cache_kv, q_bytes, *args, **kwargs):
            del args, kwargs
            return (
                torch.empty_like(cache_kv),
                q_bytes.new_empty((q_bytes.shape[0], topk), dtype=torch.int32),
            )

        jax_op.register_fake(_fake)

        def op(*args):
            new_cache, topk_indices = jax_op(*args)
            args[0].copy_(new_cache)
            return topk_indices

        return op

    def _forward_pcp_kv_gather(
        self,
        q_bytes: torch.Tensor,
        weights: torch.Tensor,
        kv_cache: torch.Tensor,
        k_packed: torch.Tensor,
        md: AttentionMetadata,
    ) -> torch.Tensor:
        """PCP manager top-k: rank-local DCP cache indices for the decode rows,
        global positions for the split prefill rows."""
        pcp = md.pcp_metadata
        assert pcp is not None
        assert self.topk_op_dcp is not None
        # The runner uploads the PCP fields as torch tensors.
        rep_rd = cast(torch.Tensor, pcp.rep_request_distribution)
        decode_topk = self.topk_op_dcp(
            kvg.take_decode_rows(q_bytes, md),
            kvg.take_decode_rows(weights, md),
            kv_cache,
            kvg.take_decode_rows(k_packed, md),
            pcp.rep_seq_lens,
            pcp.rep_block_tables,
            pcp.rep_query_start_loc,
            torch.stack([rep_rd[0], rep_rd[0], rep_rd[2]]),
        )

        rd = cast(torch.Tensor, md.request_distribution)
        prefill_topk = self.topk_op_pcp_prefill(
            kv_cache,
            q_bytes,
            weights,
            k_packed,
            pcp.hidden_restore_idx,
            pcp.split_seq_lens,
            pcp.split_block_tables,
            pcp.split_query_start_loc,
            pcp.ws_req,
            pcp.ws_vpage,
            pcp.ws_page_offset,
            md.seq_lens,
            md.query_start_loc,
            torch.stack([rd[0], rd[0], rd[2]]),
            pcp.num_split_reqs,
            pcp.ws_used_pages,
        )
        return kvg.merge_decode_rows(prefill_topk, decode_topk, md)

    @staticmethod
    def pack_k(k: torch.Tensor) -> torch.Tensor:
        """K quantized to fp8 with a per-token e8m0 scale, packed into the
        uint8 row layout the TPU kernel unpacks (head_dim value bytes + 1
        scale byte)."""
        k_quant, k_scale = quantize_tensor(
            k,
            torch.float8_e4m3fn,
            axis=-1,
            use_ue8m0=True,
        )
        # cat requires a single dtype, so view the fp8 values as raw bytes.
        return torch.cat([k_quant.view(torch.uint8), k_scale], dim=-1)

    def forward_oot(
        self,
        hidden_states: torch.Tensor,
        q_values: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        assert q_values.dtype == torch.float8_e4m3fn, (
            f"streamindex_topk expects fp8 q, got {q_values.dtype}"
        )

        k_quant_packed = VllmTPUSparseAttnIndexer.pack_k(k)

        attn_metadata = get_forward_context().attn_metadata
        metadata = None
        if isinstance(attn_metadata, dict):
            metadata = attn_metadata.get(self.k_cache.prefix)
        if not isinstance(metadata, AttentionMetadata):
            return self.topk_indices_buffer

        # uint8 [num_blocks, block_size_per_kv_packing, kv_packing, lkv_dim],
        # lkv_dim = head_dim + 1 padded to a 128 multiple
        kv_cache = self.k_cache.kv_cache
        if kv_cache.numel() == 0:
            return self.topk_indices_buffer

        seq_lens = metadata.seq_lens
        page_indices = metadata.block_tables
        cu_q_lens = metadata.query_start_loc
        rd = metadata.request_distribution
        distribution = torch.stack([rd[0], rd[0], rd[2]])

        if self.pcp_kv_gather and kvg.is_pcp_kv_gather_metadata(metadata):
            topk_indices = self._forward_pcp_kv_gather(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                metadata,
            )
        elif self.topk_op_dcp is not None:
            # DCP replicates the queries, so the token
            # inputs are already the whole batch in request-major order. What
            # comes back is not global positions but this rank's own local
            # cache indices, left-packed and `-1` padded -- the attention side
            # consumes them directly and merges across ranks by log-sum-exp.
            topk_indices = self.topk_op_dcp(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
            )
        else:
            topk_indices = self.topk_op(
                q_values.view(torch.uint8),
                weights,
                kv_cache,
                k_quant_packed,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
            )

        return self._write_topk_rows(hidden_states.shape[0], topk_indices)

    def _write_topk_rows(
        self, num_tokens: int, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """The rows the -1 fill plus partial write would leave, in one update.

        Writes the `_topk_rows` with a single row update through a donating op
        (see `_TOPK_ROWS_UPDATE_OP`), so XLA updates the table in place: same
        contents, no full-table copy per indexed layer. Returns those rows
        rather than the buffer, so attention reads them instead of a whole
        `[max_num_batched_tokens, width]` buffer version. The buffer still gets
        the same contents for the layers that reuse it.
        """
        buf = self.topk_indices_buffer
        rows = _topk_rows(buf, self.topk_tokens, num_tokens, topk_indices)
        buf.copy_(_TOPK_ROWS_UPDATE_OP(buf, rows))
        return rows


class VllmTPUIndexerCache(DeepseekV32IndexerCache):
    """Indexer K cache retyped onto the TPU backend. See `VllmTPUIndexer`."""

    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset(
        {PcpShardingPlanName.HEADTAIL}
    )

    def get_attn_backend(self) -> type[DeepseekV32IndexerBackend]:
        return VllmTPUDeepseekV32IndexerBackend


class VllmTPUIndexer(Indexer):
    """TPU-optimized out-of-tree wrapper for Indexer.

    Never constructed directly. `Indexer` is neither a `CustomOp` nor a
    `PluggableLayer`, so it has no `register_oot` hook, and
    `DeepseekV2MLAAttention` builds it before this plugin sees it. `rebind`
    retypes the finished instance in place: state is preserved, method lookup
    moves to this class.
    """

    @classmethod
    def rebind(cls, indexer: Indexer) -> "VllmTPUIndexer":
        """Retype an in-tree `Indexer`, and its K cache, onto the TPU path."""
        if isinstance(indexer, cls):
            return indexer
        assert indexer.quant_block_size == indexer.head_dim, (
            "streamindex_topk requires quant_block_size == head_dim, got "
            f"{indexer.quant_block_size} != {indexer.head_dim}"
        )
        indexer.__class__ = cls
        indexer.k_cache.__class__ = VllmTPUIndexerCache
        # ue8m0 keeps one scale byte per quant block; upstream sizes the row for
        # a 4-byte fp32 scale. Resize in place rather than rebuilding: the cache
        # is already registered in `static_forward_context` under its prefix and
        # a second instance would be rejected as a duplicate. `get_kv_cache_spec`
        # reads `head_dim` lazily, so this lands before the runner collects specs.
        indexer.k_cache.head_dim = (
            indexer.head_dim + indexer.head_dim // indexer.quant_block_size
        )
        return cast("VllmTPUIndexer", indexer)

    def _project_k(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(k_pe, k_nope, weights)`: K normed and split, before the rope."""
        # Fused wk + weights_proj: one GEMM, then split
        kw, _ = self.wk_weights_proj(hidden_states)
        k = kw[:, : self.head_dim]
        weights = kw[:, self.head_dim :]

        k = self.k_norm(k)
        k_pe, k_nope = torch.split(
            k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
        )
        return k_pe, k_nope, weights

    def forward(
        self, hidden_states: torch.Tensor, qr: torch.Tensor, positions, rotary_emb
    ) -> torch.Tensor:
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim)
        k_pe, k_nope, weights = self._project_k(hidden_states)

        extracted = (
            rope_in_graph.extract_rotary_cos_sin(rotary_emb, positions, q)
            if q.device.type == "tpu"
            and self.rope_dim < self.head_dim
            and self.head_dim <= 256
            else None
        )
        if (
            extracted is not None
            and not extracted[2]
            and extracted[0].shape[-1] * 2 == self.rope_dim
        ):
            # Rotate `[T, n_head, head_dim]` in place via MXU permutation without
            # splitting `q_pe`/`q_nope` or concatenating them back.
            cos, sin, is_neox = extracted
            num_tokens = q.shape[0]
            q = rope_in_graph.rotate_fp32(
                q,
                cos,
                sin,
                num_tokens=num_tokens,
                head_size=self.head_dim,
                rotary_dim=self.rope_dim,
                is_neox_style=is_neox,
            )
            k_pe = rope_in_graph.rotate_fp32(
                k_pe.unsqueeze(1),
                cos,
                sin,
                num_tokens=num_tokens,
                head_size=self.rope_dim,
                rotary_dim=self.rope_dim,
                is_neox_style=is_neox,
            ).reshape(-1, 1, self.rope_dim)
            k = torch.cat([k_pe.squeeze(-2), k_nope], dim=-1)
        else:
            q_pe, q_nope = torch.split(
                q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
            )
            q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
            # Note: RoPE (NeoX) can introduce extra leading dimensions during
            # compilation so we need to reshape back to token-flattened shapes
            q_pe = q_pe.reshape(-1, self.n_head, self.rope_dim)
            k_pe = k_pe.reshape(-1, 1, self.rope_dim)

            # `rotary_emb` is shape-preserving; `q_pe` is already
            # [num_tokens, n_head, rope_dim].
            q = torch.cat([q_pe, q_nope], dim=-1)
            # `k_pe` is [num_tokens, 1, rope_dim] (MQA).
            k = torch.cat([k_pe.squeeze(-2), k_nope], dim=-1)

        # we only quant q here since k quant is fused with cache insertion
        q = q.view(-1, self.head_dim)
        q_fp8, q_scale = quantize_tensor(
            q, torch.float8_e4m3fn, axis=-1, use_ue8m0=False
        )
        q_fp8 = q_fp8.view(-1, self.n_head, self.head_dim)
        q_scale = q_scale.view(-1, self.n_head, 1)

        # q_scale is fp32, so fold it in and cast back: the kernel expects the
        # weights in the activation dtype.
        weights_dtype = weights.dtype
        weights = (
            weights.unsqueeze(-1) * q_scale * self.softmax_scale * self.n_head**-0.5
        )
        weights = weights.squeeze(-1).to(weights_dtype)

        return self.indexer_op(hidden_states, q_fp8, k, weights)


class TPUDummyMLAPrefillBackend:
    def __init__(self, *args, **kwargs):
        pass

    def forward(self, *args, **kwargs):
        pass


class VllmTPUMLAAttention(MLAAttention):
    """TPU-optimized out-of-tree wrapper for Multi-Head Latent Attention."""

    # Read by vLLM's `MLAAttention.__init__`, which rejects PCP + DCP unless
    # the subclass opts in; the PCP manager handles that combination.
    supports_pcp_dcp: ClassVar[bool] = True
    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset(
        {PcpShardingPlanName.HEADTAIL}
    )

    def __init__(
        self,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        kv_b_proj: ColumnParallelLinear,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_backend: Any | None = None,
        dcp_q_replicate: bool = False,
        use_sparse: bool = False,
        indexer: object | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        **extra_impl_args,
    ):
        torch.nn.Module.__init__(self)

        original_mla_get_backend = getattr(
            mla_attention, "get_mla_prefill_backend", None
        )
        original_selector_get_backend = getattr(
            selector, "get_mla_prefill_backend", None
        )

        if original_mla_get_backend is not None:
            mla_attention.get_mla_prefill_backend = lambda config: (
                TPUDummyMLAPrefillBackend
            )
        if original_selector_get_backend is not None:
            selector.get_mla_prefill_backend = lambda config: TPUDummyMLAPrefillBackend

        try:
            # Keyword-only: vLLM inserts new positional params into
            # MLAAttention.__init__ (e.g. dcp_q_replicate in v0.26.1rc0),
            # which silently shifts positional args into the wrong slots.
            super().__init__(
                num_heads=num_heads,
                scale=scale,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                q_lora_rank=q_lora_rank,
                kv_lora_rank=kv_lora_rank,
                kv_b_proj=kv_b_proj,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
                attn_backend=attn_backend,
                use_sparse=use_sparse,
                indexer=indexer,
                **extra_impl_args,
            )
        finally:
            if original_mla_get_backend is not None:
                mla_attention.get_mla_prefill_backend = original_mla_get_backend
            if original_selector_get_backend is not None:
                selector.get_mla_prefill_backend = original_selector_get_backend

        # process_weights_after_loading masks this around upstream's copy.
        self.dcp_q_replicate = dcp_q_replicate
        # The shared top-k table. A layer that reuses an earlier layer's
        # indices has no indexer, so this is where its top-k width is stated.
        self.topk_indices_buffer = topk_indices_buffer

        # For compatibility reasons.
        self.prefix = prefix
        self.kv_sharing_target_layer_name = None
        self.attn_type = AttentionType.DECODER
        self.sliding_window = None
        self.dcp_sharded = True
        self.loop_source_layer_name: str | None = None
        self.loop_swa_window: int | None = None
        self._tpu_mla_weights_processed = False

        self.kv_cache_quantized_dtype = None
        if self.kv_cache_dtype != "auto":
            self.kv_cache_quantized_dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE.get(
                self.kv_cache_dtype.lower().strip()
            )

    def _gather_dcp_qrep_weights(self) -> None:
        """Query replication attends with the whole DCP group's heads, so the
        absorbed W_UK_T has to span them too. Gathered once here rather than
        gathering q every step -- that trade is the point of qrep."""
        self.W_UK_T_dcp_qrep = None
        self.W_UK_T_dcp_qrep_scale = None
        if not self.dcp_q_replicate:
            return
        dcp_group = get_dcp_group()
        if dcp_group is None or int(dcp_group.world_size) <= 1:
            raise RuntimeError(
                "dcp_q_replicate is set but no DCP group is initialized, "
                "so W_UK_T cannot be gathered across the group."
            )
        # Upstream MLAAttention registers W_UK_T_dcp_qrep as a Parameter.
        self.W_UK_T_dcp_qrep = Parameter(
            fresh_buffer(dcp_group.all_gather(self.W_UK_T.contiguous(), dim=0)),
            requires_grad=False,
        )
        if hasattr(self, "W_UK_T_scale"):
            self.W_UK_T_dcp_qrep_scale = Parameter(
                fresh_buffer(
                    dcp_group.all_gather(self.W_UK_T_scale.contiguous(), dim=0)
                ),
                requires_grad=False,
            )

    def process_weights_after_loading(self) -> None:
        if getattr(self, "_tpu_mla_weights_processed", False):
            return
        source_mla = self.__dict__.get("loop_source_mla_attn")
        if source_mla is not None:
            # Later-cycle MLA shares kv_b_proj with its Cycle 0 pair, which
            # extracts W_UK_T/W_UV and frees kv_b_proj's parameter buffers.
            # Ensure Cycle 0 runs first, then alias its processed weights.
            if not getattr(source_mla, "_tpu_mla_weights_processed", False):
                source_mla.process_weights_after_loading()
            self.W_UK_T = source_mla.W_UK_T
            self.W_UV = source_mla.W_UV
            for attr in (
                "W_UK_T_scale",
                "W_UV_scale",
                "W_UK_T_dcp_qrep",
                "W_UK_T_dcp_qrep_scale",
                "_q_scale",
                "_q_scale_float",
                "_k_scale",
                "_k_scale_float",
                "_v_scale",
                "_v_scale_float",
            ):
                if hasattr(source_mla, attr):
                    setattr(self, attr, getattr(source_mla, attr))
            impl = cast(PallasMLAttentionBackendImpl, self.impl)
            self.sparse_mla_prefix_read_lse_op = (
                impl._build_sparse_mla_prefix_read_lse_op(self)
            )
            self.sparse_mla_gathered_prefix_lse_op = (
                impl._build_sparse_mla_gathered_prefix_lse_op(self)
            )
            self.sparse_mla_window_lse_op = impl._build_sparse_mla_window_lse_op(
                self, int(self.loop_swa_window or 128)
            )
            window_size = int(self.loop_swa_window or 128)
            dcp_size = getattr(impl, "dcp_size", 1)
            self.sparse_mla_dual_bank_decode_op = (
                impl._build_sparse_mla_dual_bank_decode_op(self, window_size)
            )
            self.sparse_mla_dual_bank_decode_slots_op = (
                impl._build_sparse_mla_dual_bank_decode_slots_op(self, window_size)
            )
            self.register_buffer(
                "_always_include_window",
                torch.tensor(True, dtype=torch.bool, device=self.W_UK_T.device),
                persistent=False,
            )
            self.sparse_mla_dcp_prefix_read_lse_op = None
            self.sparse_mla_dcp_gathered_prefix_lse_op = None
            if dcp_size > 1:
                self.sparse_mla_dcp_prefix_read_lse_op = (
                    impl._build_sparse_mla_dcp_prefix_read_lse_op(
                        self, dcp_size, impl.dcp_interleave_size
                    )
                )
                self.sparse_mla_dcp_gathered_prefix_lse_op = (
                    impl._build_sparse_mla_dcp_gathered_prefix_lse_op(
                        self, dcp_size, impl.dcp_interleave_size
                    )
                )
                dcp_group = get_dcp_group()
                is_rank0 = (
                    int(dcp_group.rank_in_group) == 0 if dcp_group is not None else True
                )
                self.register_buffer(
                    "_dcp_is_rank0",
                    torch.tensor(is_rank0, dtype=torch.bool, device=self.W_UK_T.device),
                    persistent=False,
                )
            self._tpu_mla_weights_processed = True
            return

        # Upstream `MLAAttention.process_weights_after_loading` reads this
        # weight raw -- `get_and_maybe_dequant_weights(kv_b_proj).T` -- and
        # asserts the [n_out, n_in] shape. The TPU linear method has already
        # flipped it to (k, n), so present the layout upstream expects for the
        # duration of that call. `kv_b_proj`'s parameters are cleared a few
        # lines below once `W_UK_T`/`W_UV` are extracted, and it never runs a
        # forward pass, so this view is the only consumer either way.
        flipped = getattr(self.kv_b_proj, WEIGHT_FLIPPED_ATTR, False)
        kv_b_weight = None
        if flipped:
            kv_b_weight = cast(Parameter, self.kv_b_proj.weight)
            self.kv_b_proj.weight = Parameter(
                kv_b_weight.transpose(0, 1).contiguous(), requires_grad=False
            )
        # Upstream would gather W_UK_T across DCP too; _gather_dcp_qrep_weights
        # does it once, on device.
        dcp_q_replicate, self.dcp_q_replicate = self.dcp_q_replicate, False
        try:
            super().process_weights_after_loading()
        finally:
            self.dcp_q_replicate = dcp_q_replicate
            if flipped:
                assert kv_b_weight is not None
                self.kv_b_proj.weight = kv_b_weight

        device = torch.device("tpu")

        if should_quantize_on_load(self.prefix):
            W_UK_T, w_uk_scale = quantize_tensor(
                self.W_UK_T.to(torch.float32), torch.float8_e4m3fn, axis=1
            )
            W_UV, w_uv_scale = quantize_tensor(
                self.W_UV.to(torch.float32), torch.float8_e4m3fn, axis=1
            )
            self.W_UK_T = Parameter(W_UK_T, requires_grad=False)
            self.W_UV = Parameter(W_UV, requires_grad=False)
            self.W_UK_T_scale = Parameter(
                fresh_buffer(w_uk_scale.to(self.act_dtype)).to(device),
                requires_grad=False,
            )
            self.W_UV_scale = Parameter(
                fresh_buffer(w_uv_scale.to(self.act_dtype)).to(device),
                requires_grad=False,
            )

        # move W_UK_T and W_UV into fresh contiguous buffers
        self.W_UK_T = Parameter(fresh_buffer(self.W_UK_T), requires_grad=False)
        self.W_UV = Parameter(fresh_buffer(self.W_UV), requires_grad=False)

        # Keep W_UK_T/W_UV in the activation dtype unless quantized on load via
        # QUANTIZE_ON_LOAD_PREFIXES. There is no quantized bmm for these two, so
        # forward_mla upcasts them back to the activation dtype before torch.bmm
        # anyway; quantizing them on load is strictly a memory-saving technique
        # `kv_cache_quantized_dtype` still governs the KV cache itself.
        self.W_UK_T = Parameter(self.W_UK_T.to(device), requires_grad=False)
        self.W_UV = Parameter(self.W_UV.to(device), requires_grad=False)

        self._gather_dcp_qrep_weights()

        # Safely detach and clear kv_b_proj parameter buffers without breaking
        # PyTorch attribute integrity
        kv_b_proj_params = dict(self.kv_b_proj.named_parameters())
        for key in kv_b_proj_params:
            if key in self.kv_b_proj._parameters:
                self.kv_b_proj._parameters[key] = None
            elif hasattr(self.kv_b_proj, key):
                delattr(self.kv_b_proj, key)

        if self.W_UK_T.device.type == "tpu":
            tensors: list[torch.Tensor] = [self.W_UK_T, self.W_UV]
            if hasattr(self, "W_UK_T_scale"):
                tensors.extend([self.W_UK_T_scale, self.W_UV_scale])
            tensors.extend(
                t
                for t in (self.W_UK_T_dcp_qrep, self.W_UK_T_dcp_qrep_scale)
                if t is not None
            )
            synchronize_tensors(tensors)

        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        q_scale, k_scale, v_scale = impl._get_kv_scales(self)
        self.mla_op = impl._build_mla_op(
            self, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
        )
        self.sparse_mla_op = impl._build_sparse_mla_op(self)
        is_loop_source = bool(getattr(self, "is_loop_source_mla_attn", False))
        self.sparse_mla_export_gathered_op = (
            impl._build_sparse_mla_export_gathered_op(self) if is_loop_source else None
        )

        dcp_size = getattr(impl, "dcp_size", 1)
        self.sparse_mla_dcp_op = None
        self.sparse_mla_dcp_export_gathered_op = None
        if dcp_size > 1:
            self.sparse_mla_dcp_op = impl._build_sparse_mla_dcp_op(
                self, dcp_size, impl.dcp_interleave_size
            )
            if is_loop_source:
                self.sparse_mla_dcp_export_gathered_op = (
                    impl._build_sparse_mla_dcp_export_gathered_op(
                        self, dcp_size, impl.dcp_interleave_size
                    )
                )
        self.pcp_write_split_op = None
        self.pcp_prefill_op = None
        if getattr(impl, "pcp_kv_gather", False):
            self.pcp_write_split_op = impl._build_pcp_write_split_op(self)
            self.pcp_prefill_op = impl._build_pcp_prefill_op(self)
        self._tpu_mla_weights_processed = True

    def forward(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)

        return cast(PallasMLAttentionBackendImpl, self.impl).forward(
            layer=self,
            q=q,
            kv_c_normed=kv_c_normed,
            k_pe=k_pe,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            output=output,
            topk_indices=kwargs.get("topk_indices"),
            q_dcp_replicated=kwargs.get("q_dcp_replicated"),
        )


# Backward compatibility alias right in case legacy external imports reference old name
VllmMLAAttention = VllmTPUMLAAttention


@MultiHeadLatentAttentionWrapper.register_oot
class VllmTPUMultiHeadLatentAttentionWrapper(MultiHeadLatentAttentionWrapper):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        mla_modules: MLAModules,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        skip_topk: bool = False,
        non_causal_multi_token_decode: bool = False,
        allow_short_prefill_indexer_scoring_skip: bool = False,
        gate_is_fused: bool = False,
    ) -> None:
        torch.nn.Module.__init__(self)

        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        self.fused_qkv_a_proj = mla_modules.fused_qkv_a_proj
        self.kv_a_proj_with_mqa = mla_modules.kv_a_proj_with_mqa
        self.q_a_layernorm = mla_modules.q_a_layernorm
        self.q_b_proj = mla_modules.q_b_proj
        self.q_proj = mla_modules.q_proj
        self.kv_a_layernorm = mla_modules.kv_a_layernorm
        self.kv_b_proj = mla_modules.kv_b_proj
        self.rotary_emb = mla_modules.rotary_emb
        self.o_proj = mla_modules.o_proj
        self.g_proj = mla_modules.g_proj
        self.gate_is_fused = gate_is_fused
        if self.gate_is_fused:
            assert self.q_lora_rank is not None, "Fused MLA gating requires q_lora_rank"
            assert self.fused_qkv_a_proj is not None, (
                "Fused MLA gating requires fused_qkv_a_proj"
            )
            assert self.g_proj is None, "Fused MLA gating cannot also use g_proj"
        self.kimi_preprocess = None
        self.register_buffer("kimi_gate_weight", None, persistent=False)
        # `Indexer` has no `register_oot` hook and is fully built by
        # `DeepseekV2MLAAttention` before this wrapper runs, so retype it in
        # place. The mutation is visible through every reference to the object,
        # including `DeepseekV2MLAAttention.indexer`.
        indexer = mla_modules.indexer
        if indexer is not None:
            indexer = VllmTPUIndexer.rebind(cast(Indexer, indexer))
        self.indexer = indexer
        self.indexer_rope_emb = mla_modules.indexer_rotary_emb
        self.is_sparse = mla_modules.is_sparse
        self.skip_topk = skip_topk
        self.topk_indices_buffer = mla_modules.topk_indices_buffer

        if self.indexer is not None and not self.skip_topk:
            assert hasattr(self.indexer, "topk_tokens")
            self.topk_tokens = self.indexer.topk_tokens

        # DCP query replication: `q_proj` is sharded across DCP *groups*, so it
        # returns the group's whole head set and decode needs no q all-gather.
        q_proj_layer = self._q_proj_layer()
        self.dcp_q_replicate = bool(getattr(q_proj_layer, "qrep_active", False))
        self.dcp_group_size = (
            int(getattr(q_proj_layer, "group_size", 1)) if self.dcp_q_replicate else 1
        )

        self.mla_attn = VllmTPUMLAAttention(
            num_heads=self.num_heads,
            scale=scale,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            kv_b_proj=cast(ColumnParallelLinear, self.kv_b_proj),
            dcp_q_replicate=self.dcp_q_replicate and self.is_sparse,
            use_sparse=self.is_sparse,
            indexer=self.indexer,
            topk_indices_buffer=self.topk_indices_buffer,
            non_causal_multi_token_decode=non_causal_multi_token_decode,
        )

        self.prefix = prefix

    def _project_qkv_a(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """`(q_c, kv_lora, output_gate)`: the latent projection, before any
        norm. `q_c` is None without q_lora, `output_gate` unless fused."""
        if self.q_lora_rank is not None:
            assert self.fused_qkv_a_proj is not None, (
                "fused_qkv_a_proj is required when q_lora_rank is not None"
            )
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            if self.gate_is_fused:
                q_c, kv_lora, output_gate = qkv_lora.split(
                    [
                        self.q_lora_rank,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                        self.num_heads * self.v_head_dim,
                    ],
                    dim=-1,
                )
                return q_c, kv_lora, output_gate
            q_c, kv_lora = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            return q_c, kv_lora, None
        assert self.kv_a_proj_with_mqa is not None, (
            "kv_a_proj_with_mqa is required when q_lora_rank is None"
        )
        return None, self.kv_a_proj_with_mqa(hidden_states)[0], None

    def _split_kv_lora(
        self, kv_lora: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(kv_c_normed, k_pe)` of the latent projection, k_pe not rotated."""
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        return self.kv_a_layernorm(kv_c), k_pe

    def _q_proj_layer(self):
        """The projection that produces `q`, whichever of the two is wired."""
        return self.q_b_proj if self.q_lora_rank is not None else self.q_proj

    def process_weights_after_loading(self) -> None:
        if hasattr(super(), "process_weights_after_loading"):
            # torch's stubs resolve this hasattr-guarded method as a Tensor.
            # pyrefly: ignore[not-callable]
            super().process_weights_after_loading()
        if self.rotary_emb is not None and hasattr(self.rotary_emb, "cos_sin_cache"):
            device = torch.device("tpu")
            if isinstance(self.rotary_emb.cos_sin_cache, torch.Tensor):
                self.rotary_emb.cos_sin_cache = self.rotary_emb.cos_sin_cache.to(device)
            elif isinstance(
                self.rotary_emb.cos_sin_cache, rope_in_graph.InGraphCosSinCache
            ):
                rope_in_graph.apply_in_graph_cache_transform(
                    self.rotary_emb,
                    lambda t: torch.empty_like(t, device=device),
                )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        prefill_group=None,
    ) -> torch.Tensor:
        if self.kimi_preprocess is not None:
            assert self.fused_qkv_a_proj is not None
            assert self.q_a_layernorm is not None
            assert self.q_b_proj is not None
            q_c, kv_c_normed, k_pe, output_gate = self.kimi_preprocess(
                hidden_states,
                self.fused_qkv_a_proj.weight,
                self.kimi_gate_weight,
                self.q_a_layernorm.weight,
                self.kv_a_layernorm.weight,
                prefill_group is not None,
            )
            q = self.q_b_proj(q_c)[0]
        else:
            q_c, kv_lora, output_gate = self._project_qkv_a(hidden_states)
            if q_c is not None:
                assert self.q_a_layernorm is not None, (
                    "q_a_layernorm is required when q_lora_rank is not None"
                )
                assert self.q_b_proj is not None, (
                    "q_b_proj is required when q_lora_rank is not None"
                )
                q_c = self.q_a_layernorm(q_c)
                q = self.q_b_proj(q_c)[0]
            else:
                assert self.q_proj is not None, (
                    "q_proj is required when q_lora_rank is None"
                )
                q = self.q_proj(hidden_states)[0]
            kv_c_normed, k_pe = self._split_kv_lora(kv_lora)

        # `dcp_group_size` is 1 unless query replication is on, in which case
        # the projection already returned the whole DCP group's heads.
        q = q.view(-1, self.num_heads * self.dcp_group_size, self.qk_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # Add head dim of 1 to k_pe
        k_pe = k_pe.unsqueeze(1)

        if self.rotary_emb is not None:
            q_pe_dtype = q_pe.dtype
            k_pe_dtype = k_pe.dtype
            q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
            # RoPE caches/frequencies can be fp32 and promote the rotated
            # tensors.  Dense MLA requires new KV values to exactly match the
            # cache dtype, and queries should remain in the activation dtype.
            q_pe = q_pe.to(dtype=q_pe_dtype)
            k_pe = k_pe.to(dtype=k_pe_dtype)

        topk_indices = None
        if self.is_sparse:
            if self.indexer is not None and not self.skip_topk:
                topk_index = self.indexer(
                    hidden_states, q_c, positions, self.indexer_rope_emb
                )
            else:
                # reuse the indices an earlier layer wrote into the shared buffer.
                topk_index = self.topk_indices_buffer
            assert topk_index is not None
            topk_indices = topk_index[: hidden_states.shape[0]]

            # print(f"top_k_indices.shape: {topk_indices.shape}, topk_indices: {topk_indices[0]}")  # noqa: E501

        if llama_4_scaling is not None:
            q_nope *= llama_4_scaling
            q_pe *= llama_4_scaling

        # Hand the group-wide q to the sparse DCP path, which would otherwise
        # all-gather the heads itself; everything else takes this rank's shard.
        q_dcp_replicated = None
        if self.dcp_q_replicate:
            if self.is_sparse:
                q_dcp_replicated = (q_nope, q_pe)
            q_proj_layer = cast(DCPGroupColumnParallelLinear, self._q_proj_layer())
            if q_dcp_replicated is not None and topk_indices is not None:
                # The sparse DCP path reads only q_dcp_replicated, so this
                # rank's shard is dead. Slice the same heads on every rank: a
                # rank-dependent slice makes every rank trace a different graph,
                # and precompile peer replay then refuses every peer artifact.
                n = q_nope.shape[-2] // q_proj_layer.group_size
                q_nope, q_pe = q_nope[..., :n, :], q_pe[..., :n, :]
            else:
                local_view = q_proj_layer._local_view
                q_nope, q_pe = local_view(q_nope), local_view(q_pe)

        attn_out = self.mla_attn(
            (q_nope, q_pe),
            kv_c_normed,
            k_pe,
            output_shape=(q.shape[0], self.num_heads * self.v_head_dim),
            topk_indices=topk_indices,
            q_dcp_replicated=q_dcp_replicated,
        )

        if output_gate is not None:
            attn_out *= output_gate.sigmoid()
        elif self.g_proj is not None:
            attn_out *= self.g_proj(hidden_states)[0].sigmoid()
        if prefill_group is not None:
            return prefill_group.project_reduce_scatter(attn_out, self.o_proj)
        return self.o_proj(attn_out)[0]


VllmMultiHeadLatentAttentionWrapper = VllmTPUMultiHeadLatentAttentionWrapper


@DeepseekScalingRotaryEmbedding.register_oot
class VllmDeepseekScalingRotaryEmbedding(
    rope_in_graph.Tier1InGraphRopeMixin, DeepseekScalingRotaryEmbedding
):
    """TPU-compatible DeepSeek Scaling RoPE implementation."""

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert key is not None
        query_rot = query[..., : self.rotary_dim]
        key_rot = key[..., : self.rotary_dim]

        pos = torch.add(positions, offsets) if offsets is not None else positions
        spec = self._in_graph_spec
        if spec is not None:
            cos_sin = rope_in_graph.eval_spec_cos_sin(
                spec, pos, self.cos_sin_cache.dtype
            )
        else:
            cos_sin = self.cos_sin_cache.index_select(0, pos)
        cos, sin = cos_sin.chunk(2, dim=-1)
        if self.is_neox_style:
            cos = torch.cat((cos, cos), dim=-1).unsqueeze(-2)
            sin = torch.cat((sin, sin), dim=-1).unsqueeze(-2)
        else:
            cos = cos.repeat_interleave(2, dim=-1).unsqueeze(-2)
            sin = sin.repeat_interleave(2, dim=-1).unsqueeze(-2)

        rotate_fn = rotate_neox if self.is_neox_style else rotate_gptj
        query_rot = query_rot * cos + rotate_fn(query_rot) * sin
        key_rot = key_rot * cos + rotate_fn(key_rot) * sin

        if self.rotary_dim < self.head_size:
            query = torch.cat((query_rot, query[..., self.rotary_dim :]), dim=-1)
            key = torch.cat((key_rot, key[..., self.rotary_dim :]), dim=-1)
        else:
            query = query_rot
            key = key_rot
        return query, key
