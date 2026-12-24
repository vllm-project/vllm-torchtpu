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
import functools
import math
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import shard_map
from jax.experimental.pallas.ops.tpu.paged_attention import paged_attention
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel as splash,
)
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_mask as mask_lib,
)
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.kernels.experimental.batched_rpa.wrapper as rpa_batched
import vllm_torchtpu.kernels.mla.sparse.kernel as sparse_mla_kernel
import vllm_torchtpu.kernels.mla.sparse.union_kernel as sparse_mla_union_kernel
import vllm_torchtpu.kernels.mla.v2.kernel as mla_v2_kernel
import vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel as rpa_default
import vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel_hd64 as rpa_hd64
from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4 import streamindex_topk
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.kernels.flash_attention.kernel import flash_attention
from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
from vllm_torchtpu.kernels.mla import kv_cache_utils, swa_window_merge
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheType,
    SparseMLAKVCacheSpec,
    update_sparse_mla_kv_cache,
    update_sparse_mla_kv_cache_dcp,
    update_sparse_mla_unified_kv_cache,
    update_sparse_mla_unified_kv_cache_dcp,
)
from vllm_torchtpu.kernels.mla.v2.tuned_params import TuningKey, get_tuned_params
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import get_megacore

logger = init_logger(__name__)

# Based on experiments on v5e, 256x1024 results in smem oom but 128x1024 not.
# TODO: Adjust this based on TPU version.
MAX_ALLOWED_PAGE_INDICES_N = 128 * 1024

# Default and experimental batched RPA kernels are loaded unconditionally.
# Selection happens per attention layer via the `use_batched_rpa` flag plumbed
# from `PallasAttentionBackendImpl` / `PallasBatchedRPAAttentionBackendImpl`.

ragged_paged_attention = rpa_default.ragged_paged_attention
ragged_paged_attention_batched = rpa_batched.ragged_paged_attention
get_kv_cache_shape = rpa_default.get_kv_cache_shape

ragged_paged_attention_hd64 = rpa_hd64.ragged_paged_attention_hd64
get_kv_cache_shape_hd64 = rpa_hd64.get_kv_cache_shape

mla_ragged_paged_attention = mla_v2_kernel.mla_ragged_paged_attention
sparse_mla_ragged_paged_attention = sparse_mla_kernel.sparse_ragged_paged_attention


def sparse_mla_chunk_kwargs() -> dict[str, int]:
    """Kernel kwargs for the sparse MLA gather + attention chunk size.

    Empty unless `TPU_SPARSE_MLA_CHUNK_TOKENS` is set, so the kernel keeps its
    default chunk. The chunk must be a multiple of the attention kernel's batch
    size: the attention grid walks a chunk in whole batches, and the SparseCore
    gather splits a chunk's `chunk * topk` rows into whole owner batches.
    """
    chunk = envs.TPU_SPARSE_MLA_CHUNK_TOKENS
    if chunk is None:
        return {}
    batch = sparse_mla_kernel.DEFAULT_ATTENTION_KERNEL_BATCH_SIZE
    if chunk % batch:
        raise ValueError(
            f"TPU_SPARSE_MLA_CHUNK_TOKENS={chunk} must be a multiple of the "
            f"sparse MLA attention kernel batch size ({batch})."
        )
    return {"gather_and_attention_chunk_size": chunk}


def _matches_glm52_mla_bucket(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    topk_indices: jax.Array,
    *,
    tokens: int,
) -> bool:
    """Match the per-device shape shared by the tuned prefill and verify paths."""
    return (
        topk_indices.shape == (tokens, 2048)
        and ql_nope.shape == (tokens, 64, 512)
        and q_pe.shape == (tokens, 64, 64)
        and ql_nope.dtype == q_pe.dtype == jnp.bfloat16
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
    )


def _resolve_sparse_mla_split_q(ql_nope: jax.Array, q_pe: jax.Array) -> bool:
    """Whether to pass `q_pe` separately to `sparse_ragged_paged_attention`."""
    if not envs.TPU_MLA_SPARSE_SPLIT_Q:
        return False
    if sparse_mla_kernel.supports_split_q(ql_nope, q_pe):
        return True
    logger.warning_once(
        "TPU_MLA_SPARSE_SPLIT_Q=1 requires 128-aligned q_nope dim and packed "
        "per-device query heads, got ql_nope (heads, dim)=%s/%s and q_pe "
        "(heads, dim)=%s/%s; falling back to [ql_nope, q_pe] concat.",
        tuple(ql_nope.shape[1:]),
        ql_nope.dtype,
        tuple(q_pe.shape[1:]),
        q_pe.dtype,
    )
    return False


def _sparse_mla_gather_kwargs(sparsecore_gather_ring: bool) -> dict[str, int]:
    """Kernel kwargs for the sparse MLA SparseCore KV gather.

    `sparsecore_gather_ring` serves it with the kernel's DMA ring; off stands
    the ring down to the nested `emit_pipeline` gather. Output is bit-identical.
    """
    slots = sparse_mla_kernel.DEFAULT_SPARSECORE_GATHER_RING_SLOTS
    return {"sparsecore_gather_ring_slots": slots if sparsecore_gather_ring else 0}


def sharded_flash_attention(
    mesh: Mesh,
    causal: bool = True,
    sm_scale: float | None = None,
    vmem_limit_bytes: int | None = None,
) -> Callable[..., Any]:
    in_specs = (
        P(None, "model", None, None),  # q
        P(None, "model", None, None),  # k
        P(None, "model", None, None),  # v
        P(),  # segment_ids
    )
    out_specs = P(None, "model", None, None)

    def _flash_attention(q, k, v, segment_ids):
        return flash_attention(
            q,
            k,
            v,
            segment_ids=segment_ids,
            sm_scale=sm_scale,
            causal=causal,
            vmem_limit_bytes=vmem_limit_bytes,
        )

    return jax.jit(
        shard_map.shard_map(
            _flash_attention,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_rep=False,
        )
    )


def sharded_paged_attention(
    mesh: Mesh,
    attn_logits_soft_cap: float | None = None,
) -> Callable[..., Any]:
    """Shards GQA PagedAttention along KV heads."""
    in_specs = (
        P(None, "model", None),  # q
        P("model", None, None, None),  # k
        P("model", None, None, None),  # v
        P(),  # lengths
        P(),  # page_indices
    )
    out_specs = P(None, "model", None)

    def _paged_attention_fn(q, k, v, lengths, page_indices):
        if page_indices.size > MAX_ALLOWED_PAGE_INDICES_N:
            raise ValueError(
                "This will result in smem OOM. Use `paged_attention_with_guarded_smem` "
                "to run with minibatches."
            )
        return paged_attention(
            q,
            k,
            v,
            lengths,
            page_indices,
            attn_logits_soft_cap=attn_logits_soft_cap,
            pages_per_compute_block=min(
                16, page_indices.shape[1]
            ),  # 512 / page_size:32,
            megacore_mode="kv_head" if get_megacore() else None,
        )

    return jax.jit(
        shard_map.shard_map(
            _paged_attention_fn,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_rep=False,
        )
    )


# TODO: merge this with sharded_paged_attention
@functools.partial(jax.jit, static_argnums=[0])
def paged_attention_with_guarded_smem(
    paged_attention_kernel: Callable,
    q: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    lengths: jax.Array,
    page_indices: jax.Array,
):
    # Paged attention kernel stores `lengths` (batch_size * 4 bytes) and
    # `page_indices` (batch_size * num_blocks_per_seq * 4 bytes) in SMEM.
    # Capacity of SMEM is quite limited which is also TPU version dependent.
    # Models with higher context length or higher batch size, can cause OOM in SMEM.
    # There are two solutions:
    # 1. Reduce blocks per seq by increasing page size.
    # 2. Splitting the batch into several minibatches
    #    (Higher perf based on my benchmark).

    batch_size, blocks_per_seq = page_indices.shape

    if page_indices.size <= MAX_ALLOWED_PAGE_INDICES_N:
        return paged_attention_kernel(q, k_pages, v_pages, lengths, page_indices)

    mini_batch_size = MAX_ALLOWED_PAGE_INDICES_N // blocks_per_seq

    # If batch_size is not disible by mini_batch_size,
    # we set mini_batch_size to a smaller value, i.e GCD,
    # which will trigger more kernel launches but it's fine.
    # TODO: Fix --decode_seqs_padding with this limitation.
    mini_batch_size = math.gcd(batch_size, mini_batch_size)

    num_kernel_launches = batch_size // mini_batch_size

    outputs = jnp.zeros_like(q).reshape(
        (num_kernel_launches, mini_batch_size, *q.shape[1:])
    )
    q = q.reshape((num_kernel_launches, mini_batch_size, *q.shape[1:]))
    seq_lens = lengths.reshape((num_kernel_launches, mini_batch_size))
    block_indices = page_indices.reshape(
        (num_kernel_launches, mini_batch_size, page_indices.shape[1])
    )

    for i in range(num_kernel_launches):
        outputs = outputs.at[i].set(
            paged_attention_kernel(
                q[i], k_pages, v_pages, seq_lens[i], block_indices[i]
            )
        )

    outputs = outputs.reshape((batch_size, *outputs.shape[2:]))

    return outputs


# ruff: noqa: E741
def update_cache(
    is_prefill,
    cache,
    indices,
    operand,
    prefill_seq_len=None,
    sliding_window=None,
) -> jax.Array:
    # (8, 55640, 32, 128) (1, 8, 256, 128) -> K (8, 8, 32, 128)
    # I = B * T // S
    # k cache, operand

    B, K, T, H = operand.shape
    K_c, L, S, H = cache.shape
    assert K_c == K
    # NOTE: The cache updating is pretty tricky:
    # 1. The random access updating cache is not as performant as the slice updating.
    #    If the random access is necessary, make sure the indexing count is
    #    as small as possible.
    # 2. The random access updating may trigger extra tranpose (memory copy) of cache,
    #    which is a disaster because the cache is huge. This is a data formatting op
    #    inserted by the XLA compiler and not well documented.
    # To mitigate the issues above:
    # For prefill:
    # We reshape the operand so that we can update the cache in block wise, which only
    # requires the block indices.
    # For decode:
    # We reshape the cache so that we can update the cache in token wise, which only
    # requires the token indices (block_id + offset).
    if is_prefill:
        # In the case of sliding window, we should select sliding_window tokens from
        # actual prompt, not from the padded tokens.
        if sliding_window and sliding_window < T:
            assert B == 1
            start_index = jax.lax.max(0, prefill_seq_len - sliding_window)
            operand = jax.lax.dynamic_slice_in_dim(
                operand, start_index, sliding_window, axis=2
            )  # TODO: Perf check this.
            T = sliding_window

        I = B * T // S
        # cache: (K, L, S, H)
        # operand: (B, K, T, H) -> (K, I, S, H)
        # indices: (B, T // S) -> (I,)
        operand = jnp.swapaxes(operand, 0, 1).reshape(K, I, S, H)
        indices = indices.reshape(I)
        cache = cache.at[:, indices, :, :].set(operand)
    else:
        # cache: (K, L, S, H) -> (K, L * S, H)
        # operand: (B, K, 1, H) -> (K, B, H)
        # indices: (B,)
        cache = cache.reshape(K, L * S, H)
        operand = jnp.swapaxes(operand, 0, 1).reshape(K, B, H)
        # NOTE: `cache.[:, indices, :].set()` will trigger the extra tranpose of the
        # cache. The `jnp.arange(K)[..., None]` trick is to avoid it. WTF?
        cache = cache.at[jnp.arange(K)[..., None], indices, :].set(operand)
        cache = cache.reshape(K, L, S, H)
    return cache


@functools.partial(
    jax.jit, static_argnames=["window_size", "attn_logits_soft_cap", "is_mqa"]
)
def apply_splash(q, k, v, window_size, attn_logits_soft_cap, is_mqa) -> jax.Array:
    # q: (batch_size, num_heads, seq_len, head_dim)
    num_heads = q.shape[1]
    q_seq_len = q.shape[2]
    kv_seq_len = k.shape[2]
    assert kv_seq_len >= q_seq_len

    masks = [
        mask_lib.LocalMask(
            (q_seq_len, kv_seq_len), (window_size, 0), kv_seq_len - q_seq_len
        )
        for _ in range(num_heads)
    ]
    mask = mask_lib.MultiHeadMask(tuple(m for m in masks))
    block_sizes = splash.BlockSizes.get_default()

    if is_mqa:
        attn = splash.make_splash_mqa_single_device(
            mask, block_sizes=block_sizes, attn_logits_soft_cap=attn_logits_soft_cap
        )
    else:
        attn = splash.make_splash_mha_single_device(
            mask, block_sizes=block_sizes, attn_logits_soft_cap=attn_logits_soft_cap
        )
    attn = jax.vmap(attn)
    outputs = attn(q, k, v, None)

    return cast(jax.Array, outputs)


def sharded_splash_attention(
    mesh: Mesh,
    window_size: int | None = None,
    attn_logits_soft_cap: float | None = None,
    is_mqa: bool = False,
) -> Callable[..., Any]:
    in_specs = (
        P(None, "model", None, None),  # q
        P(None, "model", None, None),  # k
        P(None, "model", None, None),  # vx
    )
    out_specs = P(None, "model", None, None)
    return jax.jit(
        shard_map.shard_map(
            functools.partial(
                apply_splash,
                window_size=window_size,
                attn_logits_soft_cap=attn_logits_soft_cap,
                is_mqa=is_mqa,
            ),
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_rep=False,
        )
    )


def uses_seq_along_lane_kv_page(
    kv_layout: batched_rpa_configs.KVLayout | None,
    head_size: int,
) -> bool:
    """Return whether `head_size` uses `SEQ_ALONG_LANE` KV cache pages."""
    # The hd64 RPA kernel only supports HEAD_ALONG_SUBLANE pages.
    return head_size != 64 and kv_layout == batched_rpa_configs.KVLayout.SEQ_ALONG_LANE


def _live_rows(
    num_tokens: int,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The request rows of RPA v3's inputs a step of `num_tokens` tokens can hold.

    Live requests come first and each holds at least one token, so the rows past
    `num_tokens` hold none. RPA v3 scalar-prefetches its whole page table into
    SMEM on every call; dropping those rows shrinks that copy. A distribution
    that names them is clamped to the kept rows, which drops no work.
    """
    max_num_seqs = kv_lens.shape[0]
    assert page_indices.shape[0] % max_num_seqs == 0 and cu_q_lens.shape == (
        max_num_seqs + 1,
    ), (page_indices.shape, cu_q_lens.shape, max_num_seqs)
    num_rows = min(num_tokens, max_num_seqs)
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    return (
        kv_lens[:num_rows],
        page_indices[: num_rows * pages_per_seq],
        cu_q_lens[: num_rows + 1],
        jnp.minimum(distribution, num_rows),
    )


def sharded_ragged_paged_attention(
    mesh: Mesh,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    attention_sink: jax.Array | None,
    sm_scale: float,
    attention_chunk_size: int | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    skip_kv_update: bool = False,
    rpa_func: Callable = ragged_paged_attention,
    soft_cap: float | None = None,
    shard: bool = True,
    kv_block_cap: int | None = None,
    use_causal_mask: bool = True,
    kv_layout: batched_rpa_configs.KVLayout | None = None,
    chunk_prefill_size: int | None = None,
):
    """Shards along KV heads.

    `chunk_prefill_size` enables RPA v3's fixed-length PREFILL stage for the
    requests in [distribution[0], distribution[1]); each must hold exactly that
    many query tokens. RPA v3 skips those requests when it is None.
    """

    qkv_spec = P(None, "model", None)
    use_hd64 = q.shape[-1] == 64
    layout_kwargs: dict[str, Any] = {}
    kv_cache_spec = P(None, None, "model", None, None)
    page_size_axis = 1
    if kv_layout is not None and not use_hd64:
        layout_kwargs["kv_layout"] = rpa_batched.configs.KVLayout(kv_layout)
        if uses_seq_along_lane_kv_page(kv_layout, q.shape[-1]):
            kv_cache_spec = P(None, "model", None, None, None)
            page_size_axis = 4
    in_specs = (
        qkv_spec,  # q
        qkv_spec,  # k
        qkv_spec,  # v
        kv_cache_spec,  # kv cache
        P(None),  # kv_lens
        P(None),  # page_indices
        P(None),  # cu_q_lens
        P(None),  # distribution
    )
    out_specs = (qkv_spec, kv_cache_spec)

    if use_hd64:
        if chunk_prefill_size is not None:
            # TODO: ragged_paged_attention_hd64 has a PREFILL stage; pass
            # chunk_prefill_size through to it.
            raise NotImplementedError(
                "chunk_prefill_size is not passed to the hd64 RPA kernel yet"
            )
        # Batched RPA has no hd64 variant; head_dim==64 always uses default.
        func = functools.partial(
            ragged_paged_attention_hd64, strict_sliding_window=True
        )
    else:
        func = rpa_func

    if attention_sink is not None and not use_hd64:
        raise NotImplementedError(
            "Attention sink support is only available when head_dim==64"
        )

    if use_hd64 or rpa_func is ragged_paged_attention:
        # Both scalar-prefetch the whole page table; the batched kernel reads it
        # from HBM in windows.
        kv_lens, page_indices, cu_q_lens, distribution = _live_rows(
            q.shape[0], kv_lens, page_indices, cu_q_lens, distribution
        )

    args = (q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution)
    if attention_sink is not None:
        in_specs += (P("model"),)
        args += (attention_sink,)

    # Speculative decoding draft-only VMEM relief: cap the KV-fetch block on the
    # local path.
    block_kwargs: dict[str, Any] = {}
    if not shard and kv_block_cap is not None and not use_hd64:
        page_size = kv_cache.shape[page_size_axis]
        max_num_seqs = kv_lens.shape[0]
        pages_per_seq = page_indices.shape[0] // max_num_seqs
        cap_tokens = max(page_size, (kv_block_cap // page_size) * page_size)

        def _capped(case):
            bs = rpa_default.get_default_block_sizes(
                q.dtype,
                kv_cache.dtype,
                q.shape[1],  # actual_num_q_heads
                k.shape[1],  # actual_num_kv_heads
                q.shape[2],  # head_dim
                page_size,
                q.shape[0],  # max_num_tokens
                max_num_seqs,
                pages_per_seq,
                case=case,
            )
            bkv = min(bs["bkv_sz"], cap_tokens)
            bkv_csz = min(bs["bkv_csz"], bkv)
            return (bs["bq_sz"], bkv, bs["bq_csz"], bkv_csz)

        block_kwargs["d_block_sizes"] = _capped(rpa_default.RpaCase.DECODE)
        block_kwargs["m_block_sizes"] = _capped(rpa_default.RpaCase.MIXED)
        # RPA v3 reads p_block_sizes only when chunk_prefill_size is set.
        if chunk_prefill_size is not None:
            block_kwargs["p_block_sizes"] = _capped(rpa_default.RpaCase.PREFILL)
    if chunk_prefill_size is not None:
        block_kwargs["chunk_prefill_size"] = chunk_prefill_size

    def _ragged_paged_attention(*args):
        return func(
            *args,
            sm_scale=sm_scale,
            sliding_window=attention_chunk_size,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            soft_cap=soft_cap,
            skip_kv_update=skip_kv_update,
            use_causal_mask=use_causal_mask,
            **layout_kwargs,
            **block_kwargs,
        )

    if not shard:
        # Local per-worker path: run the kernel directly on the worker's device.
        return _ragged_paged_attention(*args)

    return shard_map.shard_map(
        _ragged_paged_attention,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_rep=False,
    )(*args)


def attention_bundled(
    kv_cache_bundle: jax.Array,
    layer_idx: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    attention_metadata: AttentionMetadata,
    mesh: Mesh,
    head_dim_original: int | None = None,
    attention_chunk_size: int | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    use_causal_mask: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Dispatches ragged paged attention over the bundled block-major KV cache
    across the TPU mesh.

    Args:
        kv_cache_bundle: Full-model KV cache bundle of shape
            `[num_pages, num_layers, ...]`.
        layer_idx: Dynamic scalar integer tensor specifying the target layer's
            bundle index.
        q: Query tensor of shape `[num_tokens, num_heads, head_dim]`.
        k: Key tensor of shape `[num_tokens, num_kv_heads, head_dim]`.
        v: Value tensor of shape `[num_tokens, num_kv_heads, head_dim]`.
        attention_metadata: Metadata containing sequence lengths, block tables, and
            batch bounds.
        mesh: TPU device mesh for Tensor Parallelism (TP).
        head_dim_original: Unpadded head dimension, if different from q.shape[-1].
        attention_chunk_size: Optional sliding window / chunk size.
        q_scale: Optional FP8 query scale.
        k_scale: Optional FP8 key scale.
        v_scale: Optional FP8 value scale.
        sm_scale: Softmax temperature scale.
        soft_cap: Optional attention logits soft-capping threshold.
        use_causal_mask: Whether to apply lower-triangular causal masking.

    Returns:
        A tuple of (new_bundle, output), where new_bundle aliases the input bundle
        in-place and output is the computed attention result tensor.
    """
    from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
        ragged_paged_attention_bundled,
    )

    if head_dim_original is None:
        head_dim_original = cast(int, q.shape[-1])
    md = attention_metadata
    if sm_scale is None:
        sm_scale = head_dim_original**-0.5

    def _run(
        q,
        k,
        v,
        kv_cache_bundle,
        layer_idx,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    ):
        output, new_bundle = ragged_paged_attention_bundled(
            q,
            k,
            v,
            kv_cache_bundle,
            layer_idx,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            sm_scale=sm_scale,
            sliding_window=attention_chunk_size,
            soft_cap=soft_cap,
            use_causal_mask=use_causal_mask,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        return new_bundle, output

    # Shard across KV heads along the TPU "model" axis (Tensor Parallelism):
    # - Dense bundle (6D):
    #   [num_pages, num_layers, page_size, num_kv_heads, p, head_dim] -> shard dim 3.
    # The layer dimension (dim 1) remains unsharded.
    # Query, Key, and Value shard on the head dimension (dim 1); metadata is replicated;
    # layer_idx is a scalar.
    qkv_spec = P(None, "model", None)
    bundle_spec = P(None, None, None, "model", None, None)
    data_spec = P(None)
    in_specs = (
        qkv_spec,  # q
        qkv_spec,  # k
        qkv_spec,  # v
        bundle_spec,  # kv_cache_bundle (num_layers dim unsharded)
        P(),  # layer_idx (replicated scalar)
        data_spec,  # seq_lens
        data_spec,  # block_tables
        data_spec,  # query_start_loc
        data_spec,  # request_distribution
    )
    args = (
        q,
        k,
        v,
        kv_cache_bundle,
        layer_idx,
        *_live_rows(
            q.shape[0],
            cast(jax.Array, md.seq_lens),
            cast(jax.Array, md.block_tables),
            cast(jax.Array, md.query_start_loc),
            cast(jax.Array, md.request_distribution),
        ),
    )

    # Output partition specs mirror (new_bundle, output).
    out_specs = (bundle_spec, qkv_spec)
    return shard_map.shard_map(
        _run,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_rep=False,
    )(*args)


def attention(
    kv_cache: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    attention_metadata: AttentionMetadata,
    mesh: Mesh,
    head_dim_original: int | None = None,  # before padding,
    attention_chunk_size: int | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    sinks: jax.Array | None = None,
    skip_kv_update: bool = False,
    rpa_func: Callable = ragged_paged_attention,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    shard: bool = True,
    kv_block_cap: int | None = None,
    use_causal_mask: bool = True,
    kv_layout: batched_rpa_configs.KVLayout | None = None,
    chunk_prefill_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    # T: seq_len
    # N: num_heads
    # K: num_kv_heads
    # D: hidden_size
    # H: head_dim
    # L: num_blocks
    # S: block_size

    # TODO: transpose q weight offline.
    # q: (T, N, H)
    # k,v: (T, K, H)

    if head_dim_original is None:
        head_dim_original = cast(int, q.shape[-1])

    if sm_scale is None:
        sm_scale = cast(float, head_dim_original**-0.5)

    md = attention_metadata

    # (T, N, H)
    output, kv_cache = sharded_ragged_paged_attention(
        mesh,
        q,
        k,
        v,
        kv_cache,
        cast(jax.Array, md.seq_lens),
        cast(jax.Array, md.block_tables),
        cast(jax.Array, md.query_start_loc),
        cast(jax.Array, md.request_distribution),
        sinks,
        sm_scale=sm_scale,
        attention_chunk_size=attention_chunk_size,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        skip_kv_update=skip_kv_update,
        rpa_func=rpa_func,
        kv_layout=kv_layout,
        soft_cap=soft_cap,
        shard=shard,
        kv_block_cap=kv_block_cap,
        use_causal_mask=use_causal_mask,
        chunk_prefill_size=chunk_prefill_size,
    )

    return kv_cache, output


def mla_attention(
    q_TNA: jax.Array,
    q_rope_TNH: jax.Array,
    k_SA: jax.Array,
    k_rope_SH: jax.Array,
    kv_cache: jax.Array,
    md: AttentionMetadata,
    mesh: Mesh,
    num_attention_heads: int,
    qk_nope_head_dim: int,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    sm_scale: float | None = None,
    use_causal_mask: bool = True,
    return_lse: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """Main shared interface for Multi-Head Latent Attention (MLA).

    Computes sharded MLA paged attention and applies in-place KV cache updates across
    the device mesh using custom Pallas kernels.

    Args:
        q_TNA: NOPE query activations in token-major format `(T, N, A)`
            (`[num_tokens, num_heads, lkv_dim]`).
        q_rope_TNH: RoPE query activations in token-major format `(T, N, H)`
            (`[num_tokens, num_heads, rope_dim]`).
        k_SA: New compressed latent keys to insert into the KV cache `(S, A)`
            (`[num_tokens, lkv_dim]`).
        k_rope_SH: New RoPE keys to insert into the KV cache `(S, H)`
            (`[num_tokens, rope_dim]`).
        kv_cache: Persistent paged latent KV cache tensor residing across devices.
        md: Attention metadata containing block tables, sequence lengths, and
            layout indices.
        mesh: JAX execution device mesh dictating parallel shard routing.
        num_attention_heads: Total number of attention heads across the layer.
        qk_nope_head_dim: Inner compressed projection dimension (`lkv_dim`).
        q_scale: Optional scalar activation quantization scale for queries.
        k_scale: Optional scalar parameter quantization scale for latent keys.
        v_scale: Optional scalar parameter quantization scale for latent values.
        sm_scale: Softmax temperature scale factor.
        return_lse: Also return each (token, head)'s log-sum-exp of the scaled
            scores, f32 `(T, N)`, with which this output can be merged with the
            output of the same queries over a disjoint set of keys (context
            parallelism). The output and the cache are unchanged by the flag.

    Returns:
        Tuple of `(updated_kv_cache, output_TNA)` in token-major sequence
        layout `(T, N, D)`, plus `lse_TN` when `return_lse`.
    """
    in_specs = (
        P(None, "model", None),  # q_TNA
        P(None, "model", None),  # q_rope_TNH
        P(None, None),  # k_SA
        P(None, None),  # k_rope_SH
        P(None),  # kv_cache
        P(None),  # md.seq_lens
        P(None),  # md.block_tables
        P(None),  # md.query_start_loc
        P(None),  # md.distribution
    )
    out_specs = (
        P(None, "model", None),  # attn output in token-major sequence format (T, N, D)
        P(None),  # kv cache
    )
    if return_lse:
        out_specs = (*out_specs, P(None, "model"))  # lse (T, N)

    def _mla_ragged_paged_attention(
        q,
        q_rope,
        k,
        k_rope,
        cache,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    ):
        max_num_tokens = q.shape[0]  # q is in token-major sequence format (T, N, A)
        actual_r_dim = q_rope.shape[2]
        kv_dtype_str = (
            "float8_e4m3fn"
            if any(x in str(cache.dtype).lower() for x in ("fp8", "e4m3"))
            else "bfloat16"
        )

        decode_key = TuningKey(
            case="batched_decode",
            max_num_tokens=max_num_tokens,
            actual_num_q_heads=num_attention_heads,
            actual_lkv_dim=qk_nope_head_dim,
            actual_r_dim=actual_r_dim,
            kv_dtype=kv_dtype_str,
        )
        decode_tuned = get_tuned_params(decode_key)

        _, page_size_per_kv_packing, kv_packing, _ = cache.shape
        max_num_seqs = seq_lens.shape[0]
        mixed_key = TuningKey(
            case="mixed",
            max_num_tokens=max_num_tokens,
            actual_num_q_heads=q.shape[1],
            actual_lkv_dim=q.shape[-1],
            actual_r_dim=actual_r_dim,
            q_dtype=jnp.dtype(q.dtype).name,
            kv_dtype=kv_dtype_str,
            page_size_per_kv_packing=page_size_per_kv_packing,
            kv_packing=kv_packing,
            max_num_seqs=max_num_seqs,
            pages_per_seq=block_tables.shape[0] // max_num_seqs,
        )
        mixed_tuned = get_tuned_params(mixed_key)

        # Pass explicit block ratio tuples for (decode, prefill, mixed) stages
        num_kv_pages_per_blocks = (
            decode_tuned.num_kv_pages_per_block,
            1,
            envs.MIXED_NUM_KV_PAGES_PER_BLOCK or mixed_tuned.num_kv_pages_per_block,
        )
        num_queries_per_blocks = (
            decode_tuned.num_queries_per_block,
            16,
            envs.MIXED_NUM_QUERIES_PER_BLOCK or mixed_tuned.num_queries_per_block,
        )

        # tpu-inference MLA kernel expects ql_nope directly in head-major
        # (N, T, L) layout: [num_heads, num_tokens, lkv_dim]
        q = q.transpose((1, 0, 2))

        results = mla_ragged_paged_attention(
            q,
            q_rope,
            k,
            k_rope,
            cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            sm_scale=sm_scale or 1.0,
            num_kv_pages_per_block=num_kv_pages_per_blocks,
            num_queries_per_block=num_queries_per_blocks,
            vmem_limit_bytes=min(
                decode_tuned.vmem_limit_bytes, mixed_tuned.vmem_limit_bytes
            ),
            decode_batch_size=decode_tuned.decode_batch_size,
            mixed_q_split=envs.MIXED_Q_SPLIT or mixed_tuned.q_split,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            use_causal_mask=use_causal_mask,
            return_lse=return_lse,
        )
        out, new_cache = results[0], results[1]

        # tpu-inference kernel returns out in head-major (N, T, D) layout:
        # [num_heads, num_tokens, head_dim]. Transpose back to (T, N, D).
        out = out.transpose((1, 0, 2))
        if return_lse:
            return out, new_cache, results[2]

        return out, new_cache

    results = jax.jit(
        shard_map.shard_map(
            _mla_ragged_paged_attention,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_rep=False,
        )
    )(
        q_TNA,
        q_rope_TNH,
        k_SA,
        k_rope_SH,
        kv_cache,
        md.seq_lens,
        md.block_tables,
        md.query_start_loc,
        md.request_distribution,
    )
    output_TNA, kv_cache = results[0], results[1]
    if return_lse:
        return kv_cache, output_TNA, results[2]
    return kv_cache, output_TNA


def sparse_mla_cache_partition_spec(
    dcp_size: int = 1, dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME
) -> P:
    """Partition spec of a sparse MLA layer's nope and rope caches.

    Replicated without DCP; under DCP, each rank holds its position shard
    along `dcp_axis_name`. Every `shard_map` that writes these caches with
    `sparse_mla_write_kv_shard` uses it for both caches.
    """
    return P(dcp_axis_name) if dcp_size > 1 else P(None)


def sparse_mla_write_kv_shard(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    dcp_size: int = 1,
    interleave_size: int = 1,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
) -> tuple[jax.Array, jax.Array]:
    """Write one step's latents into this shard's nope and rope caches.

    Runs inside a `shard_map` body whose caches are partitioned with
    `sparse_mla_cache_partition_spec(dcp_size)` and whose latents and
    metadata are replicated. Under DCP, the rank comes from `cp_rank_as_data`
    and each rank keeps only the rows it owns.

    Returns the updated `(kv_cache_nope, kv_cache_rope)`.
    """
    if dcp_size > 1:
        dcp_rank = streamindex_topk.cp_rank_as_data(dcp_axis_name, dcp_size)
        return update_sparse_mla_kv_cache_dcp(
            kv_cache_nope,
            kv_cache_rope,
            kv_c_normed,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp_rank,
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
        )
    return update_sparse_mla_kv_cache(
        kv_cache_nope,
        kv_cache_rope,
        kv_c_normed,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        nope_spec=nope_spec,
        rope_spec=rope_spec,
    )


def sparse_mla_write_unified_kv_shard(
    kv_cache: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    spec: SparseMLAKVCacheSpec,
    dcp_size: int = 1,
    interleave_size: int = 1,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
) -> jax.Array:
    """Write NOPE+ROPE latents into a unified SparseCore shard in one scatter."""
    if dcp_size > 1:
        dcp_rank = streamindex_topk.cp_rank_as_data(dcp_axis_name, dcp_size)
        return update_sparse_mla_unified_kv_cache_dcp(
            kv_cache,
            kv_c_normed,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp_rank,
            spec=spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
        )
    return update_sparse_mla_unified_kv_cache(
        kv_cache,
        kv_c_normed,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        spec=spec,
    )


def sparse_mla_attention_unified(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array | None,
    k_pe: jax.Array | None,
    kv_cache: jax.Array,
    topk_indices: jax.Array | None,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    skip_kv_update: bool = False,
    return_lse: bool = False,
    window_size: int | None = None,
) -> tuple[jax.Array, ...]:
    """Sharded wrapper for sparse MLA over a unified 576B SparseCore KV cache.

    Supports optional ``skip_kv_update=True`` (read-only Bank A), ``window_size``
    (causal sliding-window indices computed from ``_row_positions`` for Bank B),
    and ``return_lse=True`` (returns per-(token, head) f32 LSE alongside output).
    """
    assert spec.cache_type is KVCacheType.UNIFIED
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    if not skip_kv_update:
        assert kv_c_normed is not None and k_pe is not None
    if window_size is None:
        assert topk_indices is not None

    cache_spec = sparse_mla_cache_partition_spec()
    kv_c_arg = (
        kv_c_normed
        if kv_c_normed is not None
        else jnp.zeros((1, lkv_dim), dtype=ql_nope.dtype)
    )
    k_pe_arg = k_pe if k_pe is not None else jnp.zeros((1, rope_dim), dtype=q_pe.dtype)
    topk_arg = (
        topk_indices if topk_indices is not None else jnp.zeros((1, 1), dtype=jnp.int32)
    )
    in_specs = (
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        cache_spec,  # kv_cache (unified)
        P(None),  # topk_indices
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
    )
    if skip_kv_update and return_lse:
        out_specs: tuple[Any, ...] = (
            P(None, None, None),  # attn output
            P(None, None),  # lse
        )
    elif return_lse:
        out_specs = (
            P(None, None, None),  # attn output
            P(None, None),  # lse
            cache_spec,  # updated unified cache
        )
    elif skip_kv_update:
        out_specs = (P(None, None, None),)
    else:
        out_specs = (
            P(None, None, None),  # attn output
            cache_spec,  # updated unified cache
        )

    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    chunk_kwargs = {
        **sparse_mla_chunk_kwargs(),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    use_union_prefill = (
        envs.TPU_SPARSE_MLA_UNION_PREFILL
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and topk_indices is not None
        and sparse_mla_union_kernel.supports_union_prefill(
            ql_nope,
            q_pe,
            topk_indices,
            cache_layout=cache_layout,
            window_size=window_size,
            min_tokens=envs.TPU_SPARSE_MLA_UNION_MIN_TOKENS,
            chunk_q=envs.TPU_SPARSE_MLA_UNION_CHUNK_Q,
        )
    )
    if (
        window_size is None
        and tune_glm52
        and sparsecore_gather_ring
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and topk_indices is not None
        and _matches_glm52_mla_bucket(ql_nope, q_pe, topk_indices, tokens=1024)
    ):
        chunk_kwargs["gather_and_attention_chunk_size"] = 128
        split_q = True

    # Compute (or trace-reuse across shared-indexer layers) the union plan
    # outside shard_map so all layers sharing the same topk_indices tracer
    # execute `sc_mla_union_bitset` once per full-indexer anchor.
    # When the dynamic runtime gate (`max_mean_u > 0`) is enabled:
    # - pass `min_tokens` so decode steps running inside a large compiled bucket
    #   (e.g. `compile_sizes=[1024]` with `token_end <= 16`) short-circuit
    #   `sc_mla_union_bitset` in ~5 us with zero HBM/bitset work;
    # - disable the TC `lax.sort` cap-overflow fallback so mixed decode+prefill
    #   chunks with `u_lens > u_cap` route directly to `gcz_128` via `use_union_rt`
    #   (~1.5 ms instead of ~27.5 ms TC sort).
    union_plan_arg: Any = None
    if use_union_prefill:
        assert topk_indices is not None
        use_rt_gate = envs.TPU_SPARSE_MLA_UNION_MAX_MEAN_U > 0
        union_plan_arg = sparse_mla_union_kernel.prepare_union_plan_for_step(
            topk_indices,
            block_tables,
            query_start_loc,
            request_distribution,
            page_size=kv_cache.shape[1] * 8 // 9,
            total_num_pages=kv_cache.shape[0],
            chunk_q=envs.TPU_SPARSE_MLA_UNION_CHUNK_Q,
            fallback_on_overflow=not use_rt_gate,
            min_tokens=(envs.TPU_SPARSE_MLA_UNION_MIN_TOKENS if use_rt_gate else 0),
        )
        in_specs = (
            *in_specs,
            sparse_mla_union_kernel.UnionPlan(
                P(None), P(None), P(None), P(None), P(None)
            ),
        )

    def _local(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache,
        topk_idx,
        seq_lens_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
        *extra_args,
    ):
        if not skip_kv_update:
            kv_cache = sparse_mla_write_unified_kv_shard(
                kv_cache,
                kv_c_normed,
                k_pe,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                spec=spec,
            )
        if use_union_prefill:
            plan_ = extra_args[0]
            max_mean_u = envs.TPU_SPARSE_MLA_UNION_MAX_MEAN_U
            # Prevent XLA from hoisting `kv_cache.reshape(-1, 144)` across the
            # `lax.cond` boundary after `scatter_unified`: keeping the 3D
            # `[num_pages, page_words, 128]` shape on the conditional tuple
            # preserves exact 128-minor tiling and eliminates a 10.8 ms/layer
            # 3.26 GB KV-cache re-tiling copy on Cycle 0.
            kv_cache_read = (
                jax.lax.optimization_barrier(kv_cache)
                if (not skip_kv_update and max_mean_u > 0)
                else kv_cache
            )

            def _run_union_branch():
                res_u = sparse_mla_union_kernel.sparse_mla_union_prefill(
                    ql_nope,
                    q_pe,
                    kv_cache_read,
                    None,
                    topk_idx,
                    block_tables_,
                    query_start_loc_,
                    request_distribution_,
                    union_plan=plan_,
                    sm_scale=sm_scale or 1.0,
                    k_scale=dequant_scale,
                    return_lse=return_lse,
                    cache_layout=cache_layout,
                    chunk_q=envs.TPU_SPARSE_MLA_UNION_CHUNK_Q,
                    u_tile=envs.TPU_SPARSE_MLA_UNION_U_TILE,
                    kv_block=envs.TPU_SPARSE_MLA_UNION_KV_BLOCK,
                    compute_mode=envs.TPU_SPARSE_MLA_UNION_COMPUTE_MODE,
                    sparsecore_gather_ring_slots=chunk_kwargs[
                        "sparsecore_gather_ring_slots"
                    ],
                )
                if return_lse:
                    out_u, lse_u = res_u
                    return out_u[..., :lkv_dim], lse_u
                return cast(jax.Array, res_u)[..., :lkv_dim]

            def _run_fallback_branch():
                tk_fb = topk_idx
                owns_fb = None
                if return_lse:
                    owns_fb = jnp.any(tk_fb >= 0, axis=-1)
                    tk_fb = tk_fb.at[:, 0].set(
                        jnp.where(owns_fb, tk_fb[:, 0], jnp.int32(0))
                    )
                if split_q:
                    q_fb, sk_fb = (
                        ql_nope,
                        {
                            "q_pe": q_pe,
                            **({"lse_lane_dense": True} if return_lse else {}),
                        },
                    )
                else:
                    q_fb, sk_fb = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
                res_fb = sparse_mla_ragged_paged_attention(
                    q_fb,
                    kv_cache_read,
                    None,
                    tk_fb,
                    block_tables_,
                    query_start_loc_,
                    request_distribution_,
                    sm_scale=sm_scale or 1.0,
                    k_scale=dequant_scale,
                    return_lse=return_lse,
                    cache_layout=cache_layout,
                    **chunk_kwargs,
                    **sk_fb,
                )
                if return_lse:
                    out_fb, lse_fb = res_fb
                    assert owns_fb is not None
                    lse_fb = jnp.where(owns_fb[:, None], lse_fb, -jnp.inf)
                    return out_fb[..., :lkv_dim], lse_fb
                return cast(jax.Array, res_fb)[..., :lkv_dim]

            if max_mean_u > 0:
                sg_spans = jnp.maximum(
                    plan_.sg_ends - plan_.sg_starts, jnp.int32(0)
                ).astype(jnp.float32)
                live_sgs = jnp.maximum(
                    jnp.sum((sg_spans > 0.0).astype(jnp.float32)), jnp.float32(1.0)
                )
                mean_live_sg_u = jnp.sum(sg_spans) / live_sgs
                token_end_ = query_start_loc_[request_distribution_[2]]
                no_overflow = jnp.max(plan_.u_lens) <= jnp.int32(plan_.u_phys.shape[1])
                use_union_rt = (
                    (token_end_ >= jnp.int32(envs.TPU_SPARSE_MLA_UNION_MIN_TOKENS))
                    & no_overflow
                    & (mean_live_sg_u <= jnp.float32(max_mean_u))
                )
                res_gated = jax.lax.cond(
                    use_union_rt,
                    _run_union_branch,
                    _run_fallback_branch,
                )
            else:
                res_gated = _run_union_branch()

            if return_lse:
                out_slice, lse = res_gated
                return (
                    (out_slice, lse) if skip_kv_update else (out_slice, lse, kv_cache)
                )
            out_slice = cast(jax.Array, res_gated)
            return (out_slice,) if skip_kv_update else (out_slice, kv_cache)
        if window_size is not None:
            topk_idx = kv_cache_utils.build_causal_window_indices(
                ql_nope.shape[0], seq_lens_, query_start_loc_, window_size
            )
        owns = None
        if return_lse:
            owns = jnp.any(topk_idx >= 0, axis=-1)
            topk_idx = topk_idx.at[:, 0].set(
                jnp.where(owns, topk_idx[:, 0], jnp.int32(0))
            )
        if split_q:
            q, split_kwargs = (
                ql_nope,
                {"q_pe": q_pe, **({"lse_lane_dense": True} if return_lse else {})},
            )
        else:
            q, split_kwargs = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
        res = sparse_mla_ragged_paged_attention(
            q,
            kv_cache,
            None,
            topk_idx,
            block_tables_,
            query_start_loc_,
            request_distribution_,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            return_lse=return_lse,
            cache_layout=cache_layout,
            **chunk_kwargs,
            **split_kwargs,
        )
        if return_lse:
            output, lse = res
            assert owns is not None
            lse = jnp.where(owns[:, None], lse, -jnp.inf)
            out_slice = output[..., :lkv_dim]
            return (out_slice, lse) if skip_kv_update else (out_slice, lse, kv_cache)
        out_slice = res[..., :lkv_dim]
        return (out_slice,) if skip_kv_update else (out_slice, kv_cache)

    call_args: tuple[Any, ...] = (
        ql_nope,
        q_pe,
        kv_c_arg,
        k_pe_arg,
        kv_cache,
        topk_arg,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )
    if use_union_prefill:
        call_args = (*call_args, union_plan_arg)
    results = jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(*call_args)
    if skip_kv_update and return_lse:
        output, lse = results
        return output, lse
    if return_lse:
        output, lse, new_kv_cache = results
        return new_kv_cache, output, lse
    if skip_kv_update:
        (output,) = results
        return (output,)
    output, new_kv_cache = results
    return new_kv_cache, output


def sparse_mla_window_lse_merge_unified(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    prefix_out: jax.Array,
    prefix_lse: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    window_size: int = 128,
    return_lse: bool = False,
    merge_enabled: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Fused Bank B SWA-``window_size`` attention + online LSE merge over a
    unified 576B SparseCore KV cache.

    Scatters the current chunk's latents into ``kv_cache`` first so the donated
    KV buffer flows through a strictly linear SSA chain (preventing XLA
    CopyInsertion from cloning the multi-GB KV cache when a raw parameter forks
    into concurrent SparseCore scatter and gather custom-calls), then gathers
    ONLY the ``<= window_size - 1`` cached prefix tokens per active sequence
    (strictly ``< prefix_len``, disjoint from the newly written slots) and
    attends directly over ``(kv_c_normed, k_pe)`` for the current chunk.
    Eliminates ``[T, H, 640]`` Q concat, per-token Bank B SC gather, and
    separate ``merge_attn_lse_pair`` HBM round-trips.
    """
    assert spec.cache_type is KVCacheType.UNIFIED
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )

    cache_spec = sparse_mla_cache_partition_spec()
    merge_arg = (
        jnp.asarray(merge_enabled, jnp.bool_)
        if merge_enabled is not None
        else jnp.asarray(True, jnp.bool_)
    )
    in_specs = (
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        cache_spec,  # kv_cache (unified)
        P(None, None, None),  # prefix_out
        P(None, None),  # prefix_lse
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
        P(),  # merge_enabled
    )
    out_specs: tuple[Any, ...] = (
        (P(None, None, None), P(None, None), cache_spec)
        if return_lse
        else (P(None, None, None), cache_spec)
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT

    def _local(
        ql_nope_,
        q_pe_,
        kv_c_normed_,
        k_pe_,
        kv_cache_,
        prefix_out_,
        prefix_lse_,
        seq_lens_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
        merge_enabled_,
    ):
        # Write the new chunk into kv_cache BEFORE the SWA prefix gather so the
        # donated KV buffer stays on a strictly linear SSA chain
        # (``kv_cache_ -> scatter -> swa_window_merge``). Forking ``kv_cache_``
        # into concurrent SC gather and SC scatter custom-calls breaks input
        # donation on large 106L graphs and forces XLA CopyInsertion to clone
        # the full ~1.8 GiB KV buffer at both input and output. Prefix gather
        # only reads positions ``< prefix_len``, which are disjoint from the
        # ``[prefix_len, seq_len)`` slots written by scatter.
        new_kv_cache = sparse_mla_write_unified_kv_shard(
            kv_cache_,
            kv_c_normed_,
            k_pe_,
            seq_lens_,
            block_tables_,
            query_start_loc_,
            spec=spec,
        )
        merged = swa_window_merge.sparse_mla_swa_window_lse_merge(
            ql_nope_,
            q_pe_,
            kv_c_normed_,
            k_pe_,
            new_kv_cache,
            None,
            prefix_out_,
            prefix_lse_,
            seq_lens_,
            block_tables_,
            query_start_loc_,
            request_distribution_,
            window_size=window_size,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            cache_layout=cache_layout,
            return_lse=return_lse,
            merge_enabled=merge_enabled_,
        )
        if return_lse:
            merged_out, merged_lse = cast(tuple[jax.Array, jax.Array], merged)
            return merged_out, merged_lse, new_kv_cache
        return cast(jax.Array, merged), new_kv_cache

    results = jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache,
        prefix_out,
        prefix_lse,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        merge_arg,
    )
    if return_lse:
        merged_out, merged_lse, new_kv_cache = results
        return new_kv_cache, merged_out, merged_lse
    merged_out, new_kv_cache = results
    return new_kv_cache, merged_out


def sparse_mla_attention_dcp_unified(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array | None,
    k_pe: jax.Array | None,
    kv_cache: jax.Array,
    local_topk_indices: jax.Array,
    seq_lens: jax.Array | None,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    skip_kv_update: bool = False,
) -> tuple[jax.Array, ...]:
    """DCP sparse MLA attention over a unified 576B SparseCore KV cache shard."""
    assert spec.cache_type is KVCacheType.UNIFIED
    if dcp_size <= 1:
        raise ValueError(
            f"sparse_mla_attention_dcp_unified requires dcp_size > 1, got {dcp_size}"
        )
    if dcp_axis_name not in mesh.axis_names or mesh.shape[dcp_axis_name] != dcp_size:
        raise ValueError(
            f"dcp_size={dcp_size} does not match mesh axis {dcp_axis_name!r} "
            f"in {mesh.shape}"
        )
    num_tokens = ql_nope.shape[0]
    if local_topk_indices.shape[0] != dcp_size * num_tokens:
        raise ValueError(
            f"expected {dcp_size * num_tokens} local_topk_indices rows, got "
            f"{local_topk_indices.shape[0]}"
        )
    if not skip_kv_update:
        assert kv_c_normed is not None and k_pe is not None and seq_lens is not None

    replicated_3d = P(None, None, None)
    cache_spec = sparse_mla_cache_partition_spec(dcp_size, dcp_axis_name)
    kv_c_arg = (
        kv_c_normed
        if kv_c_normed is not None
        else jnp.zeros((1, ql_nope.shape[-1]), dtype=ql_nope.dtype)
    )
    k_pe_arg = (
        k_pe if k_pe is not None else jnp.zeros((1, q_pe.shape[-1]), dtype=q_pe.dtype)
    )
    seq_lens_arg = (
        seq_lens if seq_lens is not None else jnp.zeros((1,), dtype=jnp.int32)
    )
    in_specs = (
        replicated_3d,
        replicated_3d,
        P(None, None),
        P(None, None),
        cache_spec,
        P(dcp_axis_name, None),
        P(None),
        P(None),
        P(None),
        P(None),
    )
    out_specs: tuple[Any, ...] = (
        (
            P(dcp_axis_name, None, None),
            P(dcp_axis_name, None),
        )
        if skip_kv_update
        else (
            cache_spec,
            P(dcp_axis_name, None, None),
            P(dcp_axis_name, None),
        )
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    gather_kwargs = _sparse_mla_gather_kwargs(sparsecore_gather_ring)

    def _local(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache,
        topk_idx,
        seq_lens_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
    ):
        if not skip_kv_update:
            kv_cache = sparse_mla_write_unified_kv_shard(
                kv_cache,
                kv_c_normed,
                k_pe,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                spec=spec,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                dcp_axis_name=dcp_axis_name,
            )
        owns = jnp.any(topk_idx >= 0, axis=-1)
        topk_idx = topk_idx.at[:, 0].set(jnp.where(owns, topk_idx[:, 0], jnp.int32(0)))
        tune_decode = (
            tune_glm52
            and sparsecore_gather_ring
            and not envs.TPU_DCP_MLA_TOPK_CAP
            and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
            and dcp_size == 2
            and interleave_size == 4
            and _matches_glm52_mla_bucket(ql_nope, q_pe, topk_idx, tokens=48)
        )
        if split_q or tune_decode:
            q, split_kwargs = ql_nope, {"q_pe": q_pe, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
        topk_cap = envs.TPU_DCP_MLA_TOPK_CAP
        if not (topk_cap and topk_idx.shape[-1] > topk_cap):
            topk_cap = None
        chunk_kwargs = (
            {"gather_and_attention_chunk_size": envs.TPU_DCP_MLA_TOPK_CAP_CHUNK}
            if topk_cap
            else sparse_mla_chunk_kwargs()
        )
        if tune_decode:
            chunk_kwargs = {"attention_kernel_batch_size": 8}
        local_block_tables = jnp.mod(block_tables_, jnp.int32(spec.num_pages))
        output, lse = sparse_mla_kernel.sparse_ragged_paged_attention(
            q,
            kv_cache,
            None,
            topk_idx,
            local_block_tables,
            query_start_loc_,
            request_distribution_,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            return_lse=True,
            cache_layout=cache_layout,
            topk_cap=topk_cap,
            use_live_rows=tune_decode,
            **chunk_kwargs,
            **gather_kwargs,
            **split_kwargs,
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        out_slice = output[..., : ql_nope.shape[-1]]
        if skip_kv_update:
            return (out_slice, lse)
        return (kv_cache, out_slice, lse)

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_c_arg,
        k_pe_arg,
        kv_cache,
        local_topk_indices,
        seq_lens_arg,
        block_tables,
        query_start_loc,
        request_distribution,
    )


def sparse_mla_pcp_write_split_unified(
    kv_cache: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    restore_idx: jax.Array,
    split_seq_lens: jax.Array,
    split_block_tables: jax.Array,
    split_query_start_loc: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    *,
    dcp_size: int,
    pcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
) -> jax.Array:
    """PCP manager unified split write."""
    from vllm_torchtpu.layers.core import pcp_workspace as ws

    cache_spec = sparse_mla_cache_partition_spec(dcp_size, dcp_axis_name)
    sharded = P(dcp_axis_name)
    replicated = P()
    in_specs = (
        cache_spec,
        sharded,
        sharded,
        replicated,
        replicated,
        replicated,
        replicated,
    )
    out_specs = cache_spec

    def _local(
        kv_cache,
        kv_c_normed,
        k_pe,
        restore_idx_,
        split_seq_lens_,
        split_block_tables_,
        split_qsl_,
    ):
        gather = functools.partial(
            ws.pcp_gather_rows, dcp_axis_name=dcp_axis_name, pcp_size=pcp_size
        )
        return sparse_mla_write_unified_kv_shard(
            kv_cache,
            gather(kv_c_normed, restore_idx_),
            gather(k_pe, restore_idx_),
            split_seq_lens_,
            split_block_tables_,
            split_qsl_,
            spec=spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            dcp_axis_name=dcp_axis_name,
        )

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        kv_cache,
        kv_c_normed,
        k_pe,
        restore_idx,
        split_seq_lens,
        split_block_tables,
        split_query_start_loc,
    )


def sparse_mla_attention_pcp_prefill_unified(
    kv_cache: jax.Array,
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
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    chunk_pages: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
) -> jax.Array:
    """PCP manager split-prefill attention over a unified 576B SparseCore cache."""
    from vllm_torchtpu.layers.core import pcp_workspace as ws

    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    sharded = P(dcp_axis_name)
    replicated = P()
    in_specs = (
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
    )
    out_specs = sharded

    def _local(
        kv_cache,
        ql_nope,
        q_pe,
        topk_idx,
        split_block_tables_,
        ws_req_,
        ws_vpage_,
        ws_page_offset_,
        qsl_,
        rd_,
        num_split_,
        ws_used_pages_,
    ):
        num_tokens, num_heads, lkv_dim = ql_nope.shape

        def run(cache):
            pages = ws.workspace_pages(
                split_block_tables_,
                split_block_tables_.shape[0],
                ws_req_,
                ws_vpage_,
                spec.num_pages,
            )
            coords = ws.topk_workspace_coords(
                topk_idx,
                qsl_,
                ws_page_offset_,
                qsl_[rd_[2]],
                page_size=spec.page_size,
                dcp_size=dcp_size,
                interleave=interleave_size,
            )
            ws_idx = ws.remap_topk_chunked(
                coords,
                chunk_pages=chunk_pages,
                page_size=spec.page_size,
                dcp_size=dcp_size,
            )
            num_ws_chunks = ws_req_.shape[0] // chunk_pages
            rows_per_chunk = dcp_size * chunk_pages
            ws_rows = num_ws_chunks * rows_per_chunk

            def gather_body(c, buf):
                chunk_ids = jax.lax.dynamic_slice_in_dim(
                    pages, c * chunk_pages, chunk_pages
                )
                g_kv = ws.gather_workspace(cache, chunk_ids, axis_name=dcp_axis_name)
                at = c * rows_per_chunk
                return jax.lax.dynamic_update_slice_in_dim(
                    buf, g_kv.reshape(-1, *g_kv.shape[2:]), at, axis=0
                )

            num_chunks = (ws_used_pages_[0] + chunk_pages - 1) // chunk_pages
            init = jnp.zeros((ws_rows, *cache.shape[1:]), cache.dtype)
            ws_kv = jax.lax.fori_loop(0, num_chunks, gather_body, init)

            q = jnp.concatenate([ql_nope, q_pe], axis=-1)
            output = sparse_mla_kernel.sparse_ragged_paged_attention(
                q,
                ws_kv,
                None,
                ws_idx,
                None,
                qsl_,
                rd_,
                sm_scale=sm_scale or 1.0,
                k_scale=dequant_scale,
                cache_layout=cache_layout,
                **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
            )
            return output[..., :lkv_dim].astype(ql_nope.dtype)

        def skip(cache):
            del cache
            return jnp.zeros((num_tokens, num_heads, lkv_dim), ql_nope.dtype)

        return jax.lax.cond(num_split_[0] > 0, run, skip, kv_cache)

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        kv_cache,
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
    )


def sparse_mla_attention(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array | None,
    k_pe: jax.Array | None,
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    topk_indices: jax.Array | None,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    allow_masked_dense: bool = False,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    skip_kv_update: bool = False,
    return_lse: bool = False,
    window_size: int | None = None,
) -> tuple[jax.Array, ...]:
    """Sharded wrapper for the GLM-5.2 sparse (DSA) MLA Pallas kernel.

    Args:
      ql_nope: Query nope latents (`[num_tokens, num_heads, lkv_dim]`).
      q_pe: Decoupled RoPE query components (`[num_tokens, num_heads, rope_dim]`).
      kv_c_normed: This step's compressed KV latents (`[num_tokens, lkv_dim]`).
      k_pe: Decoupled RoPE keys (`[num_tokens, rope_dim]`).
      kv_cache_nope: Paged nope cache, shaped and typed by `nope_spec`.
      kv_cache_rope: Paged rope cache, shaped and typed by `rope_spec`.
      topk_indices: Indexer output specifying tokens to gather (`[num_tokens, topk]`).
      seq_lens: Per-sequence total KV length including the tokens being inserted
        in this step (`[num_seqs]`).
      block_tables: Flattened per-sequence-padded page table
        (`[num_seqs * pages_per_seq]`).
      query_start_loc: Cumulative new-token counts (`[num_seqs + 1]`).
      request_distribution: Tensor of (decode_end, prefill_end, num_seqs)
        indexing bounds.
      mesh: Target sharding mesh.
      nope_spec: Layout descriptor the nope cache was allocated from.
      rope_spec: Layout descriptor the rope cache was allocated from.
      sm_scale: Softmax temperature scale.
      k_scale: Dequantization scale for fp8 keys.
      allow_masked_dense: Whether masked-dense routing admitted this layer
        (`kernels.mla.dispatch.admit_layer`). A static Python bool; when false
        the layer compiles only the original sparse call.
      sparsecore_gather_ring: Whether the SparseCore KV gather uses its DMA
        ring; false serves it with the nested `emit_pipeline` gather.

    Returns:
      A tuple containing:
        - The updated `kv_cache_nope`.
        - The updated `kv_cache_rope`.
        - The sparse attention output (`[num_tokens, num_heads, lkv_dim]`).

    Contract notes:
      * With `TPU_MLA_SPARSE_SPLIT_Q=0`, the kernel takes a single
        concatenated `q` of shape (T, N, nope+rope) in token-major order;
        when `TPU_MLA_SPARSE_SPLIT_Q=1`, `ql_nope` and `q_pe` are passed
        separately if `supports_split_q(ql_nope, q_pe)` holds (packed
        per-device heads and `lkv_dim % 128 == 0`), and otherwise fall back
        to the concatenated path with a `warning_once`. (Note: layers routed
        through `mla_dispatch.attention_from_parts` under `allow_masked_dense`
        do not call this wrapper and still concatenate `[ql_nope, q_pe]`.)
      * If unset, tune_glm52 enables split Q on the supported prefill bucket.
      * `q` must be bf16 (pre-quantization): the kernel dequantizes the
        gathered KV to bf16 and has no q-scale plumbing.
      * Fused KV-cache insert: writes current step's `kv_c_normed` and `k_pe`
        into `kv_cache` before SparseCore gather execution.
      * Per-token kv_lens derive from the "-1" tail padding in
        `topk_indices`; every token must have at least one valid entry.
    """
    # Both gather implementations move 512 NoPE bytes and one padded
    # 128-byte RoPE row per token; other head dims do not fit their address
    # arithmetic.
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "dsa_gather used in the sparse MLA kernel needs the fp8 nope "
        f"head dimension to be {word_bytes * lane_bytes} and the fp8 "
        f"rope head dimension to be {lane_bytes // 2}, got {lkv_dim}+"
        f"{rope_dim}"
    )
    if not skip_kv_update:
        assert kv_c_normed is not None and k_pe is not None
    if window_size is None:
        assert topk_indices is not None

    cache_spec = sparse_mla_cache_partition_spec()
    kv_c_arg = (
        kv_c_normed
        if kv_c_normed is not None
        else jnp.zeros((1, lkv_dim), dtype=ql_nope.dtype)
    )
    k_pe_arg = k_pe if k_pe is not None else jnp.zeros((1, rope_dim), dtype=q_pe.dtype)
    topk_arg = (
        topk_indices if topk_indices is not None else jnp.zeros((1, 1), dtype=jnp.int32)
    )
    in_specs = (
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        cache_spec,  # kv_cache_nope
        cache_spec,  # kv_cache_rope
        P(None),  # topk_indices
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
    )
    if skip_kv_update and return_lse:
        out_specs: tuple[Any, ...] = (P(None, None, None), P(None, None))
    elif return_lse:
        out_specs = (P(None, None, None), P(None, None), cache_spec, cache_spec)
    elif skip_kv_update:
        out_specs = (P(None, None, None),)
    else:
        out_specs = (
            P(None, None, None),  # attn output (T, N, D)
            cache_spec,  # updated nope cache
            cache_spec,  # updated rope cache
        )

    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    if nope_spec.layout is not rope_spec.layout:
        raise ValueError(
            "sparse MLA attention requires matching NoPE and RoPE layouts; "
            f"got {nope_spec.layout.value} and {rope_spec.layout.value}"
        )
    cache_layout = nope_spec.layout.value
    chunk_kwargs = {
        **sparse_mla_chunk_kwargs(),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    use_union_prefill = (
        envs.TPU_SPARSE_MLA_UNION_PREFILL
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and not allow_masked_dense
        and topk_indices is not None
        and sparse_mla_union_kernel.supports_union_prefill(
            ql_nope,
            q_pe,
            topk_indices,
            cache_layout=cache_layout,
            window_size=window_size,
            min_tokens=envs.TPU_SPARSE_MLA_UNION_MIN_TOKENS,
            chunk_q=envs.TPU_SPARSE_MLA_UNION_CHUNK_Q,
        )
    )
    # The non-DCP path handles the full 1024-token prefill chunk. Keep
    # explicit chunk overrides, small requests and non-ring layouts intact.
    if (
        window_size is None
        and tune_glm52
        and sparsecore_gather_ring
        and cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and topk_indices is not None
        and _matches_glm52_mla_bucket(ql_nope, q_pe, topk_indices, tokens=1024)
    ):
        chunk_kwargs["gather_and_attention_chunk_size"] = 128
        split_q = True

    union_plan_arg_split: Any = None
    if use_union_prefill:
        assert topk_indices is not None
        union_plan_arg_split = sparse_mla_union_kernel.prepare_union_plan_for_step(
            topk_indices,
            block_tables,
            query_start_loc,
            request_distribution,
            page_size=kv_cache_nope.shape[1],
            total_num_pages=kv_cache_nope.shape[0],
            chunk_q=envs.TPU_SPARSE_MLA_UNION_CHUNK_Q,
        )
        in_specs = (
            *in_specs,
            sparse_mla_union_kernel.UnionPlan(
                P(None), P(None), P(None), P(None), P(None)
            ),
        )

    def _sparse_mla_ragged_paged_attention(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache_nope,
        kv_cache_rope,
        topk_idx,
        seq_lens_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
        *extra_args,
    ):
        if not skip_kv_update:
            kv_cache_nope, kv_cache_rope = sparse_mla_write_kv_shard(
                kv_cache_nope,
                kv_cache_rope,
                kv_c_normed,
                k_pe,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                nope_spec=nope_spec,
                rope_spec=rope_spec,
            )
        if use_union_prefill:
            plan_ = extra_args[0]
            lkv_dim_u = ql_nope.shape[-1]

            def _run_union_split():
                res_u = sparse_mla_union_kernel.sparse_mla_union_prefill(
                    ql_nope,
                    q_pe,
                    kv_cache_nope,
                    kv_cache_rope,
                    topk_idx,
                    block_tables_,
                    query_start_loc_,
                    request_distribution_,
                    union_plan=plan_,
                    sm_scale=sm_scale or 1.0,
                    k_scale=dequant_scale,
                    return_lse=return_lse,
                    cache_layout=cache_layout,
                    chunk_q=envs.TPU_SPARSE_MLA_UNION_CHUNK_Q,
                    u_tile=envs.TPU_SPARSE_MLA_UNION_U_TILE,
                    kv_block=envs.TPU_SPARSE_MLA_UNION_KV_BLOCK,
                    compute_mode=envs.TPU_SPARSE_MLA_UNION_COMPUTE_MODE,
                    sparsecore_gather_ring_slots=chunk_kwargs[
                        "sparsecore_gather_ring_slots"
                    ],
                )
                if return_lse:
                    out_u, lse_u = res_u
                    return out_u[..., :lkv_dim_u], lse_u
                return cast(jax.Array, res_u)[..., :lkv_dim_u]

            def _run_fallback_split():
                tk_fb = topk_idx
                owns_fb = None
                if return_lse:
                    owns_fb = jnp.any(tk_fb >= 0, axis=-1)
                    tk_fb = tk_fb.at[:, 0].set(
                        jnp.where(owns_fb, tk_fb[:, 0], jnp.int32(0))
                    )
                if split_q:
                    q_fb, sk_fb = (
                        ql_nope,
                        {
                            "q_pe": q_pe,
                            **({"lse_lane_dense": True} if return_lse else {}),
                        },
                    )
                else:
                    q_fb, sk_fb = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
                res_fb = sparse_mla_ragged_paged_attention(
                    q_fb,
                    kv_cache_nope,
                    kv_cache_rope,
                    tk_fb,
                    block_tables_,
                    query_start_loc_,
                    request_distribution_,
                    sm_scale=sm_scale or 1.0,
                    k_scale=dequant_scale,
                    return_lse=return_lse,
                    cache_layout=cache_layout,
                    **chunk_kwargs,
                    **sk_fb,
                )
                if return_lse:
                    out_fb, lse_fb = res_fb
                    assert owns_fb is not None
                    lse_fb = jnp.where(owns_fb[:, None], lse_fb, -jnp.inf)
                    return out_fb[..., :lkv_dim_u], lse_fb
                return cast(jax.Array, res_fb)[..., :lkv_dim_u]

            max_mean_u = envs.TPU_SPARSE_MLA_UNION_MAX_MEAN_U
            if max_mean_u > 0:
                sg_spans = jnp.maximum(
                    plan_.sg_ends - plan_.sg_starts, jnp.int32(0)
                ).astype(jnp.float32)
                live_sgs = jnp.maximum(
                    jnp.sum((sg_spans > 0.0).astype(jnp.float32)), jnp.float32(1.0)
                )
                mean_live_sg_u = jnp.sum(sg_spans) / live_sgs
                token_end_ = query_start_loc_[request_distribution_[2]]
                use_union_rt = (
                    token_end_ >= jnp.int32(envs.TPU_SPARSE_MLA_UNION_MIN_TOKENS)
                ) & (mean_live_sg_u <= jnp.float32(max_mean_u))
                res_gated = jax.lax.cond(
                    use_union_rt,
                    _run_union_split,
                    _run_fallback_split,
                )
            else:
                res_gated = _run_union_split()

            if return_lse:
                out_slice, lse = res_gated
                return (
                    (out_slice, lse)
                    if skip_kv_update
                    else (out_slice, lse, kv_cache_nope, kv_cache_rope)
                )
            out_slice = cast(jax.Array, res_gated)
            return (
                (out_slice,)
                if skip_kv_update
                else (out_slice, kv_cache_nope, kv_cache_rope)
            )
        if window_size is not None:
            topk_idx = kv_cache_utils.build_causal_window_indices(
                ql_nope.shape[0], seq_lens_, query_start_loc_, window_size
            )

        # Opt-in masked-dense routing builds Q inside each device branch.
        if (
            not return_lse
            and not skip_kv_update
            and window_size is None
            and allow_masked_dense
            and mla_dispatch.applies(
                ql_nope, q_pe, kv_cache_nope, kv_cache_rope, topk_idx, cache_layout
            )
        ):
            output = mla_dispatch.attention_from_parts(
                ql_nope,
                q_pe,
                kv_cache_nope,
                kv_cache_rope,
                topk_idx,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                request_distribution_,
                sm_scale=sm_scale or 1.0,
                k_scale=dequant_scale,
            )
            return output, kv_cache_nope, kv_cache_rope

        owns = None
        if return_lse:
            owns = jnp.any(topk_idx >= 0, axis=-1)
            topk_idx = topk_idx.at[:, 0].set(
                jnp.where(owns, topk_idx[:, 0], jnp.int32(0))
            )

        if split_q:
            q, split_kwargs = (
                ql_nope,
                {"q_pe": q_pe, **({"lse_lane_dense": True} if return_lse else {})},
            )
        else:
            q, split_kwargs = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
        res = sparse_mla_ragged_paged_attention(
            q,
            kv_cache_nope,
            kv_cache_rope,
            topk_idx,
            block_tables_,
            query_start_loc_,
            request_distribution_,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            return_lse=return_lse,
            cache_layout=cache_layout,
            **chunk_kwargs,
            **split_kwargs,
        )

        lkv_dim = ql_nope.shape[-1]
        if return_lse:
            output, lse = res
            assert owns is not None
            lse = jnp.where(owns[:, None], lse, -jnp.inf)
            out_slice = output[..., :lkv_dim]
            return (
                (out_slice, lse)
                if skip_kv_update
                else (out_slice, lse, kv_cache_nope, kv_cache_rope)
            )
        # On the concat path, the kernel's output is lkv_dim + rope_dim wide
        # (on the split-q path it is already lkv_dim wide); drop any rope tail
        # before the W_UV projection.
        out_slice = res[..., :lkv_dim]
        return (
            (out_slice,)
            if skip_kv_update
            else (out_slice, kv_cache_nope, kv_cache_rope)
        )

    split_call_args: tuple[Any, ...] = (
        ql_nope,
        q_pe,
        kv_c_arg,
        k_pe_arg,
        kv_cache_nope,
        kv_cache_rope,
        topk_arg,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )
    if use_union_prefill:
        split_call_args = (*split_call_args, union_plan_arg_split)
    results = jax.jit(
        shard_map.shard_map(
            _sparse_mla_ragged_paged_attention,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_rep=False,
        )
    )(*split_call_args)
    if skip_kv_update and return_lse:
        output, lse = results
        return output, lse
    if return_lse:
        output, lse, new_kv_cache_nope, new_kv_cache_rope = results
        return new_kv_cache_nope, new_kv_cache_rope, output, lse
    if skip_kv_update:
        (output,) = results
        return (output,)
    output, new_kv_cache_nope, new_kv_cache_rope = results
    return new_kv_cache_nope, new_kv_cache_rope, output


def sparse_mla_window_lse_merge(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    prefix_out: jax.Array,
    prefix_lse: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    window_size: int = 128,
    return_lse: bool = False,
    merge_enabled: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Fused Bank B SWA-``window_size`` attention + online LSE merge over split
    ``(nope, rope)`` sparse MLA KV caches."""
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "sparse MLA window merge requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    if nope_spec.layout is not rope_spec.layout:
        raise ValueError(
            "sparse MLA window merge requires matching NoPE and RoPE layouts; "
            f"got {nope_spec.layout.value} and {rope_spec.layout.value}"
        )

    cache_spec = sparse_mla_cache_partition_spec()
    merge_arg = (
        jnp.asarray(merge_enabled, jnp.bool_)
        if merge_enabled is not None
        else jnp.asarray(True, jnp.bool_)
    )
    in_specs = (
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        cache_spec,  # kv_cache_nope
        cache_spec,  # kv_cache_rope
        P(None, None, None),  # prefix_out
        P(None, None),  # prefix_lse
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
        P(),  # merge_enabled
    )
    out_specs: tuple[Any, ...] = (
        (P(None, None, None), P(None, None), cache_spec, cache_spec)
        if return_lse
        else (P(None, None, None), cache_spec, cache_spec)
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = nope_spec.layout.value

    def _local(
        ql_nope_,
        q_pe_,
        kv_c_normed_,
        k_pe_,
        kv_cache_nope_,
        kv_cache_rope_,
        prefix_out_,
        prefix_lse_,
        seq_lens_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
        merge_enabled_,
    ):
        # Keep donated split KV caches on a strictly linear SSA chain
        # (scatter -> swa_window_merge) so XLA CopyInsertion never clones the
        # full KV buffers on multi-layer graphs.
        new_nope, new_rope = sparse_mla_write_kv_shard(
            kv_cache_nope_,
            kv_cache_rope_,
            kv_c_normed_,
            k_pe_,
            seq_lens_,
            block_tables_,
            query_start_loc_,
            nope_spec=nope_spec,
            rope_spec=rope_spec,
        )
        merged = swa_window_merge.sparse_mla_swa_window_lse_merge(
            ql_nope_,
            q_pe_,
            kv_c_normed_,
            k_pe_,
            new_nope,
            new_rope,
            prefix_out_,
            prefix_lse_,
            seq_lens_,
            block_tables_,
            query_start_loc_,
            request_distribution_,
            window_size=window_size,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            cache_layout=cache_layout,
            return_lse=return_lse,
            merge_enabled=merge_enabled_,
        )
        if return_lse:
            merged_out, merged_lse = cast(tuple[jax.Array, jax.Array], merged)
            return merged_out, merged_lse, new_nope, new_rope
        return cast(jax.Array, merged), new_nope, new_rope

    results = jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache_nope,
        kv_cache_rope,
        prefix_out,
        prefix_lse,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        merge_arg,
    )
    if return_lse:
        merged_out, merged_lse, new_nope, new_rope = results
        return new_nope, new_rope, merged_out, merged_lse
    merged_out, new_nope, new_rope = results
    return new_nope, new_rope, merged_out


def sparse_mla_attention_dcp(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array | None,
    k_pe: jax.Array | None,
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    local_topk_indices: jax.Array,
    seq_lens: jax.Array | None,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    skip_kv_update: bool = False,
) -> tuple[jax.Array, ...]:
    """Sparse MLA attention over a DCP position-sharded latent cache.

    Args:
      ql_nope, q_pe: replicated queries, `[num_tokens, num_heads, *]`.
      kv_c_normed, k_pe: this step's latents, replicated and identical on every
        rank; the write mask, not the data, is what differs per rank.
      kv_cache_nope, kv_cache_rope: this rank's position shards.
      local_topk_indices: `streamindex_topk_dcp` output -- this rank's slice of
        every token's global top-k, already in *rank-local* cache coordinates,
        `-1` padded, sharded over `dcp_axis_name` with a global leading
        dimension of `dcp_size * num_tokens`.
      seq_lens, block_tables, query_start_loc, request_distribution: global
        sequence coordinates, replicated. `block_tables` holds virtual page
        ordinals, resolved per rank exactly as on the indexer side.
      dcp_size, interleave_size: the shard layout.
      sparsecore_gather_ring: as in `sparse_mla_attention`.

    Returns:
      `(kv_cache_nope, kv_cache_rope, output, lse)`. `output` is
      `[dcp_size * num_tokens, num_heads, lkv_dim]` and `lse` is
      `[dcp_size * num_tokens, num_heads]`, both sharded over `dcp_axis_name`
      and both *partial*: they must go through the log-sum-exp merge above
      before `W_UV`. `lse` is `-inf` wherever a rank owns none of a token's
      top-k, which is what makes that merge a plain softmax with no separate
      count channel.
    """
    if dcp_size <= 1:
        raise ValueError(
            f"sparse_mla_attention_dcp requires dcp_size > 1, got {dcp_size}; "
            "use sparse_mla_attention for the unsharded case."
        )
    if dcp_axis_name not in mesh.axis_names:
        raise ValueError(
            f"dcp_size={dcp_size} requires a mesh with a "
            f"{dcp_axis_name!r} axis, got {mesh.axis_names}."
        )
    if mesh.shape[dcp_axis_name] != dcp_size:
        raise ValueError(
            f"dcp_size={dcp_size} does not match mesh axis "
            f"{dcp_axis_name!r} of size {mesh.shape[dcp_axis_name]}."
        )
    num_tokens = ql_nope.shape[0]
    if local_topk_indices.shape[0] != dcp_size * num_tokens:
        raise ValueError(
            "local_topk_indices must carry one row per (rank, token): "
            f"expected {dcp_size * num_tokens} rows for {num_tokens} tokens "
            f"at dcp_size={dcp_size}, got {local_topk_indices.shape[0]}."
        )

    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "dsa_gather used in the sparse MLA kernel needs the fp8 nope "
        f"head dimension to be {word_bytes * lane_bytes} and the fp8 "
        f"rope head dimension to be {lane_bytes // 2}, got {lkv_dim}+"
        f"{rope_dim}"
    )
    if not skip_kv_update:
        assert kv_c_normed is not None and k_pe is not None and seq_lens is not None
    kv_c_arg = (
        kv_c_normed
        if kv_c_normed is not None
        else jnp.zeros((1, lkv_dim), dtype=ql_nope.dtype)
    )
    k_pe_arg = k_pe if k_pe is not None else jnp.zeros((1, rope_dim), dtype=q_pe.dtype)
    seq_lens_arg = (
        seq_lens if seq_lens is not None else jnp.zeros((1,), dtype=jnp.int32)
    )

    replicated_3d = P(None, None, None)
    cache_spec = sparse_mla_cache_partition_spec(dcp_size, dcp_axis_name)
    in_specs = (
        replicated_3d,  # ql_nope
        replicated_3d,  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        cache_spec,  # kv_cache_nope
        cache_spec,  # kv_cache_rope
        P(dcp_axis_name, None),  # local_topk_indices
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
    )
    out_specs: tuple[Any, ...] = (
        (
            P(dcp_axis_name, None, None),  # partial output
            P(dcp_axis_name, None),  # partial lse
        )
        if skip_kv_update
        else (
            cache_spec,  # nope cache shard
            cache_spec,  # rope cache shard
            P(dcp_axis_name, None, None),  # partial output
            P(dcp_axis_name, None),  # partial lse
        )
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    # One cache_layout below governs both caches, so they must agree.
    if nope_spec.layout is not rope_spec.layout:
        raise ValueError(
            "sparse MLA attention requires matching NoPE and RoPE layouts; "
            f"got {nope_spec.layout.value} and {rope_spec.layout.value}"
        )
    cache_layout = nope_spec.layout.value
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    gather_kwargs = _sparse_mla_gather_kwargs(sparsecore_gather_ring)

    def _local(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        kv_cache_nope,
        kv_cache_rope,
        topk_idx,
        seq_lens_,
        block_tables_,
        query_start_loc_,
        request_distribution_,
    ):
        if not skip_kv_update:
            kv_cache_nope, kv_cache_rope = sparse_mla_write_kv_shard(
                kv_cache_nope,
                kv_cache_rope,
                kv_c_normed,
                k_pe,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                nope_spec=nope_spec,
                rope_spec=rope_spec,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                dcp_axis_name=dcp_axis_name,
            )

        # A rank owning none of a token's top-k still has to be handed one
        # valid entry: the kernel derives `kv_len` from the `-1` tail and
        # requires `kv_len >= 1`. Position 0 always exists, so it is the
        # cheapest dummy; the softmax it produces is real but meaningless, and
        # `owns` below is what keeps it out of the merge.
        owns = jnp.any(topk_idx >= 0, axis=-1)
        topk_idx = topk_idx.at[:, 0].set(jnp.where(owns, topk_idx[:, 0], jnp.int32(0)))

        # Split q: the kernel joins q_nope and q_pe in VMEM (no padded
        # [T, H, 640] concat). The merge below needs the lse, so it also comes
        # out lane-dense as f32[T, H] rather than f32[T, H, 1].
        # Only specialize the validated DCP verify shape. Keep explicit chunks,
        # capped attention and non-ring gather on their configured paths.
        tune_decode = (
            tune_glm52
            and sparsecore_gather_ring
            and cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT
            and not envs.TPU_DCP_MLA_TOPK_CAP
            and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
            and dcp_size == 2
            and interleave_size == 4
            and _matches_glm52_mla_bucket(ql_nope, q_pe, topk_idx, tokens=48)
        )
        if split_q or tune_decode:
            q, split_kwargs = ql_nope, {"q_pe": q_pe, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
        # The capped path (and its chunk) applies only where the kernel takes
        # it: SparseCore caches and a top-k wider than the cap.
        topk_cap = envs.TPU_DCP_MLA_TOPK_CAP
        if not (
            topk_cap
            and cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT
            and topk_idx.shape[-1] > topk_cap
        ):
            topk_cap = None
        chunk_kwargs = (
            {"gather_and_attention_chunk_size": envs.TPU_DCP_MLA_TOPK_CAP_CHUNK}
            if topk_cap
            else sparse_mla_chunk_kwargs()
        )
        if tune_decode:
            chunk_kwargs = {"attention_kernel_batch_size": 8}
        # Virtual page ordinal -> physical block in this rank's own shard, the
        # same resolution the scatter above and `streamindex_topk_dcp` use.
        local_block_tables = jnp.mod(block_tables_, jnp.int32(nope_spec.num_pages))
        output, lse = sparse_mla_kernel.sparse_ragged_paged_attention(
            q,
            kv_cache_nope,
            kv_cache_rope,
            topk_idx,
            local_block_tables,
            query_start_loc_,
            request_distribution_,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            return_lse=True,
            # The kernel defaults to tensorcore; the caches follow the spec.
            cache_layout=cache_layout,
            # Ranks own ~topk/dcp of each row: a static top-k width with an
            # exact in-kernel overflow pass for the rows that need more.
            topk_cap=topk_cap,
            use_live_rows=tune_decode,
            **chunk_kwargs,
            **gather_kwargs,
            **split_kwargs,
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        # Drop the rope tail: only the nope part is the MLA value (P @ latent).
        out_slice = output[..., : ql_nope.shape[-1]]
        if skip_kv_update:
            return (out_slice, lse)
        return (kv_cache_nope, kv_cache_rope, out_slice, lse)

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        kv_c_arg,
        k_pe_arg,
        kv_cache_nope,
        kv_cache_rope,
        local_topk_indices,
        seq_lens_arg,
        block_tables,
        query_start_loc,
        request_distribution,
    )


def sparse_mla_pcp_write_split(
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    restore_idx: jax.Array,
    split_seq_lens: jax.Array,
    split_block_tables: jax.Array,
    split_query_start_loc: jax.Array,
    mesh: Mesh,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    *,
    dcp_size: int,
    pcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
) -> tuple[jax.Array, jax.Array]:
    """PCP manager: write the step's split prefill rows into the DCP shards.

    PCP-gathers the split rows' latents and writes the positions this rank
    owns. Runs before every cache reader of the layer, so XLA never copies
    the cache. No `lax.cond`: with no split prefill every row is dropped as
    padding, and a cond result would force a rope cache relayout every step.

    Returns the updated `(kv_cache_nope, kv_cache_rope)`.
    """
    from vllm_torchtpu.layers.core import pcp_workspace as ws

    # The same cache layout and DCP write step as `sparse_mla_attention_dcp`,
    # which writes rows into these caches in the same step.
    cache_spec = sparse_mla_cache_partition_spec(dcp_size, dcp_axis_name)
    sharded = P(dcp_axis_name)
    replicated = P()
    in_specs = (
        cache_spec,  # kv_cache_nope
        cache_spec,  # kv_cache_rope
        sharded,  # kv_c_normed
        sharded,  # k_pe
        replicated,  # restore_idx
        replicated,  # split_seq_lens
        replicated,  # split_block_tables
        replicated,  # split_query_start_loc
    )
    out_specs = (cache_spec, cache_spec)

    def _local(
        kv_cache_nope,
        kv_cache_rope,
        kv_c_normed,
        k_pe,
        restore_idx_,
        split_seq_lens_,
        split_block_tables_,
        split_qsl_,
    ):
        gather = functools.partial(
            ws.pcp_gather_rows, dcp_axis_name=dcp_axis_name, pcp_size=pcp_size
        )
        return sparse_mla_write_kv_shard(
            kv_cache_nope,
            kv_cache_rope,
            gather(kv_c_normed, restore_idx_),
            gather(k_pe, restore_idx_),
            split_seq_lens_,
            split_block_tables_,
            split_qsl_,
            nope_spec=nope_spec,
            rope_spec=rope_spec,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            dcp_axis_name=dcp_axis_name,
        )

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        kv_cache_nope,
        kv_cache_rope,
        kv_c_normed,
        k_pe,
        restore_idx,
        split_seq_lens,
        split_block_tables,
        split_query_start_loc,
    )


def sparse_mla_attention_pcp_prefill(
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
    mesh: Mesh,
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    chunk_pages: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
) -> jax.Array:
    """PCP manager sparse MLA for the split prefill rows (read-only).

    Under `lax.cond(num_split_reqs > 0)`, gathers the split requests' KV into
    a fixed-size workspace, `chunk_pages` pages per DCP all-gather and only as
    many chunks as in use, then attends the local queries' top-k (global
    positions) over it in one call.

    `sparsecore_gather_ring` is as in `sparse_mla_attention`.

    Returns `[local_tokens, local_heads, lkv_dim]`; zeros when nothing is split.
    """
    from vllm_torchtpu.layers.core import pcp_workspace as ws

    if nope_spec.layout is not rope_spec.layout:
        raise ValueError(
            "sparse MLA attention requires matching NoPE and RoPE layouts; "
            f"got {nope_spec.layout.value} and {rope_spec.layout.value}"
        )
    cache_layout = nope_spec.layout.value
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    sharded = P(dcp_axis_name)
    replicated = P()
    in_specs = (
        sharded,  # kv_cache_nope
        sharded,  # kv_cache_rope
        sharded,  # ql_nope
        sharded,  # q_pe
        sharded,  # topk_indices
        replicated,  # split_block_tables: [num_split_seqs, pages]
        replicated,  # ws_req
        replicated,  # ws_vpage
        sharded,  # ws_page_offset
        sharded,  # query_start_loc
        sharded,  # request_distribution
        replicated,  # num_split_reqs
        replicated,  # ws_used_pages
    )
    out_specs = sharded

    def _local(
        kv_cache_nope,
        kv_cache_rope,
        ql_nope,
        q_pe,
        topk_idx,
        split_block_tables_,
        ws_req_,
        ws_vpage_,
        ws_page_offset_,
        qsl_,
        rd_,
        num_split_,
        ws_used_pages_,
    ):
        num_tokens, num_heads, lkv_dim = ql_nope.shape

        def run(caches):
            nope, rope = caches
            pages = ws.workspace_pages(
                split_block_tables_,
                split_block_tables_.shape[0],
                ws_req_,
                ws_vpage_,
                nope_spec.num_pages,
            )
            coords = ws.topk_workspace_coords(
                topk_idx,
                qsl_,
                ws_page_offset_,
                qsl_[rd_[2]],
                page_size=nope_spec.page_size,
                dcp_size=dcp_size,
                interleave=interleave_size,
            )
            ws_idx = ws.remap_topk_chunked(
                coords,
                chunk_pages=chunk_pages,
                page_size=nope_spec.page_size,
                dcp_size=dcp_size,
            )

            # Gather only the chunks in use, then attend once (no merge).
            # Workspace pages: [chunk, dcp, chunk_pages]
            num_ws_chunks = ws_req_.shape[0] // chunk_pages
            rows_per_chunk = dcp_size * chunk_pages
            ws_rows = num_ws_chunks * rows_per_chunk

            def gather_body(c, bufs):
                buf_nope, buf_rope = bufs
                chunk_ids = jax.lax.dynamic_slice_in_dim(
                    pages, c * chunk_pages, chunk_pages
                )
                g_nope = ws.gather_workspace(nope, chunk_ids, axis_name=dcp_axis_name)
                g_rope = ws.gather_workspace(rope, chunk_ids, axis_name=dcp_axis_name)
                at = c * rows_per_chunk
                buf_nope = jax.lax.dynamic_update_slice_in_dim(
                    buf_nope, g_nope.reshape(-1, *g_nope.shape[2:]), at, axis=0
                )
                buf_rope = jax.lax.dynamic_update_slice_in_dim(
                    buf_rope, g_rope.reshape(-1, *g_rope.shape[2:]), at, axis=0
                )
                return buf_nope, buf_rope

            num_chunks = (ws_used_pages_[0] + chunk_pages - 1) // chunk_pages
            # TODO: This line zero entire workspace, we should benchmark
            # if this time-consuming.
            init = (
                jnp.zeros((ws_rows, *nope.shape[1:]), nope.dtype),
                jnp.zeros((ws_rows, *rope.shape[1:]), rope.dtype),
            )
            ws_nope, ws_rope = jax.lax.fori_loop(0, num_chunks, gather_body, init)

            q = jnp.concatenate([ql_nope, q_pe], axis=-1)
            output = sparse_mla_kernel.sparse_ragged_paged_attention(
                q,
                ws_nope,
                ws_rope,
                ws_idx,
                None,
                qsl_,
                rd_,
                sm_scale=sm_scale or 1.0,
                k_scale=dequant_scale,
                cache_layout=cache_layout,
                **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
            )
            # Drop the rope tail: only the nope part is the MLA value.
            return output[..., :lkv_dim].astype(ql_nope.dtype)

        def skip(caches):
            del caches
            return jnp.zeros((num_tokens, num_heads, lkv_dim), ql_nope.dtype)

        return jax.lax.cond(
            num_split_[0] > 0, run, skip, (kv_cache_nope, kv_cache_rope)
        )

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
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
    )
