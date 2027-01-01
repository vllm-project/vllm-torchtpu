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
from dataclasses import replace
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
import vllm_torchtpu.kernels.mla.sparse.dual_bank_decode as sparse_mla_dual_bank_decode
import vllm_torchtpu.kernels.mla.sparse.kernel as sparse_mla_kernel
import vllm_torchtpu.kernels.mla.sparse.tuned_block_sizes as sparse_mla_tuning
import vllm_torchtpu.kernels.mla.sparse.window_compact as sparse_mla_window_compact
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
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
    update_sparse_mla_kv_cache,
    update_sparse_mla_kv_cache_dcp,
    update_sparse_mla_unified_kv_cache,
    update_sparse_mla_unified_kv_cache_dcp,
)
from vllm_torchtpu.kernels.mla.v2.tuned_params import (
    TuningKey,
    get_decode_tuned_params,
    get_tuned_params,
)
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
    kv_update_only: bool = False,
):
    """Shards along KV heads.

    `chunk_prefill_size` enables the fixed-length PREFILL stage of RPA v3 (and
    of the hd64 kernel for head_dim 64) for the requests in [distribution[0],
    distribution[1]); each must hold exactly that many query tokens. When it
    is None, RPA v3 skips those requests and the hd64 kernel runs them as
    MIXED.

    `kv_update_only` writes the new K/V into the cache and skips the attention;
    the returned output is unspecified. Only RPA v3 has this mode.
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
    if kv_update_only and (use_hd64 or rpa_func is not ragged_paged_attention):
        # TODO: add kv_update_only to the hd64 and batched RPA kernels.
        raise NotImplementedError(
            "kv_update_only is only implemented in the RPA v3 kernel with "
            "head_dim != 64; run a normal attention call to write the K/V."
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
    if kv_update_only:
        block_kwargs["kv_update_only"] = True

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
    kv_update_only: bool = False,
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
        kv_update_only=kv_update_only,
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
        decode_tuned = get_decode_tuned_params(
            replace(mixed_key, case="batched_decode"), decode_key
        )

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
    num_seqs: jax.Array | int | None = None,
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
            num_seqs=num_seqs,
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
        num_seqs=num_seqs,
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


def _isolate_read_only_gather(
    ql_nope: jax.Array, topk_idx: jax.Array
) -> tuple[jax.Array, jax.Array]:
    # Tie the prefix indices to this cycle's query. Otherwise CSE can reuse
    # the writer's gather and keep every layer's output live across cycles.
    # Leave the KV pool out of the barrier to preserve in-place updates.
    return jax.lax.optimization_barrier((ql_nope, topk_idx))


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
    allow_compact_window: bool = False,
    return_gathered_kv: bool = False,
    prior: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, ...]:
    """Sharded wrapper for sparse MLA over a unified 576B SparseCore KV cache.

    Supports optional ``skip_kv_update=True`` (read-only Bank A), ``window_size``
    (causal sliding-window indices computed from ``_row_positions`` for Bank B),
    ``return_lse=True`` (returns per-(token, head) f32 LSE alongside output),
    ``return_gathered_kv=True`` (exports gathered NOPE/ROPE HBM buffers and
    raw per-token valid Top-K counts for Cycle-1 prefix reuse), and
    ``prior=(prior_out, prior_lse)`` (fuses Bank A + Bank B online-softmax merge
    directly inside the compact SWA-128 Pallas kernel, or merges in JAX on the
    fallback/non-compact path).
    """
    assert spec.cache_type is KVCacheType.UNIFIED
    if return_gathered_kv and (
        skip_kv_update or return_lse or window_size is not None or prior is not None
    ):
        raise ValueError(
            "return_gathered_kv in sparse_mla_attention_unified is only "
            "supported for Cycle-0 full-prefix writes"
        )
    if prior is not None and (skip_kv_update or window_size is None):
        raise ValueError(
            "prior in sparse_mla_attention_unified requires window_size "
            "and skip_kv_update=False"
        )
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
    in_specs: tuple[Any, ...] = (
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
    if prior is not None:
        in_specs = (*in_specs, P(None, None, None), P(None, None))
    if return_gathered_kv:
        out_specs: tuple[Any, ...] = (
            P(None, None, None),  # attn output
            cache_spec,  # updated unified cache
            *([P(None, None, None)] * GATHERED_KV_SLOTS),  # nope_slots[0..7]
            *([P(None, None, None)] * GATHERED_KV_SLOTS),  # rope_slots[0..7]
            P(None),  # raw_kv_lens
        )
    elif skip_kv_update and return_lse:
        out_specs = (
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
    chunk_kwargs: dict[str, Any] = {
        **sparse_mla_chunk_kwargs(),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    if (
        window_size is None
        and tune_glm52
        and sparsecore_gather_ring
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and topk_indices is not None
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
    ):
        blocks = sparse_mla_tuning.unified_prefill_blocks(
            ql_nope, q_pe, topk_indices.shape
        )
        if blocks:
            chunk_kwargs.update(blocks)
            split_q = True

    effective_sm_scale = sm_scale or 1.0
    allow_compact_swa128 = (
        allow_compact_window and spec.layout is KVCacheLayout.SPARSECORE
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
        *prior_args,
    ):
        local_prior = (prior_args[0], prior_args[1]) if prior is not None else None

        def _default_path(
            c,
            q_n,
            q_r,
            k_c,
            k_r,
            s_len,
            b_tab,
            q_loc,
            r_dist,
            *,
            do_kv_update: bool = not skip_kv_update,
            return_updated_cache: bool = not skip_kv_update,
            apply_prior: bool = local_prior is not None,
        ):
            local_kv_cache = c
            local_topk_idx = topk_idx
            need_lse = return_lse or local_prior is not None
            if do_kv_update:
                local_kv_cache = sparse_mla_write_unified_kv_shard(
                    local_kv_cache,
                    k_c,
                    k_r,
                    s_len,
                    b_tab,
                    q_loc,
                    spec=spec,
                )
            if window_size is not None:
                local_topk_idx = kv_cache_utils.build_causal_window_indices(
                    q_n.shape[0], s_len, q_loc, window_size
                )
            elif skip_kv_update:
                q_n, local_topk_idx = _isolate_read_only_gather(q_n, local_topk_idx)
            raw_kv_lens = (
                jnp.sum(local_topk_idx >= 0, axis=-1).astype(jnp.int32)
                if return_gathered_kv
                else None
            )
            owns = None
            if need_lse:
                owns = jnp.any(local_topk_idx >= 0, axis=-1)
                local_topk_idx = local_topk_idx.at[:, 0].set(
                    jnp.where(owns, local_topk_idx[:, 0], jnp.int32(0))
                )
            if split_q:
                q, split_kwargs = (
                    q_n,
                    {"q_pe": q_r, **({"lse_lane_dense": True} if need_lse else {})},
                )
            else:
                q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
            res = sparse_mla_ragged_paged_attention(
                q,
                local_kv_cache,
                None,
                local_topk_idx,
                b_tab,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=need_lse,
                cache_layout=cache_layout,
                return_gathered_kv=return_gathered_kv,
                **chunk_kwargs,
                **split_kwargs,
            )
            if return_gathered_kv:
                output, nope_chunks, rope_chunks = cast(
                    tuple[
                        jax.Array,
                        tuple[jax.Array, ...],
                        tuple[jax.Array, ...],
                    ],
                    res,
                )
                assert raw_kv_lens is not None
                nope_slots, rope_slots = _pack_gathered_kv_slots(
                    nope_chunks, rope_chunks, q_n.shape[0]
                )
                out_slice = output[..., :lkv_dim]
                return (
                    out_slice,
                    local_kv_cache,
                    *nope_slots,
                    *rope_slots,
                    raw_kv_lens,
                )
            if need_lse:
                output, lse = res
                assert owns is not None
                lse = jnp.where(owns[:, None], lse, -jnp.inf)
                out_slice = output[..., :lkv_dim]
                if apply_prior:
                    assert local_prior is not None
                    out_slice, lse = sparse_mla_window_compact.merge_attn_lse_pair_jax(
                        local_prior[0], local_prior[1], out_slice, lse
                    )
                if return_lse or not apply_prior:
                    return (
                        (out_slice, lse, local_kv_cache)
                        if return_updated_cache
                        else (out_slice, lse)
                    )
                return (
                    (out_slice, local_kv_cache)
                    if return_updated_cache
                    else (out_slice,)
                )
            out_slice = res[..., :lkv_dim]
            return (out_slice, local_kv_cache) if return_updated_cache else (out_slice,)

        if allow_compact_swa128 and sparse_mla_window_compact.can_use_compact_swa128(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache,
            seq_lens_,
            block_tables_,
            query_start_loc_,
            request_distribution_,
            page_size=spec.page_size,
            window_size=window_size,
            skip_kv_update=skip_kv_update,
            return_lse=return_lse,
            dequant_scale=dequant_scale,
            sm_scale=effective_sm_scale,
            dcp_size=mesh.shape.get(streamindex_topk.DCP_AXIS_NAME, 1),
            prior=local_prior,
        ):
            # Both branches execute the identical KV shard scatter. Hoisting it
            # outside jax.lax.cond donates kv_cache in place and avoids a full
            # conditional output buffer copy of the KV pool in XLA HLO.
            updated_cache = sparse_mla_write_unified_kv_shard(
                kv_cache,
                kv_c_normed,
                k_pe,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                spec=spec,
            )
            return sparse_mla_window_compact.compact_swa128_with_fallback(
                updated_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                request_distribution_,
                write_fn=None,
                fallback_fn=lambda c, q_n, q_r, k_c, k_r, s_len, b_tab, q_loc, r_dist: (
                    _default_path(
                        c,
                        q_n,
                        q_r,
                        k_c,
                        k_r,
                        s_len,
                        b_tab,
                        q_loc,
                        r_dist,
                        do_kv_update=False,
                        return_updated_cache=False,
                        apply_prior=False,
                    )
                ),
                sm_scale=effective_sm_scale,
                prior=local_prior,
                return_lse=return_lse,
            )
        return _default_path(
            kv_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            seq_lens_,
            block_tables_,
            query_start_loc_,
            request_distribution_,
        )

    results = jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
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
        *(prior if prior is not None else ()),
    )
    if return_gathered_kv:
        output = results[0]
        new_kv_cache = results[1]
        nope_slots = tuple(results[2 : 2 + GATHERED_KV_SLOTS])
        rope_slots = tuple(results[2 + GATHERED_KV_SLOTS : 2 + 2 * GATHERED_KV_SLOTS])
        raw_kv_lens = results[-1]
        return new_kv_cache, output, nope_slots, rope_slots, raw_kv_lens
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
    return_gathered_kv: bool = False,
) -> tuple[jax.Array, ...]:
    """DCP sparse MLA attention over a unified 576B SparseCore KV cache shard."""
    assert spec.cache_type is KVCacheType.UNIFIED
    if return_gathered_kv and skip_kv_update:
        raise ValueError(
            "return_gathered_kv in sparse_mla_attention_dcp_unified requires "
            "skip_kv_update=False"
        )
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
    if return_gathered_kv:
        out_specs: tuple[Any, ...] = (
            cache_spec,
            P(dcp_axis_name, None, None),
            P(dcp_axis_name, None),
            P(dcp_axis_name, None, None),
            P(dcp_axis_name, None, None),
            P(dcp_axis_name),
        )
    elif skip_kv_update:
        out_specs = (
            P(dcp_axis_name, None, None),
            P(dcp_axis_name, None),
        )
    else:
        out_specs = (
            cache_spec,
            P(dcp_axis_name, None, None),
            P(dcp_axis_name, None),
        )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    gather_kwargs: dict[str, Any] = _sparse_mla_gather_kwargs(sparsecore_gather_ring)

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
        else:
            ql_nope, topk_idx = _isolate_read_only_gather(ql_nope, topk_idx)
        raw_kv_lens = (
            jnp.sum(topk_idx >= 0, axis=-1).astype(jnp.int32)
            if return_gathered_kv
            else None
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
        topk_cap = None if return_gathered_kv else envs.TPU_DCP_MLA_TOPK_CAP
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
        res = sparse_mla_kernel.sparse_ragged_paged_attention(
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
            return_gathered_kv=return_gathered_kv,
            **chunk_kwargs,
            **gather_kwargs,
            **split_kwargs,
        )
        if return_gathered_kv:
            output, lse, nope_chunks, rope_chunks = cast(
                tuple[
                    jax.Array,
                    jax.Array,
                    tuple[jax.Array, ...],
                    tuple[jax.Array, ...],
                ],
                res,
            )
            assert raw_kv_lens is not None
            gathered_nope = (
                nope_chunks[0]
                if len(nope_chunks) == 1
                else jnp.concatenate(nope_chunks, axis=0)
            )
            gathered_rope = (
                rope_chunks[0]
                if len(rope_chunks) == 1
                else jnp.concatenate(rope_chunks, axis=0)
            )
            lse = jnp.where(owns[:, None], lse, -jnp.inf)
            out_slice = output[..., : ql_nope.shape[-1]]
            return (
                kv_cache,
                out_slice,
                lse,
                gathered_nope,
                gathered_rope,
                raw_kv_lens,
            )
        output, lse = res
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


GATHERED_KV_SLOTS = 8


def _pack_gathered_kv_slots(
    nope_chunks: tuple[jax.Array, ...],
    rope_chunks: tuple[jax.Array, ...],
    num_tokens: int,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Pack gathered NOPE/ROPE chunks into 8 fixed-rank ``[num_tokens, ...]`` slots.

    For the 1024-token 8x128 prefill bucket, each ``[128, topk, 128]`` chunk is
    reshaped directly to ``[1024, topk // 8, 128]`` — an aligned ``(8, 128)``
    zero-copy XLA bitcast that keeps ``shape[0] == num_tokens`` for vLLM's
    dynamic-batch ``IntermediateTensors`` contract while avoiding a 1.25 GiB
    ``jnp.concatenate`` copy.
    """
    topk = nope_chunks[0].shape[1]
    rope_rows = rope_chunks[0].shape[1]
    if (
        num_tokens % GATHERED_KV_SLOTS != 0
        or topk % GATHERED_KV_SLOTS != 0
        or rope_rows % GATHERED_KV_SLOTS != 0
    ):
        raise ValueError(
            f"Gathered-KV slot packing requires num_tokens ({num_tokens}), "
            f"topk ({topk}) and rope_rows ({rope_rows}) divisible by "
            f"{GATHERED_KV_SLOTS}"
        )
    step = num_tokens // GATHERED_KV_SLOTS
    if len(nope_chunks) == GATHERED_KV_SLOTS and all(
        c.shape[0] == step for c in nope_chunks
    ):
        return (
            tuple(
                c.reshape(num_tokens, topk // GATHERED_KV_SLOTS, 128)
                for c in nope_chunks
            ),
            tuple(
                c.reshape(num_tokens, rope_rows // GATHERED_KV_SLOTS, 128)
                for c in rope_chunks
            ),
        )
    full_nope = (
        nope_chunks[0]
        if len(nope_chunks) == 1
        else jnp.concatenate(nope_chunks, axis=0)
    )
    full_rope = (
        rope_chunks[0]
        if len(rope_chunks) == 1
        else jnp.concatenate(rope_chunks, axis=0)
    )
    return (
        tuple(
            full_nope[i * step : (i + 1) * step].reshape(
                num_tokens, topk // GATHERED_KV_SLOTS, 128
            )
            for i in range(GATHERED_KV_SLOTS)
        ),
        tuple(
            full_rope[i * step : (i + 1) * step].reshape(
                num_tokens, rope_rows // GATHERED_KV_SLOTS, 128
            )
            for i in range(GATHERED_KV_SLOTS)
        ),
    )


def _unpack_gathered_kv_slots(
    nope_slots: tuple[jax.Array, ...],
    rope_slots: tuple[jax.Array, ...],
    chunk_size: int,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Unpack 8 ``[num_tokens, ...]`` slots back into per-chunk NOPE/ROPE buffers."""
    if len(nope_slots) != GATHERED_KV_SLOTS or len(rope_slots) != GATHERED_KV_SLOTS:
        raise ValueError(
            f"Expected {GATHERED_KV_SLOTS} nope/rope slots, got "
            f"{len(nope_slots)} and {len(rope_slots)}"
        )
    num_tokens = nope_slots[0].shape[0]
    topk = nope_slots[0].shape[1] * GATHERED_KV_SLOTS
    rope_rows = rope_slots[0].shape[1] * GATHERED_KV_SLOTS
    num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    if num_chunks == GATHERED_KV_SLOTS and num_tokens == GATHERED_KV_SLOTS * chunk_size:
        return (
            tuple(s.reshape(chunk_size, topk, 128) for s in nope_slots),
            tuple(s.reshape(chunk_size, rope_rows, 128) for s in rope_slots),
        )
    step = num_tokens // GATHERED_KV_SLOTS
    full_nope = jnp.concatenate(
        [s.reshape(step, topk, 128) for s in nope_slots], axis=0
    )
    full_rope = jnp.concatenate(
        [s.reshape(step, rope_rows, 128) for s in rope_slots], axis=0
    )
    if num_chunks == 1:
        return (full_nope,), (full_rope,)
    return (
        tuple(
            full_nope[i * chunk_size : min((i + 1) * chunk_size, num_tokens)]
            for i in range(num_chunks)
        ),
        tuple(
            full_rope[i * chunk_size : min((i + 1) * chunk_size, num_tokens)]
            for i in range(num_chunks)
        ),
    )


def sparse_mla_from_gathered_kv(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    gathered_nope_slots: tuple[jax.Array, ...] | jax.Array,
    gathered_rope_slots: tuple[jax.Array, ...] | jax.Array,
    raw_kv_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    preserve_q: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Cycle-1 Bank A sparse MLA consuming Cycle-0's HBM-cached gathered KV."""
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    slot_mode = isinstance(gathered_nope_slots, tuple)
    if slot_mode:
        assert isinstance(gathered_rope_slots, tuple)
        if (
            len(gathered_nope_slots) != GATHERED_KV_SLOTS
            or len(gathered_rope_slots) != GATHERED_KV_SLOTS
        ):
            raise ValueError(
                f"Expected {GATHERED_KV_SLOTS} gathered NOPE/ROPE slots, got "
                f"{len(gathered_nope_slots)} and {len(gathered_rope_slots)}"
            )
        topk = gathered_nope_slots[0].shape[1] * GATHERED_KV_SLOTS
        in_specs: tuple[Any, ...] = (
            P(None, None, None),  # ql_nope
            P(None, None, None),  # q_pe
            P(None),  # raw_kv_lens
            P(None),  # query_start_loc
            P(None),  # request_distribution
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
        )
    else:
        assert not isinstance(gathered_rope_slots, tuple)
        topk = gathered_nope_slots.shape[1]
        in_specs = (
            P(None, None, None),  # ql_nope
            P(None, None, None),  # q_pe
            P(None),  # raw_kv_lens
            P(None),  # query_start_loc
            P(None),  # request_distribution
            P(None, None, None),  # gathered_nope
            P(None, None, None),  # gathered_rope
        )
    out_specs = (
        P(None, None, None),  # attn output
        P(None, None),  # lse
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    chunk_kwargs: dict[str, Any] = {
        **sparse_mla_chunk_kwargs(),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    if (
        tune_glm52
        and sparsecore_gather_ring
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
    ):
        blocks = sparse_mla_tuning.unified_prefill_blocks(
            ql_nope, q_pe, (ql_nope.shape[0], topk)
        )
        if blocks:
            chunk_kwargs.update(blocks)
            split_q = True
    effective_chunk_size = int(
        chunk_kwargs.get(
            "gather_and_attention_chunk_size",
            sparse_mla_kernel.DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )
    )
    effective_sm_scale = sm_scale or 1.0

    def _local(
        q_n,
        q_r,
        kv_lens_raw,
        q_loc,
        r_dist,
        *g_buffers,
    ):
        owns = kv_lens_raw > 0
        safe_kv_lens = jnp.where(owns, kv_lens_raw, jnp.int32(1))
        if slot_mode:
            g_nope, g_rope = _unpack_gathered_kv_slots(
                g_buffers[:GATHERED_KV_SLOTS],
                g_buffers[GATHERED_KV_SLOTS:],
                effective_chunk_size,
            )
        else:
            g_nope, g_rope = g_buffers[0], g_buffers[1]
        if split_q:
            q, split_kwargs = q_n, {"q_pe": q_r, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        output, lse = cast(
            tuple[jax.Array, jax.Array],
            sparse_mla_kernel.sparse_attention_from_gathered_kv(
                q,
                g_nope,
                g_rope,
                safe_kv_lens,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                preserve_q=preserve_q,
                **chunk_kwargs,
                **split_kwargs,
            ),
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return output[..., :lkv_dim], lse

    extra_args = (
        (*gathered_nope_slots, *gathered_rope_slots)
        if isinstance(gathered_nope_slots, tuple)
        and isinstance(gathered_rope_slots, tuple)
        else (gathered_nope_slots, gathered_rope_slots)
    )
    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        raw_kv_lens,
        query_start_loc,
        request_distribution,
        *extra_args,
    )


def resolve_sparse_mla_slot_chunk_kwargs(
    ql_nope: jax.Array | Any,
    q_pe: jax.Array | Any,
    topk: int,
    *,
    num_slot_chunks: int,
    chunk_cap: int,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
) -> tuple[dict[str, Any], int, bool]:
    """Resolve consistent chunk kwargs, chunk count and split-Q for slot ops."""
    num_tokens = int(ql_nope.shape[0])
    chunk_kwargs: dict[str, Any] = {
        **sparse_mla_chunk_kwargs(),
        **_sparse_mla_gather_kwargs(sparsecore_gather_ring),
    }
    split_q = (
        _resolve_sparse_mla_split_q(ql_nope, q_pe)
        if isinstance(ql_nope, jax.Array)
        else False
    )
    if (
        tune_glm52
        and sparsecore_gather_ring
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and isinstance(ql_nope, jax.Array)
        and isinstance(q_pe, jax.Array)
        and sparse_mla_kernel.supports_split_q(ql_nope, q_pe)
    ):
        blocks = sparse_mla_tuning.unified_prefill_blocks(
            ql_nope, q_pe, (num_tokens, topk)
        )
        if blocks:
            chunk_kwargs.update(blocks)
            split_q = True
    elif (
        tune_glm52
        and sparsecore_gather_ring
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None
        and num_tokens == 1024
        and int(ql_nope.shape[1]) == 64
        and int(ql_nope.shape[2]) == 512
        and int(q_pe.shape[2]) == 64
        and topk == 2048
    ):
        chunk_kwargs.update(
            {
                "gather_and_attention_chunk_size": 128,
                "attention_kernel_batch_size": 8,
            }
        )
        split_q = True
    chunk_size = int(
        chunk_kwargs.get(
            "gather_and_attention_chunk_size",
            sparse_mla_kernel.DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
        )
    )
    num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    if num_chunks > num_slot_chunks or chunk_size > chunk_cap:
        chunk_size = min(chunk_cap, num_tokens)
        chunk_kwargs["gather_and_attention_chunk_size"] = chunk_size
        num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    if num_chunks > num_slot_chunks:
        raise ValueError(
            f"Token count {num_tokens} needs {num_chunks} chunks of {chunk_size}, "
            f"exceeding persistent slot capacity {num_slot_chunks}x{chunk_cap}"
        )
    return chunk_kwargs, num_chunks, split_q


def sparse_mla_attention_unified_into_slot(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    topk_indices: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    slot_nope_bufs: tuple[jax.Array, ...],
    slot_rope_bufs: tuple[jax.Array, ...],
    slot_lens_buf: jax.Array,
    layer_idx: int,
    chunk_cap: int,
    mesh: Mesh,
    spec: kv_cache_utils.SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    tuple[jax.Array, ...],
    tuple[jax.Array, ...],
    jax.Array,
]:
    """Cycle-0 unified sparse MLA writing gathered KV directly into a
    persistent ping-pong HBM slot without allocating dynamic per-step buffers.
    """
    if spec.cache_type is not KVCacheType.UNIFIED:
        raise ValueError(
            "sparse_mla_attention_unified_into_slot requires KVCacheType.UNIFIED"
        )
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    num_slot_chunks = len(slot_nope_bufs)
    if len(slot_rope_bufs) != num_slot_chunks:
        raise ValueError("slot_nope_bufs and slot_rope_bufs length mismatch")
    topk = int(topk_indices.shape[-1])
    chunk_kwargs, num_chunks, split_q = resolve_sparse_mla_slot_chunk_kwargs(
        ql_nope,
        q_pe,
        topk,
        num_slot_chunks=num_slot_chunks,
        chunk_cap=chunk_cap,
        sparsecore_gather_ring=sparsecore_gather_ring,
        tune_glm52=tune_glm52,
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    effective_sm_scale = sm_scale or 1.0
    cache_spec = P(None, None) if kv_cache.ndim == 2 else P(None, None, None)
    in_specs: tuple[Any, ...] = (
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        cache_spec,  # kv_cache
        P(None),  # topk_indices
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
        *([P(None, None, None)] * num_slot_chunks),
        *([P(None, None, None)] * num_slot_chunks),
        P(None, None),  # slot_lens_buf
    )
    out_specs: tuple[Any, ...] = (
        P(None, None, None),  # attn output
        cache_spec,  # updated unified cache
        *([P(None, None, None)] * num_slot_chunks),
        *([P(None, None, None)] * num_slot_chunks),
        P(None, None),  # updated slot_lens_buf
    )

    def _local(
        q_n,
        q_r,
        k_c,
        k_r,
        c,
        topk_idx,
        s_len,
        b_tab,
        q_loc,
        r_dist,
        *slot_args,
    ):
        nope_in = slot_args[:num_slot_chunks]
        rope_in = slot_args[num_slot_chunks : 2 * num_slot_chunks]
        lens_in = slot_args[-1]
        updated_cache = sparse_mla_write_unified_kv_shard(
            c,
            k_c,
            k_r,
            s_len,
            b_tab,
            q_loc,
            spec=spec,
        )
        raw_kv_lens = jnp.sum(topk_idx >= 0, axis=-1).astype(jnp.int32)
        if split_q:
            q, split_kwargs = q_n, {"q_pe": q_r}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        kv_token_offset = jnp.int32(layer_idx * chunk_cap)
        output, updated_active_nope, updated_active_rope = cast(
            tuple[jax.Array, tuple[jax.Array, ...], tuple[jax.Array, ...]],
            sparse_mla_ragged_paged_attention(
                q,
                updated_cache,
                None,
                topk_idx,
                b_tab,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=False,
                cache_layout=cache_layout,
                return_gathered_kv=True,
                out_nope_bufs=nope_in[:num_chunks],
                out_rope_bufs=rope_in[:num_chunks],
                kv_token_offset=kv_token_offset,
                **chunk_kwargs,
                **split_kwargs,
            ),
        )
        updated_nope = (*updated_active_nope, *nope_in[num_chunks:])
        updated_rope = (*updated_active_rope, *rope_in[num_chunks:])
        updated_lens = jax.lax.dynamic_update_slice(
            lens_in, raw_kv_lens[None, :], (layer_idx, 0)
        )
        return (
            output[..., :lkv_dim],
            updated_cache,
            *updated_nope,
            *updated_rope,
            updated_lens,
        )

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
        topk_indices,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        *slot_nope_bufs,
        *slot_rope_bufs,
        slot_lens_buf,
    )
    out = results[0]
    new_kv_cache = results[1]
    new_nope = tuple(results[2 : 2 + num_slot_chunks])
    new_rope = tuple(results[2 + num_slot_chunks : 2 + 2 * num_slot_chunks])
    new_lens = results[-1]
    return new_kv_cache, out, new_nope, new_rope, new_lens


def sparse_mla_from_gathered_kv_slot(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    slot_nope_bufs: tuple[jax.Array, ...],
    slot_rope_bufs: tuple[jax.Array, ...],
    slot_lens_buf: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    layer_idx: int,
    chunk_cap: int,
    mesh: Mesh,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
    preserve_q: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Cycle-1 Bank A sparse MLA reading directly from a persistent HBM slot."""
    lkv_dim, rope_dim = ql_nope.shape[-1], q_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "unified sparse MLA requires fp8 nope=512 and rope=64, "
        f"got {lkv_dim}+{rope_dim}"
    )
    num_slot_chunks = len(slot_nope_bufs)
    if len(slot_rope_bufs) != num_slot_chunks:
        raise ValueError("slot_nope_bufs and slot_rope_bufs length mismatch")
    topk = int(slot_nope_bufs[0].shape[1])
    chunk_kwargs, num_chunks, split_q = resolve_sparse_mla_slot_chunk_kwargs(
        ql_nope,
        q_pe,
        topk,
        num_slot_chunks=num_slot_chunks,
        chunk_cap=chunk_cap,
        sparsecore_gather_ring=sparsecore_gather_ring,
        tune_glm52=tune_glm52,
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    effective_sm_scale = sm_scale or 1.0
    in_specs: tuple[Any, ...] = (
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None),  # query_start_loc
        P(None),  # request_distribution
        *([P(None, None, None)] * num_chunks),
        *([P(None, None, None)] * num_chunks),
        P(None, None),  # slot_lens_buf
    )
    out_specs = (
        P(None, None, None),  # attn output
        P(None, None),  # lse
    )

    def _local(q_n, q_r, q_loc, r_dist, *slot_args):
        active_nope = slot_args[:num_chunks]
        active_rope = slot_args[num_chunks : 2 * num_chunks]
        lens_in = slot_args[-1]
        raw_kv_lens = jax.lax.dynamic_slice(lens_in, (layer_idx, 0), (1, q_n.shape[0]))[
            0
        ]
        owns = raw_kv_lens > 0
        safe_kv_lens = jnp.where(owns, raw_kv_lens, jnp.int32(1))
        if split_q:
            q, split_kwargs = q_n, {"q_pe": q_r, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        kv_token_offset = jnp.int32(layer_idx * chunk_cap)
        output, lse = cast(
            tuple[jax.Array, jax.Array],
            sparse_mla_kernel.sparse_attention_from_gathered_kv(
                q,
                active_nope,
                active_rope,
                safe_kv_lens,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                kv_token_offset=kv_token_offset,
                preserve_q=preserve_q,
                **chunk_kwargs,
                **split_kwargs,
            ),
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return output[..., :lkv_dim], lse

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        query_start_loc,
        request_distribution,
        *slot_nope_bufs[:num_chunks],
        *slot_rope_bufs[:num_chunks],
        slot_lens_buf,
    )


def sparse_mla_dcp_from_gathered_kv(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    gathered_nope: jax.Array,
    gathered_rope: jax.Array,
    raw_kv_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mesh: Mesh,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
    sparsecore_gather_ring: bool = True,
    tune_glm52: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """DCP Cycle-1 Bank A sparse MLA consuming Cycle-0's HBM-cached gathered KV."""
    if dcp_size <= 1:
        raise ValueError(
            f"sparse_mla_dcp_from_gathered_kv requires dcp_size > 1, got {dcp_size}"
        )
    if dcp_axis_name not in mesh.axis_names or mesh.shape[dcp_axis_name] != dcp_size:
        raise ValueError(
            f"dcp_size={dcp_size} does not match mesh axis {dcp_axis_name!r} "
            f"in {mesh.shape}"
        )
    num_tokens = ql_nope.shape[0]
    if gathered_nope.shape[0] != dcp_size * num_tokens:
        raise ValueError(
            f"expected {dcp_size * num_tokens} sharded gathered_nope rows, "
            f"got {gathered_nope.shape[0]}"
        )
    replicated_3d = P(None, None, None)
    in_specs = (
        replicated_3d,
        replicated_3d,
        P(dcp_axis_name, None, None),
        P(dcp_axis_name, None, None),
        P(dcp_axis_name),
        P(None),
        P(None),
    )
    out_specs = (
        P(dcp_axis_name, None, None),
        P(dcp_axis_name, None),
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    cache_layout = sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    gather_kwargs = _sparse_mla_gather_kwargs(sparsecore_gather_ring)
    has_topk_cap = bool(envs.TPU_DCP_MLA_TOPK_CAP)
    chunk_tokens_override = envs.TPU_SPARSE_MLA_CHUNK_TOKENS
    default_chunk_kwargs = sparse_mla_chunk_kwargs()
    effective_sm_scale = sm_scale or 1.0

    def _local(
        q_n,
        q_r,
        g_nope,
        g_rope,
        kv_lens_raw,
        q_loc,
        r_dist,
    ):
        owns = kv_lens_raw > 0
        safe_kv_lens = jnp.where(owns, kv_lens_raw, jnp.int32(1))
        tune_decode = (
            tune_glm52
            and sparsecore_gather_ring
            and not has_topk_cap
            and chunk_tokens_override is None
            and dcp_size == 2
            and interleave_size == 4
            and g_nope.shape[:2] == (48, 2048)
            and q_n.shape == (48, 64, 512)
            and q_r.shape == (48, 64, 64)
            and q_n.dtype == q_r.dtype == jnp.bfloat16
            and sparse_mla_kernel.supports_split_q(q_n, q_r)
        )
        if split_q or tune_decode:
            q, split_kwargs = q_n, {"q_pe": q_r, "lse_lane_dense": True}
        else:
            q, split_kwargs = jnp.concatenate([q_n, q_r], axis=-1), {}
        chunk_kwargs = (
            {"attention_kernel_batch_size": 8} if tune_decode else default_chunk_kwargs
        )
        output, lse = cast(
            tuple[jax.Array, jax.Array],
            sparse_mla_kernel.sparse_attention_from_gathered_kv(
                q,
                g_nope,
                g_rope,
                safe_kv_lens,
                q_loc,
                r_dist,
                sm_scale=effective_sm_scale,
                k_scale=dequant_scale,
                return_lse=True,
                cache_layout=cache_layout,
                use_live_rows=tune_decode,
                **chunk_kwargs,
                **gather_kwargs,
                **split_kwargs,
            ),
        )
        lse = jnp.where(owns[:, None], lse, -jnp.inf)
        return output[..., : q_n.shape[-1]], lse

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        ql_nope,
        q_pe,
        gathered_nope,
        gathered_rope,
        raw_kv_lens,
        query_start_loc,
        request_distribution,
    )


def sparse_mla_dual_bank_decode_from_gathered_kv(
    kv_cache: jax.Array,
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    gathered_nope: jax.Array | tuple[jax.Array, ...],
    gathered_rope: jax.Array | tuple[jax.Array, ...],
    raw_kv_lens: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    include_window: jax.Array,
    mesh: Mesh,
    spec: SparseMLAKVCacheSpec,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    *,
    window_size: int = 128,
    dcp_size: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused single-kernel single-softmax Cycle-1 Decode Dual-Bank attention.

    Writes Cycle-1's new KV latents into ``kv_cache`` in place, then attends
    Bank A (Cycle-0's pre-gathered prefix KV) and Bank B (causal sliding window
    of ``kv_cache``) inside one Pallas kernel with a unified online softmax.
    Works identically for ``DCP=1`` (8-slot packed or direct gathered KV) and
    ``DCP>1`` (direct gathered KV + runtime ``include_window`` predicate).
    """
    assert spec.cache_type is KVCacheType.UNIFIED
    slot_mode = isinstance(gathered_nope, tuple)
    if slot_mode:
        assert isinstance(gathered_rope, tuple)
        if (
            len(gathered_nope) != GATHERED_KV_SLOTS
            or len(gathered_rope) != GATHERED_KV_SLOTS
        ):
            raise ValueError(
                f"Expected {GATHERED_KV_SLOTS} gathered NOPE/ROPE slots, got "
                f"{len(gathered_nope)} and {len(gathered_rope)}"
            )
        g_in_specs: tuple[Any, ...] = (
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
            *([P(None, None, None)] * GATHERED_KV_SLOTS),
        )
        g_args: tuple[Any, ...] = (*gathered_nope, *gathered_rope)
    else:
        assert not isinstance(gathered_rope, tuple)
        g_in_specs = (P(None, None, None), P(None, None, None))
        g_args = (gathered_nope, gathered_rope)

    in_specs: tuple[Any, ...] = (
        P(None),  # kv_cache
        P(None, None, None),  # ql_nope
        P(None, None, None),  # q_pe
        P(None, None),  # kv_c_normed
        P(None, None),  # k_pe
        P(None),  # raw_kv_lens
        P(None),  # seq_lens
        P(None),  # block_tables
        P(None),  # query_start_loc
        P(None),  # request_distribution
        P(),  # include_window (0-d bool/i32 scalar)
        *g_in_specs,
    )
    out_specs = (
        P(None),  # updated kv_cache
        P(None, None, None),  # output
        P(None, None),  # lse
    )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    effective_sm_scale = sm_scale or 1.0
    num_tokens = int(ql_nope.shape[0])
    batch_size = 4 if num_tokens <= 16 else 8
    use_fast_rows = bool(dcp_size == 2 and not envs.TPU_DCP_MLA_TOPK_CAP)

    def _local(
        c,
        q_n,
        q_r,
        k_c,
        k_r,
        kv_lens_raw,
        s_len,
        b_tab,
        q_loc,
        r_dist,
        inc_win,
        *g_bufs,
    ):
        if slot_mode:
            nope_chunks, rope_chunks = _unpack_gathered_kv_slots(
                g_bufs[:GATHERED_KV_SLOTS],
                g_bufs[GATHERED_KV_SLOTS:],
                chunk_size=num_tokens,
            )
            g_n, g_r = nope_chunks[0], rope_chunks[0]
        else:
            g_n, g_r = g_bufs[0], g_bufs[1]
        return sparse_mla_dual_bank_decode.sparse_mla_dual_bank_decode_step(
            c,
            q_n,
            q_r,
            k_c,
            k_r,
            g_n,
            g_r,
            kv_lens_raw,
            s_len,
            b_tab,
            q_loc,
            r_dist,
            inc_win,
            spec=spec,
            sm_scale=effective_sm_scale,
            k_scale=dequant_scale,
            window_size=window_size,
            attention_kernel_batch_size=batch_size,
            use_fast_rows=use_fast_rows,
            zero_padding_rows=(dcp_size == 1),
            dcp_window_split=(dcp_size == 2 and envs.TPU_GLM_LOOP_DCP_WINDOW_SPLIT),
        )

    return jax.jit(
        shard_map.shard_map(
            _local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False
        )
    )(
        kv_cache,
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        raw_kv_lens,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        include_window,
        *g_args,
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
                num_seqs=request_distribution_[2],
            )
        if window_size is not None:
            topk_idx = kv_cache_utils.build_causal_window_indices(
                ql_nope.shape[0], seq_lens_, query_start_loc_, window_size
            )
        elif skip_kv_update:
            ql_nope, topk_idx = _isolate_read_only_gather(ql_nope, topk_idx)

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

    results = jax.jit(
        shard_map.shard_map(
            _sparse_mla_ragged_paged_attention,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_rep=False,
        )
    )(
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
                num_seqs=request_distribution_[2],
            )
        else:
            ql_nope, topk_idx = _isolate_read_only_gather(ql_nope, topk_idx)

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
