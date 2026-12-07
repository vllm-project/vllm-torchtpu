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
    SparseMLAKVCacheSpec,
    update_sparse_mla_kv_cache,
    update_sparse_mla_kv_cache_dcp,
)
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
from vllm_torchtpu.kernels.mla.v2.tuned_params import TuningKey, get_tuned_params
from vllm_torchtpu.layers.core import turboquant as tq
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


# TODO(xiangxu): merge this with sharded_paged_attention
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
            )  # TODO: @pooyam Perf check this.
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
):
    """Shards along KV heads."""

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
        if attention_chunk_size is not None:
            block_kwargs["p_block_sizes"] = _capped(rpa_default.RpaCase.PREFILL)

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
) -> tuple[jax.Array, jax.Array]:
    # T: seq_len
    # N: num_heads
    # K: num_kv_heads
    # D: hidden_size
    # H: head_dim
    # L: num_blocks
    # S: block_size

    # TODO(jevinjiang, cuiq): transpose q weight offline.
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


def _tq_rotate(x: jax.Array, tables: tq.TQTables) -> jax.Array:
    """`x @ H` over the latent dim, in `x`'s dtype (`H` is symmetric)."""
    h = jnp.asarray(tables.hadamard)
    if x.ndim == 2 and x.shape[-1] != h.shape[0]:
        x3 = x.reshape(x.shape[0], -1, h.shape[0])
        return tq.rotate(x3, h).astype(x.dtype).reshape(x.shape)
    return tq.rotate(x, h).astype(x.dtype)


def _tq_pack_sparse_mla_latent(
    kv_c_normed: jax.Array, k_pe: jax.Array, tables: tq.TQTables
) -> tuple[jax.Array, jax.Array]:
    """(`kv_c_normed`, fp8 `k_pe`) -> (`u8[T, 256]` codes, `u8[T, 66]` RoPE row).

    The codes' 64-byte blocks 1 and 2 are swapped: `pack_tokens` bands a
    256 B token into words as `[b, b+64, b+128, b+192]`, and the native gather's
    16-bit delta swap plus the TensorCore uint8 bitcast read them back as
    blocks `[0, 2, 1, 3]` -- so storing them pre-swapped yields natural order.
    """
    codes, norm_bytes = tq.quantize_mla_latent(kv_c_normed, tables)
    block = tq.MLA_TQ_NOPE_BYTES // 4
    codes = jnp.concatenate(
        [
            codes[:, :block],
            codes[:, 2 * block : 3 * block],
            codes[:, block : 2 * block],
            codes[:, 3 * block :],
        ],
        axis=-1,
    )
    assert k_pe.dtype == jnp.float8_e4m3fn, k_pe.dtype
    assert k_pe.shape[-1] == tq.MLA_TQ_NORM_BYTE_OFFSET, k_pe.shape
    rope_row = jnp.concatenate(
        [jax.lax.bitcast_convert_type(k_pe, jnp.uint8), norm_bytes], axis=-1
    )
    return codes, rope_row


def sparse_mla_attention(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    topk_indices: jax.Array,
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
    tq_tables: tq.TQTables | None = None,
    tq_prerotated: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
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
      tq_tables: TurboQuant latent tables (`tq.make_mla_latent_tables`). When
        set, `kv_c_normed` arrives unquantized and is stored as 4-bit codes
        (`nope_spec` 256 B/token, norm in the RoPE row's padding); `k_pe` is
        still fp8. Masked-dense routing is not used.
      tq_prerotated: Whether `ql_nope` has already been rotated by `W_UK_T @ H`
        and the caller's `H @ W_UV` absorbs the output unrotation.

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
      * `q` must be bf16 (pre-quantization): the kernel dequantizes the
        gathered KV to bf16 and has no q-scale plumbing.
      * Fused KV-cache insert: writes current step's `kv_c_normed` and `k_pe`
        into `kv_cache` before SparseCore gather execution.
      * Per-token kv_lens derive from the "-1" tail padding in
        `topk_indices`; every token must have at least one valid entry.
    """
    # Both gather implementations move 512 NoPE bytes (or 256 B of 4-bit codes)
    # and one padded 128-byte RoPE row per token; other head dims do not fit
    # their address arithmetic.
    lkv_dim, rope_dim = kv_c_normed.shape[-1], k_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "dsa_gather used in the sparse MLA kernel needs the fp8 nope "
        f"head dimension to be {word_bytes * lane_bytes} and the fp8 "
        f"rope head dimension to be {lane_bytes // 2}, got {lkv_dim}+"
        f"{rope_dim}"
    )
    use_tq = tq_tables is not None
    if use_tq:
        allow_masked_dense = False

    cache_spec = sparse_mla_cache_partition_spec()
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
    chunk_kwargs = sparse_mla_chunk_kwargs()
    split_q = _resolve_sparse_mla_split_q(ql_nope, q_pe)
    packed_rope_kwargs = {"packed_rope": True} if rope_spec.packed_rope else {}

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
        if tq_tables is not None:
            kv_c_normed, k_pe = _tq_pack_sparse_mla_latent(kv_c_normed, k_pe, tq_tables)
            if not tq_prerotated:
                ql_nope = _tq_rotate(ql_nope, tq_tables)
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

        # Opt-in masked-dense routing builds Q inside each device branch.
        if allow_masked_dense and mla_dispatch.applies(
            ql_nope, q_pe, kv_cache_nope, kv_cache_rope, topk_idx, cache_layout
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

        if split_q:
            q, split_kwargs = ql_nope, {"q_pe": q_pe}
        else:
            q, split_kwargs = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
        output = sparse_mla_ragged_paged_attention(
            q,
            kv_cache_nope,
            kv_cache_rope,
            topk_idx,
            block_tables_,
            query_start_loc_,
            request_distribution_,
            sm_scale=sm_scale or 1.0,
            k_scale=dequant_scale,
            cache_layout=cache_layout,
            **({"turboquant": True} if use_tq else {}),
            # TPU_SPARSE_MLA_TQ_PIPELINE: prefill / mixed buckets only.
            **(
                {"turboquant_pipeline": True}
                if use_tq
                and envs.TPU_SPARSE_MLA_TQ_PIPELINE
                and topk_idx.shape[0] > sparse_mla_kernel.FUSED_PREP_MAX_TOKENS
                else {}
            ),
            **(
                {"turboquant_fuse_qk": True}
                if use_tq
                and envs.TPU_SPARSE_MLA_TQ_FUSE_QK
                and topk_idx.shape[0] > sparse_mla_kernel.FUSED_PREP_MAX_TOKENS
                else {}
            ),
            **chunk_kwargs,
            **split_kwargs,
            **packed_rope_kwargs,
        )

        lkv_dim = ql_nope.shape[-1]
        # On the concat path, the kernel's output is lkv_dim + rope_dim wide
        # (on the split-q path it is already lkv_dim wide); drop any rope tail
        # before the W_UV projection.
        output = output[..., :lkv_dim]
        if tq_tables is not None and not tq_prerotated:
            # Values were aggregated in the rotated basis: (P c H) H = P c.
            output = _tq_rotate(output, tq_tables)
        return output, kv_cache_nope, kv_cache_rope

    output, new_kv_cache_nope, new_kv_cache_rope = jax.jit(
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
        kv_c_normed,
        k_pe,
        kv_cache_nope,
        kv_cache_rope,
        topk_indices,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )
    return new_kv_cache_nope, new_kv_cache_rope, output


def dcp_mla_topk_cap(dcp_size: int) -> int:
    """`TPU_DCP_MLA_TOPK_CAP` as it applies at `dcp_size`; 0 is uncapped.

    The default (-1) is auto: 512 from DCP8 (#1510 shipped it from DCP16 for
    GLM-5.2 AgentX; trial 4 served it at DCP8), and off below. A rank owns
    ~topk/dcp_size slots, so a cap of 512 rarely binds at DCP16, binds
    sometimes at DCP8 and overflows every row at DCP2 (~30% slower prefill
    there). An explicit value applies at any DCP size.
    """
    topk_cap = envs.TPU_DCP_MLA_TOPK_CAP
    if topk_cap < 0:
        return 512 if dcp_size >= 8 else 0
    return topk_cap


def dcp_small_chunk_gather_atoms(num_tokens: int) -> int:
    """TPU_DCP_MLA_SMALL_CHUNK_GATHER_ATOMS: the small-chunk SparseCore gather's
    atoms per batch at a bucket of `num_tokens` (static: the JAX op's shape),
    from its `T=<atoms>` entries; a bucket it does not list takes 1."""
    spec = envs.TPU_DCP_MLA_SMALL_CHUNK_GATHER_ATOMS.strip()
    for entry in filter(None, (e.strip() for e in spec.split(","))):
        tokens, _, atoms = entry.partition("=")
        if int(tokens) != num_tokens:
            continue
        if int(atoms) < 1 or num_tokens % int(atoms):
            raise ValueError(
                f"TPU_DCP_MLA_SMALL_CHUNK_GATHER_ATOMS: {entry!r} needs atoms "
                f"dividing the {num_tokens}-token bucket"
            )
        return int(atoms)
    return 1


def dcp_mixed_gather_atoms(num_tokens: int) -> int:
    """TPU_DCP_MLA_MIXED_GATHER_ATOMS: atoms per batch of the native SparseCore
    gather on mixed / prefill buckets (`num_tokens > FUSED_PREP_MAX_TOKENS`),
    setting the 32-subcore owner-round granularity (`32 * atoms * 64` tokens).

    Accepts a single positive integer (e.g. ``"4"`` or ``"8"``) applied to all
    mixed buckets, per-bucket ``"T=<atoms>,..."`` entries (e.g.
    ``"64=4,80=4,96=4,112=4,128=4"``), or a bare fallback integer combined with
    per-bucket overrides. Empty / unset keeps the kernel default (16). Decode
    buckets (`<= FUSED_PREP_MAX_TOKENS`) keep 16 here and use
    `TPU_DCP_MLA_SMALL_CHUNK_GATHER_ATOMS`.
    """
    spec = envs.TPU_DCP_MLA_MIXED_GATHER_ATOMS.strip()
    if not spec:
        return 16
    default_atoms: int | None = None
    bucket_atoms: dict[int, int] = {}
    for entry in filter(None, (e.strip() for e in spec.split(","))):
        if "=" in entry:
            tokens_s, _, atoms_s = entry.partition("=")
            try:
                tokens = int(tokens_s.strip())
                atoms = int(atoms_s.strip())
            except ValueError as exc:
                raise ValueError(
                    f"TPU_DCP_MLA_MIXED_GATHER_ATOMS: invalid entry {entry!r}"
                ) from exc
            if tokens < 1 or atoms < 1:
                raise ValueError(
                    f"TPU_DCP_MLA_MIXED_GATHER_ATOMS: {entry!r} needs positive "
                    "tokens and atoms"
                )
            if tokens in bucket_atoms:
                raise ValueError(
                    f"TPU_DCP_MLA_MIXED_GATHER_ATOMS: duplicate bucket {tokens}"
                )
            if tokens % atoms:
                raise ValueError(
                    f"TPU_DCP_MLA_MIXED_GATHER_ATOMS: {entry!r} needs atoms "
                    f"dividing the {tokens}-token bucket"
                )
            bucket_atoms[tokens] = atoms
        else:
            try:
                atoms = int(entry)
            except ValueError as exc:
                raise ValueError(
                    f"TPU_DCP_MLA_MIXED_GATHER_ATOMS: invalid entry {entry!r}"
                ) from exc
            if atoms < 1:
                raise ValueError(
                    f"TPU_DCP_MLA_MIXED_GATHER_ATOMS: atoms must be >= 1, got {atoms}"
                )
            if default_atoms is not None:
                raise ValueError(
                    f"TPU_DCP_MLA_MIXED_GATHER_ATOMS: duplicate default {entry!r}"
                )
            default_atoms = atoms
    if num_tokens <= sparse_mla_kernel.fused_prep_max_tokens(
        envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS
    ):
        return 16
    if num_tokens in bucket_atoms:
        return bucket_atoms[num_tokens]
    if default_atoms is not None:
        return default_atoms
    return 16


def dcp_gather_early_dma(num_tokens: int) -> bool:
    """Whether TPU_MLA_GATHER_EARLY_DMA applies to a DCP bucket of `num_tokens`
    tokens (up to TPU_MLA_GATHER_EARLY_DMA_MAX_TOKENS, default 32 = fused-prep
    decode buckets)."""
    max_tokens = envs.TPU_MLA_GATHER_EARLY_DMA_MAX_TOKENS
    if max_tokens < 0:
        raise ValueError(
            f"TPU_MLA_GATHER_EARLY_DMA_MAX_TOKENS must be >= 0, got {max_tokens}"
        )
    return bool(envs.TPU_MLA_GATHER_EARLY_DMA and 0 < num_tokens <= max_tokens)


def merge_pieces_min_tokens(num_tokens: int) -> int:
    """TPU_DCP_MLA_MERGE_PIECES_MIN_TOKENS, lowered to the W_UV-before-merge
    gate on buckets that take the V-space merge (`vspace_fused_applies`): a
    sliced chunk is a slow T(16,128) copy. Only with
    TPU_DCP_MLA_MERGE_PIECES_VSPACE; off, every bucket keeps the latent gate."""
    min_tokens = envs.TPU_DCP_MLA_MERGE_PIECES_MIN_TOKENS
    if (
        envs.TPU_DCP_MLA_MERGE_PIECES_VSPACE
        and envs.TPU_DCP_MERGE_VSPACE_FUSED
        and envs.TPU_DCP_MLA_UV_BEFORE_MERGE
        and envs.TPU_DCP_MERGE_RS_BF16 != 2
        and not (
            envs.TPU_DCP_LSE_MERGE_A2A
            and num_tokens <= envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS
        )
    ):
        min_tokens = min(min_tokens, envs.TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS)
    return min_tokens


def _mixed_body_levers(value: str, kernel_v2: bool = False) -> tuple[str, ...]:
    """TPU_DCP_MLA_MIXED_BODY -> the live body's lever tuple ("1" = default set),
    plus the stage-A levers with TPU_DCP_MLA_MIXED_KERNEL_V2."""
    if not value or value == "0":
        return ()
    if value == "1":
        levers = sparse_mla_kernel.MIXED_BODY_DEFAULT
    else:
        levers = tuple(v.strip() for v in value.split(",") if v.strip())
    if kernel_v2:
        levers += tuple(
            v for v in sparse_mla_kernel.MIXED_KERNEL_V2_LEVERS if v not in levers
        )
    return levers


def _mixed_body_small_levers(value: str) -> tuple[str, ...]:
    """TPU_DCP_MLA_MIXED_BODY_SMALL -> the small live buckets' lever tuple
    ("1" = `MIXED_BODY_SMALL_DEFAULT`, else a comma list; empty / "0" = off)."""
    if not value or value == "0":
        return ()
    if value == "1":
        return sparse_mla_kernel.MIXED_BODY_SMALL_DEFAULT
    return tuple(v.strip() for v in value.split(",") if v.strip())


def _decode_body_levers(value: str) -> tuple[str, ...]:
    """TPU_MLA_DECODE_BODY_LEVERS -> the decode body's lever tuple ("1" =
    `DECODE_BODY_DEFAULT`, else a comma list; empty / "0" = off)."""
    if not value or value == "0":
        return ()
    if value == "1":
        return sparse_mla_kernel.DECODE_BODY_DEFAULT
    return tuple(v.strip() for v in value.split(",") if v.strip())


def _pack_lane_dense(values: jax.Array, token_bytes: int) -> jax.Array:
    """`kv_cache_utils.pack_tokens`, bit for bit, as 128-lane u32 rows.

    Word `w` = byte `w` of each `token_bytes / 4`-byte band (the SparseCore
    cache word). Built from lane slices of the 1-byte values, so XLA emits one
    lane-dense fusion; `pack_tokens`' [T, 4, band] reshape costs ~0.6 us of
    relayout per layer at decode sizes. Rows narrower than 128 words (rope:
    32, or 16 under packed rope; TurboQuant nope: 64) are zero-padded to 128
    lanes; the gather writes only the token's words.
    """
    u8 = jax.lax.bitcast_convert_type(values, jnp.uint8)
    band = token_bytes // kv_cache_utils.WORD_BYTES
    words = None
    for b in range(kv_cache_utils.WORD_BYTES):
        if b * band >= u8.shape[-1]:
            break
        part = u8[:, b * band : (b + 1) * band]
        if part.shape[-1] < band:
            part = jnp.pad(part, ((0, 0), (0, band - part.shape[-1])))
        part = part.astype(jnp.uint32) << (8 * b)
        words = part if words is None else words | part
    assert words is not None
    if words.shape[-1] < 128:
        words = jnp.pad(words, ((0, 0), (0, 128 - words.shape[-1])))
    return words


def kv_write_in_gather_supported(
    nope_spec: SparseMLAKVCacheSpec,
    rope_spec: SparseMLAKVCacheSpec,
    num_tokens: int,
    topk: int,
) -> bool:
    """Whether TPU_MLA_KV_WRITE_IN_GATHER can take this step's caches and size.

    A capped gather must run (SparseCore caches, a top-k wider than
    TPU_DCP_MLA_TOPK_CAP), a nope token must be a 64- or 128-word row and a
    rope token one 32-word SparseCore row (16 words under packed rope), and the
    step at most TPU_MLA_KV_WRITE_IN_GATHER_MAX_TOKENS tokens (32 by default:
    the fused-prep decode buckets, two subcore rounds) and never more than
    `native_sc_gather.MAX_WRITE_TOKENS` (four rounds). Whether one gather
    serves the call is `one_capped_gather`.
    """
    topk_cap = envs.TPU_DCP_MLA_TOPK_CAP
    rope_words = (
        native_sc_gather.PACKED_ROPE_WORDS
        if rope_spec.packed_rope
        else native_sc_gather.ROPE_WORDS
    )
    max_tokens = min(
        envs.TPU_MLA_KV_WRITE_IN_GATHER_MAX_TOKENS, native_sc_gather.MAX_WRITE_TOKENS
    )
    return (
        0 < num_tokens <= max_tokens
        and bool(topk_cap)
        and topk > topk_cap
        and nope_spec.layout is kv_cache_utils.KVCacheLayout.SPARSECORE
        and rope_spec.layout is kv_cache_utils.KVCacheLayout.SPARSECORE
        and nope_spec.token_bytes // kv_cache_utils.WORD_BYTES in (64, 128)
        and nope_spec.shape[-1] == 128
        and rope_spec.token_bytes // kv_cache_utils.WORD_BYTES == rope_words
        and rope_spec.shape[-1] % rope_words == 0
    )


def one_capped_gather(num_tokens: int, topk_cap: int | None) -> bool:
    """Whether one capped SparseCore gather serves a DCP attention call of
    `num_tokens` tokens, so it can write the call's KV rows itself: the
    fused-prep decode path (TPU_DCP_MLA_MASK_IN_KERNEL and
    TPU_DCP_MLA_FUSED_PREP), or a live-group call (TPU_DCP_MLA_MIXED_LIVE) of
    one TPU_DCP_MLA_TOPK_CAP_CHUNK chunk. `topk_cap` is the cap the call
    takes, None when it takes none."""
    if num_tokens <= sparse_mla_kernel.fused_prep_max_tokens(
        envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS
    ):
        return bool(envs.TPU_DCP_MLA_MASK_IN_KERNEL and envs.TPU_DCP_MLA_FUSED_PREP)
    return bool(
        envs.TPU_DCP_MLA_MIXED_LIVE
        and sparse_mla_kernel.live_group_one_gather(
            num_tokens,
            topk_cap,
            envs.TPU_DCP_MLA_TOPK_CAP_CHUNK,
            envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS,
            envs.TPU_DCP_MLA_SMALL_CHUNK_BATCH,
        )
    )


def fused_small_a2a_bucket_config(
    num_tokens: int, steps: bool = False
) -> tuple[bool | tuple, int]:
    """TPU_MLA_FUSED_SMALL_A2A: (operands pinned to HBM, scoped VMEM MiB) of the
    fused call at a decode bucket of `num_tokens` (static: the JAX op's shape).
    TPU_MLA_FUSED_SMALL_A2A_BUCKETS, when set, gives it per bucket as
    `T=<pins>@<MiB>` entries (`<pins>`: all | none | roles of
    `sparse_mla_kernel.SEND_EXCHANGE_PIN_ROLES` joined by `+`); a bucket it does
    not list, or an empty knob, takes PIN_MIN_TOKENS / PIN_VMEM_MIB / VMEM_MIB;
    a multi-step bucket (`steps`, TPU_MLA_FUSED_XCHG_MAX_TOKENS) it does not
    list pins only the gathered KV at VMEM_MIB (unpinned, XLA stages it into
    VMEM and the kernel's DMAs of it compile to vector copies: 2.2x the
    code)."""
    spec = (envs.TPU_MLA_FUSED_SMALL_A2A_BUCKETS or "").strip()
    for entry in filter(None, (e.strip() for e in spec.split(","))):
        tokens, _, rest = entry.partition("=")
        pins, _, mib = rest.partition("@")
        if int(tokens) != num_tokens:
            continue
        pins = pins.strip()
        if pins == "all":
            pin: bool | tuple = True
        elif pins in ("none", ""):
            pin = False
        else:
            pin = tuple(sorted(p.strip() for p in pins.split("+")))
            bad = set(pin) - set(sparse_mla_kernel.SEND_EXCHANGE_PIN_ROLES)
            if bad:
                raise ValueError(
                    f"TPU_MLA_FUSED_SMALL_A2A_BUCKETS: unknown roles {bad}"
                )
        return pin, int(mib) if mib.strip() else envs.TPU_MLA_FUSED_SMALL_A2A_VMEM_MIB
    if steps:
        return ("kv",), envs.TPU_MLA_FUSED_SMALL_A2A_VMEM_MIB
    pin = num_tokens >= envs.TPU_MLA_FUSED_SMALL_A2A_PIN_MIN_TOKENS
    vmem_mib = (
        envs.TPU_MLA_FUSED_SMALL_A2A_PIN_VMEM_MIB
        if pin
        else envs.TPU_MLA_FUSED_SMALL_A2A_VMEM_MIB
    )
    return bool(pin), int(vmem_mib)


def sparse_mla_attention_dcp(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache_nope: jax.Array,
    kv_cache_rope: jax.Array,
    local_topk_indices: jax.Array,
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
    dcp_size: int,
    interleave_size: int,
    dcp_axis_name: str = streamindex_topk.DCP_AXIS_NAME,
    q_rope_table: jax.Array | None = None,
    prologue_fault: str | None = None,
    kv_write_fault: str | None = None,
    dcp_rank_ids: jax.Array | None = None,
    send_layout: bool = False,
    fused_exchange: bool = False,
    dcp_lane_ids: jax.Array | None = None,
    fused_merge: bool = False,
    merge_pieces: bool = True,
    tq_tables: tq.TQTables | None = None,
    tq_prerotated: bool = False,
) -> tuple[jax.Array, ...]:
    """Sparse MLA attention over a DCP position-sharded latent cache.

    Args:
      ql_nope, q_pe: replicated queries, `[num_tokens, num_heads, *]` or flat
        2D `[num_tokens, num_heads * *]` when `q_rope_table` is supplied.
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
      q_rope_table: TPU_MLA_DECODE_PROLOGUE. `q_pe` is then the raw, un-roped
        q head view (`[num_tokens, num_heads, 256|128]` or flat 2D
        `[num_tokens, num_heads * (256|128)]`) and this the per-token f32
        `[num_tokens, 2, 128]` rope table (`sparse_ragged_paged_attention`):
        the kernel ropes q_pe in VMEM, and on decode buckets also owns the lse
        sentinel. Requires TPU_MLA_SPARSE_SPLIT_Q.
      kv_write_fault: test-only positive controls for
        TPU_MLA_KV_WRITE_IN_GATHER: `"wrong_owner"` (rows addressed as the
        next DCP rank's) or one of `native_sc_gather.WRITE_FAULTS`.
      dcp_rank_ids: optional i32[dcp_size] sharded over `dcp_axis_name`, entry
        r = r (`TPU_DCP_RANK_OPERAND`): the shard's rank as data, replacing
        the `all_to_all` of an iota. Same result.
      send_layout: TPU_DCP_MLA_SEND_LAYOUT, decode buckets with the prologue
        (`q_rope_table`) and TPU_DCP_MLA_MASK_IN_KERNEL only: the kernel writes
        the packed real-rows merge exchange's send buffer itself
        (`sparse_mla_kernel.SEND_PAD_ROWS`), and the op returns `(kv_cache_nope,
        kv_cache_rope, send)` with `send` int16 `[dcp_size * dcp_size,
        SEND_PAD_ROWS + num_tokens * num_heads // dcp_size, lkv_dim]`, sharded
        over `dcp_axis_name` (each rank's `[dcp_size, ...]` block, destination
        major). Its sent rows are bit for bit the rows
        `cp_mla_attention._all_to_all_packed` builds from `(output, lse)`.
      fused_exchange: TPU_MLA_FUSED_SMALL_A2A, with `send_layout`, the rank
        operand and `dcp_lane_ids` (i32[dcp_size] sharded over
        `dcp_axis_name`, this rank's lane on the mesh's other axis), on a
        bucket `cp_mla_attention.fused_small_a2a_applies` takes: the kernel
        also runs the small all-to-all on its send blocks, and the op returns
        `(kv_cache_nope, kv_cache_rope, o_recv, l_recv)` -- what
        `cp_mla_attention.send_small_unpack_local` returns from the send
        buffer, bit for bit: bf16 `[dcp_size * dcp_size, num_tokens *
        num_heads // dcp_size, lkv_dim]` and f32 `[dcp_size * dcp_size,
        num_tokens * num_heads // dcp_size]`, each rank's `[dcp_size, ...]`
        block sender-major, partial rows past the real ones zero.
      merge_pieces: TPU_DCP_MLA_MERGE_PIECES may split the output into the
        merge's chunks. False for a caller that reads it whole: joining the
        pieces is a copy.
      tq_tables: TurboQuant latent tables (`tq.make_mla_latent_tables`). When
        set, `kv_c_normed` arrives unquantized and is stored as 4-bit codes
        (`nope_spec` 256 B/token, norm in the RoPE row's padding); `k_pe` is
        still fp8.
      tq_prerotated: Whether `ql_nope` has already been rotated by `W_UK_T @ H`
        and the caller's `H @ W_UV` absorbs the output unrotation.

    TPU_MLA_KV_WRITE_IN_GATHER: on buckets one capped gather serves
    (`one_capped_gather`: fused-prep decode buckets, and one-chunk live-group
    buckets up to TPU_MLA_KV_WRITE_IN_GATHER_MAX_TOKENS) the step's KV write
    is not a kernel of its own; the SparseCore gather that feeds the
    attention kernel writes the packed rows (same owner mask, same bytes)
    and fences before it gathers.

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

    lkv_dim, rope_dim = kv_c_normed.shape[-1], k_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "dsa_gather used in the sparse MLA kernel needs the fp8 nope "
        f"head dimension to be {word_bytes * lane_bytes} and the fp8 "
        f"rope head dimension to be {lane_bytes // 2}, got {lkv_dim}+"
        f"{rope_dim}"
    )
    use_tq = tq_tables is not None
    if send_layout and use_tq and not tq_prerotated:
        raise ValueError("send_layout with TurboQuant requires tq_prerotated=True")

    cache_spec = sparse_mla_cache_partition_spec(dcp_size, dcp_axis_name)
    in_specs = (
        P(),  # ql_nope: replicated 3D [T, H, 512] or flat 2D [T, H * 512]
        P(),  # q_pe: replicated 3D [T, H, *] or flat 2D [T, H * (128|256)]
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
    q_rope = q_rope_table is not None
    if q_rope:
        if not envs.TPU_MLA_SPARSE_SPLIT_Q:
            raise ValueError("q_rope_table requires TPU_MLA_SPARSE_SPLIT_Q")
        in_specs = in_specs + (P(None, None, None),)  # q_rope_table
    out_specs = (
        cache_spec,  # nope cache shard
        cache_spec,  # rope cache shard
        P(dcp_axis_name, None, None),  # partial output
        P(dcp_axis_name, None),  # partial lse
    )
    if send_layout:
        if not (q_rope and envs.TPU_DCP_MLA_MASK_IN_KERNEL):
            raise ValueError(
                "send_layout needs the prologue (q_rope_table) and "
                "TPU_DCP_MLA_MASK_IN_KERNEL"
            )
        if num_tokens > sparse_mla_kernel.fused_prep_max_tokens(
            envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS
        ):
            raise ValueError(f"send_layout is decode-only, got {num_tokens} tokens")
        out_specs = out_specs[:2] + (P(dcp_axis_name, None, None),)  # send
    lane_axis = None
    if fused_exchange:
        if not (send_layout and dcp_rank_ids is not None and dcp_lane_ids is not None):
            raise ValueError(
                "fused_exchange needs send_layout, dcp_rank_ids and dcp_lane_ids"
            )
        lane_axes = tuple(a for a in mesh.axis_names if a != dcp_axis_name)
        if len(lane_axes) > 1:
            raise ValueError(
                f"fused_exchange: at most one lane axis, got {mesh.axis_names}"
            )
        lane_axis = lane_axes[0] if lane_axes else None
        if fused_merge:
            out_specs = out_specs[:2] + (P(dcp_axis_name, None, None),)  # merged
        else:
            out_specs = out_specs[:2] + (
                P(dcp_axis_name, None, None),  # received partials
                P(dcp_axis_name, None),  # received lse
            )
    dequant_scale = float(k_scale) if k_scale is not None else 1.0
    # One cache_layout below governs both caches, so they must agree.
    if nope_spec.layout is not rope_spec.layout:
        raise ValueError(
            "sparse MLA attention requires matching NoPE and RoPE layouts; "
            f"got {nope_spec.layout.value} and {rope_spec.layout.value}"
        )
    cache_layout = nope_spec.layout.value
    packed_rope_kwargs = {"packed_rope": True} if rope_spec.packed_rope else {}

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
        *extra_,
    ):
        if tq_tables is not None:
            kv_c_normed, k_pe = _tq_pack_sparse_mla_latent(kv_c_normed, k_pe, tq_tables)
            if not tq_prerotated:
                ql_nope = _tq_rotate(ql_nope, tq_tables)
        # Trailing operands, in order: the q rope table (TPU_MLA_DECODE_PROLOGUE),
        # then this shard's DCP rank (TPU_DCP_RANK_OPERAND), then its lane
        # (TPU_MLA_FUSED_SMALL_A2A).
        rope_table_ = extra_[0] if q_rope else None
        dcp_lane = extra_[-1][0] if fused_exchange else None
        # TPU_MLA_FUSED_SMALL_A2A_MIN_TOKENS: whether this bucket (static T)
        # runs the exchange inside the kernel or by the separate small a2a.
        fuse_here = bool(
            fused_exchange
            and topk_idx.shape[0] >= envs.TPU_MLA_FUSED_SMALL_A2A_MIN_TOKENS
        )
        if fused_merge and not fuse_here:
            raise ValueError(
                "TPU_MLA_FUSED_SMALL_A2A_MERGE needs every fused bucket in the "
                "kernel (TPU_MLA_FUSED_SMALL_A2A_MIN_TOKENS <= the bucket)"
            )
        # TPU_MLA_FUSED_SMALL_A2A_MERGE_MAX_TOKENS: buckets above it keep the
        # kernel's exchange but merge in the op (jnp), same result schema.
        # TPU_MLA_FUSED_XCHG_MAX_TOKENS: a fused bucket above the decode step
        # runs the exchange over several grid steps and merges in the kernel.
        step_tokens = sparse_mla_kernel.decode_step_tokens(
            _decode_body_levers(envs.TPU_MLA_DECODE_BODY_LEVERS)
        )
        xchg_steps = bool(fuse_here and step_tokens and topk_idx.shape[0] > step_tokens)
        merge_here = bool(
            fused_merge
            and (
                topk_idx.shape[0] <= envs.TPU_MLA_FUSED_SMALL_A2A_MERGE_MAX_TOKENS
                or xchg_steps
            )
        )
        if dcp_rank_ids is not None:
            dcp_rank = extra_[int(q_rope)][0]
        else:
            dcp_rank = streamindex_topk.cp_rank_as_data(dcp_axis_name, dcp_size)
        decode_bucket = topk_idx.shape[0] <= sparse_mla_kernel.fused_prep_max_tokens(
            envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS
        )
        # The capped path (and its chunk) applies only where the kernel takes
        # it: SparseCore caches and a top-k wider than the cap.
        topk_cap = dcp_mla_topk_cap(dcp_size)
        if not (
            topk_cap
            and cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT
            and topk_idx.shape[-1] > topk_cap
        ):
            topk_cap = None
        kv_in_gather = (
            envs.TPU_MLA_KV_WRITE_IN_GATHER
            and kv_write_in_gather_supported(
                nope_spec, rope_spec, kv_c_normed.shape[0], topk_idx.shape[-1]
            )
            and one_capped_gather(topk_idx.shape[0], topk_cap)
        )
        kv_write = None
        if kv_in_gather:
            # The gather writes the rows; only their addresses and packed
            # bytes are built here (what `tc_scatter` computed in-kernel).
            write_rank = dcp_rank
            if kv_write_fault == "wrong_owner":
                write_rank = (dcp_rank + 1) % dcp_size
            page, slot = kv_cache_utils._get_dcp_page_and_slot(
                kv_c_normed.shape[0],
                seq_lens_,
                block_tables_,
                query_start_loc_,
                write_rank,
                nope_spec=nope_spec,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
            )
            # One u32[3 * Tp, 128] operand: one TensorCore producer for the gather.
            kv_write = native_sc_gather.pack_write_rows(
                kv_cache_utils._dst_rows(page, slot, nope_spec.page_size),
                _pack_lane_dense(kv_c_normed, nope_spec.token_bytes),
                _pack_lane_dense(k_pe, rope_spec.token_bytes),
            )
        else:
            kv_cache_nope, kv_cache_rope = update_sparse_mla_kv_cache_dcp(
                kv_cache_nope,
                kv_cache_rope,
                kv_c_normed,
                k_pe,
                seq_lens_,
                block_tables_,
                query_start_loc_,
                dcp_rank,
                nope_spec=nope_spec,
                rope_spec=rope_spec,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
            )

        # Decode buckets with TPU_DCP_MLA_MASK_IN_KERNEL: the kernel takes the
        # true kv_len (0 = this rank owns none of the token's top-k) and writes
        # that token's lse as -inf itself, so none of the glue below runs.
        mask_in_kernel = envs.TPU_DCP_MLA_MASK_IN_KERNEL and decode_bucket
        fused_prep = mask_in_kernel and envs.TPU_DCP_MLA_FUSED_PREP
        # Mixed / prefill buckets with TPU_DCP_MLA_MIXED_MASK_IN_KERNEL: the
        # same contract (raw top-k, empty rows' lse -inf from the kernel).
        mask_in_kernel = mask_in_kernel or (
            envs.TPU_DCP_MLA_MIXED_MASK_IN_KERNEL and not decode_bucket
        )
        owns = None
        if not mask_in_kernel:
            # A rank owning none of a token's top-k still has to be handed one
            # valid entry: the kernel derives `kv_len` from the `-1` tail and
            # requires `kv_len >= 1`. Position 0 always exists, so it is the
            # cheapest dummy; the softmax it produces is real but meaningless,
            # and `owns` below is what keeps it out of the merge.
            owns = jnp.any(topk_idx >= 0, axis=-1)
            topk_idx = topk_idx.at[:, 0].set(
                jnp.where(owns, topk_idx[:, 0], jnp.int32(0))
            )

        # Split q: the kernel joins q_nope and q_pe in VMEM (no padded
        # [T, H, 640] concat). The merge below needs the lse, so it also comes
        # out lane-dense as f32[T, H] rather than f32[T, H, 1].
        if envs.TPU_MLA_SPARSE_SPLIT_Q:
            q, split_kwargs = ql_nope, {"q_pe": q_pe, "lse_lane_dense": True}
            if q_rope:
                # TPU_MLA_DECODE_PROLOGUE: rope q_pe in the kernel; on decode
                # buckets the kernel also lays down the lse sentinel itself.
                split_kwargs.update(
                    q_rope_table=rope_table_,
                    lse_in_kernel=mask_in_kernel and decode_bucket,
                    prologue_fault=prologue_fault,
                )
                if send_layout:
                    split_kwargs["send_world"] = dcp_size
                if fused_exchange and fuse_here:
                    # Static per bucket (the JAX op's shape, not a torch gate).
                    pin, vmem_mib = fused_small_a2a_bucket_config(
                        num_tokens, steps=xchg_steps
                    )
                    split_kwargs["send_exchange"] = (
                        dcp_axis_name,
                        lane_axis,
                        int(vmem_mib) * 1024 * 1024,
                        pin,
                        bool(merge_here),
                    )
                    assert dcp_lane is not None  # lifted when fused_exchange
                    peer = [dcp_rank.astype(jnp.int32), dcp_lane.astype(jnp.int32)]
                    if merge_here:
                        # The real-token count: the kernel's unpack mask.
                        peer.append(query_start_loc_[-1].astype(jnp.int32))
                    split_kwargs["send_peer"] = jnp.stack(peer)
        else:
            q, split_kwargs = jnp.concatenate([ql_nope, q_pe], axis=-1), {}
        chunk_kwargs = (
            {
                "gather_and_attention_chunk_size": envs.TPU_DCP_MLA_TOPK_CAP_CHUNK,
                "capped_live_rows": envs.TPU_SPARSE_MLA_LIVE_GATHER,
            }
            if topk_cap
            else sparse_mla_chunk_kwargs()
        )
        # Virtual page ordinal -> physical block in this rank's own shard, the
        # same resolution the scatter above and `streamindex_topk_dcp` use.
        local_block_tables = jnp.mod(block_tables_, jnp.int32(nope_spec.num_pages))
        # Decode-sized chunks: query tokens per attention grid step.
        small_chunk_batch = envs.TPU_DCP_MLA_SMALL_CHUNK_BATCH
        if small_chunk_batch < 1:
            raise ValueError(
                f"TPU_DCP_MLA_SMALL_CHUNK_BATCH must be >= 1, got {small_chunk_batch}"
            )
        small_chunk_tokens = envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS
        if small_chunk_tokens < 0:
            raise ValueError(
                f"TPU_DCP_MLA_SMALL_CHUNK_TOKENS must be >= 0, got {small_chunk_tokens}"
            )
        # TPU_DCP_MLA_MERGE_PIECES: one output buffer per merge chunk, so the
        # merge's reduce-scatter k waits only for the attention chunks that
        # produce its rows (mixed buckets with the in-kernel lse mask).
        out_pieces = 0
        if (
            merge_pieces
            and envs.TPU_DCP_MLA_MERGE_PIECES
            and not decode_bucket
            and mask_in_kernel
            and envs.TPU_MLA_SPARSE_SPLIT_Q
            and topk_cap
            and topk_idx.shape[0]
            > envs.bucket_gate_edge(merge_pieces_min_tokens(topk_idx.shape[0]))
        ):
            from vllm_torchtpu.layers.adapter.cp_mla_attention import _merge_chunks

            out_pieces = _merge_chunks(topk_idx.shape[0])
        attn = sparse_mla_kernel.sparse_ragged_paged_attention(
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
            # This entry point already rejects dcp_size <= 1, so every row here
            # is a shard of a global top-k and most of it is "-1" padding.
            is_dcp_mode=True,
            # The kernel defaults to tensorcore; the caches follow the spec.
            cache_layout=cache_layout,
            # Ranks own ~topk/dcp of each row: a static top-k width with an
            # exact in-kernel overflow pass for the rows that need more.
            topk_cap=topk_cap,
            # Decode chunks: tokens per grid step (1 = kernel default).
            small_chunk_batch_size=small_chunk_batch,
            # Largest chunk (tokens) that takes the small-chunk path (16 =
            # kernel default).
            small_chunk_tokens=small_chunk_tokens,
            sparsecore_atoms_per_batch=dcp_mixed_gather_atoms(topk_idx.shape[0]),
            small_chunk_gather_atoms=dcp_small_chunk_gather_atoms(topk_idx.shape[0]),
            sparsecore_gather_early_dma=dcp_gather_early_dma(topk_idx.shape[0]),
            lse_mask_empty=mask_in_kernel,
            fused_window_prep=fused_prep,
            mixed_live_gather=envs.TPU_DCP_MLA_MIXED_LIVE,
            mixed_live_widths=tuple(
                int(w) for w in envs.TPU_DCP_MLA_MIXED_LIVE_WIDTHS.split(",") if w
            ),
            mixed_body_levers=_mixed_body_levers(
                envs.TPU_DCP_MLA_MIXED_BODY, envs.TPU_DCP_MLA_MIXED_KERNEL_V2
            ),
            mixed_body_small_levers=_mixed_body_small_levers(
                envs.TPU_DCP_MLA_MIXED_BODY_SMALL
            ),
            mixed_body_small_max_tokens=(
                envs.TPU_DCP_MLA_MIXED_BODY_SMALL_MAX_TOKENS
                or sparse_mla_kernel.MIXED_BODY_MAX_SKIP_TOKENS
            ),
            kv_write=kv_write,
            kv_write_fault=None if kv_write_fault == "wrong_owner" else kv_write_fault,
            mixed_fused_prep=envs.TPU_DCP_MLA_MIXED_FUSED_PREP,
            decode_row_widths=(
                tuple(int(w) for w in envs.TPU_MLA_DECODE_ROW_WIDTHS.split(",") if w)
                if topk_cap
                else ()
            ),
            decode_body_levers=_decode_body_levers(envs.TPU_MLA_DECODE_BODY_LEVERS),
            out_pieces=out_pieces,
            out_pieces_gather_first=envs.TPU_DCP_MLA_MERGE_PIECES >= 3,
            out_vmem=(
                envs.TPU_DCP_MLA_OUT_VMEM_MIB * 1024 * 1024
                if topk_idx.shape[0] <= envs.TPU_DCP_MLA_OUT_VMEM_MAX_TOKENS
                else 0
            ),
            q_vmem=bool(
                envs.TPU_DCP_MLA_Q_VMEM_MAX_TOKENS > 0
                and topk_idx.shape[0] <= envs.TPU_DCP_MLA_Q_VMEM_MAX_TOKENS
            ),
            out_pieces_order=envs.TPU_DCP_MLA_PIECE_ORDER,
            turboquant=use_tq,
            # TPU_SPARSE_MLA_TQ_PIPELINE: prefill / mixed buckets only.
            turboquant_pipeline=bool(
                use_tq and envs.TPU_SPARSE_MLA_TQ_PIPELINE and not decode_bucket
            ),
            turboquant_fuse_qk=bool(
                use_tq and envs.TPU_SPARSE_MLA_TQ_FUSE_QK and not decode_bucket
            ),
            **chunk_kwargs,
            **split_kwargs,
            **packed_rope_kwargs,
            **(
                {"packed_gather": True}
                if envs.TPU_SPARSE_MLA_GATHER_PACKED_ROPE
                and not use_tq
                and cache_layout == sparse_mla_kernel.SPARSECORE_CACHE_LAYOUT
                and topk_idx.shape[0]
                > envs.bucket_gate_edge(
                    envs.TPU_SPARSE_MLA_GATHER_PACKED_ROPE_MIN_TOKENS
                )
                else {}
            ),
            **(
                {"gather_window_cache": True}
                if envs.TPU_PREFILL_GATHER_WINDOW_CACHE and not decode_bucket
                else {}
            ),
        )
        output, lse = attn[:2]
        if kv_write is not None:
            kv_cache_nope, kv_cache_rope = attn[2:]
        if fused_exchange:
            from vllm_torchtpu.layers.adapter import cp_mla_attention as _cp

            ql_heads = (
                ql_nope.shape[1] // lkv_dim if ql_nope.ndim == 2 else ql_nope.shape[1]
            )
            per = ql_heads // dcp_size
            tl_rows = num_tokens * per
            extra_rows = 1 if 2 * tl_rows <= lkv_dim else 2
            block = sparse_mla_kernel.SEND_PAD_ROWS + tl_rows
            rows = extra_rows + query_start_loc_[-1:].astype(jnp.int32) * per
            if merge_here:
                # The kernel merged: its second output is the merged rows' words.
                merged = jax.lax.bitcast_convert_type(lse, jnp.bfloat16)
                return (
                    kv_cache_nope,
                    kv_cache_rope,
                    merged.reshape(num_tokens, per, -1),
                )
            if fused_merge:
                # Above MERGE_MAX_TOKENS: `lse` is the receive buffer; the unpack
                # and the merge (its jnp form) run here, in the op.
                o_recv, l_recv = _cp._mask_unpack(
                    lse.reshape(dcp_size, block, lse.shape[-1]),
                    rows,
                    block - sparse_mla_kernel.SEND_PAD_ROWS,
                )
                merged = _cp.merge_received_jax(o_recv, l_recv).astype(jnp.bfloat16)
                return (
                    kv_cache_nope,
                    kv_cache_rope,
                    merged.reshape(num_tokens, per, -1),
                )
            if not fuse_here:
                # Below TPU_MLA_FUSED_SMALL_A2A_MIN_TOKENS: `lse` is the send
                # buffer, exchanged by the separate small all-to-all + unpack
                # exactly as the unfused op pair does (same kernels, same bits).
                o_recv, l_recv = _cp.send_small_unpack_local(
                    lse.reshape(dcp_size * block, lse.shape[-1]),
                    rows,
                    jnp.reshape(dcp_rank, (1,)).astype(jnp.int32),
                    # pyrefly: ignore[bad-argument-type]
                    jnp.reshape(dcp_lane, (1,)).astype(jnp.int32),
                    world=dcp_size,
                    axis_name=dcp_axis_name,
                    lane_axis=lane_axis,
                )
                return (kv_cache_nope, kv_cache_rope, o_recv, l_recv)
            # `lse` is the receive buffer [W * block, V]: the small all-to-all
            # path's unpack (cp_mla_attention.send_small_unpack_local's).
            o_recv, l_recv = _cp._mask_unpack(
                lse.reshape(dcp_size, block, lse.shape[-1]),
                rows,
                block - sparse_mla_kernel.SEND_PAD_ROWS,
            )
            return (kv_cache_nope, kv_cache_rope, o_recv, l_recv)
        if send_layout:
            return (kv_cache_nope, kv_cache_rope, lse)  # `lse` is the send buffer
        if not mask_in_kernel:
            assert owns is not None
            lse = jnp.where(owns[:, None], lse, -jnp.inf)
        # Drop the rope tail: only the nope part is the MLA value (P @ latent).
        output = output[..., :lkv_dim]
        if tq_tables is not None and not tq_prerotated:
            output = _tq_rotate(output, tq_tables)
        return (kv_cache_nope, kv_cache_rope, output, lse)

    rank_args = () if dcp_rank_ids is None else (dcp_rank_ids,)
    if rank_args:
        in_specs = in_specs + (P(dcp_axis_name),)
    if fused_exchange:
        rank_args = rank_args + (dcp_lane_ids,)
        in_specs = in_specs + (P(dcp_axis_name),)
    return jax.jit(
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
        local_topk_indices,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        *((q_rope_table,) if q_rope else ()),
        *rank_args,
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
) -> jax.Array:
    """PCP manager sparse MLA for the split prefill rows (read-only).

    Under `lax.cond(num_split_reqs > 0)`, gathers the split requests' KV into
    a fixed-size workspace, `chunk_pages` pages per DCP all-gather and only as
    many chunks as in use, then attends the local queries' top-k (global
    positions) over it in one call.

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
            # TODO(weiyulin): This line zero entire workspace, we should benchmark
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
