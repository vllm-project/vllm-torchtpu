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
"""DCP (Decode Context Parallelism) attention: kernel building and forward
orchestration, on top of batched_rpa's schedule_cp.CPMetadataComputer.
Process-group access lives in distributed/dcp.py.

Each DCP rank stores a shard of the KV cache (interleaved by page_size).
DCP ranks own *different* Q heads but share one GQA-replicated KV head.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import torch
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from vllm.compilation import backends as vllm_compilation_backends

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import graph_fingerprint, shape_variants
from vllm_torchtpu.distributed.dcp import (
    DCP_AXIS_NAME,
    get_dcp_group,
    get_or_create_dcp_mesh,
)
from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs
from vllm_torchtpu.kernels.collectives.dcp_merge import (
    LSE_PACKING,
    NewTokenAttention,
    merge_supports,
    sharded_exchange_merge,
    sharded_gather_heads,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as _batched_rpa_configs,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    cp_kv_write as _cp_kv_write,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    wrapper as _batched_rpa_wrapper,
)
from vllm_torchtpu.utils import synchronize_tensors

# ---------------------------------------------------------------------------
# LSE-weighted combination
# ---------------------------------------------------------------------------


def merge_attn_results(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable LSE-weighted combination of two partial attentions.

    Args:
        out_a / out_b: [T, H, D]
        lse_a / lse_b: [T, H]  (log-sum-exp in natural-log base)
    Returns:
        (combined_out [T, H, D], combined_lse [T, H])
    """
    m = torch.maximum(lse_a, lse_b)
    m_finite = torch.isfinite(m)
    m_safe = torch.where(m_finite, m, torch.zeros_like(m))
    ea = torch.exp(lse_a - m_safe)
    eb = torch.exp(lse_b - m_safe)
    norm = ea + eb
    out_a = torch.nan_to_num(out_a, nan=0.0, posinf=0.0, neginf=0.0)
    out_b = torch.nan_to_num(out_b, nan=0.0, posinf=0.0, neginf=0.0)
    norm_safe = torch.where(norm > 0, norm, torch.ones_like(norm))
    out = (ea.unsqueeze(-1) * out_a + eb.unsqueeze(-1) * out_b) / norm_safe.unsqueeze(
        -1
    )
    lse_out = torch.where(m_finite, m + torch.log(norm_safe), m)
    return out, lse_out


# ---------------------------------------------------------------------------
# DCP kernel entry functions (for pallas.jax_op)
# ---------------------------------------------------------------------------


def _pallas_rpa_kernel_dcp(
    kv_cache: jax.Array,
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    *,
    sliding_window: int | None,
    sm_scale: float | None = None,
    soft_cap: float | None = None,
    cp_group_size: int,
    cp_rank_val: int,
    attention_scope: _batched_rpa_configs.AttentionScope,
    kv_layout: _batched_rpa_configs.KVLayout = (
        _batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE
    ),
    decode_query_size: int = 1,
    kv_page_run: int = 1,
    writes_new_kv: bool = False,
    raw_lse: bool = False,
) -> tuple[jax.Array, ...]:
    """One DCP pass (CACHE_ONLY or NEW_TOKENS_ONLY). Returns (new_kv_cache,
    output, lse), or with raw_lse (new_kv_cache, output, the LSE rows
    [T, H, lanes] as the kernel writes them, reached [T] int32), which
    `dcp_exchange_merge` takes. decode_query_size widens the DECODE bucket so
    speculative verify windows (K + 1 tokens) run there instead of in MIXED. kv_page_run
    is ragged_paged_attention's promise about block_tables. writes_new_kv
    (CACHE_ONLY over SEQ_ALONG_LANE pages) also writes the step's new tokens
    into this rank's pages, as `cp_kv_write.write_new_kv_cp` would.
    cp_group_size/cp_rank select schedule_cp.CPMetadataComputer
    inside ragged_paged_attention, needed by both scopes: CACHE_ONLY to
    compute this rank's local cache length, NEW_TOKENS_ONLY to land the
    write on the right physical page of this rank's DCP-interleaved
    kv_cache (its own write offset is otherwise global, not rank-local).
    """
    import jax.numpy as jnp

    cp_rank_arr = jnp.array([cp_rank_val], dtype=jnp.int32)
    kv_page_writes = None
    if writes_new_kv:
        kv_page_writes = _cp_kv_write.page_writes(
            seq_lens.astype(jnp.int32),
            block_tables.astype(jnp.int32),
            query_start_loc.astype(jnp.int32),
            cp_group_size=cp_group_size,
            cp_rank=cp_rank_val,
            page=_cp_kv_write.page_size(kv_cache.shape, kv_layout),
        )
    result = _batched_rpa_wrapper.ragged_paged_attention(
        queries=query,
        keys=key,
        values=value,
        kv_cache=kv_cache,
        kv_lens=seq_lens,
        page_indices=block_tables,
        cu_q_lens=query_start_loc,
        distribution=request_distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        cp_group_size=cp_group_size,
        cp_rank=cp_rank_arr,
        attention_scope=attention_scope,
        decode_query_size=decode_query_size,
        return_lse=True,
        kv_layout=kv_layout,
        # The metadata rule for unreached LSE rows assumes no window.
        init_lse=sliding_window is not None,
        kv_page_run=kv_page_run,
        kv_page_writes=kv_page_writes,
        return_raw_lse=raw_lse,
    )
    if not raw_lse:
        output, new_kv_cache, lse = result
        return new_kv_cache, output, lse
    output, new_kv_cache, lse_rows, reached = result
    num_kv_heads, num_tokens, heads, lanes = lse_rows.shape
    lse_rows = lse_rows.swapaxes(0, 1).reshape(num_tokens, num_kv_heads * heads, lanes)
    return new_kv_cache, output, lse_rows, reached.astype(jnp.int32)


# ---------------------------------------------------------------------------
# Kernel op builder
# ---------------------------------------------------------------------------

# Class-level registry shared across all PallasAttentionBackendImpl instances.
# Keyed by config tuple; values are the (cache_kernel_impl, new_kernel_impl)
# pair so layers with identical configs share one set of compiled ops.
_DCP_KERNEL_REGISTRY: dict = {}
_DCP_KERNEL_INSTANCE_COUNTER = 0


def _alloc_instance_id() -> int:
    global _DCP_KERNEL_INSTANCE_COUNTER
    _id = _DCP_KERNEL_INSTANCE_COUNTER
    _DCP_KERNEL_INSTANCE_COUNTER += 1
    return _id


def _fake_dcp(kv_cache: torch.Tensor, query: torch.Tensor, *args, **kwargs):
    lse = torch.empty(
        query.shape[0], query.shape[1], dtype=query.dtype, device=query.device
    )
    return torch.empty_like(kv_cache), torch.empty_like(query), lse


# Lanes of the RPA kernel's LSE rows (`pltpu.get_tpu_info().num_lanes`).
_LSE_LANES = 128


def _fake_dcp_raw_lse(kv_cache: torch.Tensor, query: torch.Tensor, *args, **kwargs):
    num_tokens, heads = query.shape[:2]
    lse_rows = query.new_empty((num_tokens, heads, _LSE_LANES))
    reached = torch.empty(num_tokens, dtype=torch.int32, device=query.device)
    return torch.empty_like(kv_cache), torch.empty_like(query), lse_rows, reached


def _build_dcp_kernel_op(op_name: str, fn, raw_lse: bool = False):
    """Wrap fn (a _pallas_rpa_kernel_dcp partial) as a callable kernel.

    kv_cache (arg 0) is donated: CACHE_ONLY never mutates it (unless built to
    write the new tokens), so its returned new_kv_cache is identical to the
    input; NEW_TOKENS_ONLY writes the new tokens into it. Either way donation
    lets XLA alias the output onto the input pool instead of materializing a
    second, full-sized copy.
    The kv_cache.copy_ below keeps the caller's tensor validly bound to
    that (possibly aliased) result and compiles to a no-op for CACHE_ONLY.
    """
    op = pallas.jax_op(
        op_name, fn, donate_argnums=(0,), mesh=None, input_partition_specs=None
    )
    op.register_fake(_fake_dcp_raw_lse if raw_lse else _fake_dcp)

    def kernel_impl(kv_cache, *args, **kwargs):
        new_kv_cache, *outs = op(kv_cache, *args, **kwargs)
        kv_cache.copy_(new_kv_cache)
        return tuple(outs)

    return kernel_impl


# Schema-name prefix of the RPA pass ops `build_dcp_kernels` registers.
_RPA_DCP_OP_PREFIX = "pallas::rpa_dcp_"


def build_dcp_kernels(
    sliding_window: int | None,
    sm_scale: float,
    logits_soft_cap: float | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    cp_group_size: int,
    cp_rank: int,
    kv_layout: _batched_rpa_configs.KVLayout = (
        _batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE
    ),
    decode_query_size: int = 1,
    kv_page_run: int = 1,
    cache_writes_new_kv: bool = False,
    raw_lse: bool = False,
) -> tuple:
    """Build and cache the CACHE_ONLY and NEW_TOKENS_ONLY jax_ops. The
    CACHE_ONLY op fetches runs of kv_page_run pages per DMA, so each sequence's
    block-table row must be such runs (`kernel_block_table.kernel_page_run`).
    With cache_writes_new_kv (SEQ_ALONG_LANE), the CACHE_ONLY op also writes
    the step's new tokens into this rank's KV pages, in place of the
    NEW_TOKENS_ONLY pass's write, for steps `cp_kv_write.supports`: the
    remote-DMA forward, whose merge attends the new tokens (see
    `forward_with_dcp`).

    Returns:
        (cache_kernel, new_kernel) where each is callable as
        ``kernel(kv_cache, query, key, value, seq_lens, block_tables,
                 query_start_loc, request_distribution, q_scale, k_scale,
                 v_scale) -> (output [T,H,D], lse [T,H])``; with raw_lse the
        CACHE_ONLY op returns (output, LSE rows [T,H,lanes], reached [T]) for
        `dcp_exchange_merge` instead.

    Both ops hold `cp_rank` as a constant under per-process instance names,
    so graphs calling them are marked rank-dependent (see
    `build_dcp_remote_dma_ops`).
    """
    # The adapter uses batched_rpa's equivalent enum. Normalize here so both
    # entry points bind LONGCTX's enum and share ops for the same layout.
    kv_layout = _batched_rpa_configs.KVLayout(kv_layout)
    base_key = (
        sliding_window,
        sm_scale,
        logits_soft_cap,
        q_scale,
        k_scale,
        v_scale,
        cp_group_size,
        cp_rank,
        kv_layout,
        decode_query_size,
    )
    cache_key = ("dcp_cache", *base_key, kv_page_run, cache_writes_new_kv, raw_lse)
    new_key = ("dcp_new", *base_key)

    cached_cache = _DCP_KERNEL_REGISTRY.get(cache_key)
    cached_new = _DCP_KERNEL_REGISTRY.get(new_key)
    if cached_cache is not None and cached_new is not None:
        return cached_cache, cached_new
    # Only on a build (initialize_kernel, before tracing): the traced call above
    # stays a registry lookup.
    graph_fingerprint.mark_rank_dependent(_RPA_DCP_OP_PREFIX)

    if cached_cache is None:
        fn = functools.partial(
            _pallas_rpa_kernel_dcp,
            sliding_window=sliding_window,
            sm_scale=sm_scale,
            soft_cap=logits_soft_cap,
            cp_group_size=cp_group_size,
            cp_rank_val=cp_rank,
            attention_scope=_batched_rpa_configs.AttentionScope.CACHE_ONLY,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
            kv_page_run=kv_page_run,
            writes_new_kv=cache_writes_new_kv,
            raw_lse=raw_lse,
        )
        cached_cache = _DCP_KERNEL_REGISTRY[cache_key] = _build_dcp_kernel_op(
            f"{_RPA_DCP_OP_PREFIX}{'cache_write' if cache_writes_new_kv else 'cache'}"
            f"{'_raw_lse' if raw_lse else ''}_{_alloc_instance_id()}",
            fn,
            raw_lse=raw_lse,
        )

    if cached_new is None:
        fn = functools.partial(
            _pallas_rpa_kernel_dcp,
            sliding_window=sliding_window,
            sm_scale=sm_scale,
            soft_cap=logits_soft_cap,
            cp_group_size=cp_group_size,
            cp_rank_val=cp_rank,
            attention_scope=_batched_rpa_configs.AttentionScope.NEW_TOKENS_ONLY,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
        )
        cached_new = _DCP_KERNEL_REGISTRY[new_key] = _build_dcp_kernel_op(
            f"{_RPA_DCP_OP_PREFIX}new_{_alloc_instance_id()}", fn
        )

    return cached_cache, cached_new


# The remote-DMA ops `build_dcp_remote_dma_ops` registers, and its op writing
# the new tokens into the KV cache.
_GATHER_HEADS_OP = "pallas::dcp_gather_heads"
_EXCHANGE_MERGE_OP = "pallas::dcp_exchange_merge"
_KV_WRITE_OP = "pallas::dcp_kv_write"


def _fake_kv_write(kv_cache: torch.Tensor, *args):
    return torch.empty_like(kv_cache)


class DcpRemoteDmaOps(NamedTuple):
    """`build_dcp_remote_dma_ops`'s ops, and how the merge attends the new
    tokens (fixed when they are built)."""

    gather_heads: Callable
    exchange_merge: Callable
    write_kv: Callable
    attn: NewTokenAttention


@functools.cache
def build_dcp_remote_dma_ops(
    dcp_rank: int,
    dcp_world_size: int,
    attn: NewTokenAttention,
    kv_layout: _batched_rpa_configs.KVLayout,
) -> DcpRemoteDmaOps:
    """The remote-DMA gather and exchange-merge jax_ops on the full-world DCP
    mesh (see `dcp_gather_heads` and `dcp_exchange_merge`: the merge attends
    the step's new tokens itself, as `attn` says) and the write of the new
    tokens into this rank's KV pages (`cp_kv_write`), which the
    NEW_TOKENS_ONLY pass would do (for HEAD_ALONG_SUBLANE pages: the cache
    pass writes SEQ_ALONG_LANE ones itself, `build_dcp_kernels`). The write is
    an op of its own, off the mesh: a mesh jax_op does not alias a donated
    operand, so the KV pool would be copied in and out. Build them before
    torch.compile traces the model (the mesh cannot be built while tracing).
    A process is one DCP rank, so one set is built per `attn`, and the op
    names are the same on every rank.

    Each op's program holds this rank's DCP index as a constant under a name
    every rank shares, so a graph calling one is marked rank-dependent: no
    rank may replay a peer's artifact of it (TPU_PRECOMPILE_PEER_REPLAY, the
    artifact store), which would target the peer's DMA partners or pages.
    Otherwise the ranks' programs must agree in everything but the values of
    that index: the gather's peers write its output at their own address of
    it, so a rank whose XLA program is laid out differently receives the rows
    elsewhere. Pass the gather a row count XLA cannot fold (`forward_with_dcp`)."""
    for op_name in (_GATHER_HEADS_OP, _EXCHANGE_MERGE_OP, _KV_WRITE_OP):
        graph_fingerprint.mark_rank_dependent(op_name)
    instance = _alloc_instance_id()
    mesh = get_or_create_dcp_mesh()
    rank_local = P(DCP_AXIS_NAME)
    replicated = P()
    gather = pallas.jax_op(
        f"{_GATHER_HEADS_OP}_{instance}",
        sharded_gather_heads(mesh, dcp_rank, DCP_AXIS_NAME),
        mesh=mesh,
        input_partition_specs=(rank_local, replicated),
        output_partition_specs=(rank_local,),
    )
    gather.register_fake(
        lambda q, n_valid: q.new_empty(
            (q.shape[0], q.shape[1] * dcp_world_size, q.shape[2])
        )
    )
    merge = pallas.jax_op(
        f"{_EXCHANGE_MERGE_OP}_{instance}",
        sharded_exchange_merge(mesh, dcp_rank, DCP_AXIS_NAME, attn),
        mesh=mesh,
        input_partition_specs=(*(rank_local,) * 6, *(replicated,) * 3),
        output_partition_specs=(rank_local,),
    )
    merge.register_fake(
        lambda ctx_out, ctx_lse, reached, query, *args: torch.empty_like(query)
    )

    write = pallas.jax_op(
        f"{_KV_WRITE_OP}_{instance}",
        functools.partial(
            _cp_kv_write.write_new_kv_cp,
            cp_group_size=dcp_world_size,
            cp_rank=dcp_rank,
            kv_layout=_batched_rpa_configs.KVLayout(kv_layout),
        ),
        donate_argnums=(0,),
        mesh=None,
        input_partition_specs=None,
    )
    write.register_fake(_fake_kv_write)

    def write_kv(kv_cache, *args):
        # Donated and copied back, as `_build_dcp_kernel_op` does: in place.
        kv_cache.copy_(write(kv_cache, *args))

    return DcpRemoteDmaOps(gather, merge, write_kv, attn)


# The model tag the speculative drafters' forwards run under (spec_decode/eagle3.py).
_DRAFT_MODEL_TAG = "eagle_head"


def _use_remote_dma_dcp(
    num_tokens,
    heads: int,
    kv_cache_shape,
    kv_layout,
    dcp_world_size: int,
    query_itemsize: int = 2,
) -> bool:
    """Whether this step takes the remote-DMA ops
    (TPU_DCP_GQA_REMOTE_DMA_MAX_TOKENS).

    The token count is compared at trace time, so only a module traced per
    bucket group may compare it: the backbone, and a draft traced inside its
    warmup (`shape_variants.can_branch_on_token_count`). A draft traced once
    for every bucket and other modules keep the XLA collectives, and the trace
    check comes first so they never compare it. The merge and the new-token
    KV write take only some shapes (`merge_supports`, `cp_kv_write.supports`),
    and the merge reads the cache pass's LSE rows as whole 32-bit words of
    16-bit heads; other steps keep the XLA collectives and the NEW_TOKENS_ONLY
    pass.
    """
    limit = envs.TPU_DCP_GQA_REMOTE_DMA_MAX_TOKENS
    kv_layout = _batched_rpa_configs.KVLayout(kv_layout)
    return (
        limit > 0
        and (
            vllm_compilation_backends.model_tag == "backbone"
            or (
                envs.TPU_DCP_GQA_REMOTE_DMA_DRAFT
                and vllm_compilation_backends.model_tag == _DRAFT_MODEL_TAG
                and shape_variants.can_branch_on_token_count()
            )
        )
        and num_tokens <= limit
        and merge_supports(num_tokens, heads)
        and query_itemsize * LSE_PACKING == 4
        and heads * dcp_world_size % LSE_PACKING == 0
        and _cp_kv_write.supports(
            num_tokens,
            _cp_kv_write.page_size(kv_cache_shape, kv_layout),
            kv_layout,
            dcp_world_size,
        )
    )


# ---------------------------------------------------------------------------
# Top-level DCP forward
# ---------------------------------------------------------------------------


def forward_with_dcp(
    *,
    layer,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata,
    sliding_window: int | None,
    sm_scale: float,
    logits_soft_cap: float | None,
    kv_cache_quantized_dtype,
    dcp_world_size: int,
    dcp_rank: int,
    kv_layout: _batched_rpa_configs.KVLayout = (
        _batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE
    ),
    decode_query_size: int = 1,
    remote_dma_ops: DcpRemoteDmaOps | None = None,
    kv_page_run: int = 1,
) -> torch.Tensor:
    """Two-pass DCP attention forward.
    1. CACHE_ONLY: query is all-gathered by heads to attend every rank's KV
        shard, then partials are merged by `cp_lse_ag_out_rs` back to own heads.
    2. NEW_TOKENS_ONLY: new tokens aren't DCP-sharded (every rank has the
        full local K/V for this step), so this rank's own heads attend
            directly; no gather/combine needed.

    With `remote_dma_ops` (`build_dcp_remote_dma_ops`), steps of at most
    TPU_DCP_GQA_REMOTE_DMA_MAX_TOKENS tokens (`_use_remote_dma_dcp`) take the
    gather and the merge as one-round Pallas remote DMAs instead
    (`kernels/collectives/dcp_merge.py`): the merge exchanges the cache-pass
    partials and attends the new tokens while they fly, in place of the
    NEW_TOKENS_ONLY pass, whose KV write the cache pass does (SEQ_ALONG_LANE)
    or a small op.
    """
    dcp_group = get_dcp_group()
    if dcp_group is None:
        raise RuntimeError("DCP group not initialized; cannot run DCP attention.")

    q_scale = None
    k_scale = layer._k_scale_float if kv_cache_quantized_dtype else None
    v_scale = layer._v_scale_float if kv_cache_quantized_dtype else None

    cache_kernel, new_kernel = build_dcp_kernels(
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        logits_soft_cap=logits_soft_cap,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        cp_group_size=dcp_world_size,
        cp_rank=dcp_rank,
        kv_layout=kv_layout,
        decode_query_size=decode_query_size,
        kv_page_run=kv_page_run,
    )

    remote_dma = remote_dma_ops is not None and _use_remote_dma_dcp(
        query.shape[0],
        query.shape[1],
        kv_cache.shape,
        kv_layout,
        dcp_world_size,
        query.element_size(),
    )
    # A draft writes the new tokens first (see below); otherwise SEQ_ALONG_LANE
    # pages take them in the cache pass itself, while its KV DMAs fly, instead
    # of in a launch of their own after it.
    draft = vllm_compilation_backends.model_tag == _DRAFT_MODEL_TAG
    cache_writes_new_kv = (
        remote_dma
        and not draft
        and _batched_rpa_configs.KVLayout(kv_layout)
        == _batched_rpa_configs.KVLayout.SEQ_ALONG_LANE
    )
    if remote_dma:
        # The merge reads the pass's LSE rows as the kernel writes them.
        cache_kernel, _ = build_dcp_kernels(
            sliding_window=sliding_window,
            sm_scale=sm_scale,
            logits_soft_cap=logits_soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            cp_group_size=dcp_world_size,
            cp_rank=dcp_rank,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
            kv_page_run=kv_page_run,
            cache_writes_new_kv=cache_writes_new_kv,
            raw_lse=True,
        )
    shared_args = (
        key,
        value,
        attn_metadata.seq_lens,
        attn_metadata.block_tables,
        attn_metadata.query_start_loc,
        attn_metadata.request_distribution,
        q_scale,
        k_scale,
        v_scale,
    )
    if remote_dma:
        gather_heads, exchange_merge, write_kv, attn = remote_dma_ops
        if (attn.k_scale, attn.v_scale) != (k_scale or 1.0, v_scale or 1.0):
            raise ValueError(
                f"KV scales {k_scale}, {v_scale} differ from the {attn.k_scale}, "
                f"{attn.v_scale} the DCP merge was built with"
            )
        # In a draft this is the module's only attention layer, so its first
        # use of the step's metadata decides the order of the trace's inputs,
        # which the bucket hand-over between this trace and the XLA-path trace
        # of the draft's larger buckets needs to agree
        # (`shape_variants.BucketExecutables`): writing the new tokens first
        # uses them in the cache pass's order, as that trace does.
        new_kv_args = (
            kv_cache,
            key,
            value,
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
        if draft:
            write_kv(*new_kv_args)
        # The step's token count (padded entries repeat the last offset): the
        # remote DMAs move only the valid rows, so the gathered query's padding
        # rows are unwritten; only the RPA passes, which read no padding row,
        # may consume it. It has to be a step input: a constant count (the
        # bucket size) makes the gather's scalar operands constants that XLA
        # folds differently on each rank, so the ranks' programs, and the
        # address of the gather's output that peers write by remote DMA,
        # differ (`build_dcp_remote_dma_ops`).
        num_valid = attn_metadata.query_start_loc[-1:]
        query_across_dcp = gather_heads(query.contiguous(), num_valid)
        ctx_output, ctx_lse, reached = cache_kernel(
            kv_cache, query_across_dcp, *shared_args
        )
        # The merge attends the new tokens, so no NEW_TOKENS_ONLY pass runs:
        # write them as it would, unless the cache pass or the draft did.
        if not draft and not cache_writes_new_kv:
            write_kv(*new_kv_args)
        output = exchange_merge(
            ctx_output,
            ctx_lse,
            reached,
            query,
            key,
            value,
            num_valid,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
    else:
        query_across_dcp = dcp_group.all_gather(query.contiguous(), dim=1)
        ctx_output, ctx_lse = cache_kernel(kv_cache, query_across_dcp, *shared_args)
        # The backbone's partials are weighted and cross the reduce-scatter in
        # the output's precision (the MLA merge reduce-scatters in it too); the
        # drafter keeps f32.
        rs_dtype = (
            ctx_output.dtype
            if envs.TPU_DCP_RS_OUT_PRECISION
            and vllm_compilation_backends.model_tag == "backbone"
            else None
        )
        ctx_output, ctx_lse = cp_lse_ag_out_rs(
            ctx_output,
            ctx_lse,
            dcp_group,
            return_lse=True,
            rs_dtype=rs_dtype,
            weight_in_rs_dtype=True,
        )

        new_output, new_lse = new_kernel(kv_cache, query, *shared_args)

        output, _ = merge_attn_results(ctx_output, ctx_lse, new_output, new_lse)
        output = output.to(new_output.dtype)  # f32 ctx_lse promotes the merge

    if not torch.compiler.is_compiling():
        synchronize_tensors(kv_cache, wait=False)
    return output
