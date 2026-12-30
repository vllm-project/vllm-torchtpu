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

import dataclasses
import functools
import importlib
from typing import Any, Literal

import jax
import torch
from jax.experimental.pallas import tpu as pltpu
from torch.tpu import pallas

from vllm_torchtpu import envs

try:
    _decode_switches = importlib.import_module("vllm_torchtpu.decode_switches")
except ImportError:
    _decode_switches = None
from vllm_torchtpu.distributed.dcp import get_dcp_group
from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as _batched_rpa_configs,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    wrapper as _batched_rpa_wrapper,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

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
    cache_run_ratio: int = 1,
    decode_block_bkv: int | None = None,
    decode_block_batch: int | None = None,
    verify_window: bool = False,
    q_is_fp8_u8: bool = False,
    use_dcp_new_decode_window: bool = False,
    compact_lse: bool | Literal["auto"] = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One DCP pass (CACHE_ONLY or NEW_TOKENS_ONLY). Returns (new_kv_cache,
    output, lse). decode_query_size widens the DECODE bucket so speculative
    verify windows (K + 1 tokens) run there instead of in MIXED.
    cp_group_size/cp_rank select schedule_cp.CPMetadataComputer
    inside ragged_paged_attention, needed by both scopes: CACHE_ONLY to
    compute this rank's local cache length, NEW_TOKENS_ONLY to land the
    write on the right physical page of this rank's DCP-interleaved
    kv_cache (its own write offset is otherwise global, not rank-local).
    """
    import jax.numpy as jnp

    out_dtype = jnp.dtype(jnp.bfloat16) if q_is_fp8_u8 else jnp.dtype(query.dtype)
    q_compute_dtype = (
        jnp.dtype(jnp.float8_e4m3fn) if q_is_fp8_u8 else jnp.dtype(query.dtype)
    )
    # Keep uint8 through prepare_inputs/HBM when q_is_fp8_u8=True so kernel.py
    # bitcasts inside VMEM via strided_load(..., dtype=f8e4m3fn) instead of
    # spilling S(1)->HBM at bitcast_convert_type(u8->f8).
    decode_block_sizes = (
        None
        if decode_block_bkv is None or decode_block_batch is None
        else _batched_rpa_configs.BlockSizes(
            bq_sz=decode_query_size,
            bq_c_sz=decode_query_size,
            bkv_sz=decode_block_bkv,
            batch_size=decode_block_batch,
        )
    )
    if (
        verify_window
        and decode_block_sizes is None
        and attention_scope == _batched_rpa_configs.AttentionScope.CACHE_ONLY
        and decode_query_size > 1
    ):
        page_size = (
            kv_cache.shape[4]
            if kv_layout == _batched_rpa_configs.KVLayout.SEQ_ALONG_LANE
            else kv_cache.shape[1]
        )
        if query.ndim == 4:
            dcp_sz, total_q_tokens, h_loc, head_dim = query.shape
            num_q_heads = dcp_sz * h_loc
        else:
            total_q_tokens, num_q_heads, head_dim = query.shape
        model_cfgs = _batched_rpa_configs.ModelConfigs(
            num_q_heads=num_q_heads,
            num_kv_heads=key.shape[1],
            head_dim=head_dim,
            mask_value=0.0,
        )
        serve_cfgs = _batched_rpa_configs.ServingConfigs(
            num_seqs=seq_lens.shape[0],
            page_size=page_size,
            total_q_tokens=total_q_tokens,
            num_page_indices=block_tables.shape[0],
            dtype_q=q_compute_dtype,
            dtype_kv=kv_cache.dtype,
            dtype_out=out_dtype,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
            cp_group_size=cp_group_size,
            attention_scope=attention_scope,
            cache_run_ratio=cache_run_ratio,
        )
        default, _ = _batched_rpa_wrapper.calculate_block_sizes(
            model_cfgs,
            serve_cfgs,
            pltpu.get_tpu_info().vmem_capacity_bytes,
            decode_query_size=decode_query_size,
        )
        decode_block_sizes = dataclasses.replace(default, bq_c_sz=default.bq_sz)
    sw = _decode_switches.get() if _decode_switches is not None else None
    sw_path = sw.path if sw is not None else (lambda _name: False)
    dcp_new_partition_bkv = (
        4096
        if (
            attention_scope == _batched_rpa_configs.AttentionScope.NEW_TOKENS_ONLY
            and (
                use_dcp_new_decode_window
                or (decode_block_sizes is not None and decode_block_sizes.bkv_sz == 512)
            )
        )
        else None
    )

    cp_rank_arr = jnp.array([cp_rank_val], dtype=jnp.int32)
    output, new_kv_cache, lse = _batched_rpa_wrapper.ragged_paged_attention(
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
        decode_block_sizes=decode_block_sizes,
        return_lse=True,
        # The metadata rule for unreached LSE rows assumes no window.
        init_lse=sliding_window is not None,
        compact_lse=compact_lse,
        out_dtype=out_dtype,
        kv_layout=kv_layout,
        cache_run_ratio=cache_run_ratio,
        skip_empty_modes=sw_path("skip_empty_modes"),
        skip_interior_masks=sw_path("skip_interior_masks"),
        defer_v_load=sw_path("defer_v_load"),
        trim_sched_flush=envs.TPU_BATCHED_RPA_TRIM_SCHED_FLUSH,
        mixed_cache_skip_masks=envs.TPU_BATCHED_RPA_MIXED_CACHE_SKIP_MASKS,
        mixed_cache_carry_only=envs.TPU_BATCHED_RPA_MIXED_CACHE_CARRY_ONLY,
        mixed_cache_qc64=envs.TPU_BATCHED_RPA_MIXED_CACHE_QC64,
        direct_fp8_q_qc64=envs.TPU_DCP_Q_AG_FP8_DIRECT_QC64,
        q_compute_dtype=q_compute_dtype if q_is_fp8_u8 else None,
        dcp_new_partition_bkv=dcp_new_partition_bkv,
    )
    return new_kv_cache, output, lse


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


def _fake_dcp_fp8q(kv_cache: torch.Tensor, query: torch.Tensor, *args, **kwargs):
    if query.ndim == 4:
        dcp_sz, m_tok, h_loc, d_head = query.shape
        out_shape = (m_tok, dcp_sz * h_loc, d_head)
        lse_shape = (m_tok, dcp_sz * h_loc)
    else:
        out_shape = query.shape
        lse_shape = (query.shape[0], query.shape[1])
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=query.device)
    lse = torch.empty(lse_shape, dtype=torch.bfloat16, device=query.device)
    return torch.empty_like(kv_cache), out, lse


def _build_dcp_kernel_op(op_name: str, fn, *, fake_fn=_fake_dcp):
    """Wrap fn (a _pallas_rpa_kernel_dcp partial) as a callable kernel.

    kv_cache (arg 0) is donated: CACHE_ONLY never mutates it, so its
    returned new_kv_cache is identical to the input; NEW_TOKENS_ONLY writes
    the new tokens into it. Either way donation lets XLA alias the output
    onto the input pool instead of materializing a second, full-sized copy.
    The kv_cache.copy_ below keeps the caller's tensor validly bound to
    that (possibly aliased) result and compiles to a no-op for CACHE_ONLY.
    """
    op = pallas.jax_op(
        op_name, fn, donate_argnums=(0,), mesh=None, input_partition_specs=None
    )
    op.register_fake(fake_fn)

    def kernel_impl(kv_cache, *args, **kwargs):
        new_kv_cache, output, lse = op(kv_cache, *args, **kwargs)
        kv_cache.copy_(new_kv_cache)
        return output, lse

    return kernel_impl


def dcp_cache_decode_block(
    decode_query_size: int,
) -> tuple[_batched_rpa_configs.BlockSizes | None, bool]:
    """Resolve TPU_BATCHED_RPA_DECODE_BLOCK / VERIFY_BLOCK for DCP CACHE_ONLY."""
    if decode_query_size == 1:
        block = envs.TPU_BATCHED_RPA_DECODE_BLOCK
        if block is None:
            return None, False
        bkv, batch, _ = block
        return (
            _batched_rpa_configs.BlockSizes(
                bq_sz=1, bq_c_sz=1, bkv_sz=bkv, batch_size=batch
            ),
            False,
        )
    verify = envs.TPU_BATCHED_RPA_VERIFY_BLOCK
    if verify is None:
        return None, False
    if not isinstance(verify, tuple):
        return None, True
    bkv, batch, _ = verify
    return (
        _batched_rpa_configs.BlockSizes(
            bq_sz=decode_query_size,
            bq_c_sz=decode_query_size,
            bkv_sz=bkv,
            batch_size=batch,
        ),
        False,
    )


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
    cache_run_ratio: int = 1,
    cache_decode_block: _batched_rpa_configs.BlockSizes | None = None,
    verify_window: bool = False,
    direct_fp8_q: bool = False,
    use_dcp_new_decode_window: bool = False,
) -> tuple:
    """Build and cache the CACHE_ONLY and NEW_TOKENS_ONLY jax_ops.

    Returns:
        (cache_kernel, new_kernel) where each is callable as
        ``kernel(kv_cache, query, key, value, seq_lens, block_tables,
                 query_start_loc, request_distribution, q_scale, k_scale,
                 v_scale) -> (output [T,H,D], lse [T,H])``
    """
    # The adapter uses batched_rpa's equivalent enum. Normalize here so both
    # entry points bind LONGCTX's enum and share ops for the same layout.
    if cache_run_ratio < 1:
        raise ValueError(f"cache_run_ratio must be >= 1, got {cache_run_ratio}")
    kv_layout = _batched_rpa_configs.KVLayout(kv_layout)
    compact_lse: bool | Literal["auto"] = (
        "auto" if envs.TPU_BATCHED_RPA_COMPACT_LSE else False
    )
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
        cache_run_ratio,
        cache_decode_block,
        verify_window,
        compact_lse,
    )
    new_block = envs.TPU_BATCHED_RPA_DCP_NEW_DECODE_BLOCK
    new_bkv = new_block[0] if new_block is not None else None
    new_batch = new_block[1] if new_block is not None else None
    cache_key = ("dcp_cache", *base_key, bool(direct_fp8_q))
    new_key = (
        ("dcp_new", *base_key, use_dcp_new_decode_window)
        if new_block is None
        else ("dcp_new", *base_key, use_dcp_new_decode_window, new_bkv, new_batch)
    )

    cached_cache = _DCP_KERNEL_REGISTRY.get(cache_key)
    cached_new = _DCP_KERNEL_REGISTRY.get(new_key)
    if cached_cache is not None and cached_new is not None:
        return cached_cache, cached_new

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
            cache_run_ratio=cache_run_ratio,
            decode_block_bkv=(
                cache_decode_block.bkv_sz if cache_decode_block is not None else None
            ),
            decode_block_batch=(
                cache_decode_block.batch_size
                if cache_decode_block is not None
                else None
            ),
            verify_window=verify_window,
            q_is_fp8_u8=direct_fp8_q,
            compact_lse=compact_lse,
        )
        op_prefix = (
            f"pallas::rpa_dcp_cache_r{cache_run_ratio}"
            if cache_run_ratio > 1
            else "pallas::rpa_dcp_cache"
        )
        if direct_fp8_q:
            op_prefix += "_fp8q"
        cached_cache = _DCP_KERNEL_REGISTRY[cache_key] = _build_dcp_kernel_op(
            f"{op_prefix}_{_alloc_instance_id()}",
            fn,
            fake_fn=_fake_dcp_fp8q if direct_fp8_q else _fake_dcp,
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
            decode_block_bkv=new_bkv,
            decode_block_batch=new_batch,
            use_dcp_new_decode_window=use_dcp_new_decode_window,
            compact_lse=compact_lse,
        )
        cached_new = _DCP_KERNEL_REGISTRY[new_key] = _build_dcp_kernel_op(
            f"pallas::rpa_dcp_new_{_alloc_instance_id()}", fn
        )

    return cached_cache, cached_new


# ---------------------------------------------------------------------------
# Top-level DCP forward
# ---------------------------------------------------------------------------


def resolve_dcp_q_ag_fp8_mode(
    *,
    dcp_world_size: int,
    kv_cache_quantized_dtype: torch.dtype | None,
    query_dtype: torch.dtype | None = None,
    kv_cache_dtype: torch.dtype | None = None,
    q_scale: float | None = None,
    k_scale: Any = None,
    v_scale: Any = None,
    warn_on_disable: bool = False,
) -> tuple[bool, bool]:
    """Resolve ``(use_q_ag_fp8, direct_fp8_q)`` for DCP ``CACHE_ONLY`` attention.

    Shared by ``initialize_kernel`` (static inputs only, with
    ``warn_on_disable=True``) and ``forward_with_dcp`` (adding runtime
    ``query_dtype`` / ``kv_cache_dtype`` checks) so kernel prebuild and forward
    gating stay aligned.
    """
    if envs.TPU_DCP_Q_AG_FP8_DIRECT and not envs.TPU_DCP_Q_AG_FP8:
        raise ValueError("TPU_DCP_Q_AG_FP8_DIRECT=1 requires TPU_DCP_Q_AG_FP8=1.")
    if not envs.TPU_DCP_Q_AG_FP8:
        return False, False

    reasons: list[str] = []
    if dcp_world_size <= 1:
        reasons.append(f"dcp_world_size={dcp_world_size} (requires > 1)")
    if envs.TPU_BATCHED_RPA_FP8_MODE.lower() != "all":
        reasons.append(
            f"TPU_BATCHED_RPA_FP8_MODE={envs.TPU_BATCHED_RPA_FP8_MODE!r} "
            "(requires 'all')"
        )
    if kv_cache_quantized_dtype != torch.float8_e4m3fn:
        reasons.append(
            f"kv_cache_quantized_dtype={kv_cache_quantized_dtype} "
            "(requires torch.float8_e4m3fn)"
        )
    if query_dtype is not None and query_dtype != torch.bfloat16:
        reasons.append(f"query.dtype={query_dtype} (requires torch.bfloat16)")
    if kv_cache_dtype is not None and kv_cache_dtype != torch.float8_e4m3fn:
        reasons.append(
            f"kv_cache.dtype={kv_cache_dtype} (requires torch.float8_e4m3fn)"
        )
    if q_scale is not None:
        reasons.append("q_scale is not None")
    if isinstance(k_scale, torch.Tensor) or isinstance(v_scale, torch.Tensor):
        reasons.append("per-token k/v scale tensors are unsupported")
    if reasons:
        if warn_on_disable:
            logger.warning_once(
                "Disabling TPU_DCP_Q_AG_FP8: %s.",
                ", ".join(reasons),
            )
        return False, False
    return True, bool(envs.TPU_DCP_Q_AG_FP8_DIRECT)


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
    cache_run_ratio: int = 1,
    cache_decode_block: _batched_rpa_configs.BlockSizes | None = None,
    verify_window: bool = False,
    use_dcp_new_decode_window: bool = False,
) -> torch.Tensor:
    """Two-pass DCP attention forward.
    1. CACHE_ONLY: query is all-gathered by heads to attend every rank's KV
        shard, then partials are merged by `cp_lse_ag_out_rs` back to own heads.
    2. NEW_TOKENS_ONLY: new tokens aren't DCP-sharded (every rank has the
        full local K/V for this step), so this rank's own heads attend
            directly; no gather/combine needed.

    """
    dcp_group = get_dcp_group()
    if dcp_group is None:
        raise RuntimeError("DCP group not initialized; cannot run DCP attention.")

    q_scale = None
    k_scale = layer._k_scale_float if kv_cache_quantized_dtype else None
    v_scale = layer._v_scale_float if kv_cache_quantized_dtype else None

    use_q_ag_fp8, direct_fp8_q = resolve_dcp_q_ag_fp8_mode(
        dcp_world_size=dcp_world_size,
        kv_cache_quantized_dtype=kv_cache_quantized_dtype,
        query_dtype=query.dtype,
        kv_cache_dtype=kv_cache.dtype,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )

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
        cache_run_ratio=cache_run_ratio,
        cache_decode_block=cache_decode_block,
        verify_window=verify_window,
        direct_fp8_q=direct_fp8_q,
        use_dcp_new_decode_window=use_dcp_new_decode_window,
    )

    if use_q_ag_fp8:
        # Opt-in lossy E4M3FN query quantization for CACHE_ONLY: halves
        # all_gather bytes while NEW_TOKENS_ONLY keeps BF16 (unlike the default
        # path where q_scale=None keeps BF16 queries). Carry E4M3FN bytes as
        # uint8 across all_gather; with TPU_DCP_Q_AG_FP8_DIRECT=1, pass uint8
        # straight into CACHE_ONLY without widening back to BF16 first.
        q_fp8 = torch.clamp(query, min=-448.0, max=448.0).to(torch.float8_e4m3fn)
        q_u8 = q_fp8.view(torch.uint8).contiguous()
        q_u8_ag = dcp_group.all_gather(q_u8, dim=1)
        query_across_dcp = (
            q_u8_ag
            if direct_fp8_q
            else q_u8_ag.view(torch.float8_e4m3fn).to(query.dtype)
        )
    else:
        query_across_dcp = dcp_group.all_gather(query.contiguous(), dim=1)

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

    ctx_output, ctx_lse = cache_kernel(kv_cache, query_across_dcp, *shared_args)

    ctx_output, ctx_lse = cp_lse_ag_out_rs(
        ctx_output, ctx_lse, dcp_group, return_lse=True
    )

    new_output, new_lse = new_kernel(kv_cache, query, *shared_args)

    output, _ = merge_attn_results(ctx_output, ctx_lse, new_output, new_lse)
    output = output.to(new_output.dtype)  # f32 ctx_lse promotes the merge

    if not torch.compiler.is_compiling():
        synchronize_tensors(kv_cache, wait=False)
    return output
