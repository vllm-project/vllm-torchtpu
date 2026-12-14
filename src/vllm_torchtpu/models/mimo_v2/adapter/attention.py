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
"""MiMo-V2 attention on the model's own copy of the RPA v3 kernel.

MiMo-V2's SWA layers need three things the shared RPA v3 kernel does not do:
attention sinks at head dim 192, writing every new token of a sliding-window
prefill to the cache, and KV blocks capped at the window
(`../kernels/ragged_paged_attention_v3.py`). `use_mimo_v2_rpa_kernel` points a
layer's Pallas attention impl at that copy through the entry chain below,
copied from the shared one so that it reaches the copy and passes it the sinks.
Every other model keeps the shared kernel.
"""

import functools
import math
from collections.abc import Callable
from typing import Any, cast

import jax
from jax.experimental import shard_map
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from torch_tpu._internal.pallas import pallas as pallas_impl
from vllm.model_executor.layers.attention import Attention

# Under both names its source modules use, so the copies below stay verbatim.
import vllm_torchtpu.kernels.experimental.batched_rpa.wrapper as rpa_batched
import vllm_torchtpu.kernels.experimental.batched_rpa.wrapper as rpa_batched_wrapper
import vllm_torchtpu.models.mimo_v2.kernels.ragged_paged_attention_v3 as rpa_default
from vllm_torchtpu.block_major_pool import kernel_view
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
    _reshape_packed_kv_cache,
)
from vllm_torchtpu.layers.core.attention_interface import (
    _live_rows,
    ragged_paged_attention_hd64,
    uses_seq_along_lane_kv_page,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.tpu_info import get_chip_version

ragged_paged_attention = rpa_default.ragged_paged_attention

# A prefix of its own keeps this kernel's ops out of the registry entries that
# layers on the shared kernel reuse (`_build_rpa_kernel` keys on the prefix).
# TPU_KERNEL_ITER_MODE splits graphs at the shared prefixes' op names only.
_KERNEL_OP_PREFIX = "pallas::rpa_kernel_mimo_v2"


def use_mimo_v2_rpa_kernel(attn: Attention) -> None:
    """Run `attn` on `mimo_v2_rpa_kernel` instead of the shared RPA v3 entry.

    Only the default Pallas backend's impl is rebound. The batched-RPA backend
    (`--attention-backend CUSTOM`) keeps its own kernel, which has no sinks.
    """
    impl = attn.impl
    if type(impl) is not PallasAttentionBackendImpl:
        return
    # Instance attributes shadow the ClassVars, as the runner's draft rebind does.
    impl._kernel_entry = mimo_v2_rpa_kernel  # pyrefly: ignore[read-only]
    impl._kernel_op_prefix = _KERNEL_OP_PREFIX  # pyrefly: ignore[read-only]


# Copied from vllm_torchtpu/layers/core/attention_interface.py at 498a0df735;
# changes: sinks for any head dim of the RPA v3 kernel, and the window
# passed to the capped (local) path's block sizes.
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

    if attention_sink is not None and not (use_hd64 or func is ragged_paged_attention):
        raise NotImplementedError(
            "Attention sinks are supported by the RPA v3 kernels only"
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
                sliding_window=attention_chunk_size,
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


# Copied from vllm_torchtpu/layers/core/attention_interface.py at 498a0df735;
# unchanged, it calls this module's `sharded_ragged_paged_attention`.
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


# Copied from vllm_torchtpu/layers/adapter/attention.py at 498a0df735; unchanged,
# it calls this module's `attention`.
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


# Copied from `_pallas_rpa_kernel_default` in
# vllm_torchtpu/layers/adapter/attention.py at 498a0df735; changes: the name, and
# `ragged_paged_attention` is this model's kernel.
def mimo_v2_rpa_kernel(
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
) -> tuple[jax.Array, jax.Array]:
    """MiMo-V2's Pallas RPA kernel entry, set by `use_mimo_v2_rpa_kernel`.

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
    )
