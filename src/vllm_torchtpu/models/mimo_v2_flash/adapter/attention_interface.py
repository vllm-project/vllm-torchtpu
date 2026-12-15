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
"""RPA v3 entry points for MiMo-V2-Flash: this directory's kernel, with sinks."""

# Copied from vllm_torchtpu/layers/core/attention_interface.py at 498a0df735;
# changes: `ragged_paged_attention` is kernels/rpa_v3_sinks.py, and
# sharded_ragged_paged_attention passes attention sinks to it. `attention` is
# unchanged; it is copied so that it calls this sharded_ragged_paged_attention.

import functools
from collections.abc import Callable
from typing import Any, cast

import jax
from jax.experimental import shard_map
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

import vllm_torchtpu.kernels.experimental.batched_rpa.wrapper as rpa_batched
import vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel as rpa_default
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.layers.core.attention_interface import (
    _live_rows,
    ragged_paged_attention_hd64,
    uses_seq_along_lane_kv_page,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.mimo_v2_flash.kernels.rpa_v3_sinks import (
    ragged_paged_attention,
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

    if attention_sink is not None and not (
        use_hd64 or rpa_func is ragged_paged_attention
    ):
        raise NotImplementedError(
            "Attention sinks need the RPA v3 kernel (FLASH_ATTN backend) or "
            "head_dim==64; the batched RPA kernel does not support them"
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
