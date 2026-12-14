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
"""Sparse MLA (DSA) attention with ERNIE 5.5's per-head attention sinks;
`ops/sink_sparse_mla.py` calls it for the DSA layers."""

# Copied from vllm_torchtpu/layers/core/attention_interface.py at 498a0df735;
# changes: the `attention_sinks` argument, folded into the kernel's
# normalized output from its log-sum-exp by `apply_attention_sinks`.

from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import shard_map
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import SparseMLAKVCacheSpec
from vllm_torchtpu.layers.core.attention_interface import (
    _resolve_sparse_mla_split_q,
    _sparse_mla_gather_kwargs,
    sparse_mla_cache_partition_spec,
    sparse_mla_chunk_kwargs,
    sparse_mla_ragged_paged_attention,
    sparse_mla_write_kv_shard,
)


def apply_attention_sinks(
    output: jax.Array, lse: jax.Array, sinks: jax.Array
) -> jax.Array:
    """Fold per-head sink logits into a normalized attention output.

    With ``L = exp(lse)`` the kernel's softmax denominator, a sink adds
    ``exp(sink)`` to it: ``o * L / (L + exp(sink)) = o * sigmoid(lse - sink)``.

    Args:
      output: ``[T, H, D]`` softmax-normalized attention output.
      lse: ``[T, H]`` f32 log-sum-exp of the scaled scores.
      sinks: ``[H]`` sink logits.
    """
    keep = jax.nn.sigmoid(lse - sinks.astype(jnp.float32))
    return (output.astype(jnp.float32) * keep[..., None]).astype(output.dtype)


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
    sparsecore_gather_ring: bool = True,
    attention_sinks: jax.Array | None = None,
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
      sparsecore_gather_ring: Whether the SparseCore KV gather uses its DMA
        ring; false serves it with the nested `emit_pipeline` gather.
      attention_sinks: Per-head sink logits (`[num_heads]` f32), added to
        each softmax denominator as `exp(sink)`. Applied to the normalized
        output from the kernel's log-sum-exp: `o * sigmoid(lse - sink)`.
        Not supported with masked-dense routing.

    Returns:
      A tuple containing:
        - The updated `kv_cache_nope`.
        - The updated `kv_cache_rope`.
        - The sparse attention output (`[num_tokens, num_heads, lkv_dim]`).

    Contract notes:
      * By default (`TPU_MLA_SPARSE_SPLIT_Q=0`), the kernel takes a single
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
    # Both gather implementations move 512 NoPE bytes and one padded
    # 128-byte RoPE row per token; other head dims do not fit their address
    # arithmetic.
    lkv_dim, rope_dim = kv_c_normed.shape[-1], k_pe.shape[-1]
    word_bytes = kv_cache_utils.WORD_BYTES
    lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert lkv_dim == word_bytes * lane_bytes and rope_dim * 2 == lane_bytes, (
        "dsa_gather used in the sparse MLA kernel needs the fp8 nope "
        f"head dimension to be {word_bytes * lane_bytes} and the fp8 "
        f"rope head dimension to be {lane_bytes // 2}, got {lkv_dim}+"
        f"{rope_dim}"
    )

    if attention_sinks is not None and allow_masked_dense:
        raise NotImplementedError(
            "sparse MLA attention sinks need the sparse kernel's log-sum-exp; "
            "masked-dense routing has none, so do not admit a layer with sinks."
        )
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
    sink_args: tuple[jax.Array, ...] = ()
    if attention_sinks is not None:
        in_specs += (P(None),)
        sink_args = (attention_sinks,)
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
        *sinks,
    ):
        sinks_ = sinks[0] if sinks else None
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
        result = sparse_mla_ragged_paged_attention(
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
            return_lse=sinks_ is not None,
            **chunk_kwargs,
            **split_kwargs,
        )
        output = (
            result
            if sinks_ is None
            else apply_attention_sinks(
                *cast(tuple[jax.Array, jax.Array], result), sinks_
            )
        )

        lkv_dim = ql_nope.shape[-1]
        # On the concat path, the kernel's output is lkv_dim + rope_dim wide
        # (on the split-q path it is already lkv_dim wide); drop any rope tail
        # before the W_UV projection.
        return output[..., :lkv_dim], kv_cache_nope, kv_cache_rope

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
        *sink_args,
    )
    return new_kv_cache_nope, new_kv_cache_rope, output
