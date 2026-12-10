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
"""Paged attention with Inkling's relative position bias.

Per layer, ``inkling_attention`` writes this step's K/V into the layer's
Pallas paged KV cache and returns the attention output of every token:

* token ``t`` of request ``r`` sits at position ``p_t = seq_lens[r] -
  query_len[r] + (t - query_start_loc[r])`` and attends to the keys of ``r`` at
  positions ``p_k`` with ``0 <= p_t - p_k`` (and ``< sliding_window``, if set);
* ``logit = sm_scale * q.k + rel_states[t, h] @ rel_proj[:, p_t - p_k]``, the
  bias being 0 for distances ``>= rel_proj.shape[1]``;
* with ``log_scaling = (n_floor, alpha)``, both terms are scaled by
  ``tau(p_t) = 1 + alpha * log(max((p_t + 1) / n_floor, 1))``, q in fp32 and
  rounded back to its dtype (HF's global layers);
* local query head ``j`` reads local KV head ``j // (Hq / Hkv)``.

Tokens past ``query_start_loc[request_distribution[2]]`` are padding: they
neither write the cache nor read it, and return zeros.

XLA path, vectorized over segments: the intersections of a grid of
``chunk``-token blocks with the requests, so each segment is a run of
consecutive tokens of one request. All segments are computed together, with
one page gather per key range and no per-segment loop. Every segment reads

* a near band of whole pages covering distances ``[0, near_span)`` of all its
  rows, ``near_span`` being the window or the bias extent. Its bias comes from
  the ``kernels/rel_bias.py`` kernel (a matmul and a strided roll per tile);
* without a window, the far keys (distance ``>= rel_extent``, no bias) of the
  request's pages, in key blocks sized to a memory budget, over the fewest
  quarters of the page table that cover the longest request (``lax.switch``).
  With one block the probabilities are normalized before their bf16 cast, as
  in HF; with several the softmax is online (bf16 unnormalized weights,
  rescaled per block, divided at the end).

Small-table lookups avoid scatters and element gathers (see ``ragged.py``), and
the score and value matmuls contract over the interleaved (K, V) rows of the
gathered pages, since slicing K or V out costs a relayout copy on TPU. With
several KV heads and grouped queries XLA miscompiles the interleaved value
matmul on TPU when two of them are summed or accumulated (the global layers'
near band plus far keys), so there the value matmul reads V sliced out.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import merge_kv
from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc
from vllm_torchtpu.models.inkling.kernels.rel_bias import relative_bias
from vllm_torchtpu.models.inkling.ops.ragged import (
    lookup,
    one_hot,
    rank_positions,
    token_sequence_ids,
)

_MAX_CHUNK_TOKENS = 128
# Page gather of a segment's key window, in query rows of score and value
# matmuls over the same window: 512 B per key at ~0.7 TB/s gather bandwidth
# against ~5 ps per key and row (XProf of the 32- to 8192-token buckets).
_SEGMENT_COST_ROWS = 150
# fp32 logits plus gathered K/V of one far key block over all segments.
_FAR_BLOCK_BYTES = 512 << 20
# Far windows compiled per call, by whole fractions of the page table.
_FAR_WINDOW_VARIANTS = 4
_NEG = float(jnp.finfo(jnp.float32).min)


def segment_chunk_tokens(num_tokens: int, num_seqs: int) -> int:
    """Grid block size minimizing ``segments * (_SEGMENT_COST_ROWS + chunk)``:
    each segment gathers its key window once, and each of its ``chunk`` query
    rows costs matmuls and exponentials over it. 1 or whole sublane tiles, as
    ``relative_bias`` needs."""

    def cost(chunk: int) -> int:
        segments = min(-(-num_tokens // chunk) + num_seqs, num_tokens)
        return segments * (_SEGMENT_COST_ROWS + chunk)

    return min((1, *range(8, _MAX_CHUNK_TOKENS + 1, 8)), key=cost)


def _segment_table(
    sequence_ids: jax.Array,
    total_tokens: jax.Array,
    *,
    chunk: int,
    num_segments: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Returns ``(start, length)`` of the segments, padded to ``num_segments``
    with zero-length entries, and the segment and offset in it of every
    token."""
    num_tokens = sequence_ids.shape[0]
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    new_sequence = jnp.append(True, sequence_ids[1:] != sequence_ids[:-1])
    is_start = (token < total_tokens) & ((token % chunk == 0) | new_sequence)
    count = jnp.cumsum(is_start.astype(jnp.int32))
    start = rank_positions(count, num_segments)
    end = jnp.minimum(jnp.append(start[1:], num_tokens), total_tokens)
    offset = token - jax.lax.cummax(jnp.where(is_start, token, 0))
    return start, jnp.maximum(end - start, 0), count - 1, offset


def rel_paged_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_states: jax.Array,
    rel_proj: jax.Array,
    kv_cache: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    sm_scale: float,
    sliding_window: int | None,
    log_scaling: tuple[float, float] | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(out [T, Hq, D] in q.dtype, updated kv_cache)``.

    Args:
      q: ``[T, Hq, D]``; k, v: ``[T, Hkv, D]`` in the cache dtype.
      rel_states: ``[T, Hq, R]``; rel_proj: ``[R, E]``.
      kv_cache: ``[pages, page_size, 2 * Hkv / packing, packing, D_pad]``, K and
        V of head ``h`` interleaved at rows ``2h, 2h + 1`` (``merge_kv``).
      block_tables: flat ``[max_num_seqs * pages_per_seq]``.
      seq_lens: ``[max_num_seqs]`` lengths including this step's tokens.
      query_start_loc: ``[max_num_seqs + 1]``.
      request_distribution: ``[3]``, active request count at index 2.
      sm_scale: multiplier of ``q.k``.
      sliding_window: attend to distances ``< sliding_window``; None for all.
      log_scaling: ``(n_floor, alpha)`` of the position scaling ``tau``; None
        for none.
      interpret: run the Pallas pieces on the host, for tests without a TPU.
    """
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    num_pages, page_size = kv_cache.shape[:2]
    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    rel_extent = rel_proj.shape[1]
    group = num_q_heads // num_kv_heads
    kv_itemsize = kv_cache.dtype.itemsize
    if num_q_heads % num_kv_heads or k.shape != v.shape:
        raise ValueError(f"Bad GQA shapes q={q.shape} k={k.shape} v={v.shape}.")
    if k.dtype != kv_cache.dtype or v.dtype != kv_cache.dtype:
        raise NotImplementedError(
            f"K/V dtype {k.dtype} must match the KV cache dtype {kv_cache.dtype}; "
            "a quantized KV cache is not supported by this attention."
        )
    if sliding_window is not None and sliding_window < 1:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}.")
    if math.prod(kv_cache.shape[2:4]) != 2 * num_kv_heads:
        raise NotImplementedError(
            f"KV cache {kv_cache.shape} pads the {num_kv_heads} K/V head pairs."
        )

    # Past the active requests qsl repeats their token total.
    _, qsl, query_lens = clip_query_start_loc(query_start_loc, request_distribution)
    total_tokens = jnp.minimum(qsl[-1], num_tokens)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    sequence_ids = token_sequence_ids(qsl, num_tokens)
    context_lens = seq_lens - query_lens
    positions = token + lookup(context_lens - qsl[:-1], sequence_ids)
    tau = None
    if log_scaling is not None:
        n_floor, alpha = log_scaling
        tau = 1.0 + alpha * jnp.log(
            jnp.maximum((positions + 1).astype(jnp.float32) / n_floor, 1.0)
        )
        q = (q.astype(jnp.float32) * tau[:, None, None]).astype(q.dtype)

    def page_of(seq: jax.Array, logical_page: jax.Array) -> jax.Array:
        logical_page = jnp.clip(logical_page, 0, pages_per_seq - 1)
        page = block_tables[seq * pages_per_seq + logical_page]
        return jnp.clip(page, 0, num_pages - 1)

    # The pages of the tokens' requests as a one-hot matmul (exact below 2**24),
    # then the column of each token's page; see ragged.py.
    table = jnp.dot(
        one_hot(sequence_ids, max_num_seqs, jnp.float32),
        block_tables.reshape(max_num_seqs, pages_per_seq).astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    logical_page = jnp.clip(positions // page_size, 0, pages_per_seq - 1)
    token_page = jnp.sum(
        jnp.where(one_hot(logical_page, pages_per_seq, jnp.bool_), table, 0), axis=1
    ).astype(jnp.int32)
    write_page = jnp.where(
        token < total_tokens, jnp.clip(token_page, 0, num_pages - 1), num_pages
    )
    kv_cache = kv_cache.at[write_page, positions % page_size].set(
        merge_kv(k, v), mode="drop"
    )

    # Every segment holds at least one token.
    chunk = segment_chunk_tokens(num_tokens, max_num_seqs)
    num_segments = min(-(-num_tokens // chunk) + max_num_seqs, num_tokens)
    seg_start, seg_len, token_segment, token_offset = _segment_table(
        sequence_ids, total_tokens, chunk=chunk, num_segments=num_segments
    )
    first_token = jnp.minimum(seg_start, num_tokens - 1)
    seq = sequence_ids[first_token]
    first_pos = positions[first_token]
    row = jnp.arange(chunk, dtype=jnp.int32)
    live = row < seg_len[:, None]  # [S, C]
    tokens = jnp.minimum(seg_start[:, None] + row, num_tokens - 1)

    def gather_kv(logical_pages: jax.Array) -> jax.Array:
        """Pages ``[S, P]`` as ``[S, P * page_size, Hkv, 2 (K, V), D]``."""
        kv = kv_cache[page_of(seq[:, None], logical_pages)]
        return kv.reshape(num_segments, -1, num_kv_heads, 2, kv.shape[-1])[
            ..., :head_dim
        ]

    # Heads before rows, so the score matmuls come out as [S, Hkv, G * C, K].
    # The matmuls contract over (K/V row, D) with zeros against the V rows: a
    # K-only operand would cost a relayout copy of every gathered page on TPU.
    qg = jnp.swapaxes(q[tokens], 1, 2).reshape(
        num_segments, num_kv_heads, group, chunk, head_dim
    )
    q_kv = jnp.stack([qg, jnp.zeros_like(qg)], axis=-2)

    def scores(kv: jax.Array) -> jax.Array:
        """``sm_scale * q.k`` as ``[S, Hq, C, K]``."""
        out = jnp.einsum(
            "sngcjd,sknjd->sngck", q_kv, kv, preferred_element_type=jnp.float32
        )
        return out.reshape(num_segments, num_q_heads, chunk, -1) * sm_scale

    # Near band: distances [0, near_span) of every row, with the bias.
    near_span = rel_extent if sliding_window is None else sliding_window
    near_pages = min(
        pages_per_seq, -(-(near_span + chunk + page_size - 2) // page_size)
    )
    near_keys = near_pages * page_size
    first_page = jnp.maximum(first_pos - near_span + 1, 0) // page_size
    # Distance of row c to near key j is shift + c - j.
    shift = first_pos - first_page * page_size
    dist = shift[:, None, None] + row[:, None] - jnp.arange(near_keys)
    near_ok = live[:, :, None] & (dist >= 0) & (dist < near_span)
    rel_rows = jnp.swapaxes(rel_states[tokens], 1, 2)
    # tau of each segment row, scaling its bias.
    row_tau = None if tau is None else tau[tokens][:, None, :, None]

    def near_band() -> tuple[jax.Array, jax.Array, jax.Array]:
        """Masked near logits ``[S, Hq, C, near_keys]``, their K/V, and their
        row max."""
        kv = gather_kv(first_page[:, None] + jnp.arange(near_pages, dtype=jnp.int32))
        bias = relative_bias(
            rel_rows,
            rel_proj,
            shift,
            num_keys=near_keys,
            max_shift=near_span + page_size - 2,
            interpret=interpret,
        )
        if row_tau is not None:
            bias = bias * row_tau
        logits = jnp.where(near_ok[:, None], scores(kv) + bias, _NEG)
        return logits, kv, logits.max(-1)

    def attend(
        logits: jax.Array, kv: jax.Array, top: jax.Array, denom: jax.Array
    ) -> jax.Array:
        """``softmax-weights @ values`` as fp32 ``[S, Hq, C, D]``."""
        probs = (jnp.exp(logits - top[..., None]) / denom[..., None]).astype(kv.dtype)
        probs = probs.reshape(num_segments, num_kv_heads, group, chunk, -1)
        if num_kv_heads > 1 and group > 1:
            # Several KV heads with grouped queries: XLA on TPU miscompiles the
            # interleaved form when two products are summed or accumulated.
            out = jnp.einsum(
                "sngck,sknd->sngcd",
                probs,
                kv[..., 1, :],
                preferred_element_type=jnp.float32,
            )
        else:
            out = jnp.einsum(
                "sngck,sknjd->sngcjd", probs, kv, preferred_element_type=jnp.float32
            )[..., 1, :]
        return out.reshape(num_segments, num_q_heads, chunk, head_dim)

    if sliding_window is not None:
        near_logits, near_kv, top = near_band()
        denom = jnp.exp(near_logits - top[..., None]).sum(-1)
        out = attend(near_logits, near_kv, top, denom)
    else:
        # Far keys: row c reads key position p iff p <= first_pos + c - E.
        far_last = jnp.where(live, first_pos[:, None] + row - rel_extent, -1)
        far_last = far_last[:, None, :, None]

        def merge_stats(
            top: jax.Array, denom: jax.Array, logits: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Running max and denominator, and the factor rescaling the old."""
            new_top = jnp.maximum(top, logits.max(-1))
            rescale = jnp.exp(top - new_top)
            denom = denom * rescale + jnp.exp(logits - new_top[..., None]).sum(-1)
            return new_top, denom, rescale

        def attend_far(far_pages: int) -> jax.Array:
            """The attention output over the near band and far pages
            ``[0, far_pages)`` (all far keys of every request)."""
            # Per page: the fp32 logits and the gathered K/V of every segment.
            page_bytes = (
                num_segments
                * page_size
                * (num_q_heads * chunk * 4 + 2 * num_kv_heads * head_dim * kv_itemsize)
            )
            num_blocks = -(-page_bytes * far_pages // _FAR_BLOCK_BYTES)
            block_pages = -(-far_pages // max(num_blocks, 1))
            num_blocks = -(-far_pages // block_pages)

            def far_block(b: jax.Array | int) -> tuple[jax.Array, jax.Array]:
                first = b * block_pages
                pages = first + jnp.arange(block_pages, dtype=jnp.int32)
                kv = gather_kv(jnp.broadcast_to(pages, (num_segments, block_pages)))
                key_pos = first * page_size + jnp.arange(block_pages * page_size)
                return jnp.where(key_pos <= far_last, scores(kv), _NEG), kv

            # Inside the branch, so the near page gather overlaps the far one.
            near_logits, near_kv, top = near_band()
            denom = jnp.exp(near_logits - top[..., None]).sum(-1)
            if num_blocks == 1:
                far_logits, far_kv = far_block(0)
                far_top, denom, _ = merge_stats(top, denom, far_logits)
                out = attend(near_logits, near_kv, far_top, denom)
                return out + attend(far_logits, far_kv, far_top, denom)
            # Online softmax: unnormalized weights, rescaled per block.
            ones = jnp.ones_like(denom)

            def block_step(
                b: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                top, denom, acc = carry
                logits, kv = far_block(b)
                top, denom, rescale = merge_stats(top, denom, logits)
                acc *= rescale[..., None]
                return top, denom, acc + attend(logits, kv, top, ones)

            _, denom, out = jax.lax.fori_loop(
                0,
                num_blocks,
                block_step,
                (top, denom, attend(near_logits, near_kv, top, ones)),
            )
            return out / denom[..., None]

        # Far pages past the longest request are all masked: run the variant
        # reading the fewest whole quarters of the page table that covers it.
        quarter = -(-pages_per_seq // _FAR_WINDOW_VARIANTS)
        longest = jnp.max(jnp.where(token < total_tokens, positions, 0))
        far_pages_needed = jnp.maximum(longest - rel_extent, 0) // page_size + 1
        out = jax.lax.switch(
            jnp.clip((far_pages_needed - 1) // quarter, 0, _FAR_WINDOW_VARIANTS - 1),
            [
                functools.partial(attend_far, min(pages_per_seq, (v + 1) * quarter))
                for v in range(_FAR_WINDOW_VARIANTS)
            ],
        )
    rows = jnp.swapaxes(out, 1, 2).reshape(num_segments * chunk, num_q_heads, -1)
    picked = rows[token_segment * chunk + token_offset]
    out = jnp.where((token < total_tokens)[:, None, None], picked, 0)
    return out.astype(q.dtype), kv_cache


def inkling_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    kv_cache: torch.Tensor,
    *,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    sm_scale: float,
    sliding_window: int | None,
    log_scaling: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Torch entry of ``rel_paged_attention``; updates
    ``kv_cache`` in place and returns the attention output."""
    n_floor, alpha = log_scaling or (0.0, 0.0)
    new_kv_cache, out = _attention_op(
        kv_cache,
        q,
        k,
        v,
        rel_states,
        rel_proj,
        block_tables,
        seq_lens,
        query_start_loc,
        request_distribution,
        sm_scale,
        0 if sliding_window is None else sliding_window,
        float(n_floor),
        float(alpha),
    )
    # Donation plus copy_ is aliased in place by XLA, as for the RPA kernel.
    kv_cache.copy_(new_kv_cache)
    return out


@pallas.jax_op("pallas::inkling_rel_attention", donate_argnums=(0,))
def _attention_op(
    kv_cache: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_states: jax.Array,
    rel_proj: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sm_scale: float,
    sliding_window: int,
    log_scaling_n_floor: float,
    log_scaling_alpha: float,
) -> tuple[jax.Array, jax.Array]:
    out, kv_cache = rel_paged_attention(
        q,
        k,
        v,
        rel_states,
        rel_proj,
        kv_cache,
        block_tables,
        seq_lens,
        query_start_loc,
        request_distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window or None,
        log_scaling=(
            (log_scaling_n_floor, log_scaling_alpha) if log_scaling_n_floor else None
        ),
    )
    return kv_cache, out


@_attention_op.register_fake
def _(
    kv_cache: torch.Tensor, q: torch.Tensor, *args: object
) -> tuple[torch.Tensor, torch.Tensor]:
    del args
    return torch.empty_like(kv_cache), torch.empty_like(q)
