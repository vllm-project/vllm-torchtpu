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
"""Paged attention with Inkling2's relative position bias and per-token sink.

Per layer, ``inkling2_attention`` writes this step's K/V into the layer's
Pallas paged KV cache and returns the attention output of every token, with
the Pallas kernel of ``kernels/rel_sink_attention.py``. The XLA path below,
``rel_sink_paged_attention``, is the reference that kernel is tested against:

* token ``t`` of request ``r`` sits at position ``p_t = seq_lens[r] -
  query_len[r] + (t - query_start_loc[r])`` and attends to the keys of ``r`` at
  positions ``p_k`` with ``0 <= p_t - p_k`` (and ``< sliding_window``, if set);
* ``logit = sm_scale * q.k + rel_states[t, h] @ rel_proj[:, p_t - p_k]``, the
  bias being 0 for distances ``>= rel_proj.shape[1]``;
* the softmax has one extra zero-value column of logit ``sink[t, h]``;
* local query head ``j`` reads local KV head ``j // (Hq / Hkv)``.

Tokens past ``query_start_loc[request_distribution[2]]`` are padding: they
neither write the cache nor read it, and return zeros.

XLA path, vectorized over segments: the intersections of a grid of
``chunk``-token blocks with the requests, so each segment is a run of
consecutive tokens of one request. Every segment reads

* a near band of whole pages covering distances ``[0, near_span)`` of all its
  rows, ``near_span`` being the window or the bias extent. Its bias is one
  batched matmul against per-segment shifted columns of ``rel_proj`` followed
  by a static skew (row ``c`` shifted by ``c``), so no element-wise gather;
* without a window, the far keys (distance ``>= rel_extent``, no bias) of all
  the request's pages, in key blocks sized to a memory budget. With one block
  the probabilities are normalized before their bf16 cast, as in HF; with
  several the softmax is online (bf16 unnormalized weights, rescaled per
  block, divided at the end).
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc
from vllm_torchtpu.models.inkling2_mini.kernels import rel_sink_attention
from vllm_torchtpu.models.inkling2_mini.ops.ragged import (
    rank_positions,
    token_sequence_ids,
)

_MAX_CHUNK_TOKENS = 128
# fp32 logits of one far key block over all segments.
_FAR_BLOCK_LOGITS_BYTES = 256 << 20
_NEG = float(jnp.finfo(jnp.float32).min)


def segment_chunk_tokens(num_tokens: int, num_seqs: int) -> int:
    """Grid block size; ``chunk <= num_tokens / num_seqs`` keeps the padded
    query rows ``(ceil(num_tokens / chunk) + num_seqs) * chunk`` under twice
    ``num_tokens``."""
    return max(1, min(_MAX_CHUNK_TOKENS, num_tokens // max(num_seqs, 1)))


def _segment_table(
    query_start_loc: jax.Array,
    sequence_ids: jax.Array,
    total_tokens: jax.Array,
    *,
    chunk: int,
    num_segments: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Returns ``(start, length)`` of the segments, padded to ``num_segments``
    with zero-length entries, and the segment of every token."""
    num_tokens = sequence_ids.shape[0]
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    is_start = (token < total_tokens) & (
        (token % chunk == 0) | (token == query_start_loc[sequence_ids])
    )
    count = jnp.cumsum(is_start.astype(jnp.int32))
    start = rank_positions(count, num_segments)
    end = jnp.minimum(jnp.append(start[1:], num_tokens), total_tokens)
    return start, jnp.maximum(end - start, 0), count - 1


def _skewed_bias(
    rel_states: jax.Array, rel_proj: jax.Array, shift: jax.Array, num_keys: int
) -> jax.Array:
    """``bias[s, h, c, k] = rel_states[s, c, h] @ rel_proj[:, shift[s] + c - k]``,
    0 where that column is outside ``[0, E)``; ``0 <= shift < num_keys``.

    ``g[s, h, c, u] = bias[s, h, c, u - (C - 1)]`` for ``u < num_keys + C``
    needs one column window of the reversed ``rel_proj`` per segment; reading
    ``g`` with a row stride one short of its width then moves row ``c`` by
    ``c`` (the relative-shift trick).
    """
    _, chunk, num_heads, _ = rel_states.shape
    rel_extent = rel_proj.shape[1]
    width = num_keys + chunk
    # Column u of the window is rel_proj[:, shift + C - 1 - u]: column
    # u + E - C - shift of the reversed matrix, padded to stay in range.
    pad_left = num_keys + chunk
    reversed_proj = jnp.pad(
        rel_proj.astype(jnp.float32)[:, ::-1], ((0, 0), (pad_left, width))
    )
    windows = jax.vmap(
        lambda st: jax.lax.dynamic_slice_in_dim(reversed_proj, st, width, axis=1)
    )(pad_left + rel_extent - chunk - shift)
    g = jnp.einsum(
        "schr,sru->shcu",
        rel_states.astype(jnp.float32),
        windows,
        precision=jax.lax.Precision.HIGHEST,
    )
    lead = g.shape[:2]
    g = g.reshape(*lead, chunk * width)[..., : chunk * (width - 1)]
    g = g.reshape(*lead, chunk, width - 1)
    return g[..., chunk - 1 : chunk - 1 + num_keys]


def rel_sink_paged_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_states: jax.Array,
    rel_proj: jax.Array,
    sink: jax.Array,
    kv_cache: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    sm_scale: float,
    sliding_window: int | None,
) -> tuple[jax.Array, jax.Array]:
    """Returns ``(out [T, Hq, D] in q.dtype, updated kv_cache)``.

    Args:
      q: ``[T, Hq, D]``; k, v: ``[T, Hkv, D]``, in the cache dtype or, for a
        float8_e4m3fn cache, the compute dtype they are cast from.
      rel_states: ``[T, Hq, R]``; rel_proj: ``[R, E]``; sink: ``[T, Hq]``.
      kv_cache: ``[pages, page_size, rows, packing, D]`` (the attention
        backend's page shape) holding its tokens as
        ``rel_sink_attention.cache_view`` lays them out.
      block_tables: flat ``[max_num_seqs * pages_per_seq]``.
      seq_lens: ``[max_num_seqs]`` lengths including this step's tokens.
      query_start_loc: ``[max_num_seqs + 1]``.
      request_distribution: ``[3]``, active request count at index 2.
      sm_scale: multiplier of ``q.k``.
      sliding_window: attend to distances ``< sliding_window``; None for all.
    """
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    num_pages, page_size, _, packing, padded_dim = kv_cache.shape
    view = rel_sink_attention.cache_view(kv_cache, num_kv_heads)
    stride = view.shape[0] // num_pages
    max_num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // max_num_seqs
    rel_extent = rel_proj.shape[1]
    group = num_q_heads // num_kv_heads
    if num_q_heads % num_kv_heads or k.shape != v.shape:
        raise ValueError(f"Bad GQA shapes q={q.shape} k={k.shape} v={v.shape}.")
    if k.dtype != v.dtype or kv_cache.dtype not in (k.dtype, jnp.float8_e4m3fn):
        raise NotImplementedError(
            f"K/V dtype {k.dtype} / {v.dtype} with a {kv_cache.dtype} KV cache: "
            "the cache holds the K/V dtype or float8_e4m3fn (--kv-cache-dtype fp8)."
        )
    # An fp8 cache stores K/V cast without a scale: K is L2-clipped and V
    # RMS-normalized per head, well inside the e4m3 range.
    compute_dtype = k.dtype
    k, v = k.astype(kv_cache.dtype), v.astype(kv_cache.dtype)
    if sliding_window is not None and sliding_window < 1:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}.")

    # Past the active requests qsl repeats their token total.
    _, qsl, query_lens = clip_query_start_loc(query_start_loc, request_distribution)
    total_tokens = jnp.minimum(qsl[-1], num_tokens)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    sequence_ids = token_sequence_ids(qsl, num_tokens)
    context_lens = seq_lens - query_lens
    positions = context_lens[sequence_ids] + token - qsl[sequence_ids]

    def page_of(seq: jax.Array, logical_page: jax.Array) -> jax.Array:
        logical_page = jnp.clip(logical_page, 0, pages_per_seq - 1)
        page = block_tables[seq * pages_per_seq + logical_page]
        return jnp.clip(page, 0, num_pages - 1)

    write_page = jnp.where(
        token < total_tokens,
        page_of(sequence_ids, positions // page_size),
        num_pages,
    )
    row = positions % page_size
    rows = jnp.stack([k, v], axis=2).reshape(num_tokens, 2 * num_kv_heads, head_dim)
    view = view.at[write_page * stride, row // packing, :, row % packing].set(
        jnp.pad(rows, ((0, 0), (0, 0), (0, padded_dim - head_dim))), mode="drop"
    )
    # As the kernel writes whole groups: a request's last group holds zeros
    # past its tokens.
    last = token + 1 == qsl[sequence_ids + 1]
    for j in range(1, packing):
        tail = row + j
        view = view.at[
            jnp.where(
                last & (row % packing + j < packing), write_page * stride, view.shape[0]
            ),
            tail // packing,
            :,
            tail % packing,
        ].set(0, mode="drop")

    # Every segment holds at least one token.
    chunk = segment_chunk_tokens(num_tokens, max_num_seqs)
    num_segments = min(-(-num_tokens // chunk) + max_num_seqs, num_tokens)
    seg_start, seg_len, token_segment = _segment_table(
        qsl, sequence_ids, total_tokens, chunk=chunk, num_segments=num_segments
    )
    first_token = jnp.minimum(seg_start, num_tokens - 1)
    seq = sequence_ids[first_token]
    first_pos = positions[first_token]
    row = jnp.arange(chunk, dtype=jnp.int32)
    live = row < seg_len[:, None]  # [S, C]
    tokens = jnp.minimum(seg_start[:, None] + row, num_tokens - 1)

    def gather_kv(logical_pages: jax.Array) -> tuple[jax.Array, jax.Array]:
        """K, V ``[S, P * page_size, Hkv, D]`` of logical pages ``[S, P]``."""
        kv = view[page_of(seq[:, None], logical_pages) * stride]
        kv = jnp.swapaxes(kv, -3, -2).reshape(
            num_segments, -1, num_kv_heads, 2, padded_dim
        )[..., :head_dim]
        kv = kv.astype(compute_dtype)
        return kv[..., 0, :], kv[..., 1, :]

    qg = q[tokens].reshape(num_segments, chunk, num_kv_heads, group, head_dim)

    def scores(keys: jax.Array) -> jax.Array:
        """``sm_scale * q.k`` as ``[S, Hq, C, K]``."""
        out = jnp.einsum(
            "scngd,sknd->sngck", qg, keys, preferred_element_type=jnp.float32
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
    near_k, near_v = gather_kv(
        first_page[:, None] + jnp.arange(near_pages, dtype=jnp.int32)
    )
    dist = shift[:, None, None] + row[:, None] - jnp.arange(near_keys)
    near_ok = live[:, :, None] & (dist >= 0) & (dist < near_span)
    bias = _skewed_bias(
        rel_states[tokens].reshape(num_segments, chunk, num_q_heads, -1),
        rel_proj,
        shift,
        near_keys,
    )
    near_logits = jnp.where(near_ok[:, None], scores(near_k) + bias, _NEG)

    sink_logit = jnp.swapaxes(sink[tokens].astype(jnp.float32), 1, 2)  # [S, Hq, C]
    top = jnp.maximum(near_logits.max(-1), sink_logit)

    def attend(
        logits: jax.Array, values: jax.Array, top: jax.Array, denom: jax.Array
    ) -> jax.Array:
        """``softmax-weights @ values`` as fp32 ``[S, C, Hq, D]``."""
        probs = (jnp.exp(logits - top[..., None]) / denom[..., None]).astype(
            values.dtype
        )
        probs = probs.reshape(num_segments, num_kv_heads, group, chunk, -1)
        out = jnp.einsum(
            "sngck,sknd->scngd", probs, values, preferred_element_type=jnp.float32
        )
        return out.reshape(num_segments, chunk, num_q_heads, head_dim)

    if sliding_window is not None:
        denom = jnp.exp(near_logits - top[..., None]).sum(-1)
        denom += jnp.exp(sink_logit - top)
        out = attend(near_logits, near_v, top, denom)
    else:
        # Far keys: row c reads key position p iff p <= first_pos + c - E.
        far_last = jnp.where(live, first_pos[:, None] + row - rel_extent, -1)
        far_last = far_last[:, None, :, None]
        far_logits_bytes = num_segments * num_q_heads * chunk * page_size * 4
        num_blocks = -(-far_logits_bytes * pages_per_seq // _FAR_BLOCK_LOGITS_BYTES)
        block_pages = -(-pages_per_seq // max(num_blocks, 1))
        num_blocks = -(-pages_per_seq // block_pages)

        def far_block(b: jax.Array | int) -> tuple[jax.Array, jax.Array]:
            first = b * block_pages
            pages = first + jnp.arange(block_pages, dtype=jnp.int32)
            keys, values = gather_kv(
                jnp.broadcast_to(pages, (num_segments, block_pages))
            )
            key_pos = first * page_size + jnp.arange(block_pages * page_size)
            return jnp.where(key_pos <= far_last, scores(keys), _NEG), values

        def merge_stats(
            top: jax.Array, denom: jax.Array, logits: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Running max and denominator, and the factor rescaling the old."""
            new_top = jnp.maximum(top, logits.max(-1))
            rescale = jnp.exp(top - new_top)
            denom = denom * rescale + jnp.exp(logits - new_top[..., None]).sum(-1)
            return new_top, denom, rescale

        denom = jnp.exp(near_logits - top[..., None]).sum(-1)
        denom += jnp.exp(sink_logit - top)
        if num_blocks == 1:
            far_logits, far_v = far_block(0)
            top, denom, _ = merge_stats(top, denom, far_logits)
            out = attend(near_logits, near_v, top, denom)
            out += attend(far_logits, far_v, top, denom)
        else:
            # Online softmax: unnormalized weights, rescaled per block.
            ones = jnp.ones_like(denom)

            def block_step(
                b: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                top, denom, acc = carry
                logits, values = far_block(b)
                top, denom, rescale = merge_stats(top, denom, logits)
                acc *= jnp.swapaxes(rescale, 1, 2)[..., None]
                return top, denom, acc + attend(logits, values, top, ones)

            top, denom, out = jax.lax.fori_loop(
                0,
                num_blocks,
                block_step,
                (top, denom, attend(near_logits, near_v, top, ones)),
            )
            out /= jnp.swapaxes(denom, 1, 2)[..., None]
    flat = out.reshape(num_segments * chunk, num_q_heads, head_dim)
    picked = flat[token_segment * chunk + token - seg_start[token_segment]]
    out = jnp.where((token < total_tokens)[:, None, None], picked, 0)
    return out.astype(q.dtype), view.reshape(kv_cache.shape)


def inkling2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_reversed: torch.Tensor,
    sink: torch.Tensor | None,
    kv_cache: torch.Tensor,
    *,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    sm_scale: float,
    sliding_window: int | None,
) -> torch.Tensor:
    """Torch entry of the Pallas ``rel_sink_attention`` kernel; updates
    ``kv_cache`` in place and returns the attention output. Arguments as
    ``rel_sink_paged_attention`` but ``rel_proj_reversed``, ``rel_proj`` with
    its columns reversed once at weight load (a per-call reverse costs ~0.7 us
    a layer). With ``sink`` None, ``rel_states`` holds the decode kernel's
    ``rel | sink`` rows (``ops/q_rel_sink.py``), which the attention kernel
    reads as they are."""
    new_kv_cache, out = _attention_op(
        kv_cache,
        q,
        k,
        v,
        rel_states,
        rel_proj_reversed,
        [] if sink is None else [sink],
        block_tables,
        seq_lens,
        query_start_loc,
        request_distribution,
        sm_scale,
        0 if sliding_window is None else sliding_window,
    )
    # Donation plus copy_ is aliased in place by XLA, as for the RPA kernel.
    kv_cache.copy_(new_kv_cache)
    return out


@pallas.jax_op("pallas::inkling2_mini_rel_sink_attention", donate_argnums=(0,))
def _attention_op(
    kv_cache: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_states: jax.Array,
    rel_proj_reversed: jax.Array,
    sinks: Sequence[jax.Array],
    block_tables: jax.Array,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    sm_scale: float,
    sliding_window: int,
) -> tuple[jax.Array, jax.Array]:
    out, kv_cache = rel_sink_attention.rel_sink_paged_attention(
        q,
        k,
        v,
        rel_states,
        rel_proj_reversed,
        sinks[0] if sinks else None,
        kv_cache,
        block_tables,
        seq_lens,
        query_start_loc,
        request_distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window or None,
        rel_proj_reversed=True,
    )
    return kv_cache, out


@_attention_op.register_fake
def _(
    kv_cache: torch.Tensor, q: torch.Tensor, *args: object
) -> tuple[torch.Tensor, torch.Tensor]:
    del args
    return torch.empty_like(kv_cache), torch.empty_like(q)
