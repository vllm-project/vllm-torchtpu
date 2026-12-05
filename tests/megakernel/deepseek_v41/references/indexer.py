# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/indexer.py``: queries, scores and selections."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    dot_f32,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.indexer import (
    BF16,
    CAND_BLOCK,
    CAND_BLOCKS,
    F32,
    FP8,
    FP8_MAX,
    HEAD_DIM,
    HEADS,
    KEY_FIELDS,
    MIN_AMAX,
    PAGE_RECORDS,
    rope_coefficients,
    rotate_tail,
)

from . import dense as dense_ref


def _bf16(x):
    """Round to BF16 and back (forced: XLA may drop convert round trips)."""
    return lax.reduce_precision(jnp.asarray(x, F32), exponent_bits=8, mantissa_bits=7)


def reference_query(qr, wq_b, wq_b_scale, x, weights_proj, rope):
    """(q8 values FP32 [rows, 32, 128], folded BF16 weights FP32 [rows, 32]).

    ``wq_b`` FP8 [1280, 4096] with column scales [4096]; ``weights_proj``
    [hidden, 128] (32 used columns); ``rope`` [rows, 64] at the positions.
    """
    q = _bf16(dense_ref.reference(qr, wq_b, wq_b_scale, "divide"))
    rows = q.shape[0]
    cos, sin = rope_coefficients(jnp.asarray(rope, F32))
    q = q.reshape(rows, HEADS, HEAD_DIM)
    y = _bf16(rotate_tail(q, cos[:, None, :], sin[:, None, :]))
    amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1, keepdims=True), MIN_AMAX)
    scale = jnp.exp2(jnp.ceil(jnp.log2(amax / FP8_MAX)))
    q8 = (y / scale).astype(FP8).astype(F32)
    w = _bf16(dot_f32(jnp.asarray(x, BF16), jnp.asarray(weights_proj, BF16))[:, :HEADS])
    w = w * jnp.float32(HEAD_DIM**-0.5) * jnp.float32(HEADS**-0.5)
    return q8, _bf16(w * scale[..., 0])


def decode_keys(
    pool, page_ids, count, page_size, page_stride=KEY_FIELDS, page_offset=0
):
    """Records ``0 .. count - 1`` of one request: (E4M3 values FP32 [count,
    128], FP32 scales [count]) from its page ids (NumPy)."""
    pool = np.asarray(pool)
    parts = page_size // PAGE_RECORDS
    j = np.arange(count)
    base = page_offset + np.asarray(page_ids)[j // page_size] * page_stride
    part = (j % page_size) // PAGE_RECORDS
    lane = j % PAGE_RECORDS
    fields = np.stack(
        [pool[base + f * parts + part, lane] for f in range(KEY_FIELDS)], 1
    )
    return fields_to_keys(fields)


def fields_to_keys(fields):
    """int32 [n, 33] page fields -> (E4M3 values FP32 [n, 128], scales [n])."""
    words = np.ascontiguousarray(fields[:, :32]).view(np.uint32)
    data = np.stack([(words >> (8 * i)) & 255 for i in range(4)], -1).astype(np.uint8)
    values = data.reshape(-1, 128).view(jnp.float8_e4m3fn).astype(np.float32)
    return values, np.ascontiguousarray(fields[:, 32]).view(np.float32)


def reference_scores(q8, weights, keys, key_scales):
    """FP32 [rows, n] scores: per-head FP32 logits rounded to BF16, ReLU,
    BF16 weights, FP32 head sum, key scale."""
    logits = jnp.einsum(
        "rhd,nd->rhn",
        jnp.asarray(q8, F32),
        jnp.asarray(keys, F32),
        precision=lax.Precision.HIGHEST,
    )
    relu = jnp.maximum(_bf16(logits), 0.0)
    total = jnp.einsum(
        "rhn,rh->rn", relu, jnp.asarray(weights, F32), precision=lax.Precision.HIGHEST
    )
    return total * jnp.asarray(key_scales, F32)[None, :]


def reference_topk(scores, lengths, k):
    """Ascending ids of the ``k`` best finite scores among ``j < length``,
    ties to the lowest id, ``-1`` suffix (NumPy, per row)."""
    scores = np.asarray(scores, np.float32)
    out = np.full((scores.shape[0], k), -1, np.int32)
    for r in range(scores.shape[0]):
        n = int(min(lengths[r], scores.shape[1]))
        row = scores[r, :n]
        cols = np.flatnonzero(np.isfinite(row) | (row == np.inf))
        cols = cols[row[cols] > -np.inf]
        order = np.lexsort((cols, -row[cols].astype(np.float64)))
        chosen = np.sort(cols[order[:k]])
        out[r, : chosen.size] = chosen
    return out


def reference_blocks(scores, lengths, count=CAND_BLOCKS):
    """Layer 20's candidates per row: ids of the ``count`` best block maxima
    (blocks of 8 visible scores), the newest visible block forced first;
    ascending, ``-1`` suffix."""
    scores = np.asarray(scores, np.float32)
    rows = scores.shape[0]
    blocks = -(-scores.shape[1] // CAND_BLOCK)
    maxima = np.full((rows, blocks), -np.inf, np.float32)
    lens = np.zeros(rows, np.int32)
    for r in range(rows):
        n = int(lengths[r])
        nb = -(-n // CAND_BLOCK)
        padded = np.full(nb * CAND_BLOCK, -np.inf, np.float32)
        padded[:n] = scores[r, :n]
        maxima[r, :nb] = padded.reshape(nb, CAND_BLOCK).max(1)
        if nb:
            maxima[r, nb - 1] = np.inf
        lens[r] = nb
    return reference_topk(maxima, lens, count)
