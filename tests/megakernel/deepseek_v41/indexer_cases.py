# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic indexer cases (keys, queries, page tables) and their expected outputs."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    round_up,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.compressor import KEY_FIELD_ROWS
from vllm_torchtpu.megakernel.deepseek_v41.kernels.dense import (
    DenseSpec,
    pack_scales,
    pack_weight,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.indexer import (
    BF16,
    CAND_BLOCK,
    F32,
    FP8,
    FP8_MAX,
    HEAD_DIM,
    HEADS,
    KEY_FIELDS,
    LANES,
    MIN_AMAX,
    PAGE_RECORDS,
    SUB,
    TOPK,
    IndexerSpec,
    pack_weights_proj,
)

from .references.indexer import (
    decode_keys,
    fields_to_keys,
    reference_blocks,
    reference_query,
    reference_scores,
    reference_topk,
)


def span_layout(spec: IndexerSpec, buf):
    """A piece-layout buffer [groups, block_columns / 128 * 8, 128] (each
    piece's prefix, then its span records) as the span's records
    [groups, pieces * piece_span / 128 * 8, 128] (NumPy; tests)."""
    buf = np.asarray(buf)
    if spec.pieces == 1:
        return buf
    g = buf.shape[0]
    per = buf.reshape(g, spec.pieces, spec.piece_rows, LANES)
    skip = spec.prefix_columns // LANES * SUB
    return per[:, :, skip:].reshape(g, -1, LANES)


def encode_key_fields(keys: np.ndarray) -> np.ndarray:
    """BF16-valued keys [n, 128] -> int32 page fields [n, 33] (exact exponent)."""
    keys = np.asarray(keys, np.float32)
    amax = np.maximum(np.abs(keys).max(1), MIN_AMAX) / np.float32(FP8_MAX)
    bits = amax.astype(np.float32).view(np.int32)
    exponent = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0)
    scale = ((exponent + 127).astype(np.int32) << 23).view(np.float32)
    quantized = (keys / scale[:, None]).astype(jnp.float8_e4m3fn)
    data = quantized.view(np.uint8).astype(np.uint32).reshape(-1, 32, 4)
    words = (
        data[..., 0] | (data[..., 1] << 8) | (data[..., 2] << 16) | (data[..., 3] << 24)
    )
    return np.concatenate((words.view(np.int32), scale.view(np.int32)[:, None]), 1)


def synthetic_case(
    spec: IndexerSpec,
    positions,
    *,
    seed=0,
    hidden=None,
    q_rank=None,
    spare_pages=4,
    layers=1,
):
    """Random operands for ``indexer_call`` (NumPy / BF16 arrays).

    ``positions`` [rows] (-1 marks a padding row). Pages are scattered over
    the pool in random order. Returns a dict with the call's arguments
    (``args``) and the pieces the reference needs.
    """
    rng = np.random.default_rng(seed)
    hidden = hidden or spec.hidden
    q_rank = q_rank or spec.q_rank
    rows, rpr = spec.rows, spec.rows_per_request
    positions = np.asarray(positions, np.int32)
    owners = np.where(
        (np.arange(rows) < spec.requests * rpr) & (positions >= 0),
        np.arange(rows) // rpr,
        -1,
    ).astype(np.int32)
    positions = np.maximum(positions, 0)
    visible = np.where(owners >= 0, (positions + 1) // spec.ratio, 0)
    longest = np.zeros(spec.requests, np.int64)
    for t in range(rows):
        if owners[t] >= 0:
            longest[owners[t]] = max(longest[owners[t]], visible[t])
    pages = -(-longest // spec.page_size)
    total = int(pages.sum()) + spare_pages
    order = rng.permutation(total).astype(np.int32)
    table = np.zeros((spec.requests, spec.max_pages), np.int32)
    offset = 0
    for b in range(spec.requests):
        table[b, : pages[b]] = order[offset : offset + pages[b]]
        offset += int(pages[b])
    records = total * spec.page_size
    keys = np.asarray(
        jnp.asarray(
            rng.standard_normal((records, HEAD_DIM))
            * rng.uniform(0.2, 3.0, (records, 1)),
            BF16,
        ).astype(F32)
    )
    fields = encode_key_fields(keys)  # record r = physical page r // page_size
    parts = spec.parts
    pool = np.zeros((total * spec.page_rows, LANES), np.int32)
    r = np.arange(records)
    page, part, lane = (
        r // spec.page_size,
        (r % spec.page_size) // PAGE_RECORDS,
        r % PAGE_RECORDS,
    )
    for f in range(KEY_FIELDS):
        pool[page * spec.page_rows + f * parts + part, lane] = fields[:, f]
    key_lanes = round_up(rows, LANES)
    new_fields = encode_key_fields(
        np.asarray(jnp.asarray(rng.standard_normal((rows, HEAD_DIM)), BF16).astype(F32))
    )
    new_keys = np.zeros((KEY_FIELD_ROWS, key_lanes), np.int32)
    new_keys[:KEY_FIELDS, :rows] = new_fields.T
    wq_b = np.asarray(
        (rng.standard_normal((layers, q_rank, HEADS * HEAD_DIM)) * 32).astype(FP8)
    )
    wq_b_scale = (rng.uniform(0.5, 1.0, (layers, HEADS * HEAD_DIM)) * 2.0**-9).astype(
        np.float32
    )
    wp = np.stack(
        [
            pack_weights_proj(
                (rng.standard_normal((HEADS, hidden)) * 0.05).astype(np.float32), hidden
            )
            for _ in range(layers)
        ]
    )
    qr = np.asarray(jnp.asarray(rng.standard_normal((rows, q_rank)), BF16))
    x = np.asarray(jnp.asarray(rng.standard_normal((rows, hidden)), BF16))
    angles = rng.uniform(0, 6.3, (rows, 32)).astype(np.float32)
    rope = np.concatenate((np.cos(angles), np.sin(angles)), 1).astype(np.float32)
    return dict(
        positions=positions,
        owners=owners,
        visible=visible,
        table=table,
        pool=pool,
        new_keys=new_keys,
        new_fields=new_fields,
        wq_b=wq_b,
        wq_b_scale=wq_b_scale,
        weights_proj=wp,
        qr=qr,
        x=x,
        rope=rope,
    )


def case_args(spec: IndexerSpec, case: dict, dense_spec: DenseSpec | None = None):
    """The ``indexer_call`` arguments of a :func:`synthetic_case`."""
    dense_spec = dense_spec or dataclasses.replace(
        spec.wq_b_spec(), k=case["qr"].shape[1]
    )
    wq = np.stack([pack_weight(dense_spec, w) for w in case["wq_b"]])
    ws = np.stack([pack_scales(dense_spec, s) for s in case["wq_b_scale"]])
    return [
        jnp.asarray(case["positions"]),
        jnp.asarray(case["owners"]),
        jnp.asarray(case["qr"]),
        jnp.asarray(case["x"]),
        jnp.asarray(case["rope"]),
        jnp.asarray(case["new_keys"]),
        jnp.asarray(wq),
        jnp.asarray(ws),
        jnp.asarray(case["weights_proj"]),
        jnp.asarray(case["pool"]),
        jnp.asarray(case["table"]),
    ]


def reference_case(spec: IndexerSpec, case: dict, candidates=None, layer=0):
    """Reference scores [rows, max_records] (-inf beyond each row's visible
    length or outside its candidates) and ids for a :func:`synthetic_case`."""
    q8, w = reference_query(
        jnp.asarray(case["qr"]),
        case["wq_b"][layer],
        case["wq_b_scale"][layer],
        jnp.asarray(case["x"]),
        case["weights_proj"][layer],
        case["rope"],
    )
    q8, w = np.asarray(q8), np.asarray(w)
    rows, rpr = spec.rows, spec.rows_per_request
    scores = np.full((rows, spec.max_records), -np.inf, np.float32)
    for b in range(spec.requests):
        rows_b = [t for t in range(b * rpr, (b + 1) * rpr) if case["owners"][t] >= 0]
        if not rows_b:
            continue
        count = int(max(case["visible"][t] for t in rows_b))
        if not count:
            continue
        keys, kscale = decode_keys(
            case["pool"], case["table"][b], count, spec.page_size, spec.page_rows
        )
        for t in rows_b:
            position = int(case["positions"][t])
            if (position + 1) % spec.ratio == 0:
                record = position // spec.ratio
                if record < count:
                    nk, ns = fields_to_keys(case["new_fields"][t : t + 1])
                    keys[record], kscale[record] = nk[0], ns[0]
        s = np.asarray(reference_scores(q8[rows_b], w[rows_b], keys, kscale))
        for i, t in enumerate(rows_b):
            n = int(case["visible"][t])
            scores[t, :n] = s[i, :n]
    lengths = case["visible"]
    published = None
    if spec.kind == "publish":
        published = reference_blocks(scores, lengths)
    if spec.kind == "consume" and candidates is not None:
        keep = np.zeros_like(scores, bool)
        for t in range(rows):
            blocks = candidates[t][candidates[t] >= 0]
            for blk in blocks:
                keep[t, blk * CAND_BLOCK : (blk + 1) * CAND_BLOCK] = True
        scores = np.where(keep, scores, -np.inf)
    if lengths.max() <= TOPK:
        ids = np.where(
            np.arange(TOPK)[None, :] < lengths[:, None], np.arange(TOPK)[None, :], -1
        )
        ids = ids.astype(np.int32)
    else:
        ids = reference_topk(scores, lengths, TOPK)
    return scores, ids, published
