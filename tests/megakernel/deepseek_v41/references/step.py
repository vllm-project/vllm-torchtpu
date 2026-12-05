# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-JAX reference of one DeepSeek-V4.1-Flash decode or verify step.

Each request contributes R rows at consecutive positions (R = 1 for plain
decode, ``cfg.verify_rows`` for DSpark verification); every row has its own
causal window, top-k and candidates. The step writes its SWA rows, records,
index keys and compressor rows before any attention reads them.

Numerics follow the stock TPU serving path on weights from
``weights.stock_weights``: per-row FP8 activations into per-channel FP8
linears, the fused-EP expert math with Four-Over-Six FP4 weights, the packed
mHC mixers and the stock rounding of every norm, attention probability,
indexer logit and combine. The expert outputs travel as BF16 (the stock FP8
push is a property of its EP dispatch).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels.caches import (
    INDEX_FIELDS,
    Caches,
    Geometry,
    PageTables,
    compress,
    index_key_values,
    latent_index_keys,
    latent_records,
    read_swa,
    record_address,
    record_values,
    swa_records,
    write_index_keys,
    write_records,
    write_swa,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Candidates, Config
from vllm_torchtpu.megakernel.deepseek_v41.kernels.numerics import (
    HIGHEST,
    RopeTables,
    all_reduce,
    bf16,
    dequant_fp8_rows,
    fp8_linear,
    fp8_linear_ranks,
    linear,
    native_rms_norm,
    quantize_pow2,
    rms_norm,
    rotate,
    rowquant_fp8,
    sqrt_softplus,
    swiglu,
    swiglu_bf16,
    wo_a_linear,
)

LIMB_BITS = 15
LIMBS = 4


class StepInput(NamedTuple):
    tokens: jax.Array  # int32 [B, R]
    positions: jax.Array  # int32 [B]: position of each request's first row
    history: jax.Array  # int32 [B, ngram - 1]: tokens before it, -1 before 0
    tables: PageTables


class Writes(NamedTuple):
    """This step's cache rows, per row; the dicts are keyed by KV source."""

    swa: jax.Array  # bf16 [layers, T, head_dim]
    closes: dict[int, jax.Array]  # bool [T]: the row completes a record
    latents: dict[int, jax.Array]  # bf16 [T, head_dim], pre-RoPE
    records: dict[int, jax.Array]  # int32 [T, head_dim // 4]
    record_scales: dict[int, jax.Array]  # f32 [T]
    index_keys: dict[int, jax.Array]  # int32 [T, 33]
    ring: dict[int, jax.Array]  # f32 [T, 2 * head_dim] (ratio 2)


class StepOutput(NamedTuple):
    logits: jax.Array  # f32 [B, R, vocab]
    tokens: jax.Array  # int32 [B, R], greedy
    caches: Caches
    writes: Writes
    features: jax.Array  # bf16 [B, R, len(dspark_targets) * hidden]
    trace: dict[str, jax.Array] | None


class _Rows(NamedTuple):
    requests: jax.Array  # int32 [T]
    offsets: jax.Array  # int32 [T]: row within its request
    positions: jax.Array  # int32 [T]
    per_request: int


class Mixer(NamedTuple):
    """One sublayer's mHC coefficients: collapse ``pre``, ``post``, ``comb[i, j]``."""

    pre: jax.Array  # f32 [T, hc]
    post: jax.Array  # f32 [T, hc]
    comb: jax.Array  # f32 [T, hc, hc]


def hc_gates(cfg: Config, mix: jax.Array, square_sum: jax.Array, scale, base) -> Mixer:
    """Gates and Sinkhorn of the mix logits; ``square_sum`` over every copy."""
    t, hc = mix.shape[0], cfg.hc
    mixed = mix * jax.lax.rsqrt(
        square_sum * np.float32(1.0 / (hc * cfg.hidden)) + cfg.eps
    )
    pre = jax.nn.sigmoid(mixed[:, :hc] * scale[0] + base[:hc]) + cfg.hc_eps
    post = jax.nn.sigmoid(mixed[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc]) * 2.0
    comb = mixed[:, 2 * hc :].reshape(t, hc, hc) * scale[2]
    comb = jax.nn.softmax(comb + base[2 * hc :].reshape(hc, hc), -1) + cfg.hc_eps
    comb = comb / (jnp.sum(comb, -2, keepdims=True) + cfg.hc_eps)
    for _ in range(cfg.sinkhorn_iters - 1):
        comb = comb / (jnp.sum(comb, -1, keepdims=True) + cfg.hc_eps)
        comb = comb / (jnp.sum(comb, -2, keepdims=True) + cfg.hc_eps)
    return Mixer(pre, post, comb)


def packed_mix(cfg: Config, residual: jax.Array, packed: jax.Array) -> jax.Array:
    """Mix logits from the BF16 stream and the ``hi | mid | lo`` packed mixer."""
    parts = jnp.einsum(
        "tk,kc->tc",
        residual.reshape(residual.shape[0], -1),
        packed,
        preferred_element_type=jnp.float32,
    )
    m = cfg.mix
    return (parts[:, :m] + parts[:, m : 2 * m]) + parts[:, 2 * m : 3 * m]


def _split3(c: jax.Array) -> tuple[jax.Array, ...]:
    """FP32 as three BF16 values (nearest even) that sum to it exactly."""
    high = bf16(c).astype(jnp.float32)
    middle = bf16(c - high).astype(jnp.float32)
    return bf16(c - high - middle).astype(jnp.float32), middle, high


def fused_post(y: jax.Array, residual: jax.Array, mixer: Mixer) -> jax.Array:
    """``out[j] = post[j] * y + sum_i comb[i, j] * residual[i]`` as the fused
    boundary computes it: exact products of BF16-split coefficients, one sum."""
    values = [y.astype(jnp.float32)] + [
        residual[:, i].astype(jnp.float32) for i in range(residual.shape[1])
    ]
    coefficients = [mixer.post] + [mixer.comb[:, i] for i in range(residual.shape[1])]
    total = None
    for part in range(3):
        for value, coefficient in zip(values, coefficients):
            term = _split3(coefficient)[part][..., None] * value[:, None]
            total = term if total is None else total + term
    return bf16(total)


def sequential_post(y: jax.Array, residual: jax.Array, mixer: Mixer) -> jax.Array:
    """The same mix with FP32 products accumulated in copy order."""
    total = mixer.post[..., None] * y.astype(jnp.float32)[:, None]
    for i in range(residual.shape[1]):
        total = total + mixer.comb[:, i, :, None] * residual[:, i, None].astype(
            jnp.float32
        )
    return bf16(total)


def collapse(residual: jax.Array, pre: jax.Array, balanced: bool) -> jax.Array:
    """``sum_j pre[j] * residual[j]``: in copy order, or ``(t0 + t2) + (t1 + t3)``."""
    terms = [pre[:, j, None] * residual[:, j].astype(jnp.float32) for j in range(4)]
    if balanced:
        return bf16((terms[0] + terms[2]) + (terms[1] + terms[3]))
    return bf16(((terms[0] + terms[1]) + terms[2]) + terms[3])


def boundary(cfg, residual, fn, scale, base, pre, norm, *, balanced):
    """Mix the new stream, collapse it with the previous ``pre`` and normalize."""
    copies = residual.astype(jnp.float32)
    if balanced:
        sums = jnp.sum(copies * copies, -1)
        square_sum = ((sums[:, 0] + sums[:, 1]) + sums[:, 2]) + sums[:, 3]
    else:
        square_sum = jnp.sum(copies * copies, (1, 2))
    mixer = hc_gates(
        cfg, packed_mix(cfg, residual, fn), square_sum[:, None], scale, base
    )
    x = rms_norm(collapse(residual, pre, balanced), norm, cfg.eps)
    return x, mixer


def residual_mean(residual: jax.Array) -> jax.Array:
    copies = residual.astype(jnp.float32)
    return bf16(((copies[:, 0] + copies[:, 2]) + (copies[:, 1] + copies[:, 3])) * 0.25)


def engram_hashes(cfg: Config, token_map, tokens, history) -> jax.Array:
    """Bucket ids ``[engram layers, B * R, columns]`` of each row's n-grams.

    Exact 64-bit products and XORs on uint32 pairs; the remainder is taken
    one byte at a time, so every intermediate stays below 2^32.
    """
    layout = cfg.engram
    lookback = cfg.engram_ngram - 1
    rows = tokens.shape[1]
    sequence = jnp.concatenate((history, tokens), 1)
    mapped = token_map[jnp.maximum(sequence, 0)].astype(jnp.uint32)
    pad = token_map[cfg.engram_pad_token].astype(jnp.uint32)
    grams, blocked = [], jnp.zeros(tokens.shape, bool)
    for shift in range(cfg.engram_ngram):
        window = slice(lookback - shift, lookback - shift + rows)
        blocked = blocked | (sequence[:, window] < 0)
        grams.append(jnp.where(blocked, pad, mapped[:, window]).reshape(-1))
    out = []
    for primes, offsets, multipliers in zip(
        layout.primes, layout.offsets, layout.multipliers
    ):
        if max(primes) >= 1 << 24 or max(multipliers) >= 1 << (LIMB_BITS * LIMBS):
            raise ValueError("Engram buckets exceed the exact 32-bit hash")
        high = low = None
        columns = []
        for shift, (gram, multiplier) in enumerate(zip(grams, multipliers)):
            part_high, part_low = _product(gram, multiplier)
            if shift == 0:
                high, low = part_high, part_low
                continue
            high, low = high ^ part_high, low ^ part_low
            for head in range(cfg.engram_heads):
                column = (shift - 1) * cfg.engram_heads + head
                bucket = _remainder(high, low, primes[column])
                columns.append(bucket.astype(jnp.int32) + offsets[column])
        out.append(jnp.stack(columns, -1))
    return jnp.stack(out)


def _product(value: jax.Array, multiplier: int) -> tuple[jax.Array, jax.Array]:
    """``value * multiplier`` as (high, low) uint32 from 15-bit limbs."""
    high = jnp.zeros_like(value)
    low = jnp.zeros_like(value)
    mask = (1 << LIMB_BITS) - 1
    for i in range(LIMBS):
        part = value * jnp.uint32((multiplier >> (LIMB_BITS * i)) & mask)
        shift = LIMB_BITS * i
        if shift == 0:
            part_high, part_low = jnp.zeros_like(part), part
        elif shift < 32:
            part_high, part_low = part >> (32 - shift), part << shift
        else:
            part_high, part_low = part << (shift - 32), jnp.zeros_like(part)
        total = low + part_low
        high = high + part_high + (total < low).astype(jnp.uint32)
        low = total
    return high, low


def _remainder(high: jax.Array, low: jax.Array, prime: int) -> jax.Array:
    rest = jnp.zeros_like(low)
    divisor = jnp.uint32(prime)
    for word in (high, low):
        for shift in (24, 16, 8, 0):
            rest = (rest * 256 + ((word >> shift) & 0xFF)) % divisor
    return rest


def engram_rows(cfg: Config, table, scale, ids, mesh: Mesh | None) -> jax.Array:
    """Dequantized BF16 table rows ``[T, columns, head_dim]``.

    With ``mesh``, the tables are row-sharded over its axis: each device
    gathers the rows it holds and one sum assembles them (exact, one hit).
    """
    if mesh is None:
        return dequant_fp8_rows(table[ids], scale[ids], cfg.block)

    (axis,) = mesh.axis_names

    def local(table, scale, ids):
        start = jax.lax.axis_index(axis) * table.shape[0]
        hit = (ids >= start) & (ids < start + table.shape[0])
        index = jnp.where(hit, ids - start, 0)
        rows = dequant_fp8_rows(table[index], scale[index], cfg.block)
        rows = jnp.where(hit[..., None], rows.astype(jnp.float32), 0.0)
        return jax.lax.psum(rows, axis)

    rows = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P(axis), P(axis), P()),
        out_specs=P(),
        check_vma=False,
    )(table, scale, ids)
    return bf16(rows)


def engram(cfg: Config, weights, prefix: str, residual, ids, mesh=None):
    """Gated n-gram injection into every residual copy; returns the gates too."""
    t, hc, h = residual.shape
    rows = engram_rows(
        cfg,
        weights[prefix + "embed.weight"],
        weights[prefix + "embed.scale"],
        ids,
        mesh,
    )
    kv = fp8_linear(
        rows.reshape(t, -1),
        weights[prefix + "wkv.weight"],
        weights[prefix + "wkv.weight_scale"],
    )
    keys = kv[:, : hc * h].reshape(t, hc, h).astype(jnp.float32)
    value = kv[:, hc * h :].astype(jnp.float32)
    hidden = residual.astype(jnp.float32)
    q_weight = weights[prefix + "q_weight"].astype(jnp.float32)
    k_weight = weights[prefix + "k_weight"].astype(jnp.float32)
    dot = jnp.sum(hidden * q_weight * k_weight * keys, -1)
    dot = dot * jax.lax.rsqrt(jnp.mean(hidden * hidden, -1) + cfg.eps)
    dot = dot * (
        jax.lax.rsqrt(jnp.mean(keys * keys, -1) + cfg.eps) * np.float32(h**-0.5)
    )
    magnitude = jnp.sqrt(jnp.maximum(jnp.abs(dot), 1e-6))
    gate = jax.nn.sigmoid(jnp.where(dot < 0, -magnitude, magnitude))
    out = hidden + gate[..., None] * value[:, None, :]
    return bf16(out), gate


def sparse_attention(
    q, swa, swa_valid, records, record_scales, record_valid, sink, scale
):
    """CSA2 attention of each row over its selected records and SWA rows.

    ``records`` are unscaled E4M3 features; their FP32 scales multiply the
    logits and are folded into the probabilities before the BF16 rounding.
    The sink adds ``exp(sink - max)`` to the denominator; a row with no
    valid key returns zero. Returns FP32 ``[T, heads, head_dim]``.
    """
    q = q.astype(jnp.bfloat16)
    parts, main = [], None
    if records is not None:
        main = records.astype(jnp.bfloat16)
        main_logits = jnp.einsum(
            "thd,tkd->thk", q, main, preferred_element_type=jnp.float32
        )
        main_logits = main_logits * (record_scales[:, None] * scale)
        parts.append(jnp.where(record_valid[:, None], main_logits, -jnp.inf))
    swa_logits = jnp.einsum("thd,twd->thw", q, swa, preferred_element_type=jnp.float32)
    parts.append(jnp.where(swa_valid[:, None], swa_logits * scale, -jnp.inf))
    logits = jnp.concatenate(parts, -1)
    maximum = jnp.maximum(jnp.max(logits, -1, keepdims=True), sink[None, :, None])
    weights = jnp.exp(logits - maximum)
    weights = weights / (
        jnp.sum(weights, -1, keepdims=True) + jnp.exp(sink[None, :, None] - maximum)
    )
    selected = 0 if main is None else main.shape[1]
    out = None
    if main is not None:
        main_p = bf16(weights[..., :selected] * record_scales[:, None])
        out = jnp.einsum(
            "thk,tkd->thd", main_p, main, preferred_element_type=jnp.float32
        )
    swa_out = jnp.einsum(
        "thw,twd->thd",
        bf16(weights[..., selected:]),
        swa,
        preferred_element_type=jnp.float32,
    )
    return swa_out if out is None else out + swa_out


def index_scores(q8, weights, keys, key_scales) -> jax.Array:
    """``sum_h w[h] * relu(bf16(q8[h] . k8)) * key_scale`` per ``[rows, keys]``.

    ``q8`` ``[R, heads, d]`` and ``keys`` ``[N, d]`` hold E4M3 values;
    ``weights`` ``[R, heads]`` carry the query scales. Heads sum in FP32.
    """
    logits = jnp.einsum(
        "rhd,nd->rhn",
        q8.astype(jnp.bfloat16),
        keys.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    logits = jnp.maximum(bf16(logits), 0).astype(jnp.float32)
    return jnp.einsum("rhn,rh->rn", logits, weights, precision=HIGHEST) * key_scales


def top_k_ids(scores: jax.Array, k: int) -> jax.Array:
    """Ascending ids of the ``k`` best finite scores, ties to the lower id; -1 pads."""
    width = scores.shape[-1]
    if width < k:
        padding = [(0, 0)] * (scores.ndim - 1) + [(0, k - width)]
        scores = jnp.pad(scores, padding, constant_values=-jnp.inf)
    values, ids = jax.lax.top_k(scores, k)
    big = jnp.iinfo(jnp.int32).max
    ids = jnp.sort(jnp.where(values > -jnp.inf, ids, big), -1)
    return jnp.where(ids == big, -1, ids).astype(jnp.int32)


def candidate_blocks(cfg: Config, scores: jax.Array, visible: jax.Array) -> jax.Array:
    """Bool ``[..., blocks]``: the best blocks by maximum score, newest forced."""
    size = cfg.candidate_block_size
    width = scores.shape[-1]
    padding = [(0, 0)] * (scores.ndim - 1) + [(0, -width % size)]
    padded = jnp.pad(scores, padding, constant_values=-jnp.inf)
    maxima = jnp.max(padded.reshape(*scores.shape[:-1], -1, size), -1)
    blocks = maxima.shape[-1]
    newest = (visible - 1) // size
    maxima = jnp.where(jnp.arange(blocks) == newest[..., None], jnp.inf, maxima)
    values, ids = jax.lax.top_k(maxima, min(cfg.candidate_blocks, blocks))
    keep = jnp.zeros(maxima.shape, bool)
    return jnp.put_along_axis(keep, ids, values > -jnp.inf, -1, inplace=False)


def _request_pages(pages: jax.Array, table_row: jax.Array, parts: int) -> jax.Array:
    """All index fields of one request, ``[records, 33]`` in logical order."""
    fields = pages[table_row].reshape(-1, INDEX_FIELDS, parts, pages.shape[-1])
    return fields.transpose(0, 2, 3, 1).reshape(-1, INDEX_FIELDS)


def indexer(cfg, weights, prefix, spec, x, qr, rows, caches, tables, rope, shared):
    """Top-k compressed records of each row; publishes or applies candidates."""
    t = x.shape[0]
    heads, dim = cfg.index_heads, cfg.index_head_dim
    q = fp8_linear(
        qr,
        weights[prefix + "indexer.wq_b.weight"],
        weights[prefix + "indexer.wq_b.weight_scale"],
    ).reshape(t, heads, dim)
    q = bf16(rotate(q, rope.rows(spec, rows.positions)[:, None]))
    q8, q_scale = quantize_pow2(q)
    w = bf16(linear(x, weights[prefix + "indexer.weights_proj.weight"]))
    w = w.astype(jnp.float32) * np.float32(dim**-0.5) * np.float32(heads**-0.5)
    w = bf16(w * q_scale).astype(jnp.float32)

    ratio = spec.compress_ratio
    pages = caches.index_keys[spec.kv_source]
    parts = pages.shape[1] // INDEX_FIELDS
    b, r = t // rows.per_request, rows.per_request
    candidates = shared.get("candidates")
    if spec.candidates is Candidates.CONSUME and candidates is None:
        raise ValueError(f"layer {spec.layer} consumes candidates nobody published")

    def score(inputs):
        q8_b, w_b, positions_b, table_row, allowed = inputs
        keys, key_scale = index_key_values(_request_pages(pages, table_row, parts))
        scores = index_scores(q8_b, w_b, keys, key_scale)
        visible = (positions_b + 1) // ratio
        column = jnp.arange(scores.shape[-1])
        scores = jnp.where(column < visible[:, None], scores, -jnp.inf)
        published = allowed
        if spec.candidates is Candidates.PUBLISH:
            published = candidate_blocks(cfg, scores, visible)
        elif spec.candidates is Candidates.CONSUME:
            block = column // cfg.candidate_block_size
            scores = jnp.where(allowed[:, block], scores, -jnp.inf)
        return top_k_ids(scores, cfg.index_topk), published

    width = tables.blocks.shape[1] * pages.shape[2] * parts
    blocks = -(-width // cfg.candidate_block_size)
    allowed = (
        candidates
        if candidates is not None and spec.candidates is Candidates.CONSUME
        else jnp.zeros((b, r, blocks), bool)
    )
    selected, published = jax.lax.map(
        score,
        (
            q8.reshape(b, r, heads, dim),
            w.reshape(b, r, heads),
            rows.positions.reshape(b, r),
            tables.blocks,
            allowed,
        ),
    )
    if spec.candidates is Candidates.PUBLISH:
        shared["candidates"] = published
    return selected.reshape(t, -1)


def compressor(cfg, geometry, weights, prefix, spec, x, rows, caches, tables, rope):
    """Close records, write them, their index keys and the ring; return the rows."""
    ratio, source = spec.compress_ratio, spec.layer
    weight = weights[prefix + "compressor.wkv.weight"]
    if ratio > 1:
        weight = jnp.concatenate((weight, weights[prefix + "compressor.wgate.weight"]))
    kv_score = linear(x, weight)
    norm = weights[prefix + "compressor.norm.weight"]
    rings = dict(caches.rings)
    if ratio > 1:
        ring = rings[source]
        slot = tables.ring[rows.requests]
        stored = ring[slot, (rows.positions - 1) % geometry.ring_rows]
        in_step = jnp.concatenate((kv_score[:1], kv_score[:-1]))
        previous = jnp.where((rows.offsets > 0)[:, None], in_step, stored)
        latent = compress(kv_score, previous, norm, cfg.eps)
        target = jnp.where(slot > 0, slot, ring.shape[0])
        rings[source] = ring.at[target, rows.positions % geometry.ring_rows].set(
            kv_score, mode="drop"
        )
    else:
        latent = compress(kv_score, None, norm, cfg.eps)
    closes = (rows.positions + 1) % ratio == 0
    group_rows = rope.compressed[rows.positions // ratio * ratio]
    words, record_scale = latent_records(latent, group_rows)
    fields = latent_index_keys(
        latent,
        weights[prefix + "indexer.wk.weight"],
        weights[prefix + "indexer.k_norm.weight"],
        cfg.eps,
        group_rows,
    )
    page, column = record_address(
        tables.blocks,
        rows.requests,
        jnp.where(closes, rows.positions // ratio, -1),
        geometry.records_per_page(ratio),
    )
    records, scales = write_records(
        caches.records[source],
        caches.record_scales[source],
        page,
        column,
        words,
        record_scale,
    )
    keys = write_index_keys(caches.index_keys[source], page, column, fields)
    caches = caches._replace(
        records={**caches.records, source: records},
        record_scales={**caches.record_scales, source: scales},
        index_keys={**caches.index_keys, source: keys},
        rings=rings,
    )
    written = dict(
        closes=closes,
        latents=jnp.where(closes[:, None], latent, 0),
        records=words,
        record_scales=record_scale,
        index_keys=fields,
    )
    if ratio > 1:
        written["ring"] = kv_score
    return caches, written


def attention(
    cfg, geometry, weights, prefix, spec, x, rows, caches, tables, rope, shared, layout
):
    t, hd = x.shape[0], cfg.head_dim
    rope_rows = rope.rows(spec, rows.positions)
    projected = fp8_linear(
        x,
        weights[prefix + "fused_wqa_wkv.weight"],
        weights[prefix + "fused_wqa_wkv.weight_scale"],
    )
    qr = native_rms_norm(
        projected[:, : cfg.q_rank], weights[prefix + "q_norm.weight"], cfg.eps
    )
    kv = native_rms_norm(
        projected[:, cfg.q_rank :], weights[prefix + "kv_norm.weight"], cfg.eps
    )
    kv = bf16(rotate(kv, rope_rows))
    q = fp8_linear(
        qr, weights[prefix + "wq_b.weight"], weights[prefix + "wq_b.weight_scale"]
    ).reshape(t, cfg.heads, hd)
    q = bf16(rotate(q, rope_rows[:, None]))

    pages = write_swa(
        caches.swa[spec.layer],
        swa_records(geometry, tables.swa, rows.requests, rows.positions),
        kv,
    )
    caches = caches._replace(swa=caches.swa.at[spec.layer].set(pages))
    written = {}
    if spec.owns_compressor:
        caches, written = compressor(
            cfg, geometry, weights, prefix, spec, x, rows, caches, tables, rope
        )
    if spec.runs_indexer:
        shared[spec.layer] = indexer(
            cfg, weights, prefix, spec, x, qr, rows, caches, tables, rope, shared
        )

    window = rows.positions[:, None] - cfg.window + 1 + jnp.arange(cfg.window)
    slots = swa_records(geometry, tables.swa, rows.requests[:, None], window)
    swa = read_swa(pages, slots)
    swa_valid = (window >= 0) & (slots >= 0)
    records = record_scales = record_valid = selected = None
    if spec.compress_ratio:
        selected = shared[spec.index_source]
        ratio = spec.compress_ratio
        page, column = record_address(
            tables.blocks,
            rows.requests[:, None],
            selected,
            geometry.records_per_page(ratio),
        )
        records = record_values(caches.records[spec.kv_source][page, column])
        record_scales = caches.record_scales[spec.kv_source][page, column]
        visible = (rows.positions + 1) // ratio
        record_valid = (selected >= 0) & (selected < visible[:, None])
    o = sparse_attention(
        q,
        swa,
        swa_valid,
        records,
        record_scales,
        record_valid,
        weights[prefix + "attn_sink"],
        hd**-0.5,
    )
    o = bf16(rotate(o, rope_rows[:, None], inverse=True))
    o = wo_a_linear(
        o.reshape(t, cfg.o_groups, -1),
        weights[prefix + "wo_a.weight"],
        weights[prefix + "wo_a.weight_scale"],
    )
    wo_b = (weights[prefix + "wo_b.weight"], weights[prefix + "wo_b.weight_scale"])
    if layout is None:
        y = fp8_linear(o, *wo_b)
    else:
        y = all_reduce(fp8_linear_ranks(o, *wo_b, cfg.layout.ranks))
    return y, caches, kv, written, selected


def select_experts(scores: jax.Array, bias: jax.Array, k: int):
    """Top-k of ``scores + bias`` (ties to the lower id) with the unbiased
    scores renormalized: pairs summed, then left to right; ``max(sum, 1e-20)``."""
    _, ids = jax.lax.top_k(scores + bias, k)
    picked = jnp.take_along_axis(scores, ids, -1)
    sums = [picked[:, i] + picked[:, i + 1] for i in range(0, k - 1, 2)]
    if k % 2:
        sums.append(picked[:, -1])
    total = sums[0]
    for value in sums[1:]:
        total = total + value
    return ids, picked / jnp.maximum(total, 1e-20)[:, None]


def route(cfg: Config, weights, prefix: str, x: jax.Array):
    """``(expert ids, weights)`` from BF16 gate logits."""
    logits = bf16(linear(x, weights[prefix + "gate.weight"])).astype(jnp.float32)
    return select_experts(
        sqrt_softplus(logits), weights[prefix + "gate.bias"], cfg.top_k
    )


def _contract(lhs, weight, scale, block, start, stop):
    """``lhs @ weight[start:stop]`` summed per scale block in block order."""
    parts = []
    for b in range(start // block, -(-stop // block)):
        rows = slice(max(start, b * block), min(stop, (b + 1) * block))
        local = slice(rows.start - start, rows.stop - start)
        part = jnp.einsum(
            "tk,kn->tn",
            lhs[:, local].astype(jnp.bfloat16),
            weight[rows].astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
        parts.append(part * scale[b])
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def _expert_hidden(cfg: Config, x, w13, w13_scale) -> jax.Array:
    """The expert's BF16 clamped-SwiGLU intermediate over its logical columns."""
    inter, padded = cfg.expert_hidden, cfg.expert_padded
    q, row_scale = rowquant_fp8(x)
    gate_up = _contract(q, w13, w13_scale, cfg.fp4_block, 0, w13.shape[0])
    gate = gate_up[:, :inter] * row_scale
    up = gate_up[:, padded : padded + inter] * row_scale
    return bf16(swiglu(gate, up, cfg.swiglu_limit))


def routed_expert(cfg: Config, x, w13, w13_scale, w2, w2_scale) -> jax.Array:
    """One expert on every row as the fused EP kernel computes it; BF16 out.

    FP8 rows by FP4 weights, each K block's partial times its FP32 scale and
    summed in block order; the intermediate (logical columns only) is
    quantized per row again before the down projection.
    """
    hq, mid_scale = rowquant_fp8(_expert_hidden(cfg, x, w13, w13_scale))
    down = _contract(hq, w2, w2_scale, cfg.w2_block, 0, cfg.expert_hidden)
    return bf16(down * mid_scale)


def routed_expert_ranks(cfg: Config, x, w13, w13_scale, w2, w2_scale) -> jax.Array:
    """The expert-TP form: FP32 down partials ``[ranks, T, hidden]``, each
    rank's slice of the padded intermediate quantized with its own row maximum."""
    hidden = _expert_hidden(cfg, x, w13, w13_scale)
    columns, inter = cfg.layout.expert_columns, cfg.expert_hidden
    partials = []
    for rank in range(cfg.layout.ranks):
        start, stop = rank * columns, min((rank + 1) * columns, inter)
        if start >= stop:
            partials.append(jnp.zeros((x.shape[0], w2.shape[1]), jnp.float32))
            continue
        hq, mid_scale = rowquant_fp8(hidden[:, start:stop])
        down = _contract(hq, w2[:stop], w2_scale, cfg.w2_block, start, stop)
        partials.append(down * mid_scale)
    return jnp.stack(partials)


def shared_expert(cfg: Config, weights, prefix: str, x, layout: str | None):
    """BF16 output, or FP32 per-rank partials ``[ranks, T, hidden]`` under a layout."""
    gate_up = fp8_linear(
        x, weights[prefix + "gate_up.weight"], weights[prefix + "gate_up.weight_scale"]
    )
    gate, up = jnp.split(gate_up, 2, axis=-1)
    hidden = swiglu_bf16(gate, up, cfg.swiglu_limit)
    down = (weights[prefix + "down.weight"], weights[prefix + "down.weight_scale"])
    if layout is None:
        return fp8_linear(hidden, *down)
    return fp8_linear_ranks(hidden, *down, cfg.layout.ranks)


def _slot_outputs(cfg, x, ids, stacked, first, partials: bool) -> jax.Array:
    """Each pick's expert output, FP32 ``[T, k, P, hidden]`` (``P`` ranks or 1),
    from the experts ``first ..`` stacked in ``stacked``."""
    width = cfg.layout.ranks if partials else 1

    def body(outputs, expert):
        e, w13, w13_scale, w2, w2_scale = expert
        hit = ids == e

        def run(outputs):
            if partials:
                y = routed_expert_ranks(cfg, x, w13, w13_scale, w2, w2_scale)
            else:
                y = routed_expert(cfg, x, w13, w13_scale, w2, w2_scale)[None]
            y = jnp.moveaxis(y.astype(jnp.float32), 0, 1)[:, None]
            return jnp.where(hit[..., None, None], y, outputs)

        return jax.lax.cond(jnp.any(hit), run, lambda o: o, outputs), None

    count = stacked[0].shape[0]
    outputs, _ = jax.lax.scan(
        body,
        jnp.zeros((*ids.shape, width, cfg.hidden), jnp.float32),
        (first + jnp.arange(count), *stacked),
    )
    return outputs


def slot_outputs(cfg, x, ids, stacked, partials: bool, mesh: Mesh | None):
    """``_slot_outputs`` over every expert; with ``mesh`` the experts are
    sharded over its axis and the disjoint slot sets are summed (exact)."""
    if mesh is None:
        return _slot_outputs(cfg, x, ids, stacked, 0, partials)
    (axis,) = mesh.axis_names

    def local(x, ids, *stacked):
        first = jax.lax.axis_index(axis) * stacked[0].shape[0]
        return jax.lax.psum(_slot_outputs(cfg, x, ids, stacked, first, partials), axis)

    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P(), P(), *(P(axis) for _ in stacked)),
        out_specs=P(),
        check_vma=False,
    )(x, ids, *stacked)


def moe(cfg: Config, weights, prefix: str, x, layout: str | None, mesh=None):
    """Stock: ``bf16(shared + bf16(1.5 * bf16(sum_k w_k * y_k)))``, ``k`` in pick
    order. Under ``layout`` ("ep" or "etp") each rank's shared and routed
    partials (``1.5 * sum_k w_k * y_k`` over its experts or its intermediate
    slice) meet on one BF16 wire per rank (``all_reduce``)."""
    ids, coefficients = route(cfg, weights, prefix, x)
    shared = shared_expert(cfg, weights, prefix + "shared_experts.", x, layout)
    stacked = tuple(
        weights[f"{prefix}experts.{n}"]
        for n in ("w13.weight", "w13.weight_scale", "w2.weight", "w2.weight_scale")
    )
    outputs = slot_outputs(cfg, x, ids, stacked, layout == "etp", mesh)
    if layout == "ep":
        owner = ids // cfg.layout.experts
        ranks = jnp.arange(cfg.layout.ranks)
        mask = (owner[:, :, None] == ranks).astype(jnp.float32)
        outputs = outputs[:, :, 0, None] * mask[..., None]
    weighted = outputs * coefficients[:, :, None, None]
    routed = weighted[:, 0]
    for k in range(1, cfg.top_k):
        routed = routed + weighted[:, k]
    if layout is None:
        routed = bf16(bf16(routed[:, 0]).astype(jnp.float32) * cfg.routed_scale)
        y = bf16(shared.astype(jnp.float32) + routed.astype(jnp.float32))
    else:
        y = all_reduce(shared + jnp.moveaxis(routed, 1, 0) * cfg.routed_scale)
    return y, ids, coefficients


def reference_step(
    cfg: Config,
    weights: dict[str, jax.Array],
    rope: RopeTables,
    token_map: jax.Array,
    caches: Caches,
    step: StepInput,
    *,
    geometry: Geometry | None = None,
    layout: str | None = None,
    mesh: Mesh | None = None,
    trace: bool = False,
) -> StepOutput:
    """One decode (R = 1) or verify (R = rows per request) step.

    ``weights`` are ``weights.stock_weights`` or
    ``dummy_checkpoint.dummy_stock_weights``; ``token_map`` maps token ids
    to the Engram compressed vocabulary.
    ``layout`` None keeps the stock whole-row quantization; ``"ep"`` or
    ``"etp"`` quantize the rows the TP8 layout splits over ranks (the wo_b input,
    the shared-expert intermediate and, for ``"etp"``, the routed one) per
    rank slice and sum the ranks' partials over BF16 wires. ``mesh`` (one axis)
    runs the routed experts and the Engram lookups on the sharding
    of ``weights.stock_shardings``; it changes no value.
    """
    geometry = geometry or Geometry.for_config(cfg)
    b, r = step.tokens.shape
    t = b * r
    requests = jnp.repeat(jnp.arange(b, dtype=jnp.int32), r)
    offsets = jnp.tile(jnp.arange(r, dtype=jnp.int32), b)
    rows = _Rows(requests, offsets, step.positions[requests] + offsets, r)
    tables = step.tables
    hashes = (
        engram_hashes(cfg, token_map, step.tokens, step.history)
        if cfg.engram_layers
        else jnp.zeros((0, t, cfg.engram_columns), jnp.int32)
    )

    embedded = weights["embed.weight"][step.tokens.reshape(t)]
    residual = jnp.broadcast_to(embedded[:, None], (t, cfg.hc, cfg.hidden))
    shared: dict = {}
    features, swa_rows, traced = [], [], {}
    written: dict[str, dict] = {
        k: {}
        for k in ("closes", "latents", "records", "record_scales", "index_keys", "ring")
    }
    y: jax.Array | None = None
    ffn: Mixer | None = None
    for spec in cfg.layer_specs:
        p = f"layers.{spec.layer}."
        fn, scale, base = (weights[f"{p}hc_attn_{n}"] for n in ("fn", "scale", "base"))
        norm = weights[p + "attn_norm.weight"]
        if ffn is None:
            mix = jnp.einsum(
                "tk,mk->tm",
                embedded.astype(jnp.float32),
                weights[p + "hc_attn_fn_broadcast"],
                precision=HIGHEST,
            )
            values = embedded.astype(jnp.float32)
            square_sum = jnp.mean(values * values, -1, keepdims=True) * (
                cfg.hc * cfg.hidden
            )
            attn = hc_gates(cfg, mix, square_sum, scale, base)
            x = rms_norm(embedded, norm, cfg.eps)
        elif spec.engram:
            residual = sequential_post(y, residual, ffn)
            index = cfg.engram_layers.index(spec.layer)
            residual, gate = engram(
                cfg, weights, p + "engram.", residual, hashes[index], mesh
            )
            if trace:
                traced[f"{spec.layer}.engram_gate"] = gate
            x, attn = boundary(
                cfg, residual, fn, scale, base, ffn.pre, norm, balanced=True
            )
        else:
            residual = fused_post(y, residual, ffn)
            x, attn = boundary(
                cfg, residual, fn, scale, base, ffn.pre, norm, balanced=False
            )
        if spec.dspark_feature:
            features.append(residual_mean(residual))
        y, caches, kv, rows_written, selected = attention(
            cfg,
            geometry,
            weights,
            p + "attn.",
            spec,
            x,
            rows,
            caches,
            tables,
            rope,
            shared,
            layout,
        )
        swa_rows.append(kv)
        for key, value in rows_written.items():
            written[key][spec.layer] = value
        if trace:
            traced[f"{spec.layer}.attn_x"] = x
            traced[f"{spec.layer}.attn_y"] = y
            if spec.runs_indexer:
                traced[f"{spec.layer}.selected"] = selected
            if spec.candidates is Candidates.PUBLISH:
                traced[f"{spec.layer}.candidates"] = shared["candidates"]

        residual = fused_post(y, residual, attn)
        fn, scale, base = (weights[f"{p}hc_ffn_{n}"] for n in ("fn", "scale", "base"))
        x, ffn = boundary(
            cfg,
            residual,
            fn,
            scale,
            base,
            attn.pre,
            weights[p + "ffn_norm.weight"],
            balanced=False,
        )
        y, ids, coefficients = moe(cfg, weights, p + "ffn.", x, layout, mesh)
        if trace:
            traced[f"{spec.layer}.ffn_x"] = x
            traced[f"{spec.layer}.ffn_y"] = y
            traced[f"{spec.layer}.experts"] = ids
            traced[f"{spec.layer}.expert_weights"] = coefficients
            traced[f"{spec.layer}.residual"] = residual

    assert y is not None and ffn is not None
    residual = sequential_post(y, residual, ffn)
    x = native_rms_norm(
        collapse(residual, ffn.pre, True), weights["norm.weight"], cfg.eps
    )
    logits = linear(x, weights["head.weight"])
    vocab = logits.shape[-1]
    feature_width = len(cfg.dspark_targets) * cfg.hidden
    return StepOutput(
        logits=logits.reshape(b, r, vocab),
        tokens=jnp.argmax(logits, -1).astype(jnp.int32).reshape(b, r),
        caches=caches,
        writes=Writes(swa=jnp.stack(swa_rows), **written),
        features=(
            jnp.concatenate(features, -1).reshape(b, r, feature_width)
            if features
            else jnp.zeros((b, r, 0), jnp.bfloat16)
        ),
        trace=traced if trace else None,
    )


def make_step(
    cfg: Config,
    mesh: Mesh,
    *,
    layout: str | None = None,
    trace: bool = False,
    donate_caches: bool = False,
    geometry: Geometry | None = None,
):
    """``reference_step`` compiled for global arrays on ``mesh`` (ranks in
    device order): weights placed by ``weights.stock_shardings``, every other
    input and all outputs replicated. ``donate_caches`` updates the caches in
    place. Call as ``step(weights, rope, token_map, caches, step_input)``.
    """

    def run(weights, rope, token_map, caches, step):
        return reference_step(
            cfg,
            weights,
            rope,
            token_map,
            caches,
            step,
            geometry=geometry,
            layout=layout,
            mesh=mesh,
            trace=trace,
        )

    return jax.jit(
        run,
        out_shardings=NamedSharding(mesh, P()),
        donate_argnums=(3,) if donate_caches else (),
    )
