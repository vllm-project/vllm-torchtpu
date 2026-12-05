# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache geometry and byte formats of the TPU serving path, and their producers.

- SWA: BF16 rows in 64-token pages of INT32 ``[128, 128]`` words; a token
  pair shares 512 words, the even token in the low 16 bits.
- Compressed records: CSA2, 128 INT32 words per record (byte g of lane l is
  feature ``g * 128 + l`` in E4M3) plus one FP32 scale ``max(amax, 1e-4)/448``;
  ``block_tokens / ratio`` records per page.
- Index keys: pages of ``33 * parts`` INT32 rows of 128 lanes; field f of
  record c sits at row ``f * parts + c // 128``, lane ``c % 128``. Fields 0-31
  hold E4M3 features ``4f .. 4f + 3`` (byte d % 4), field 32 the FP32
  power-of-two scale.
- Compressor ring (ratio 2): FP32 ``[kv | score]`` rows of the last
  ``ring_rows`` positions, slot ``position % ring_rows``.

Physical page 0 of every cache is a null page: unmapped logical pages point at
it and nothing writes it.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import Config
from .numerics import (
    FP8_MAX,
    MIN_AMAX,
    RopeTables,
    bf16,
    e4m3,
    linear,
    native_rms_norm,
    quantize_pow2,
    rms_norm,
    rotate,
)

WORD_LANES = 128
INDEX_PART = 128  # records per index-key page part
INDEX_FIELDS = 33


@dataclass(frozen=True)
class Geometry:
    swa_page_tokens: int = 64
    block_tokens: int = 256
    ring_rows: int = 8

    @classmethod
    def for_config(cls, cfg: Config, block_tokens: int = 256) -> "Geometry":
        """Ring capacity holds the drafts, the bonus token and the previous row."""
        rows = cfg.dspark_block + 2
        return cls(
            block_tokens=block_tokens, ring_rows=max(8, 1 << (rows - 1).bit_length())
        )

    def records_per_page(self, ratio: int) -> int:
        return self.block_tokens // ratio

    def index_parts(self, ratio: int) -> int:
        records = self.records_per_page(ratio)
        if records % INDEX_PART:
            raise ValueError(f"index pages need whole {INDEX_PART}-record parts")
        return records // INDEX_PART


class PageTables(NamedTuple):
    """Per-request physical pages: SWA (64 tokens), compressed blocks, ring."""

    swa: jax.Array  # int32 [B, swa pages]
    blocks: jax.Array  # int32 [B, blocks]; every compressed and index cache
    ring: jax.Array  # int32 [B]


class Caches(NamedTuple):
    """Physical caches; the dicts are keyed by KV-source layer."""

    swa: jax.Array  # int32 [layers, pages, 2 * page tokens, 128]
    records: dict[int, jax.Array]  # int32 [pages, records per page, 128]
    record_scales: dict[int, jax.Array]  # f32 [pages, records per page]
    index_keys: dict[int, jax.Array]  # int32 [pages, 33 * parts, 128]
    rings: dict[int, jax.Array]  # f32 [ring pages, ring rows, 2 * head_dim]


def encode_record(latent: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Post-RoPE BF16 ``[..., 512]`` -> CSA2 words ``[..., 128]`` and scales."""
    values = latent.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(values), -1), MIN_AMAX) / FP8_MAX
    quantized = e4m3(values / scale[..., None]).astype(jnp.float8_e4m3fn)
    planes = jax.lax.bitcast_convert_type(quantized, jnp.uint8)
    planes = planes.reshape(*latent.shape[:-1], 4, WORD_LANES).astype(jnp.uint32)
    words = (
        planes[..., 0, :]
        | (planes[..., 1, :] << 8)
        | (planes[..., 2, :] << 16)
        | (planes[..., 3, :] << 24)
    )
    return jax.lax.bitcast_convert_type(words, jnp.int32), scale


def record_values(words: jax.Array) -> jax.Array:
    """CSA2 words ``[..., 128]`` -> unscaled E4M3 features ``[..., 512]`` (FP32)."""
    shifts = (jnp.arange(4, dtype=jnp.uint32) * 8)[:, None]
    planes = (
        jax.lax.bitcast_convert_type(words, jnp.uint32)[..., None, :] >> shifts
    ) & 255
    values = jax.lax.bitcast_convert_type(planes.astype(jnp.uint8), jnp.float8_e4m3fn)
    return values.astype(jnp.float32).reshape(*words.shape[:-1], 4 * WORD_LANES)


def encode_index_key(key: jax.Array) -> jax.Array:
    """Post-RoPE BF16 ``[..., 128]`` -> 33 INT32 fields."""
    values, scale = quantize_pow2(key)
    codes = jax.lax.bitcast_convert_type(values.astype(jnp.float8_e4m3fn), jnp.uint8)
    codes = codes.reshape(*key.shape[:-1], key.shape[-1] // 4, 4).astype(jnp.uint32)
    words = (
        codes[..., 0]
        | (codes[..., 1] << 8)
        | (codes[..., 2] << 16)
        | (codes[..., 3] << 24)
    )
    scale_bits = jax.lax.bitcast_convert_type(scale, jnp.uint32)[..., None]
    fields = jnp.concatenate((words, scale_bits), -1)
    return jax.lax.bitcast_convert_type(fields, jnp.int32)


def index_key_values(fields: jax.Array) -> tuple[jax.Array, jax.Array]:
    """33 INT32 fields -> unscaled E4M3 features ``[..., 128]`` and the scale."""
    words = jax.lax.bitcast_convert_type(fields[..., :-1], jnp.uint32)
    codes = (words[..., None] >> (jnp.arange(4, dtype=jnp.uint32) * 8)) & 255
    values = jax.lax.bitcast_convert_type(codes.astype(jnp.uint8), jnp.float8_e4m3fn)
    values = values.astype(jnp.float32).reshape(*fields.shape[:-1], -1)
    return values, jax.lax.bitcast_convert_type(fields[..., -1], jnp.float32)


def swa_records(
    geometry: Geometry, table: jax.Array, requests: jax.Array, positions: jax.Array
) -> jax.Array:
    """Global SWA token slots (``page * page_tokens + offset``); -1 if invalid."""
    tokens = geometry.swa_page_tokens
    safe = jnp.maximum(positions, 0)
    column = jnp.minimum(safe // tokens, table.shape[1] - 1)
    page = table[requests, column]
    valid = (positions >= 0) & (safe // tokens < table.shape[1]) & (page > 0)
    return jnp.where(valid, page * tokens + safe % tokens, -1)


def _swa_pairs(pages: jax.Array) -> jax.Array:
    return pages.reshape(-1, 4 * WORD_LANES)


def write_swa(pages: jax.Array, records: jax.Array, rows: jax.Array) -> jax.Array:
    """One layer's pages ``[P, 128, 128]``; unique ``records``, -1 writes nothing."""
    pairs = _swa_pairs(pages)
    bits = jax.lax.bitcast_convert_type(bf16(rows), jnp.uint16)
    bits = bits.astype(jnp.uint32)
    for parity, keep in ((0, 0xFFFF0000), (1, 0x0000FFFF)):
        target = jnp.where((records >= 0) & (records % 2 == parity), records // 2, -1)
        target = jnp.where(target >= 0, target, pairs.shape[0])
        old = jax.lax.bitcast_convert_type(
            pairs[jnp.minimum(target, pairs.shape[0] - 1)], jnp.uint32
        )
        new = (old & jnp.uint32(keep)) | (bits << (16 * parity))
        pairs = pairs.at[target].set(
            jax.lax.bitcast_convert_type(new, jnp.int32), mode="drop"
        )
    return pairs.reshape(pages.shape)


def read_swa(pages: jax.Array, records: jax.Array) -> jax.Array:
    """BF16 rows ``[..., 512]`` at ``records``; zero where ``records < 0``."""
    pairs = _swa_pairs(pages)
    safe = jnp.maximum(records, 0)
    words = jax.lax.bitcast_convert_type(pairs[safe // 2], jnp.uint32)
    halves = (words >> (16 * (safe % 2)).astype(jnp.uint32)[..., None]) & 0xFFFF
    rows = jax.lax.bitcast_convert_type(halves.astype(jnp.uint16), jnp.bfloat16)
    return jnp.where((records >= 0)[..., None], rows, jnp.bfloat16(0))


def record_address(
    table: jax.Array, requests: jax.Array, records: jax.Array, per_page: int
) -> tuple[jax.Array, jax.Array]:
    """``(page, column)`` of logical compressed records; page 0 when invalid."""
    safe = jnp.maximum(records, 0)
    column = jnp.minimum(safe // per_page, table.shape[1] - 1)
    valid = (records >= 0) & (safe // per_page < table.shape[1])
    page = jnp.where(valid, table[requests, column], 0)
    return page, jnp.where(valid, safe % per_page, 0)


def write_records(pages, scales, page, column, words, record_scale):
    """Write CSA2 records; ``page == 0`` writes nothing."""
    page = jnp.where(page > 0, page, pages.shape[0])
    return (
        pages.at[page, column].set(words, mode="drop"),
        scales.at[page, column].set(record_scale, mode="drop"),
    )


def _index_rows(pages: jax.Array, column: jax.Array) -> tuple[jax.Array, jax.Array]:
    parts = pages.shape[1] // INDEX_FIELDS
    rows = jnp.arange(INDEX_FIELDS) * parts + (column // INDEX_PART)[..., None]
    return rows, (column % INDEX_PART)[..., None]


def write_index_keys(pages, page, column, fields):
    """Write 33-field index keys; ``page == 0`` writes nothing."""
    rows, lanes = _index_rows(pages, column)
    page = jnp.where(page > 0, page, pages.shape[0])[..., None]
    return pages.at[page, rows, lanes].set(fields, mode="drop")


def read_index_keys(pages, page, column):
    rows, lanes = _index_rows(pages, column)
    return pages[page[..., None], rows, lanes]


def compress(
    kv_score: jax.Array,
    previous: jax.Array | None,
    norm: jax.Array,
    eps: float,
) -> jax.Array:
    """Pre-RoPE BF16 latents from FP32 compressor rows (the fused compressor).

    Ratio 1 (``previous`` None) normalizes ``kv``. Ratio 2 pools the pair
    ``(previous, kv_score)`` of ``[kv | score]`` rows with per-feature weights
    ``exp(s - max) / total``, then normalizes (one BF16 rounding).
    """
    dim = norm.shape[-1]
    values = kv_score[..., :dim]
    if previous is not None:
        score_prev, score_cur = previous[..., dim:], kv_score[..., dim:]
        peak = jnp.maximum(score_prev, score_cur)
        e_prev, e_cur = jnp.exp(score_prev - peak), jnp.exp(score_cur - peak)
        total = e_prev + e_cur
        values = previous[..., :dim] * (e_prev / total) + values * (e_cur / total)
    return rms_norm(values, norm, eps)


def latent_records(latent: jax.Array, rope_rows: jax.Array):
    """CSA2 words and scales of latents rotated at their group positions."""
    return encode_record(bf16(rotate(latent, rope_rows)))


def latent_index_keys(latent, wk, k_norm, eps, rope_rows) -> jax.Array:
    """``RoPE(k_norm(wk(latent)))`` at the group positions, as index fields.

    ``wk`` is a BF16 linear and ``k_norm`` vLLM's RMSNorm (two roundings).
    """
    key = native_rms_norm(bf16(linear(latent, wk)), k_norm, eps)
    return encode_index_key(bf16(rotate(key, rope_rows)))


class Context(NamedTuple):
    caches: Caches
    tables: PageTables
    positions: jax.Array  # int32 [B]: cached tokens, the next row's position
    history: jax.Array  # int32 [B, ngram - 1]: token ids before ``positions``


def allocate(
    geometry: Geometry,
    contexts: list[int],
    rows: int,
    window: int,
    window_only: bool,
) -> tuple[PageTables, int, int]:
    """Distinct physical pages for each request's next ``rows`` positions.

    ``window_only`` maps only the SWA pages a step at ``contexts`` reads or
    writes. Returns the tables and the SWA and block page counts.
    """
    tokens, block = geometry.swa_page_tokens, geometry.block_tokens
    ends = [c + rows for c in contexts]
    swa = np.zeros((len(contexts), -(-max(ends) // tokens)), np.int32)
    blocks = np.zeros((len(contexts), -(-max(ends) // block)), np.int32)
    swa_pages = block_pages = 1
    for b, (context, end) in enumerate(zip(contexts, ends)):
        first = max(0, context - window) // tokens if window_only else 0
        for page in range(first, -(-end // tokens)):
            swa[b, page], swa_pages = swa_pages, swa_pages + 1
        for page in range(-(-end // block)):
            blocks[b, page], block_pages = block_pages, block_pages + 1
    ring = np.arange(1, len(contexts) + 1, dtype=np.int32)
    tables = PageTables(jnp.asarray(swa), jnp.asarray(blocks), jnp.asarray(ring))
    return tables, swa_pages, block_pages


def empty_caches(
    cfg: Config, geometry: Geometry, swa_pages: int, block_pages: int, rings: int
) -> Caches:
    hd = cfg.head_dim
    records, scales, keys, ring = {}, {}, {}, {}
    for source in cfg.kv_sources:
        ratio = cfg.compress_ratios[source]
        per_page = geometry.records_per_page(ratio)
        records[source] = jnp.zeros((block_pages, per_page, hd // 4), jnp.int32)
        scales[source] = jnp.zeros((block_pages, per_page), jnp.float32)
        rows = INDEX_FIELDS * geometry.index_parts(ratio)
        keys[source] = jnp.zeros((block_pages, rows, WORD_LANES), jnp.int32)
        if ratio > 1:
            ring[source] = jnp.zeros((rings, geometry.ring_rows, 2 * hd), jnp.float32)
    swa = jnp.zeros(
        (cfg.layers, swa_pages, 2 * geometry.swa_page_tokens, WORD_LANES), jnp.int32
    )
    return Caches(swa, records, scales, keys, ring)


def swa_noise(key: jax.Array, layer: int, requests, positions, dim: int) -> jax.Array:
    """FP32 normals ``[N, dim]``, one draw per ``(layer, request, position)``."""
    layer_key = jax.random.fold_in(jax.random.fold_in(key, 1), layer)

    def draw(request, position):
        token_key = jax.random.fold_in(jax.random.fold_in(layer_key, request), position)
        return jax.random.normal(token_key, (dim,), jnp.float32)

    return jax.vmap(draw)(requests, jnp.maximum(positions, 0))


def compressor_rows(
    cfg: Config, key: jax.Array, source: int, request: int, length: int
) -> jax.Array:
    """FP32 ``[kv | score]`` (ratio 2) or ``kv`` rows of positions ``0 .. length``."""
    width = cfg.head_dim * (2 if cfg.compress_ratios[source] > 1 else 1)
    row_key = jax.random.fold_in(
        jax.random.fold_in(jax.random.fold_in(key, 2), source), request
    )
    return jax.random.normal(row_key, (length, width), jnp.float32)


def build_context(
    cfg: Config,
    weights: dict[str, jax.Array],
    rope: RopeTables,
    contexts: list[int],
    *,
    seed: int = 0,
    rows: int | None = None,
    window_only: bool = True,
    geometry: Geometry | None = None,
) -> Context:
    """Caches holding ``contexts[b]`` synthetic tokens for each request.

    Compressor rows (``compressor_rows``) are pooled, normalized, rotated and
    encoded exactly as a step's compressor does, so records, index keys and
    rings agree; SWA rows are normalized ``swa_noise`` rotated at their
    positions. ``window_only`` builds just the SWA rows a step at
    ``contexts`` reads; ``rows`` reserves pages for that many next positions
    (default: one verify step).
    """
    geometry = geometry or Geometry.for_config(cfg)
    rows = cfg.verify_rows if rows is None else rows
    tables, swa_pages, block_pages = allocate(
        geometry, contexts, rows, cfg.window, window_only
    )
    caches = empty_caches(cfg, geometry, swa_pages, block_pages, len(contexts) + 1)
    key = jax.random.PRNGKey(seed)
    positions = jnp.asarray(contexts, jnp.int32)
    hd = cfg.head_dim

    span = min(cfg.window, max(contexts)) if window_only else max(contexts)
    window = positions[:, None] - span + jnp.arange(span)[None, :]
    requests = jnp.broadcast_to(jnp.arange(len(contexts))[:, None], window.shape)
    requests, window = requests.reshape(-1), window.reshape(-1)
    swa_slots = swa_records(geometry, tables.swa, requests, window)
    swa = []
    for spec in cfg.layer_specs:
        noise = swa_noise(key, spec.layer, requests, window, hd)
        kv = native_rms_norm(
            noise, weights[f"layers.{spec.layer}.attn.kv_norm.weight"], cfg.eps
        )
        kv = rotate(kv, rope.rows(spec, jnp.maximum(window, 0)))
        swa.append(write_swa(caches.swa[spec.layer], swa_slots, kv))
    caches = caches._replace(swa=jnp.stack(swa))

    records, scales, keys, rings = (
        dict(caches.records),
        dict(caches.record_scales),
        dict(caches.index_keys),
        dict(caches.rings),
    )
    for source in cfg.kv_sources:
        ratio = cfg.compress_ratios[source]
        p = f"layers.{source}.attn."
        norm = weights[p + "compressor.norm.weight"]
        for b, context in enumerate(contexts):
            kv_score = compressor_rows(cfg, key, source, b, context)
            groups = context // ratio
            if ratio > 1:
                pairs = kv_score[: groups * ratio].reshape(
                    groups, ratio, kv_score.shape[1]
                )
                latent = compress(pairs[:, 1], pairs[:, 0], norm, cfg.eps)
                tail = jnp.arange(max(0, context - geometry.ring_rows), context)
                rings[source] = (
                    rings[source]
                    .at[tables.ring[b], tail % geometry.ring_rows]
                    .set(kv_score[tail])
                )
            else:
                latent = compress(kv_score, None, norm, cfg.eps)
            group_rows = rope.compressed[jnp.arange(groups) * ratio]
            words, record_scale = latent_records(latent, group_rows)
            fields = latent_index_keys(
                latent,
                weights[p + "indexer.wk.weight"],
                weights[p + "indexer.k_norm.weight"],
                cfg.eps,
                group_rows,
            )
            page, column = record_address(
                tables.blocks,
                jnp.full((groups,), b),
                jnp.arange(groups),
                geometry.records_per_page(ratio),
            )
            records[source], scales[source] = write_records(
                records[source], scales[source], page, column, words, record_scale
            )
            keys[source] = write_index_keys(keys[source], page, column, fields)
    caches = caches._replace(
        records=records, record_scales=scales, index_keys=keys, rings=rings
    )

    lookback = cfg.engram_ngram - 1
    history = jax.random.randint(
        jax.random.fold_in(key, 3), (len(contexts), lookback), 0, cfg.vocab
    )
    before = positions[:, None] - lookback + jnp.arange(lookback)[None, :]
    history = jnp.where(before >= 0, history, -1).astype(jnp.int32)
    return Context(caches, tables, positions, history)
