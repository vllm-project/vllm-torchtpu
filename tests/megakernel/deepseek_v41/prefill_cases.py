# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic cases for the prefill attention and record-gather tests: window
pieces, one rank's record gather with its numpy reference, and attention-core
cases with the stock ``csa2`` run per piece as the oracle."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_core as pc
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_swa as ps

from . import attn_cases

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn
PAGE = 128  # records per pool page (ratio-2 sources)
PIECES = 16  # page table rows (the window's piece slots)


# -- window pieces -------------------------------------------------------------------


def sublayer_pieces(rows: int, prefix: int, kind: str):
    """Pieces of a window of 8 stripes of ``rows`` rows (window offsets
    16-aligned): "single" one piece of the whole window continuing an
    earlier chunk mid-page; "replay" a prefix-hit replay (window start =
    first row); "packed" several pieces, some spanning stripes, one shorter
    than the halo, padding at the end; "many" 16 pieces of a sixteenth of the
    window each (some rows of padding after each)."""
    w = 8 * rows
    if kind == "single":
        spec = [(0, w, prefix + 37, 0)]
    elif kind == "replay":
        start = prefix + 128 if prefix else 128
        spec = [(0, w - 16, start, start)]
    elif kind == "many":
        slot = w // 16
        spec = [
            (k * slot, slot - 16 * (k % 2) - 3, prefix + 1000 * k + 37, 0)
            for k in range(16)
        ]
    else:
        a = w // 2 - 48
        b = a + 16 + 96
        c = b + 16 + rows + 40
        spec = [
            (0, a - 7, prefix + 101, 0),
            (a, 96, 9, 0),
            (b, rows + 40, prefix + 64 * 5, prefix + 64 * 5 - 70),
            (c, w - c - 24, 3, 0),
        ]
    return [ps.Piece(off, n, first, minimum) for off, n, first, minimum in spec]


def decoder_pieces(rows: int, prefix: int, kind: str):
    """Pieces of a decoder block of ``rows`` rows at 16-row aligned offsets:
    "one" a final piece's 127 rows, "packed" pieces of mixed lengths (127 at
    most) filling the block, each window starting at its first row; "split"
    / "split-packed" the same pieces with their decoder rows begun in an
    earlier chunk (the clip before the first row: those rows from the
    pool)."""
    lengths = [127] if kind in ("one", "split") else [127, 90, 17, 127, 64, 33, 1, 100]
    split = kind.startswith("split")
    pieces, at, k = [], 0, 0
    while at < rows and len(pieces) < 16:
        n = min(lengths[k % len(lengths)], rows - at - 1 if rows - at > 1 else 1)
        first = prefix + 3000 * k + 37 * (k % 3) + 5 + (200 if split else 0)
        earlier = (112, 127 - n, 1, 60)[k % 4] if split else 0
        pieces.append(ps.Piece(at, n, first, first - max(earlier, 0)))
        at += -(-n // 16) * 16
        k += 1
        if kind in ("one", "split"):
            break
    return pieces


# -- record gather -------------------------------------------------------------------


def window_pieces(rows: int, prefix: int, layout: str) -> list[tuple[int, int, int]]:
    """Pieces ``(window offset, length, first position)`` of a window of 8
    stripes of ``rows``; the gathered rank holds the last stripe.
    ``single``: one piece continuing an earlier chunk at ``prefix``.
    ``packed``: a piece ending a quarter into the last stripe (prefix + 37,
    mid-page), one of a quarter stripe at half the prefix, one of a quarter
    stripe less 16 rows of a fresh prompt (position 3), padding after."""
    window = 8 * rows
    if layout == "single":
        return [(0, window, prefix)]
    quarter = rows // 4
    last = 7 * rows
    return [
        (0, last + quarter, prefix + 37),
        (last + quarter, quarter, prefix // 2),
        (last + 2 * quarter, quarter - 16, 3),
    ]


def gather_case(
    rows: int, prefix: int, width: int, banks: int, layout: str, seed: int = 0
):
    """Operands of one rank's record gather, or None if a piece's pool ids
    need more page table columns than ``width``."""
    rng = np.random.default_rng(seed)
    pieces = window_pieces(rows, prefix, layout)
    lo = [a // 2 for _, _, a in pieces]
    need = [-(-v // PAGE) for v in lo]
    if max(need) > width:
        return None
    shift = np.zeros(PIECES, np.int32)
    for k, (o, _, a) in enumerate(pieces):
        shift[k] = a // 2 - o // 2
    pool_pages = max(sum(need), 8) + 8
    order = rng.permutation(pool_pages).astype(np.int32)
    tables = rng.integers(0, pool_pages, (PIECES, width)).astype(np.int32)
    used = 0
    for k, n in enumerate(need):
        tables[k, :n] = order[used : used + n]
        used += n
    sel = np.full((rows, 512), -1, np.int32)
    count = np.zeros(rows, np.int32)
    split = np.zeros(rows, np.int32)
    piece = np.full(rows, -1, np.int32)
    for t in range(rows):
        w = 7 * rows + t
        for k, (o, n, a) in enumerate(pieces):
            if o <= w < o + n:
                break
        else:
            continue
        p = a + w - o
        visible = (p + 1) // 2
        ids = (
            np.arange(visible)
            if visible <= 512
            else np.sort(rng.choice(visible, 512, False))
        )
        sel[t, : ids.size] = ids
        count[t], split[t], piece[t] = ids.size, int((ids < lo[k]).sum()), k
    slots = 8 * rows // 2
    key = jax.random.PRNGKey(seed + rows + prefix + width)
    pool_words = jax.random.bits(key, (pool_pages * PAGE, 128), jnp.uint32)
    pool_words = jax.lax.bitcast_convert_type(pool_words, jnp.int32)
    pool_scales = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool_pages * PAGE,), minval=1e-3
    )
    win_rec = jax.lax.bitcast_convert_type(
        jax.random.bits(jax.random.fold_in(key, 2), (slots, 128), jnp.uint32), jnp.int32
    )
    win_scale = jax.random.uniform(jax.random.fold_in(key, 3), (slots,), minval=1e-3)
    if banks == 2:
        cut = pool_pages // 2 * PAGE
        word_banks = (pool_words[:cut], pool_words[cut:], win_rec)
        scale_banks = (pool_scales[:cut], pool_scales[cut:], win_scale)
    else:
        word_banks, scale_banks = (pool_words, win_rec), (pool_scales, win_scale)
    return {
        "sel": sel,
        "count": count,
        "split": split,
        "piece": piece,
        "tables": tables,
        "shift": shift,
        "pool_records": pool_pages * PAGE,
        "word_banks": word_banks,
        "scale_banks": scale_banks,
        "pool_words": pool_words,
        "pool_scales": pool_scales,
        "win_rec": win_rec,
        "win_scale": win_scale,
    }


def gather_reference(case):
    """Numpy gather of the case's logical ids: (words, scales)."""
    sel, count, split, piece = case["sel"], case["count"], case["split"], case["piece"]
    j = np.arange(512)[None, :]
    k = np.maximum(piece, 0)[:, None]
    ids = np.maximum(sel, 0)
    tables = case["tables"]
    pool_row = (
        tables[k, np.minimum(ids // PAGE, tables.shape[1] - 1)] * PAGE + ids % PAGE
    )
    slot = ids - case["shift"][k]
    valid = (j < count[:, None]) & (piece[:, None] >= 0)
    from_pool = valid & (j < split[:, None])
    from_window = valid & ~from_pool
    pw, ps_ = np.asarray(case["pool_words"]), np.asarray(case["pool_scales"])
    ww, ws = np.asarray(case["win_rec"]), np.asarray(case["win_scale"])
    words = np.zeros((*sel.shape, 128), np.int32)
    scales = np.zeros(sel.shape, np.float32)
    words[from_pool] = pw[pool_row[from_pool]]
    scales[from_pool] = ps_[pool_row[from_pool]]
    words[from_window] = ww[slot[from_window]]
    scales[from_window] = ws[slot[from_window]]
    return words, scales


# -- attention core ------------------------------------------------------------------


def _random_words(key, shape):
    """CSA2 record words with E4M3 bytes from normal values (no NaN codes)."""
    values = jax.random.normal(key, (*shape[:-1], shape[-1] * 4), F32) * 2
    bits = jax.lax.bitcast_convert_type(values.astype(FP8), jnp.uint8)
    bits = bits.reshape(*shape[:-1], 4, shape[-1]).astype(jnp.uint32)
    words = bits[..., 0, :] | (bits[..., 1, :] << 8)
    words = words | (bits[..., 2, :] << 16) | (bits[..., 3, :] << 24)
    return jax.lax.bitcast_convert_type(words, jnp.int32)


def _pages_of(values: np.ndarray, base: int):
    """BF16 token rows at positions ``base ..`` (``base`` a multiple of 64)
    -> SWA word pages [pages, 128, 128] int32 (two tokens per word)."""
    assert base % 64 == 0 and values.shape[0] % 64 == 0
    return np.stack(
        [
            attn_cases._pack_swa_tokens(values[i : i + 64])
            for i in range(0, values.shape[0], 64)
        ]
    )


def core_case(rows: int, prefix: int, kind: str, seed: int = 0, heads: int = 64):
    """Own rows of one rank as pieces ``(first row, rows, first position,
    minimum visible)``, the per-piece BF16 key rows by position, q, records,
    sink, RoPE rows. ``kind``: "single" (one piece, mid-page start),
    "replay" (one piece whose window starts at its first row), "multi"
    (three pieces and padding rows), "decoder" (pieces of at most 127 rows
    at 128-row offsets, each window starting at its first row: a decoder
    block's tails)."""
    rng = np.random.default_rng(seed)
    if kind == "single":
        pieces = [(0, rows, prefix + 37, 0)]
    elif kind == "replay":
        start = prefix + 128 if prefix else 256
        pieces = [(0, rows, start, start)]
    elif kind == "decoder":
        pieces = []
        for k, r0 in enumerate(range(0, rows, 128)):
            n = min(127 - 3 * (k % 5), rows - r0)
            first = prefix + 1000 * k + 37 * (k % 3) + 5
            pieces.append((r0, n, first, first))
    else:
        half, quarter = rows // 2, rows // 4
        pieces = [
            (0, half - 16, prefix + 101, 0),
            (half, quarter, prefix + 4096 + 3, prefix + 4096 - 50),
            (half + quarter, quarter - 8, 5, 0),
        ]
    positions = np.zeros((rows,), np.int32)
    active = np.zeros((rows,), bool)
    minimum = np.zeros((rows,), np.int32)
    keyrows = []
    for r0, n, a, ws in pieces:
        positions[r0 : r0 + n] = a + np.arange(n)
        active[r0 : r0 + n] = True
        minimum[r0 : r0 + n] = ws
        base = max(0, a - 192) // 64 * 64
        end = -(-(a + n + 256) // 64) * 64
        vals = (rng.standard_normal((end - base, 512)) * 2).astype(np.float32)
        keyrows.append((base, vals.astype(BF16)))
    # Padding rows sit at the last position of the piece before them.
    for t in range(rows):
        if not active[t] and t:
            positions[t] = positions[t - 1]
    key = jax.random.PRNGKey(seed)
    ks = jax.random.split(key, 6)
    q = jax.random.normal(ks[0], (rows, heads, 512), F32).astype(BF16)
    words = _random_words(ks[1], (rows, 512, 128))
    scales = jax.random.uniform(ks[2], (rows, 512), F32, 0.001, 0.02)
    counts = np.minimum((positions + 1) // 2, 512).astype(np.int32)
    partial = rng.random(rows) < 0.3
    counts = np.where(partial, rng.integers(0, 513, rows), counts)
    counts = np.where(active, counts, 0).astype(np.int32)
    sink = jax.random.normal(ks[3], (heads,), F32)
    angles = rng.uniform(0, 2 * np.pi, (rows, 32))
    rope = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    return {
        "pieces": pieces,
        "positions": positions,
        "active": active,
        "minimum": minimum,
        "keyrows": keyrows,
        "q": q,
        "words": words,
        "scales": scales,
        "counts": counts,
        "sink": sink,
        "rope": jnp.asarray(rope),
    }


def core_kvw(case, bq: int | None = None):
    """The kvw buffer (pieces' key rows concatenated, FP32) and the tile
    scalars (tiles of ``bq`` rows, default the core's 8)."""
    bases, parts, at = [], [], 0
    for base, vals in case["keyrows"]:
        bases.append((at, base))
        parts.append(vals.astype(np.float32))
        at += vals.shape[0]
    parts.append(np.zeros((512, 512), np.float32))
    kvw = np.concatenate(parts)
    piece_of = np.full((case["positions"].shape[0],), -1)
    for k, (r0, n, _, _) in enumerate(case["pieces"]):
        piece_of[r0 : r0 + n] = k

    bq = bq or pc.BQ
    starts = np.zeros(piece_of.shape, np.int64)
    for r0, n, a, _ in case["pieces"]:
        starts[r0 : r0 + n] = a

    def row_of(row, position):
        k = piece_of[row]
        if k < 0:
            return 0
        region, base = bases[k]
        return region + position - base

    tiles = pc.tile_info(
        case["positions"], case["active"], case["minimum"], row_of, bq, starts
    )
    return jnp.asarray(kvw), jnp.asarray(tiles)


def core_stock(case, has_main: bool, bq: int = 8):
    """The stock csa2 (the case's heads, ``bq`` rows per tile) per piece on
    the case; [rows, heads, 512] with zeros on padding rows."""
    from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import prepare_swa_metadata
    from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2

    rows = case["positions"].shape[0]
    out = np.zeros((rows, *case["q"].shape[1:]), np.float32)
    for (r0, n, a, ws), (base, vals) in zip(case["pieces"], case["keyrows"]):
        pages = _pages_of(np.asarray(vals), base)
        first_page = base // 64
        # Physical page 0 is a dummy (zeros) for logical pages before base.
        pool = np.concatenate([np.zeros((1, 128, 128), np.int32), pages])
        columns = (a + n) // 64 + 2
        table = np.zeros((1, columns), np.int32)
        for c in range(columns):
            if c >= first_page and c - first_page < pages.shape[0]:
                table[0, c] = 1 + c - first_page
        positions = jnp.asarray(case["positions"][r0 : r0 + n])
        starts = jnp.array([0, n], jnp.int32)
        metadata, _, _ = prepare_swa_metadata(
            jnp.asarray(table),
            starts,
            positions,
            jnp.array([ws], jnp.int32),
            page_size=64,
            page_stride=64,
            row_offset=0,
        )
        rope = attn_cases.stock_inverse_rope(case["rope"][r0 : r0 + n])
        main = {}
        if has_main:
            main = {"main_lengths": jnp.asarray(case["counts"][r0 : r0 + n])}
        o = csa2(
            case["q"][r0 : r0 + n],
            case["words"][r0 : r0 + n] if has_main else None,
            case["scales"][r0 : r0 + n] if has_main else None,
            jnp.asarray(pool),
            starts,
            positions,
            case["sink"],
            rope,
            swa_metadata=metadata,
            bq=bq,
            **main,
        )
        out[r0 : r0 + n] = np.asarray(o.astype(F32))
    return out
