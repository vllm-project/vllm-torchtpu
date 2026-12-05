# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram rows of a prefill window, on the host of each rank.

A prompt-only step hashes on the host in the stock (``hash_on_host``: every
n-gram source of a prompt row is in the chunk or in the request's lookback
ids, the slot cache is neither read nor written); so does the prefill
program, for every row of the window (:func:`window_hashes`, the stock's
integer arithmetic). Each rank then gathers its own table columns (the
stock head shard ``s = shard_of_rank[rank]``: columns ``3 s .. 3 s + 2`` of
both layers) for every window row (:func:`gather_rows`) into the layout the
kernel's all-to-all moves (:func:`pack_rows`): per destination stripe, row
tile and column, ``tile`` rows of 128 words (the 66 words of the packed
table row, ``engram._row_words``, then zeros) -- after the exchange each
tile is the decode Engram's gathered layout ``[ranks, 3 * tile, 128]``.
"""

from __future__ import annotations

import concurrent.futures
from collections.abc import Sequence

import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram

DEAD_ID = engram.DEAD_ID
LOOKBACK = engram.NGRAM - 1  # the stock lookback depth


def lookback_limit(piece: pp.Piece) -> int:
    """Positions below this have known lookback ids (the stock runner's
    ``_prepare_lookback_token_ids``: the prompt, or every known token on the
    admission step of a request resumed at its replay start)."""
    if piece.replay_start > 0 and piece.start == piece.replay_start:
        return piece.num_tokens
    return piece.prompt_len


def window_hashes(
    window: pp.Window,
    token_rows: Sequence[np.ndarray],
    token_map: np.ndarray,
    tables: engram.HashTables,
    *,
    pad_id: int,
    sentinel: int,
    pool: concurrent.futures.Executor | None = None,
    block: int = 1024,
) -> np.ndarray:
    """``[W, 2, 24]`` int64: each window row's table row per (layer,
    column), the stock ``hash_on_host`` of the row's piece as the chunk
    (rows outside every piece: -1). ``token_rows[r]`` the token ids of the
    piece's request (index ``piece.request``); ``pool``: row blocks of
    ``block`` rows in parallel."""
    out = np.full((window.size, engram.LAYERS, engram.COLUMNS), -1, np.int64)
    token_map = np.asarray(token_map, np.int64)
    mult = np.asarray(tables.multipliers, np.int64)  # [layers, ngram]
    primes = np.asarray(tables.primes, np.int64).reshape(
        engram.LAYERS, engram.NGRAM - 1, engram.HEADS
    )
    offsets = np.asarray(tables.offsets, np.int64)
    shifts = np.arange(engram.NGRAM, dtype=np.int64)

    def rows(piece, offset, lo, hi):
        ids = np.asarray(token_rows[piece.request], np.int64)
        positions = np.arange(lo, hi, dtype=np.int64)
        past = positions[:, None] - shifts  # [rows, ngram]
        in_chunk = past >= piece.start
        limit = lookback_limit(piece)
        cols = piece.start - 1 - past
        known = (
            (~in_chunk) & (cols >= 0) & (cols < LOOKBACK) & (past >= 0) & (past < limit)
        )
        token = ids[np.clip(past, 0, ids.size - 1)]
        mapped = token_map[np.maximum(token, 0)]
        mapped = np.where(token == sentinel, DEAD_ID, mapped)
        source = np.where(in_chunk | known, mapped, pad_id)
        blocked = np.cumsum((past < 0) | (source == DEAD_ID), axis=1) > 0
        source = np.where(blocked, pad_id, source)
        terms = source[:, None, :] * mult[None, :, :]  # int64, wrapping
        rolled = np.bitwise_xor.accumulate(terms, axis=2)[:, :, 1:]
        hashed = (rolled[:, :, :, None] % primes[None, :, :, :]).reshape(
            positions.size, engram.LAYERS, -1
        ) + offsets[None, :, :]
        first = offset + lo - piece.start
        out[first : first + positions.size] = hashed

    tasks = [
        (piece, offset, lo, min(lo + block, piece.end))
        for piece, offset in zip(window.pieces, window.offsets)
        for lo in range(piece.start, piece.end, block)
    ]
    if pool is None:
        for task in tasks:
            rows(*task)
    else:
        list(pool.map(lambda task: rows(*task), tasks))
    return out


def _words(raw: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """``engram._row_words`` vectorized: FP8 bytes [n, 256] and E8M0 bytes
    [n, 8] -> int32 [n, 66] (word ``w`` = bytes ``w, w + 64, w + 128, w + 192``
    little-endian, then the scale bytes)."""
    n = raw.shape[0]
    out = np.empty((n, engram.ROW_WORDS), np.int32)
    quarter = engram.HEAD_DIM // 4
    out[:, :quarter] = (
        np.ascontiguousarray(raw.reshape(n, 4, quarter).transpose(0, 2, 1))
        .view(np.int32)
        .reshape(n, quarter)
    )
    out[:, quarter:] = np.ascontiguousarray(scales).view(np.int32).reshape(n, -1)
    return out


def gather_rows(
    hashed: np.ndarray,
    tables: engram.HashTables,
    shard: int,
    raw: Sequence[np.ndarray],
    scales: Sequence[np.ndarray],
    ranks: int = 8,
) -> np.ndarray:
    """``[2, W, cols, 66]`` int32: the packed table rows of this rank's
    columns (shard ``shard``) for every window row (padding rows zero);
    ``raw[layer]`` FP8 bytes ``[rows, 256]`` and ``scales[layer]`` E8M0
    ``[rows, 8]`` of the shard (the stock host shard), row 0 = the shard's
    first table row."""
    cols = engram.COLUMNS // ranks
    w = hashed.shape[0]
    out = np.zeros((engram.LAYERS, w, cols, engram.ROW_WORDS), np.int32)
    live = hashed[:, 0, 0] >= 0
    for layer in range(engram.LAYERS):
        start = tables.shard_start(layer, shard, cols)
        flat = (hashed[live, layer, shard * cols : (shard + 1) * cols] - start).reshape(
            -1
        )
        words = _words(np.asarray(raw[layer])[flat], np.asarray(scales[layer])[flat])
        out[layer, live] = words.reshape(-1, cols, engram.ROW_WORDS)
    return out


def exchange_rows(
    hashed: np.ndarray,
    tables: engram.HashTables,
    shard: int,
    raw: Sequence[np.ndarray],
    scales: Sequence[np.ndarray],
    ranks: int,
    tile: int,
    natural: bool = False,
    pool: concurrent.futures.Executor | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """:func:`gather_rows` written straight into :func:`pack_rows`' layout
    ``[2, ranks, tiles * cols * tile, 128]`` int32, by bulk operations (one
    gather per layer, one transposed copy). ``natural``: the rows tight
    (66 words, the FP8 words in the stock byte order) and flattened into
    ``[2, lines, 128]``, for :func:`kernels.prefill_engram.repack_words` on
    the device (half the upload, no host byte transpose). ``pool``: the two
    layers in parallel. ``out`` (``natural`` only): a zero ``natural_shape``
    array to write into instead of new ones (every word of its rows is
    written; the tail past them is never touched, so it stays zero)."""
    cols = engram.COLUMNS // ranks
    w = hashed.shape[0]
    stripe = w // ranks
    tiles = stripe // tile
    width = engram.ROW_WORDS if natural else engram.LANES
    shape = (engram.LAYERS, ranks, tiles, cols, tile, width)
    padded = None
    if out is not None:
        if not natural or out.shape != natural_shape(w, ranks) or out.dtype != np.int32:
            raise ValueError(f"out must be the natural {natural_shape(w, ranks)} int32")
        padded = out
        words_per_layer = int(np.prod(shape[1:]))
        out = padded.reshape(engram.LAYERS, -1)[:, :words_per_layer].reshape(shape)
    else:
        out = np.zeros(shape, np.int32)
    pad = hashed[:, 0, 0] < 0
    quarter = engram.HEAD_DIM // 4

    def layer_rows(layer):
        start = tables.shard_start(layer, shard, cols)
        local = hashed[:, layer, shard * cols : (shard + 1) * cols] - start
        local[pad] = 0
        flat = local.reshape(-1)
        if natural:
            words = np.empty((flat.size, engram.ROW_WORDS), np.int32)
            words[:, :quarter] = np.asarray(raw[layer])[flat].view(np.int32)
            words[:, quarter:] = np.asarray(scales[layer])[flat].view(np.int32)
        else:
            words = _words(
                np.asarray(raw[layer])[flat], np.asarray(scales[layer])[flat]
            )
        words = words.reshape(w, cols, engram.ROW_WORDS)
        words[pad] = 0
        view = words.reshape(ranks, tiles, tile, cols, engram.ROW_WORDS)
        out[layer, ..., : engram.ROW_WORDS] = view.transpose(0, 1, 3, 2, 4)

    if pool is None:
        for layer in range(engram.LAYERS):
            layer_rows(layer)
    else:
        list(pool.map(layer_rows, range(engram.LAYERS)))
    if not natural:
        return out.reshape(engram.LAYERS, ranks, tiles * cols * tile, width)
    if padded is not None:
        return padded
    # Tight words flattened into whole 128-lane rows: a 66-wide minor
    # dimension would be relaid out on the host for the device's tiling.
    flat = out.reshape(engram.LAYERS, -1)
    lines = -(-flat.shape[1] // engram.LANES)
    padded = np.zeros((engram.LAYERS, lines * engram.LANES), np.int32)
    padded[:, : flat.shape[1]] = flat
    return padded.reshape(engram.LAYERS, lines, engram.LANES)


def natural_shape(window: int, ranks: int) -> tuple[int, int, int]:
    """The shape of a ``window``-row window's :func:`exchange_rows` with
    ``natural=True``: ``[layers, lines, 128]``."""
    words = window * (engram.COLUMNS // ranks) * engram.ROW_WORDS
    return (engram.LAYERS, -(-words // engram.LANES), engram.LANES)


def pack_rows(rows: np.ndarray, ranks: int, tile: int) -> np.ndarray:
    """``rows`` [2, W, cols, 66] -> ``[2, ranks, (W / ranks / tile) * cols *
    tile, 128]`` int32: destination stripe ``d``, then row tile, column, row
    (the 66 words at lanes 0..65)."""
    layers, w, cols, words = rows.shape
    stripe = w // ranks
    tiles = stripe // tile
    out = np.zeros((layers, ranks, tiles, cols, tile, engram.LANES), np.int32)
    view = rows.reshape(layers, ranks, tiles, tile, cols, words)
    out[..., :words] = view.transpose(0, 1, 2, 4, 3, 5)
    return out.reshape(layers, ranks, tiles * cols * tile, engram.LANES)
