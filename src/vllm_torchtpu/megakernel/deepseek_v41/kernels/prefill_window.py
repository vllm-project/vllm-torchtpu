# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill window's geometry and per-piece descriptor layout, shared by
the window plan (``prefill_plan``) and the kernels that read the descriptor."""

from __future__ import annotations

SLOTS = 16  # sequences per window
RING_ROWS = 8  # compressor ring records per request
SWA_PAGE = 64  # tokens of one SWA page
SWA_COLUMNS = 3  # SWA pages 127 consecutive positions can span
BLOCK_TOKENS = 256  # tokens of one compressed-group block
DRAFT_LAYERS = 3

# Rows of the per-piece descriptor ``[len(FIELDS), SLOTS]`` int32; an empty
# slot has LENGTH 0 and every other field 0.
FIELDS = (
    "offset",  # first window row (a multiple of 16)
    "length",  # rows
    "start",  # position of the first row
    "prompt_len",  # the request's prompt tokens (CED's prompt length)
    "num_tokens",  # known tokens N: the prompt side ends at N - 2
    "window_start",  # encoder SWA clip: the replay start, 0 without a hit
    "replay_end",  # rows [window_start, replay_end) write no record or key
    "decoder_start",  # decoder SWA clip: max(0, prompt_len - 128, window_start)
    "decoder_offset",  # first row of the piece's decoder rows in the decoder block
    "decoder_length",  # decoder rows (0: none)
    "decoder_first",  # position of the first decoder row
    "draft_first",  # first position whose DSpark draft context is written
    "swa_first",  # first position whose encoder-layer SWA row is committed
    "decoder_swa_first",  # first position whose decoder-layer SWA row is committed
    "ring_first",  # first position whose compressor ring row is committed
    "final",  # 1: the piece ends at N - 2 (the decode program computes N - 1)
    "ring_base",  # ring record of p % 8 == 0 in the bound pool (0: not bound)
    # Per ratio r (2: sources L2/8/14, 1: L20) the window's records and
    # index-key pages (``P = 256 / r`` ids a page):
    "lo2",  # first record id the window emits: first_emitting // r
    "hi2",  # end of the emitted ids: end // r
    "shift2",  # window slot of id i is i - shift: start // r - offset / r
    "pg2",  # first pool page the window rewrites: lo // P (ceil without ids)
    "pn2",  # window key pages: ceil(hi / P) - pg (0 without ids)
    "pb2",  # first window key page of the piece (pages of earlier slots)
    "lo1",
    "hi1",
    "shift1",
    "pg1",
    "pn1",
    "pb1",
)
FIELD = {name: i for i, name in enumerate(FIELDS)}


def key_pages(window_size: int) -> int:
    """Window index-key pages per source (``win_key[s]``, static): each
    piece adds at most two partial pages to the window's ``W / 256``."""
    return window_size // BLOCK_TOKENS + 2 * SLOTS
