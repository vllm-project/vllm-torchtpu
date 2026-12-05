# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/prefill_commit.py``: the window commit on host arrays."""

from __future__ import annotations

import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_window as plan
from vllm_torchtpu.megakernel.deepseek_v41.kernels import stack
from vllm_torchtpu.megakernel.deepseek_v41.kernels.prefill_commit import (
    COLUMNS,
    INDEX_FIELDS,
    LANES,
    PAGE_TOKENS,
    PAIR_ROWS,
    RATIOS,
    RING_RECORD_ROWS,
    RING_ROWS,
    SLOTS,
    TAIL,
    UNIT_ROWS,
    CommitSpec,
    F,
)


def reference_commit(spec: CommitSpec, scalars: dict, words, scales, hand: dict):
    """The commit on host arrays (numpy), from the kernel's own operands:
    ``words`` int32 ``[rows, 128]`` and ``scales`` float32 ``[rows]`` (the
    pool's banks joined), ``hand`` the window scratch. Returns the written
    pool and ``(written, scale_written)``: a uint32 mask per word of the bits
    the commit writes (SWA writes half-words) and a bool mask per scale."""
    pool = spec.pool
    words = np.array(words, np.int32).view(np.uint32)
    scales = np.array(scales, np.float32)
    written = np.zeros(words.shape, np.uint32)
    scale_written = np.zeros(scales.shape, bool)
    desc = np.asarray(scalars["desc"]).reshape(len(plan.FIELDS), SLOTS)
    swa_write = np.asarray(scalars["swa_write"]).reshape(spec.layers, SLOTS, COLUMNS)
    draft_write = np.asarray(scalars["draft_write"]).reshape(-1, SLOTS, COLUMNS)
    blocks = np.asarray(scalars["blocks"]).reshape(SLOTS, spec.block_columns)

    def f(name, k):
        return int(desc[F[name], k])

    for k in range(SLOTS):
        n = f("length", k)
        if not n:
            continue
        end = f("start", k) + n
        page0 = f("swa_first", k) // PAGE_TOKENS
        for layer in range(spec.swa_layers):
            if layer < spec.encoder_layers:
                lo = f("swa_first", k)
            elif layer < spec.layers:
                lo = f("decoder_swa_first", k) if f("decoder_length", k) else end
            else:
                lo = f("draft_first", k)
            target = layer < spec.layers
            units = (
                swa_write[layer, k] if target else draft_write[layer - spec.layers, k]
            )
            tail = (
                hand["win_swa"][layer, k]
                if target
                else hand["draft_swa"][layer - spec.layers, k]
            )
            for p in range(lo, end):
                unit = int(units[p // PAGE_TOKENS - page0])
                if unit <= 0:
                    continue
                bits = np.asarray(tail[p % TAIL]).view(np.uint16).astype(np.uint32)
                row = unit * UNIT_ROWS + (p % PAGE_TOKENS) // 2 * PAIR_ROWS
                half = p % 2
                mask = np.uint32(0xFFFF) << np.uint32(16 * half)
                old = words[row : row + PAIR_ROWS].reshape(-1)
                new = (old & ~mask) | (bits << np.uint32(16 * half))
                words[row : row + PAIR_ROWS] = new.reshape(PAIR_ROWS, LANES)
                written[row : row + PAIR_ROWS] |= mask
        for source, ratio in enumerate(RATIOS):
            per = plan.BLOCK_TOKENS // ratio
            parts = per // LANES
            lo, hi = f(f"lo{ratio}", k), f(f"hi{ratio}", k)
            shift, pg, pb = (
                f(f"shift{ratio}", k),
                f(f"pg{ratio}", k),
                f(f"pb{ratio}", k),
            )
            rec = np.asarray(hand[f"win_rec{source}"]).view(np.uint32)
            keys = np.asarray(hand[f"win_key{source}"]).view(np.uint32)
            for i in range(lo, hi):
                block = int(blocks[k, min(i // per, spec.block_columns - 1)])
                if block <= 0:
                    continue
                row = block * pool.block_rows + pool.records[source] + i % per
                words[row] = rec[i - shift]
                written[row] = 0xFFFFFFFF
                page = keys[pb + i // per - pg]
                part, lane = (i % per) // LANES, i % LANES
                scales[row] = page[INDEX_FIELDS * parts + part, lane].view(np.float32)
                scale_written[row] = True
                key0 = block * pool.block_rows + pool.keys[source]
                for fld in range(INDEX_FIELDS):
                    r = key0 + fld * parts + part
                    words[r, lane] = page[fld * parts + part, lane]
                    written[r, lane] = 0xFFFFFFFF
        for source in range(len(stack.RATIO2_SOURCES)):
            ring = np.asarray(hand["win_ring"][source, k]).view(np.uint32)
            for p in range(f("ring_first", k), end):
                record = f("ring_base", k) + p % RING_ROWS
                row = pool.rings[source] + record * RING_RECORD_ROWS
                words[row : row + RING_RECORD_ROWS] = ring[p % RING_ROWS]
                written[row : row + RING_RECORD_ROWS] = 0xFFFFFFFF
    return words.view(np.int32), scales, (written, scale_written)
