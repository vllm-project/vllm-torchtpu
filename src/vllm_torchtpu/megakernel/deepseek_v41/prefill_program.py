# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill program's host side: a step's prompt rows to window runs.

:class:`PrefillProgram` takes the prompt side of a step (the runner's
:class:`~vllm_torchtpu.megakernel.program.RequestInput` rows the split step
leaves to it, ``prefill_plan.prompt_chunks``), plans its windows
(``prefill_plan.step_windows``) and runs each window's ops in order: the
encoder, the decoder when a piece ends its prompt there, then the commit into
vLLM's pool, so a later window of the same request reads what the earlier one
wrote. :func:`window_tables` builds one window's tables from the requests and
the bound caches (``decoder.BoundCaches``): token ids and positions, RoPE rows,
the descriptor and pool tables, the decoder rows' hand-off and the commit's
write tables.

The ops of a ``(window, decoder)`` size come from ``ops_for`` (built once per
size and cached); the Engram rows of a window from ``engram_rows`` (the
rank's host table shard). Both are injected so the call path runs on the CPU
with stand-ins.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as plan
from vllm_torchtpu.megakernel.deepseek_v41 import step_bindings
from vllm_torchtpu.megakernel.program import RequestInput

DRAFT_LAYERS = 3


class WindowOps(Protocol):
    """The ops of one window size (``prefill_stack.PrefillOps``)."""

    def encoder(self, weights, tables, pool) -> dict: ...

    def decoder(self, enc, weights, tables, pool) -> dict: ...

    def commit(self, tables, pools, enc, dec=None) -> Sequence[Any]: ...


@dataclasses.dataclass(frozen=True)
class Binding:
    """Where the window's caches live in vLLM's pool (from
    ``decoder.BoundCaches``): each target layer's SWA ``(group, stride,
    offset)``, the draft layers' the same, the compressed caches' group and
    table width, the rings' group, and the pool's ring base of a block."""

    swa: tuple[plan.SwaLayer, ...]
    draft: tuple[plan.SwaLayer, ...]
    record_group: int
    ring_group: int
    record_columns: int
    ring_base: Callable[[int], int]

    @classmethod
    def of(cls, bound: Any) -> Binding:
        """From ``decoder.BoundCaches``."""

        def layer(geometry, group):
            stride, offset = step_bindings.swa_units(geometry)
            return plan.SwaLayer(group, stride, offset)

        return cls(
            swa=tuple(layer(g, k) for g, k in zip(bound.swa, bound.swa_group)),
            draft=tuple(
                layer(g, k) for g, k in zip(bound.draft_swa, bound.draft_group)
            ),
            record_group=bound.record_group,
            ring_group=bound.ring_group,
            record_columns=bound.record_columns,
            ring_base=bound.pool.ring_base,
        )


def rope_rows(table: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """``[rows, 64]`` FP32 ``[cos | sin]`` rows of ``positions`` (padding
    rows, position -1, read position 0)."""
    return np.asarray(table[np.maximum(positions, 0)], np.float32)


def ends_on(window: plan.Window, ranks: int, decoder: bool = False) -> np.ndarray:
    """``[ranks, SLOTS]`` int32: 1 where the piece's last (decoder) row is on
    the rank's stripe."""
    out = np.zeros((ranks, plan.SLOTS), np.int32)
    if decoder:
        rows = window.decoder_size // ranks
        ends = [
            (doff + p.decoder_length - 1) if p.decoder_length else -1
            for p, doff in zip(window.pieces, window.decoder_offsets)
        ]
    else:
        rows = window.size // ranks
        ends = [off + p.length - 1 for p, off in zip(window.pieces, window.offsets)]
    for k, end in enumerate(ends):
        if end >= 0:
            out[end // rows, k] = 1
    return out


def handoff_tables(window: plan.Window, ranks: int) -> tuple[np.ndarray, np.ndarray]:
    """Decoder rows from the window stripes to the decoder stripes: ``send``
    [ranks (source), ranks (destination), D] the source's local window row of
    each destination row (-1: none), ``source`` [ranks, D] the source rank of
    each decoder-stripe row (-1: padding)."""
    s_rows, d_rows = window.size // ranks, window.decoder_size // ranks
    send = np.full((ranks, ranks, d_rows), -1, np.int32)
    source = np.full((ranks, d_rows), -1, np.int32)
    for b, w in enumerate(window.decoder_rows()):
        if w >= 0:
            dst, j = divmod(b, d_rows)
            src, local = divmod(int(w), s_rows)
            send[src, dst, j] = local
            source[dst, j] = src
    return send, source


def window_tables(
    window: plan.Window,
    requests: Sequence[RequestInput],
    binding: Binding,
    *,
    ranks: int,
    rope_swa: np.ndarray,
    rope_compressed: np.ndarray,
) -> dict[str, np.ndarray]:
    """One window's host tables (whole-mesh arrays; per-rank tables stacked
    on a leading rank axis): ``ids``, ``keep``, ``valid`` (the live rows'
    spans, ``Window.spans``; ``dec_valid`` the decoder block's), the attention
    plan's ``meta`` / ``tiles`` (``prefill_swa.plan``), the RoPE rows of
    both kinds at each row's position and the compressed kind's at its
    ratio-2 group start (``rope_comp2``: a record's RoPE position), ``desc``,
    ``blocks`` / ``blocks2d``, ``shift2`` / ``shift1``, ``row_slots``,
    ``ends``, the commit's ``swa_write`` / ``draft_write`` and the pool
    tables' ``swa_read``; with decoder rows also ``send`` /
    ``source``, ``dec_slots`` / ``dec_slots_all`` / ``dec_positions``,
    ``dec_rope`` (every rank's copy) / ``dec_rope_own`` (placed by rank: each
    rank's decoder stripe), ``ctx_rope``, ``draft_first`` and ``dec_valid``."""
    size, rows = window.size, window.size // ranks
    positions = window.positions()
    live = positions >= 0
    ids = np.full(size, -1, np.int32)
    for piece, offset in zip(window.pieces, window.offsets):
        tokens = requests[piece.request].token_ids
        ids[offset : offset + piece.length] = tokens[piece.start : piece.end]
    tables = [tuple(r.block_tables) for r in requests]
    bound = plan.pool_tables(
        window,
        tables,
        binding.swa,
        binding.draft,
        record_group=binding.record_group,
        ring_group=binding.ring_group,
        block_columns=binding.record_columns,
        ring_base=binding.ring_base,
    )
    desc = window.descriptor(ring_base=bound["ring_base"][: len(window.pieces)])
    blocks = bound["blocks"].astype(np.int32)
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_swa

    pieces = [
        prefill_swa.Piece(offset, piece.length, piece.start, piece.replay_start)
        for piece, offset in zip(window.pieces, window.offsets)
    ]
    plans = [prefill_swa.plan(pieces, r, rows) for r in range(ranks)]
    out = {
        "ids": ids,
        "keep": live.astype(np.int32),
        "meta": np.stack([p[0] for p in plans]),
        "tiles": np.stack([p[1] for p in plans]),
        "valid": window.spans(),
        "rope_swa": rope_rows(rope_swa, positions),
        "rope_comp": rope_rows(rope_compressed, positions),
        "rope_comp2": rope_rows(rope_compressed, positions // 2 * 2),
        "desc": desc.reshape(-1),
        "blocks": blocks.reshape(-1),
        "blocks2d": blocks,
        "shift2": desc[plan.FIELD["shift2"]],
        "shift1": desc[plan.FIELD["shift1"]],
        "row_slots": window.row_slots().reshape(ranks, rows),
        "ends": ends_on(window, ranks),
        "swa_read": bound["swa_read"].astype(np.int32),
        "swa_write": bound["swa_write"].reshape(-1).astype(np.int32),
        # Without draft layers the commit still takes one layer's table.
        "draft_write": bound.get(
            "draft_write", np.zeros((1, plan.SLOTS, plan.SWA_COLUMNS), np.int32)
        )
        .reshape(-1)
        .astype(np.int32),
    }
    if window.decoder_size:
        big, d = window.decoder_size, window.decoder_size // ranks
        send, source = handoff_tables(window, ranks)
        dec_positions = window.decoder_positions()
        from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
            prefill_core,
        )

        # Each piece's decoder window clipped at its decoder clip: rows of it
        # before the piece (an earlier chunk's) come from the pool; slots are
        # the window's (the page tables, the commit's blocks).
        dec_pieces = [
            prefill_swa.Piece(
                doff, p.decoder_length, p.decoder_first, p.decoder_start, slot=slot
            )
            for slot, (p, doff) in enumerate(zip(window.pieces, window.decoder_offsets))
            if p.decoder_length
        ]
        # The stock prefill's 64-head decoder call.
        bq = prefill_core.stock_bq(window.size)
        dec_meta, dec_tiles, _ = prefill_swa.plan(dec_pieces, 0, big, bq)
        out.update(
            dec_meta=dec_meta,
            dec_tiles=dec_tiles,
            send=send,
            source=source,
            dec_slots=window.decoder_slots().reshape(ranks, d),
            dec_slots_all=window.decoder_slots(),
            dec_positions=dec_positions,
            dec_rope=rope_rows(rope_compressed, dec_positions),
            dec_rope_own=rope_rows(rope_compressed, dec_positions),
            ctx_rope=rope_rows(rope_swa, dec_positions),
            draft_first=desc[plan.FIELD["draft_first"]],
            dec_valid=window.spans(decoder=True),
            dec_ends=ends_on(window, ranks, decoder=True),
        )
    return out


@dataclasses.dataclass
class WindowRun:
    """What one window's run returned (kept for checks and timing)."""

    window: plan.Window
    encoder: dict
    decoder: dict | None


class PrefillProgram:
    """The prompt side of the program: plans each step's windows and runs
    them over the bound pool.

    ``ops_for(window_size, decoder_size)`` -> the :class:`WindowOps` of that
    size; ``place(tables)`` -> the tables as the ops take them (device
    arrays); ``engram_rows(window, requests)`` -> the window's Engram send
    rows (this rank's host table shard through the exchange layout), or a
    future of them, resolved after the window's tables are built;
    ``pools`` the commit's pool banks (replaced by each commit's output)."""

    def __init__(
        self,
        *,
        binding: Binding,
        ranks: int,
        rope_swa: np.ndarray,
        rope_compressed: np.ndarray,
        ops_for: Callable[[int, int], WindowOps],
        place: Callable[[dict], Mapping[str, Any]],
        engram_rows: Callable[[plan.Window, Sequence[RequestInput]], Any],
        windows: Sequence[int] = plan.WINDOWS,
        decoder_buckets: Sequence[int] = plan.DECODER_BUCKETS,
    ):
        self.binding, self.ranks = binding, ranks
        self.rope_swa, self.rope_compressed = rope_swa, rope_compressed
        self.ops_for, self.place, self.engram_rows = ops_for, place, engram_rows
        self.windows = tuple(windows)
        self.decoder_buckets = tuple(decoder_buckets)

    def plan(self, requests: Sequence[RequestInput]) -> list[plan.Window]:
        chunks = plan.prompt_chunks(requests)
        return plan.step_windows(
            chunks, self.windows, decoder_buckets=self.decoder_buckets
        )

    def run(
        self,
        requests: Sequence[RequestInput],
        weights: Mapping[str, Any],
        pool: Mapping[str, Any],
        pools: list[Any],
    ) -> tuple[list[Any], list[WindowRun]]:
        """Every window of the step in order -> (the pools after the last
        commit, the runs). ``pool`` the phases' read views of the pool,
        ``pools`` the commit's banks."""
        runs = []
        for window in self.plan(requests):
            ops = self.ops_for(window.size, window.decoder_size)
            # The Engram rows first: ``engram_rows`` may return a future (its
            # host gather and upload then run beside the tables).
            engram = self.engram_rows(window, requests)
            host = window_tables(
                window,
                requests,
                self.binding,
                ranks=self.ranks,
                rope_swa=self.rope_swa,
                rope_compressed=self.rope_compressed,
            )
            host["engram_send"] = (
                engram.result()
                if isinstance(engram, concurrent.futures.Future)
                else engram
            )
            tables = self.place(host)
            enc = ops.encoder(weights, tables, pool)
            dec = (
                ops.decoder(enc, weights, tables, pool) if window.decoder_size else None
            )
            pools = list(ops.commit(tables, pools, enc, dec))
            runs.append(WindowRun(window, enc, dec))
        return pools, runs


__all__ = [
    "Binding",
    "PrefillProgram",
    "WindowOps",
    "WindowRun",
    "ends_on",
    "handoff_tables",
    "rope_rows",
    "window_tables",
]
