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
"""Hy4-Flash DFly's token memory searched on the SparseCores.

The token memory (`models/hy_v4_flash/dfly_memory.py`) keeps each request's
tokens by position in a row of `history` and proposes, at each request's
anchor (the position of its newest token), the continuation of the most
recent earlier occurrence of the longest suffix of `min_n` to `max_n`
tokens ending there. On the TensorCore that search compares every position
of every row of the batch, up to the model's longest context, whatever the
requests' lengths: work for the drafter's program to wait on.

Here each vector subcore takes whole requests (row `r` goes to worker
`r % workers`) and scans only its request's positions before the anchor, in
chunks copied from HBM: for a vector of `lanes` candidate ends `e`, `max_n`
indexed loads from the chunk compare positions `e - k` with the suffix's
`k`-th last token, and a running maximum keeps `match * 2**shift + e` (the
longest match, then the latest end). Its continuation's tokens come from one
more copy. With a `tail` of tokens after the anchor (a drafter's drafts),
the suffix is that of the anchor's text continued by each query's first
`tail_len` of them: the memory's continuation of the drafts from there, for
several splice points in one call. The call holds no TensorCore work. In
xprof traces on a v6e, XLA runs it while the TensorCore computes the
drafter's forward
(`--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true`), and
the route that reads its result comes after.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper

# Positions a worker copies and scans at a time.
CHUNK = 2048
# The history's lane tile: copies of a row start at multiples of it, so the
# kernel reads `history` in the layout the TensorCore keeps it in. With a
# flat view, xprof traces on a v6e showed XLA copy the whole history before
# each call.
_TILE = 128


def _kernel(
    meta_hbm,  # [R * M] int32: each query's row, anchor, tail length, tail
    history_hbm,  # [S, L] int32
    out_hbm,  # [R * width] int32: tokens, then (match, valid)
    meta_v,  # [M], M a multiple of lanes
    chunk_v,  # [_TILE + CHUNK]: `_TILE` positions before the chunk, then it
    window_v,  # [W]: `_TILE` tiles holding a suffix or a continuation
    out_v,  # [width]
    *,
    rows: int,
    row_len: int,
    min_n: int,
    max_n: int,
    length: int,
    lanes: int,
    workers: int,
    num_cores: int,
    shift: int,
    tail: int,
):
    tokens_width = out_v.shape[0] - lanes
    last = window_v.shape[0] - 1
    wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
    lane = lax.iota(jnp.int32, lanes)

    def scalar(ref, i):
        v = ref[pl.ds(pl.multiple_of(i - (i & (lanes - 1)), lanes), lanes)]
        return jnp.sum(jnp.where(lane == (i & (lanes - 1)), v, 0))

    def load_window(slot, start):
        """Copies the tiles of row `slot` around position `start` (any in the
        row) to `window_v`; returns where `start` lands in it."""
        aligned = jnp.clip(
            start - (start & (_TILE - 1)), 0, row_len - window_v.shape[0]
        )
        aligned = pl.multiple_of(aligned, _TILE)
        pltpu.sync_copy(
            history_hbm.at[slot, pl.ds(aligned, window_v.shape[0])], window_v
        )
        return start - aligned

    @pl.loop(0, (rows - wid + workers - 1) // workers)
    def _(it):
        r = wid + it * workers
        meta_w = meta_v.shape[0]
        at = pl.multiple_of(r * meta_w, lanes)
        pltpu.sync_copy(meta_hbm.at[pl.ds(at, meta_w)], meta_v)
        slot, anchor = scalar(meta_v, 0), scalar(meta_v, 1)
        used = scalar(meta_v, 2) if tail else 0
        # The suffix ending at the anchor and then the first `used` tokens
        # of the tail after it, its k-th last token in `suffix[k]` (-2,
        # matching nothing, before the row's start).
        off = load_window(slot, anchor - (max_n - 1))
        suffix = []
        for k in range(max_n):
            at = jnp.clip(off + max_n - 1 - (k - used), 0, last)
            token = plsc.load_gather(window_v, [jnp.broadcast_to(at, (lanes,))])
            token = jnp.where(anchor - (k - used) >= 0, token, -2)
            if k < tail:
                drafted = scalar(meta_v, 3 + jnp.maximum(used - 1 - k, 0))
                token = jnp.where(k < used, drafted, token)
            suffix.append(token)

        def scan_chunk(c, best):
            c0 = c * CHUNK

            # A tile before the chunk (none before the row), then the
            # chunk: `chunk_v[_TILE + i]` is position `c0 + i`.
            @pl.when(c0 > 0)
            def _():
                pltpu.sync_copy(
                    history_hbm.at[
                        slot, pl.ds(pl.multiple_of(c0 - _TILE, _TILE), _TILE + CHUNK)
                    ],
                    chunk_v,
                )

            @pl.when(c0 == 0)
            def _():
                for j in range(_TILE // lanes):
                    chunk_v[pl.ds(j * lanes, lanes)] = jnp.full((lanes,), -1, jnp.int32)
                pltpu.sync_copy(
                    history_hbm.at[slot, pl.ds(0, CHUNK)],
                    chunk_v.at[pl.ds(_TILE, CHUNK)],
                )

            def scan(v, best):
                e = c0 + v * lanes + lane
                run = e < anchor
                score = jnp.zeros((lanes,), jnp.int32)
                for k in range(max_n):
                    h = plsc.load_gather(chunk_v, [_TILE + v * lanes + lane - k])
                    run = run & (h == suffix[k])
                    score = score + run.astype(jnp.int32)
                key = jnp.where(score >= min_n, (score << shift) + e, -1)
                return jnp.maximum(best, key)

            used = jnp.minimum(anchor - c0, CHUNK)
            return lax.fori_loop(0, (used + lanes - 1) // lanes, scan, best)

        chunks = (anchor + CHUNK - 1) // CHUNK
        best = lax.fori_loop(0, chunks, scan_chunk, jnp.full((lanes,), -1, jnp.int32))
        best = jnp.max(best)
        match = jnp.where(best >= 0, best >> shift, 0)
        end = jnp.where(best >= 0, best & ((1 << shift) - 1), 0)
        valid = jnp.where(match > 0, jnp.minimum(anchor - end, length), 0)
        off = load_window(slot, end + 1)
        for j in range(tokens_width // lanes):
            out_v[pl.ds(j * lanes, lanes)] = plsc.load_gather(
                window_v, [jnp.minimum(off + j * lanes + lane, last)]
            )
        out_v[pl.ds(tokens_width, lanes)] = jnp.where(
            lane == 0, match, jnp.where(lane == 1, valid, 0)
        )
        width = out_v.shape[0]
        pltpu.sync_copy(
            out_v, out_hbm.at[pl.ds(pl.multiple_of(r * width, lanes), width)]
        )


def token_memory_lookup(
    history: jax.Array,
    slots: jax.Array,
    anchors: jax.Array,
    *,
    min_n: int,
    max_n: int,
    length: int,
    sc_info,
    tail: jax.Array | None = None,
    tail_len: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`(tokens [R, length], match [R], valid [R])`, as
    `dfly_memory.lookup` finds them, for the `[R]` rows `slots` of `history`
    (`[S, L]` int32, `L` a multiple of `CHUNK`) at `anchors`; with `tail`
    (`[R, T]` int32), for the suffix that the anchor's text continued by the
    first `tail_len` (`[R]`, default T) tokens of the tail ends."""
    lanes = sc_info.num_lanes
    num_slots, row_len = history.shape
    rows = slots.shape[0]
    num_tail = 0 if tail is None else tail.shape[1]
    if row_len % CHUNK or _TILE % lanes or max_n > lanes or num_tail >= max_n:
        raise ValueError(
            f"token_memory_lookup: rows of {row_len} (a multiple of {CHUNK}), "
            f"suffixes up to {lanes} tokens, not {max_n}, and tails shorter "
            f"than them, not {num_tail}"
        )
    tokens_width = -(-length // lanes) * lanes
    width = tokens_width + lanes
    window = -(-(_TILE + max(max_n, tokens_width)) // _TILE) * _TILE
    shift = max(row_len - 1, 1).bit_length()
    # Each query's ints: its row, its anchor, then its tail's length and
    # tokens.
    meta_w = -(-(2 + num_tail + (num_tail > 0)) // lanes) * lanes
    starts = jnp.arange(rows, dtype=jnp.int32) * meta_w
    meta = jnp.zeros((rows * meta_w,), jnp.int32)
    meta = meta.at[starts].set(slots.astype(jnp.int32))
    meta = meta.at[starts + 1].set(jnp.clip(anchors.astype(jnp.int32), 0, row_len - 1))
    if tail is not None and num_tail:
        if tail_len is None:
            tail_len = jnp.full((rows,), num_tail, jnp.int32)
        meta = meta.at[starts + 2].set(
            jnp.clip(tail_len.astype(jnp.int32), 0, num_tail)
        )
        at = starts[:, None] + 3 + jnp.arange(num_tail, dtype=jnp.int32)
        meta = meta.at[at.reshape(-1)].set(tail.astype(jnp.int32).reshape(-1))
    out = core_map_helper.kernel(
        functools.partial(
            _kernel,
            rows=rows,
            row_len=row_len,
            min_n=min_n,
            max_n=max_n,
            length=length,
            lanes=lanes,
            workers=sc_info.num_cores * sc_info.num_subcores,
            num_cores=sc_info.num_cores,
            shift=shift,
            tail=num_tail,
        ),
        out_type=jax.ShapeDtypeStruct((rows * width,), jnp.int32),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=sc_info.num_cores,
        ),
        scratch_types=[
            pltpu.VMEM((meta_w,), jnp.int32),
            pltpu.VMEM((_TILE + CHUNK,), jnp.int32),
            pltpu.VMEM((window,), jnp.int32),
            pltpu.VMEM((width,), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="hy4_flash_token_memory_sc",
    )(
        pltpu.with_memory_space_constraint(meta, pltpu.HBM),
        pltpu.with_memory_space_constraint(history, pltpu.HBM),
    )
    out = out.reshape(rows, width)
    return out[:, :length], out[:, tokens_width], out[:, tokens_width + 1]
