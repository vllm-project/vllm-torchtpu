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
"""q38 W0 (runner/w0_step.py): Pallas kernels on the KV pool for the shadow
steps (gate 3) and the write read-back (gate 4).

Every kernel reads the pool through an int32 word view of its plain ref and
never through an XLA-level f8 conversion (on the device an f8 -> u8 bitcast
reads 0xFF as 0x7F; a Pallas DMA through a ref view keeps every byte). The
view of an f8e4m3fn [pages, 512, 1, 4, 256] pool is int32 [pages, 512, 256]:
byte ``s`` of word ``[r, l]`` is element ``[r, 0, s, l]``, one 1 KiB token row
a word row.

A span is ``span_rows`` consecutive word rows of one page: ``(page, row)``
with ``page < 0`` for an unused entry, which every kernel skips. A write set
is a list of spans of one length (the GDN pages of layers 1-47 at m 1 are
whole pages, row 0); ``W0WriteSet`` in runner/w0_check.py builds them.

- ``gather_spans``: the spans copied into a buffer [N, span_rows, W] (the
  save before a shadow step's program);
- ``swap_spans``: pool spans and buffer rows exchanged (after the program:
  its bytes into the buffer, the saved bytes back into the pool);
- ``copy_spans``: one span's words copied over another's (the stale-page
  plant, between two spans of the saved write set);
- ``compare_spans``: per span and region (static row ranges), the pool's
  words against the buffer's read as f32: max |a - b|, max |b|, and the count
  of unequal words; a NaN or inf in either side counts as unequal and makes
  the difference inf;
- ``compare_rows``: per span and row, over the row's first words as bf16
  halves (the compressed keys, the raw ring keys) or exactly (the ring
  tags): the sum of squared differences, the sum of the buffer's squares,
  the unequal halves (words) and the non-finite halves;
- ``compare_planes``: per span and byte plane (byte ``s`` of every word, a
  paired QSA KV row's K and V of one layer each: ``[K_a, V_a, K_b, V_b]``),
  the pool's bytes against the buffer's read as e4m3fn codes: the largest
  distance in code steps, the unequal bytes, the NaN bytes and the bytes
  exactly one code apart;
- ``checksum_spans``: per span two wrapping int32 sums, plain and weighted
  by ``2 * index + 1`` (page 0 and untouched pages before and after a step,
  and written spans against the program's digest).

The ``*_local`` functions run on one member (inside ``shard_map`` on the
device, or on CPU with ``interpret=True``); ``words`` is the int32 view or,
with ``f8_pool=True``, the f8 pool itself, viewed inside the kernel.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

PAGE_ROWS = 512
LANES = 256
# Stats row of compare_spans: lanes 4 * region + (0 max diff, 1 max ref,
# 2 unequal words).
STAT_LANES = 128
STATS_PER_REGION = 4
_I32 = jnp.int32
_F32 = jnp.float32


def _words_view(pool_ref):
    """The f8 pool's HBM ref as int32 [pages, PAGE_ROWS, LANES]."""
    return pool_ref.bitcast(_I32).reshape(pool_ref.shape[0], PAGE_ROWS, LANES)


def _view(ref, f8_pool: bool):
    return _words_view(ref) if f8_pool else ref


def _pad8(n: int) -> int:
    return -(-n // 8) * 8


def _any():
    return pl.BlockSpec(memory_space=pl.ANY)


def _smem():
    return pl.BlockSpec(memory_space=pltpu.SMEM)


def _vmem():
    return pl.BlockSpec(memory_space=pltpu.VMEM)


# Gather -----------------------------------------------------------------------


def _gather_kernel(
    pages_ref, rows_ref, pool_ref, buf_in, buf_ref, sem, *, n, span_rows, f8_pool
):
    del buf_in  # aliased to buf_ref
    words = _view(pool_ref, f8_pool)

    def body(i, carry):
        page = pages_ref[i]

        @pl.when(page >= 0)
        def _():
            cp = pltpu.make_async_copy(
                words.at[page, pl.ds(rows_ref[i], span_rows)], buf_ref.at[i], sem
            )
            cp.start()
            cp.wait()

        return carry

    lax.fori_loop(0, n, body, 0)


def gather_spans_local(
    words, buf, pages, rows, *, span_rows: int, f8_pool=False, interpret=False
):
    """``buf[i] = words[pages[i], rows[i]:rows[i] + span_rows]`` for every
    used entry; unused entries keep ``buf``'s rows. ``buf`` is aliased to the
    output."""
    n = int(pages.shape[0])
    kernel = functools.partial(
        _gather_kernel, n=n, span_rows=span_rows, f8_pool=f8_pool
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(buf.shape, buf.dtype),
        in_specs=[_smem(), _smem(), _any(), _any()],
        out_specs=_any(),
        scratch_shapes=[pltpu.SemaphoreType.DMA(())],
        input_output_aliases={3: 0},
        interpret=interpret,
        name="q38_w0_gather_spans",
    )(pages, rows, words, buf)


# Swap -------------------------------------------------------------------------


def _swap_kernel(
    pages_ref,
    rows_ref,
    pool_in,
    buf_in,
    pool_ref,
    buf_ref,
    a,
    b,
    sem,
    *,
    n,
    span_rows,
    f8_pool,
):
    del pool_in, buf_in  # aliased to pool_ref, buf_ref
    words = _view(pool_ref, f8_pool)

    def body(i, carry):
        page = pages_ref[i]

        @pl.when(page >= 0)
        def _():
            span = words.at[page, pl.ds(rows_ref[i], span_rows)]
            for src, dst in (
                (span, a),
                (buf_ref.at[i], b),
                (a, buf_ref.at[i]),
                (b, span),
            ):
                cp = pltpu.make_async_copy(src, dst, sem)
                cp.start()
                cp.wait()

        return carry

    lax.fori_loop(0, n, body, 0)


def swap_spans_local(
    words, buf, pages, rows, *, span_rows: int, f8_pool=False, interpret=False
):
    """Exchanges every used span of ``words`` with ``buf[i]``; returns
    ``(words, buf)``, both aliased to their inputs."""
    n = int(pages.shape[0])
    width = int(buf.shape[-1])
    kernel = functools.partial(_swap_kernel, n=n, span_rows=span_rows, f8_pool=f8_pool)
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct(words.shape, words.dtype),
            jax.ShapeDtypeStruct(buf.shape, buf.dtype),
        ),
        in_specs=[_smem(), _smem(), _any(), _any()],
        out_specs=(_any(), _any()),
        scratch_shapes=[
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.SemaphoreType.DMA(()),
        ],
        input_output_aliases={2: 0, 3: 1},
        interpret=interpret,
        name="q38_w0_swap_spans",
    )(pages, rows, words, buf)


# Copy -------------------------------------------------------------------------


def _copy_kernel(src_ref, dst_ref, pool_in, pool_ref, a, sem, *, n, span_rows, f8_pool):
    del pool_in  # aliased to pool_ref
    words = _view(pool_ref, f8_pool)

    def body(i, carry):
        @pl.when((src_ref[i] >= 0) & (dst_ref[i] >= 0))
        def _():
            for s, d in (
                (words.at[src_ref[i], pl.ds(0, span_rows)], a),
                (a, words.at[dst_ref[i], pl.ds(0, span_rows)]),
            ):
                cp = pltpu.make_async_copy(s, d, sem)
                cp.start()
                cp.wait()

        return carry

    lax.fori_loop(0, n, body, 0)


def copy_spans_local(
    words,
    src,
    dst,
    *,
    span_rows: int,
    width: int = LANES,
    f8_pool=False,
    interpret=False,
):
    """``words[dst[i], :span_rows] = words[src[i], :span_rows]`` for every
    entry with both ids used (the shadow steps' stale-page plant, inside the
    write set); ``words`` is aliased to the output."""
    n = int(src.shape[0])
    kernel = functools.partial(_copy_kernel, n=n, span_rows=span_rows, f8_pool=f8_pool)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(words.shape, words.dtype),
        in_specs=[_smem(), _smem(), _any()],
        out_specs=_any(),
        scratch_shapes=[
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.SemaphoreType.DMA(()),
        ],
        input_output_aliases={2: 0},
        interpret=interpret,
        name="q38_w0_copy_spans",
    )(src, dst, words)


# Compare ----------------------------------------------------------------------


def _region_stats(aw, bw, keep):
    """(max |a - b|, max |b|, unequal words) of two int32 tiles read as f32,
    over the words where ``keep`` holds (a row mask, so a region's bounds
    need no tile alignment)."""
    a = lax.bitcast_convert_type(aw, _F32)
    b = lax.bitcast_convert_type(bw, _F32)
    bad = jnp.logical_not(jnp.isfinite(a) & jnp.isfinite(b))
    diff = jnp.where(keep, jnp.where(bad, jnp.inf, jnp.abs(a - b)), 0.0)
    ref = jnp.where(keep, jnp.where(jnp.isfinite(b), jnp.abs(b), jnp.inf), 0.0)
    neq = jnp.sum(jnp.where(keep & (aw != bw), 1.0, 0.0))
    return jnp.max(diff), jnp.max(ref), neq


def _compare_kernel(
    pages_ref,
    rows_ref,
    pool_ref,
    buf_ref,
    out_ref,
    a,
    b,
    sem,
    *,
    n,
    span_rows,
    regions,
    f8_pool,
):
    words = _view(pool_ref, f8_pool)
    lane = lax.broadcasted_iota(_I32, (1, STAT_LANES), 1)
    out_ref[...] = jnp.zeros(out_ref.shape, _F32)

    def body(i, carry):
        page = pages_ref[i]

        @pl.when(page >= 0)
        def _():
            for src, dst in (
                (words.at[page, pl.ds(rows_ref[i], span_rows)], a),
                (buf_ref.at[i], b),
            ):
                cp = pltpu.make_async_copy(src, dst, sem)
                cp.start()
                cp.wait()
            row = jnp.zeros((1, STAT_LANES), _F32)
            aw, bw = a[...], b[...]
            at = lax.broadcasted_iota(_I32, aw.shape, 0)
            for r, (lo, hi) in enumerate(regions):
                stats = _region_stats(aw, bw, (at >= lo) & (at < hi))
                for k, v in enumerate(stats):
                    row = jnp.where(lane == STATS_PER_REGION * r + k, v, row)
            out_ref[pl.ds(i, 1), :] = row

        return carry

    lax.fori_loop(0, n, body, 0)


def compare_spans_local(
    words,
    buf,
    pages,
    rows,
    *,
    span_rows: int,
    regions: tuple[tuple[int, int], ...],
    f8_pool=False,
    interpret=False,
):
    """Per used span ``i`` and region ``r`` (rows ``[lo, hi)`` of the span),
    lanes ``4r .. 4r + 2`` of ``out[i]``: max |pool - buf| and max |buf| over
    the region read as f32, and the count of unequal words. Unused entries
    are rows of zeros. Returns f32 [pad8(N), 128]."""
    n = int(pages.shape[0])
    width = int(buf.shape[-1])
    if STATS_PER_REGION * len(regions) > STAT_LANES:
        raise ValueError(f"{len(regions)} regions do not fit a stats row")
    for lo, hi in regions:
        if not 0 <= lo < hi <= span_rows:
            raise ValueError(f"region [{lo}, {hi}) outside a {span_rows}-row span")
    kernel = functools.partial(
        _compare_kernel,
        n=n,
        span_rows=span_rows,
        regions=tuple(regions),
        f8_pool=f8_pool,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((_pad8(n), STAT_LANES), _F32),
        in_specs=[_smem(), _smem(), _any(), _any()],
        out_specs=_vmem(),
        scratch_shapes=[
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=interpret,
        name="q38_w0_compare_spans",
    )(pages, rows, words, buf)


# Rows -------------------------------------------------------------------------

# Stats of compare_rows: lanes ROW_STATS * r + (0 sum of squared differences,
# 1 sum of the buffer's squares, 2 unequal halves or words, 3 non-finite
# halves) for span row r.
ROW_STATS = 4


def _halves(w):
    """The two bf16 halves of int32 words as f32 (each half the high half of
    an f32 word)."""
    mask = jnp.int32(-65536)
    lo = lax.bitcast_convert_type(lax.shift_left(w, jnp.int32(16)) & mask, _F32)
    hi = lax.bitcast_convert_type(w & mask, _F32)
    return lo, hi


def _row_stats(aw, bw, kind: str, words: int):
    """(sum (a - b)^2, sum b^2, unequal, non-finite) of one row's first
    ``words`` words of two int32 rows [1, W]."""
    keep = lax.broadcasted_iota(_I32, aw.shape, 1) < words
    if kind == "int":
        neq = jnp.sum(jnp.where(keep & (aw != bw), 1.0, 0.0))
        return jnp.float32(0.0), jnp.float32(0.0), neq, jnp.float32(0.0)
    d2 = r2 = neq = bad = jnp.float32(0.0)
    for a, b, shift in zip(_halves(aw), _halves(bw), (16, 0)):
        fin = jnp.isfinite(a) & jnp.isfinite(b)
        diff = jnp.where(keep & fin, a - b, 0.0)
        ref = jnp.where(keep & fin, b, 0.0)
        d2 = d2 + jnp.sum(diff * diff)
        r2 = r2 + jnp.sum(ref * ref)
        ha = lax.shift_left(aw, jnp.int32(shift)) & jnp.int32(-65536)
        hb = lax.shift_left(bw, jnp.int32(shift)) & jnp.int32(-65536)
        neq = neq + jnp.sum(jnp.where(keep & (ha != hb), 1.0, 0.0))
        bad = bad + jnp.sum(jnp.where(keep & jnp.logical_not(fin), 1.0, 0.0))
    return d2, r2, neq, bad


def _rows_kernel(
    pages_ref,
    rows_ref,
    pool_ref,
    buf_ref,
    out_ref,
    a,
    b,
    sem,
    *,
    n,
    span_rows,
    row_spec,
    f8_pool,
):
    words = _view(pool_ref, f8_pool)
    lane = lax.broadcasted_iota(_I32, (1, STAT_LANES), 1)
    out_ref[...] = jnp.zeros(out_ref.shape, _F32)

    def body(i, carry):
        page = pages_ref[i]

        @pl.when(page >= 0)
        def _():
            for src, dst in (
                (words.at[page, pl.ds(rows_ref[i], span_rows)], a),
                (buf_ref.at[i], b),
            ):
                cp = pltpu.make_async_copy(src, dst, sem)
                cp.start()
                cp.wait()
            row = jnp.zeros((1, STAT_LANES), _F32)
            for r, (kind, width) in enumerate(row_spec):
                stats = _row_stats(a[pl.ds(r, 1), :], b[pl.ds(r, 1), :], kind, width)
                for k, v in enumerate(stats):
                    row = jnp.where(lane == ROW_STATS * r + k, v, row)
            out_ref[pl.ds(i, 1), :] = row

        return carry

    lax.fori_loop(0, n, body, 0)


def compare_rows_local(
    words,
    buf,
    pages,
    rows,
    *,
    span_rows: int,
    row_spec: tuple[tuple[str, int], ...],
    f8_pool=False,
    interpret=False,
):
    """Per used span ``i`` and row ``r`` (``row_spec[r]`` = (kind, words):
    "bf16" the row's first ``words`` words as two bf16 halves each, "int"
    exactly), lanes ``4r .. 4r + 3`` of ``out[i]``: the sum of squared
    differences pool - buf, the sum of buf's squares (finite elements on both
    sides), the unequal halves (words for "int") and the non-finite halves.
    Unused entries are rows of zeros. Returns f32 [pad8(N), 128]."""
    n = int(pages.shape[0])
    width = int(buf.shape[-1])
    if len(row_spec) != span_rows or ROW_STATS * span_rows > STAT_LANES:
        raise ValueError(f"row spec {row_spec} for {span_rows}-row spans")
    if any(k not in ("bf16", "int") or not 0 < w <= width for k, w in row_spec):
        raise ValueError(f"row spec {row_spec} for {width}-word rows")
    kernel = functools.partial(
        _rows_kernel,
        n=n,
        span_rows=span_rows,
        row_spec=tuple((str(k), int(w)) for k, w in row_spec),
        f8_pool=f8_pool,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((_pad8(n), STAT_LANES), _F32),
        in_specs=[_smem(), _smem(), _any(), _any()],
        out_specs=_vmem(),
        scratch_shapes=[
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=interpret,
        name="q38_w0_compare_rows",
    )(pages, rows, words, buf)


def row_stats_np(a_words: np.ndarray, b_words: np.ndarray, kind: str, words: int):
    """Host reference of one row's ``compare_rows`` stats."""
    a = np.asarray(a_words, np.int32)[:words]
    b = np.asarray(b_words, np.int32)[:words]
    if kind == "int":
        return 0.0, 0.0, int((a != b).sum()), 0
    d2 = r2 = 0.0
    neq = bad = 0
    for shift in (16, 0):
        ha = (a.astype(np.int64) << shift) & 0xFFFF0000
        hb = (b.astype(np.int64) << shift) & 0xFFFF0000
        fa = ha.astype(np.uint32).view(np.float32).astype(np.float64)
        fb = hb.astype(np.uint32).view(np.float32).astype(np.float64)
        fin = np.isfinite(fa) & np.isfinite(fb)
        d2 += float(((fa - fb)[fin] ** 2).sum())
        r2 += float((fb[fin] ** 2).sum())
        neq += int((ha != hb).sum())
        bad += int((~fin).sum())
    return d2, r2, neq, bad


# Byte planes ------------------------------------------------------------------

# Code steps reported for a NaN byte (e4m3fn S.1111.111) on either side.
NAN_STEPS = 1024


def _plane_stats(aw, bw, plane: int, keep):
    """(largest code-step distance, unequal bytes, NaN bytes, bytes one code
    apart) of byte plane ``plane`` of two int32 tiles over the words where
    ``keep`` holds; e4m3fn codes of one sign are ordered by their low seven
    bits, codes of opposite signs are their two distances from zero apart."""
    a = lax.shift_right_logical(aw, jnp.int32(8 * plane)) & 0xFF
    b = lax.shift_right_logical(bw, jnp.int32(8 * plane)) & 0xFF
    ma, mb = a & 0x7F, b & 0x7F
    nan = (ma == 0x7F) | (mb == 0x7F)
    steps = jnp.where((a & 0x80) == (b & 0x80), jnp.abs(ma - mb), ma + mb)
    steps = jnp.where(nan, NAN_STEPS, steps)
    big = jnp.max(jnp.where(keep, steps, 0)).astype(_F32)
    neq = jnp.sum(jnp.where(keep & (a != b), 1.0, 0.0))
    nans = jnp.sum(jnp.where(keep & nan, 1.0, 0.0))
    one = jnp.sum(jnp.where(keep & (steps == 1), 1.0, 0.0))
    return big, neq, nans, one


def _planes_kernel(
    pages_ref,
    rows_ref,
    pool_ref,
    buf_ref,
    out_ref,
    a,
    b,
    sem,
    *,
    n,
    span_rows,
    planes,
    f8_pool,
):
    words = _view(pool_ref, f8_pool)
    lane = lax.broadcasted_iota(_I32, (1, STAT_LANES), 1)
    out_ref[...] = jnp.zeros(out_ref.shape, _F32)

    def body(i, carry):
        page = pages_ref[i]

        @pl.when(page >= 0)
        def _():
            for src, dst in (
                (words.at[page, pl.ds(rows_ref[i], span_rows)], a),
                (buf_ref.at[i], b),
            ):
                cp = pltpu.make_async_copy(src, dst, sem)
                cp.start()
                cp.wait()
            row = jnp.zeros((1, STAT_LANES), _F32)
            aw, bw = a[...], b[...]
            keep = jnp.ones(aw.shape, jnp.bool_)
            for k, plane in enumerate(planes):
                for j, v in enumerate(_plane_stats(aw, bw, plane, keep)):
                    row = jnp.where(lane == STATS_PER_REGION * k + j, v, row)
            out_ref[pl.ds(i, 1), :] = row

        return carry

    lax.fori_loop(0, n, body, 0)


def compare_planes_local(
    words,
    buf,
    pages,
    rows,
    *,
    span_rows: int,
    planes: tuple[int, ...],
    f8_pool=False,
    interpret=False,
):
    """Per used span ``i`` and listed byte plane ``k`` (``planes[k]`` in
    0..3), lanes ``4k .. 4k + 3`` of ``out[i]``: the largest e4m3fn
    code-step distance between the pool's and the buffer's bytes, the
    unequal bytes, the NaN bytes, the bytes exactly one code apart. Unused
    entries are rows of zeros. Returns f32 [pad8(N), 128]."""
    n = int(pages.shape[0])
    width = int(buf.shape[-1])
    if STATS_PER_REGION * len(planes) > STAT_LANES or any(
        not 0 <= p < 4 for p in planes
    ):
        raise ValueError(f"byte planes {planes}")
    kernel = functools.partial(
        _planes_kernel,
        n=n,
        span_rows=span_rows,
        planes=tuple(planes),
        f8_pool=f8_pool,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((_pad8(n), STAT_LANES), _F32),
        in_specs=[_smem(), _smem(), _any(), _any()],
        out_specs=_vmem(),
        scratch_shapes=[
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=interpret,
        name="q38_w0_compare_planes",
    )(pages, rows, words, buf)


# Checksums --------------------------------------------------------------------


def _checksum_kernel(
    pages_ref, rows_ref, pool_ref, out_ref, a, sem, *, n, span_rows, f8_pool
):
    words = _view(pool_ref, f8_pool)
    width = a.shape[1]
    lane = lax.broadcasted_iota(_I32, (1, STAT_LANES), 1)
    weight = (
        lax.broadcasted_iota(_I32, (span_rows, width), 0) * width
        + lax.broadcasted_iota(_I32, (span_rows, width), 1)
    ) * 2 + 1
    out_ref[...] = jnp.zeros(out_ref.shape, _I32)

    def body(i, carry):
        page = pages_ref[i]

        @pl.when(page >= 0)
        def _():
            cp = pltpu.make_async_copy(
                words.at[page, pl.ds(rows_ref[i], span_rows)], a, sem
            )
            cp.start()
            cp.wait()
            w = a[...]
            plain = jnp.sum(w)
            weighted = jnp.sum(w * weight)
            row = jnp.where(lane == 0, plain, jnp.where(lane == 1, weighted, 0))
            out_ref[pl.ds(i, 1), :] = row.astype(_I32)

        return carry

    lax.fori_loop(0, n, body, 0)


def checksum_spans_local(
    words,
    pages,
    rows,
    *,
    span_rows: int,
    width: int = LANES,
    f8_pool=False,
    interpret=False,
):
    """Per used span, lanes 0 and 1 of ``out[i]``: the wrapping int32 sum of
    its words and of ``word * (2 * index + 1)``, ``index = row * width +
    lane`` inside the span. Returns int32 [pad8(N), 128]."""
    n = int(pages.shape[0])
    kernel = functools.partial(
        _checksum_kernel, n=n, span_rows=span_rows, f8_pool=f8_pool
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((_pad8(n), STAT_LANES), _I32),
        in_specs=[_smem(), _smem(), _any()],
        out_specs=_vmem(),
        scratch_shapes=[
            pltpu.VMEM((span_rows, width), _I32),
            pltpu.SemaphoreType.DMA(()),
        ],
        interpret=interpret,
        name="q38_w0_checksum_spans",
    )(pages, rows, words)


# Host references ----------------------------------------------------------------


def checksum_np(words: np.ndarray) -> tuple[int, int]:
    """Host reference of one span's two checksums."""
    w = words.astype(np.int64).reshape(-1)
    weight = np.arange(w.size, dtype=np.int64) * 2 + 1
    return _wrap32(int(w.sum())), _wrap32(int((w * weight % 2**32).sum()))


def _wrap32(x: int) -> int:
    return ((x + 2**31) % 2**32) - 2**31


def region_stats_np(
    a_words: np.ndarray, b_words: np.ndarray
) -> tuple[float, float, int]:
    """Host reference of one region's compare stats."""
    a = a_words.astype(np.int32).view(np.float32)
    b = b_words.astype(np.int32).view(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        bad = ~(np.isfinite(a) & np.isfinite(b))
        diff = np.where(bad, np.inf, np.abs(a.astype(np.float64) - b)).astype(
            np.float32
        )
        ref = np.where(np.isfinite(b), np.abs(b), np.inf)
    return float(diff.max()), float(ref.max()), int((a_words != b_words).sum())


def plane_stats_np(
    a_words: np.ndarray, b_words: np.ndarray, plane: int
) -> tuple[int, int, int, int]:
    """Host reference of one byte plane's compare stats."""
    a = (a_words.astype(np.int64) >> (8 * plane)) & 0xFF
    b = (b_words.astype(np.int64) >> (8 * plane)) & 0xFF
    ma, mb = a & 0x7F, b & 0x7F
    nan = (ma == 0x7F) | (mb == 0x7F)
    steps = np.where((a & 0x80) == (b & 0x80), np.abs(ma - mb), ma + mb)
    steps = np.where(nan, NAN_STEPS, steps)
    return (
        int(steps.max()),
        int((a != b).sum()),
        int(nan.sum()),
        int((steps == 1).sum()),
    )


# Over the EP mesh -------------------------------------------------------------------


def sharded(local_fn, mesh, axis: str, n_in: int, n_out: int, **static):
    """``local_fn`` on every member of ``mesh``, every operand and output
    sharded on dim 0 (each member reads and writes its own), as a function of
    ``n_in`` annotated arrays (``typed``)."""
    from jax.sharding import PartitionSpec

    spec = PartitionSpec(axis)
    body = functools.partial(local_fn, **static)
    outs = spec if n_out == 1 else (spec,) * n_out

    def fn(*args):
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec,) * n_in, out_specs=outs, check_vma=False
        )(*args)

    return typed(getattr(local_fn, "__name__", "w0_pool_op"), fn, n_in, n_out)


def typed(name: str, fn, n_in: int, n_out: int):
    """``fn`` behind ``n_in`` positional parameters annotated ``jax.Array``,
    returning one array or a tuple of ``n_out``: torch_tpu's ``jax_op``
    builds the op's schema from the function's annotations and refuses
    ``*args``."""
    params = [f"x{i}" for i in range(n_in)]
    ret = "jax.Array" if n_out == 1 else f"tuple[{', '.join(['jax.Array'] * n_out)}]"
    src = (
        f"def {name}({', '.join(p + ': jax.Array' for p in params)}) -> {ret}:\n"
        f"    return _fn({', '.join(params)})\n"
    )
    ns = {"jax": jax, "_fn": fn}
    # dont_inherit: this module's postponed annotations would make them strings.
    exec(compile(src, f"<{name}>", "exec", dont_inherit=True), ns)  # noqa: S102
    return ns[name]
