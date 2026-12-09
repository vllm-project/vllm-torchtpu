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
"""Pallas pack and unpack of KV staging rows (`offload/raiden_staging`).

The same bytes as `make_pack_fn` / `make_unpack_fn` for a layout whose every
page has `WordRows`. Per pair, each page moves between its KV array and a
VMEM buffer as one DMA in its native layout; viewed as `[rows, 128]` uint32
that buffer is its span of the staging row, so the row is assembled in (or
split from) a VMEM row buffer with whole-vreg loads and stores, and moves to
(from) its staging row as one DMA. Pairs are double-buffered, and the bucket
padding (`pad_pairs` repeats pair 0) is skipped.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_DEPTH = 2
_LANES = 128  # raiden_staging.STAGING_LANES, checked in `_plan`
_WORD_ROW_BYTES = 4 * _LANES


@dataclass(frozen=True)
class _Page:
    shape: tuple[int, ...]  # the page: `(split, *array.shape[1:])`
    dtype: jnp.dtype
    rows: int  # word rows
    row0: int  # first word row in the staging row

    @property
    def split(self) -> int:
        return self.shape[0]


@dataclass(frozen=True)
class _Plan:
    pages: tuple[_Page, ...]
    row_shape: tuple[int, int]  # the staging row, int8 `(row_bytes // 128, 128)`
    pad_row0: int  # the zero tile padding: word rows [pad_row0, row_words)

    @property
    def row_words(self) -> int:
        return self.row_shape[0] // 4

    @property
    def vmem_bytes(self) -> int:
        page_bytes = sum(p.rows for p in self.pages) * _WORD_ROW_BYTES
        return _DEPTH * (page_bytes + self.row_shape[0] * self.row_shape[1])


def supports(layout) -> bool:
    """Whether the kernels can move this `StagingLayout`'s rows: every page
    has `WordRows` that tile densely in VMEM, and the double-buffered pages
    and row fit in half the core's VMEM (the rest is the compiler's).
    Evaluated on the TPU host: `get_tpu_info()` initializes the runtime."""
    if any(wr is None or not _dense(wr.words_shape[-2]) for wr in layout.word_rows):
        return False
    return _plan(layout).vmem_bytes <= pltpu.get_tpu_info().vmem_capacity_bytes // 2


def _dense(word_rows: int) -> bool:
    """Whether a page's second-minor word dim tiles without padding, so its
    VMEM buffer viewed as `[rows, 128]` uint32 is its word rows."""
    return word_rows in (1, 2, 4) or word_rows % 8 == 0


@functools.cache
def _plan(layout) -> _Plan:
    assert all(wr is not None for wr in layout.word_rows), layout
    assert layout.staging_shape[-1] == _LANES, layout.staging_shape
    pages = []
    for geom, wr, off in zip(layout.pools, layout.word_rows, layout.offsets):
        assert off % _WORD_ROW_BYTES == 0, off
        pages.append(
            _Page(
                wr.page_shape,
                jnp.dtype(geom.dtype),
                wr.num_rows,
                off // _WORD_ROW_BYTES,
            )
        )
    return _Plan(
        pages=tuple(pages),
        row_shape=layout.staging_shape[1:],
        pad_row0=layout.payload_bytes // _WORD_ROW_BYTES,
    )


def _num_pairs(ids_ref):
    """Pairs before the padding: pads repeat pair 0, and `ids` (the side
    each pair writes) are otherwise distinct."""
    size = ids_ref.shape[0]

    def body(i, n):
        return jnp.where((n == size) & (ids_ref[i] == ids_ref[0]), i, n)

    return jax.lax.fori_loop(1, size, body, jnp.int32(size))


def _pipeline(n, start_in, wait_in, wait_out, move, start_out):
    """For pairs `0..n-1`: in-copies one pair ahead, out-copies drained
    `_DEPTH` pairs behind, `move(slot)` between them."""

    @pl.when(n > 0)
    def _():
        start_in(0, 0)

    def body(i, carry):
        slot = i % _DEPTH

        @pl.when(i + 1 < n)
        def _():
            start_in(i + 1, (i + 1) % _DEPTH)

        wait_in(i, slot)

        @pl.when(i >= _DEPTH)
        def _():
            wait_out(i - _DEPTH, slot)

        move(slot)
        start_out(i, slot)
        return carry

    jax.lax.fori_loop(0, n, body, 0)
    for back in range(_DEPTH, 0, -1):
        _drain(n - back, wait_out)


def _drain(i, wait_out):
    @pl.when(i >= 0)
    def _():
        wait_out(i, i % _DEPTH)


def _start(copies) -> None:
    for c in copies:
        c.start()


def _wait(copies) -> None:
    for c in copies:
        c.wait()


def _page_copies(plan, arrays, bufs, block, slot, sem, to_vmem):
    """One pair's page DMAs between the arrays (HBM) and their buffers."""
    out = []
    for page, array, buf in zip(plan.pages, arrays, bufs):
        hbm = array.at[pl.ds(block * page.split, page.split)]
        src, dst = (hbm, buf.at[slot]) if to_vmem else (buf.at[slot], hbm)
        out.append(pltpu.make_async_copy(src, dst, sem.at[slot]))
    return out


def _spans(plan, bufs, row_buf, slot):
    """Per page: its buffer and its span of the row buffer, as word rows."""
    row_words = row_buf.at[slot].bitcast(jnp.uint32)
    for page, buf in zip(plan.pages, bufs):
        words = buf.at[slot].bitcast(jnp.uint32).reshape(page.rows, _LANES)
        yield words, row_words.at[pl.ds(page.row0, page.rows)]


def _pack_kernel(blocks_ref, rows_ref, *refs, plan: _Plan):
    num = len(plan.pages)
    arrays = refs[:num]
    staging = refs[num + 1]  # aliased to refs[num]
    bufs = refs[num + 2 : 2 * num + 2]
    row_buf, in_sem, out_sem = refs[2 * num + 2 :]
    pad = plan.row_words - plan.pad_row0

    def out_copy(i, slot):
        return pltpu.make_async_copy(
            row_buf.at[slot], staging.at[rows_ref[i]], out_sem.at[slot]
        )

    def move(slot):
        for words, span in _spans(plan, bufs, row_buf, slot):
            span[...] = words[...]
        if pad:
            row_words = row_buf.at[slot].bitcast(jnp.uint32)
            row_words[pl.ds(plan.pad_row0, pad)] = jnp.zeros((pad, _LANES), jnp.uint32)

    def in_copies(i, slot):
        return _page_copies(plan, arrays, bufs, blocks_ref[i], slot, in_sem, True)

    _pipeline(
        _num_pairs(rows_ref),
        start_in=lambda i, s: _start(in_copies(i, s)),
        wait_in=lambda i, s: _wait(in_copies(i, s)),
        wait_out=lambda i, s: out_copy(i, s).wait(),
        move=move,
        start_out=lambda i, s: out_copy(i, s).start(),
    )


def _unpack_kernel(rows_ref, blocks_ref, staging, *refs, plan: _Plan):
    num = len(plan.pages)
    arrays = refs[num : 2 * num]  # aliased to refs[:num]
    bufs = refs[2 * num : 3 * num]
    row_buf, in_sem, out_sem = refs[3 * num :]

    def in_copy(i, slot):
        return pltpu.make_async_copy(
            staging.at[rows_ref[i]], row_buf.at[slot], in_sem.at[slot]
        )

    def move(slot):
        for words, span in _spans(plan, bufs, row_buf, slot):
            words[...] = span[...]

    def out_copies(i, slot):
        return _page_copies(plan, arrays, bufs, blocks_ref[i], slot, out_sem, False)

    _pipeline(
        _num_pairs(blocks_ref),
        start_in=lambda i, s: in_copy(i, s).start(),
        wait_in=lambda i, s: in_copy(i, s).wait(),
        wait_out=lambda i, s: _wait(out_copies(i, s)),
        move=move,
        start_out=lambda i, s: _start(out_copies(i, s)),
    )


def _scratch(plan: _Plan) -> list:
    return [
        *(pltpu.VMEM((_DEPTH, *p.shape), p.dtype) for p in plan.pages),
        pltpu.VMEM((_DEPTH, *plan.row_shape), jnp.int8),
        pltpu.SemaphoreType.DMA((_DEPTH,)),
        pltpu.SemaphoreType.DMA((_DEPTH,)),
    ]


def _compiler_params(plan: _Plan):
    return pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=plan.vmem_bytes + (8 << 20),
    )


def pack(staging, pools, blocks, rows, *, layout, interpret=False):
    """`make_pack_fn(layout)(staging, pools, blocks, rows)`, in place, for a
    layout the caller checked with `supports`."""
    plan = _plan(layout)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        functools.partial(_pack_kernel, plan=plan),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[any_spec] * (len(pools) + 1),
            out_specs=any_spec,
            scratch_shapes=_scratch(plan),
        ),
        out_shape=jax.ShapeDtypeStruct(staging.shape, staging.dtype),
        input_output_aliases={2 + len(pools): 0},
        compiler_params=_compiler_params(plan),
        interpret=interpret,
        name="raiden_staging_pack",
    )(blocks, rows, *pools, staging)


def unpack(pools, staging, rows, blocks, *, layout, interpret=False):
    """`make_unpack_fn(layout)(pools, staging, rows, blocks)`, in place, for
    a layout the caller checked with `supports`."""
    plan = _plan(layout)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        functools.partial(_unpack_kernel, plan=plan),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[any_spec] * (len(pools) + 1),
            out_specs=[any_spec] * len(pools),
            scratch_shapes=_scratch(plan),
        ),
        out_shape=[jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools],
        input_output_aliases={3 + i: i for i in range(len(pools))},
        compiler_params=_compiler_params(plan),
        interpret=interpret,
        name="raiden_staging_unpack",
    )(rows, blocks, staging, *pools)
