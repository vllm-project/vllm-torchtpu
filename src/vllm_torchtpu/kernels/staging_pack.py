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
"""Pallas pack of KV pages into block-major staging rows.

Computes exactly `staging.at[rows].set(<row-major bytes of every page>)`
(`offload.raiden_staging.make_pack_fn`), one grid step per pair: the pages of
block `blocks[i]` are DMA'd into VMEM, laid into the row in VMEM and the row
is written to `staging[rows[i]]` (aliased in place). XLA's lowering of the
same program gathers every page, relayouts and concatenates them into an
`(n, row)` intermediate, retiles it and scatters it with a while loop.

In VMEM a staging row is viewed as int32 `(row_bytes // 512, 128)`: one word
holds 4 consecutive int8 rows at a lane (Mosaic `ref.bitcast`). Per pool:

- "copy": 8-bit pages `(..., 4, 128)`. The int32 view of the page is already
  the int32 view of its row-major bytes; copied word for word.
- "spread": 8-bit pages `(..., 4, 128 * J)`, `J % 4 == 0`. A page word holds
  the 4 sublane bytes `b` of one lane; the row-major bytes put lane groups
  `j` of one `b` side by side. The page is read as int32 `(L * J, 128)` with
  sublane-strided loads, 4 words at a time byte-transposed (SWAR).
- "lanes": 32-bit pages `(..., 8k, 128)`. Each word gathers its 4 bytes from 4
  page words of the same row (an in-vreg lane gather).
- "xla": anything else; XLA builds those pages' row bytes (the reference
  path) and the kernel copies them in. Consecutive such pools form one span.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
_WORD_BYTES = 4 * _LANES  # one int32 row of the staging view
# Two buffers of the pages and two of the row, plus headroom.
_VMEM_HEADROOM = 8 << 20
VMEM_LIMIT_BYTES = 56 << 20


@dataclass(frozen=True)
class _Pool:
    kind: str  # "copy" | "spread" | "lanes" | "xla"
    block_shape: tuple[int, ...]  # (split, *page dims)
    word_offset: int  # row offset in the int32 view
    words: int  # int32 rows of the page


@dataclass(frozen=True)
class _Span:
    pools: tuple[int, ...]  # consecutive "xla" pools
    word_offset: int
    words: int


@dataclass(frozen=True)
class PackPlan:
    pools: tuple[_Pool, ...]
    spans: tuple[_Span, ...]
    row_words: int
    payload_words: int


def _kind(page: tuple[int, ...], itemsize: int) -> str:
    if itemsize == 4 and len(page) >= 2 and page[-2] % 8 == 0 and page[-1] == _LANES:
        return "lanes"
    if itemsize != 1 or len(page) < 2 or page[-2] != 4 or page[-1] % _LANES:
        return "xla"
    j = page[-1] // _LANES
    if j == 1:
        return "copy"
    return "spread" if j % 4 == 0 else "xla"


def make_plan(layout) -> PackPlan | None:
    """The kernel's plan for a `StagingLayout`, None when it cannot run it."""
    if (
        layout.row_bytes % _WORD_BYTES
        or 4 * layout.row_bytes + _VMEM_HEADROOM > VMEM_LIMIT_BYTES
    ):
        return None
    pools, spans, run = [], [], []
    for idx, (geom, off, page) in enumerate(
        zip(layout.pools, layout.offsets, layout.page_bytes)
    ):
        if off % _WORD_BYTES or page % _WORD_BYTES:
            return None
        split = geom.split(layout.num_blocks)
        kind = _kind(tuple(geom.shape[1:]), geom.itemsize)
        pools.append(
            _Pool(
                kind,
                (split,) + tuple(geom.shape[1:]),
                off // _WORD_BYTES,
                page // _WORD_BYTES,
            )
        )
        if kind == "xla":
            run.append(idx)
        if run and (kind != "xla" or idx == len(layout.pools) - 1):
            first, last = pools[run[0]], pools[run[-1]]
            spans.append(
                _Span(
                    tuple(run),
                    first.word_offset,
                    last.word_offset + last.words - first.word_offset,
                )
            )
            run = []
    return PackPlan(
        tuple(pools),
        tuple(spans),
        layout.row_bytes // _WORD_BYTES,
        layout.payload_bytes // _WORD_BYTES,
    )


def _words(ref):
    """An 8-bit `(..., 4k, lanes)` VMEM ref as int32 `(rows, lanes)`."""
    ref = ref.bitcast(jnp.int32)
    return ref.reshape(-1, ref.shape[-1])


def _transpose_bytes(w):
    """4x4 byte transpose: word `b` of the result holds byte `b` of `w[t]`
    as its byte `t` (SWAR, two swap stages)."""
    srl, shl = jax.lax.shift_right_logical, jax.lax.shift_left
    lo8, hi8 = jnp.int32(0x00FF00FF), jnp.int32(-0x00FF0100)  # 0xFF00FF00
    lo16, hi16 = jnp.int32(0x0000FFFF), jnp.int32(-0x00010000)  # 0xFFFF0000
    even, odd = [], []
    for w0, w1 in ((w[0], w[1]), (w[2], w[3])):
        even.append((w0 & lo8) | shl(w1 & lo8, 8))
        odd.append((srl(w0, 8) & lo8) | (w1 & hi8))
    out = [None] * 4
    for b, x in ((0, even), (1, odd)):
        out[b] = (x[0] & lo16) | shl(x[1], 16)
        out[b + 2] = srl(x[0], 16) | (x[1] & hi16)
    return out


def _lanes(src):
    """`src` int32 `(R, 128)` words of a 32-bit page -> its staging words.

    Row-major byte `(r*128 + l)*4 + k` is staging row `4r + l // 32`, lane
    `(l % 32)*4 + k`, so word `(r, L)` takes byte `L % 4` of page word
    `(r, 32t + L // 4)` as its byte `t` (an in-vreg lane gather).
    """
    lane = jax.lax.broadcasted_iota(jnp.int32, src.shape, 1)
    shift = (lane % 4) * 8
    out = None
    for t in range(4):
        word = jnp.take_along_axis(
            src, 32 * t + lane // 4, axis=1, mode="promise_in_bounds"
        )
        byte = jax.lax.shift_right_logical(word, shift) & 0xFF
        byte = jax.lax.shift_left(byte, 8 * t) if t else byte
        out = byte if out is None else out | byte
    return out


def _spread(src, out, base: int, j: int):
    """`src` int32 `(L * j, 128)` page words, row `a*j + jj` holding the 4
    sublane bytes `b` of lane group `jj` -> `out` rows `base + ...`.

    Row-major byte `a*4C + b*C + c` (C = 128 j) is staging row
    `a*4j + b*j + c // 128`, so int32 row `a*j + b*(j//4) + k` takes byte `b`
    of page words `(a*j + 4k + t, lane)` as its byte `t`.
    """
    rows = src.shape[0] // j
    for k in range(j // 4):
        words = [src[pl.ds(4 * k + t, rows, stride=j), :] for t in range(4)]
        for b, val in enumerate(_transpose_bytes(words)):
            out[pl.ds(base + b * (j // 4) + k, rows, stride=j), :] = val


def _kernel(plan: PackPlan, blocks_ref, rows_ref, *refs):
    n_pools, n_spans = len(plan.pools), len(plan.spans)
    pool_refs = refs[1 : 1 + n_pools]
    span_refs = refs[1 + n_pools : 1 + n_pools + n_spans]
    out = _words(refs[1 + n_pools + n_spans].at[0])
    i = pl.program_id(0)
    prev = jnp.maximum(i - 1, 0)
    # A repeat of the previous pair keeps its row block (same output index).
    fresh = (i == 0) | (blocks_ref[i] != blocks_ref[prev])
    fresh |= rows_ref[i] != rows_ref[prev]
    pl.when(fresh)(functools.partial(_fill, plan, pool_refs, span_refs, out))


def _fill(plan: PackPlan, pool_refs, span_refs, out):
    for pool, ref in zip(plan.pools, pool_refs):
        if pool.kind == "copy":
            out[pl.ds(pool.word_offset, pool.words), :] = _words(ref)[...]
        elif pool.kind == "lanes":
            src = ref.bitcast(jnp.int32) if ref.dtype != jnp.int32 else ref
            src = src.reshape(-1, _LANES)[...]
            out[pl.ds(pool.word_offset, pool.words), :] = _lanes(src)
        elif pool.kind == "spread":
            j = pool.block_shape[-1] // _LANES
            _spread(_words(ref).reshape(-1, _LANES), out, pool.word_offset, j)
    for span, ref in zip(plan.spans, span_refs):
        out[pl.ds(span.word_offset, span.words), :] = _words(ref.at[0])[...]
    pad = plan.row_words - plan.payload_words
    if pad:
        out[pl.ds(plan.payload_words, pad), :] = jnp.zeros((pad, _LANES), jnp.int32)


def pack(plan: PackPlan, staging, pools, blocks, rows, span_bytes, interpret=False):
    """`staging` with row `rows[i]` <- every page of block `blocks[i]`.

    `span_bytes[s]`: `(n, words * 512 // 128, 128)` int8 row bytes of
    `plan.spans[s]`'s pools (XLA-built). `staging` is aliased to the output.
    Repeated consecutive pairs are fetched and written once.
    """
    n = blocks.shape[0]

    def pool_spec(pool: _Pool):
        if pool.kind == "xla":  # its bytes come in through `span_bytes`
            return pl.BlockSpec(memory_space=pl.ANY)
        zeros = (0,) * (len(pool.block_shape) - 1)
        return pl.BlockSpec(pool.block_shape, lambda i, b, r: (b[i],) + zeros)

    in_specs = [pl.BlockSpec(memory_space=pl.ANY)]
    in_specs += [pool_spec(p) for p in plan.pools]
    in_specs += [
        pl.BlockSpec((1,) + s.shape[1:], lambda i, b, r: (i, 0, 0)) for s in span_bytes
    ]
    row_shape = (1,) + staging.shape[1:]
    return pl.pallas_call(
        functools.partial(_kernel, plan),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n,),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(row_shape, lambda i, b, r: (r[i], 0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct(staging.shape, staging.dtype),
        input_output_aliases={2: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
        ),
        name="raiden_staging_pack_rows",
        interpret=interpret,
    )(blocks, rows, staging, *pools, *span_bytes)
