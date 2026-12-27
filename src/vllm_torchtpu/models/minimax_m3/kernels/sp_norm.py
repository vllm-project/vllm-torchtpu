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
"""One pass over a sequence-parallel token shard: residual add, Gemma RMSNorm
and per-row e4m3 quantization of the normed rows for the next all-gather.

``shard [S, H]`` bf16 plus a bf16 update ``[S, H]`` (a reduce-scatter
output). Outputs the new residual (bf16), the normed rows as e4m3 and their
per-row scale ``amax / 448``. Rounding points follow model.py's unfused
chain: the residual sum rounds to bf16, the norm runs in f32 (the TPU
``rms_norm`` provider) and rounds to bf16 before the amax and quantization;
the quantization multiplies by the scale's reciprocal, so a rare element can
land one e4m3 step from the unfused ``x / scale``.
As XLA fusions the chain re-read the shard three times (add + stats, amax,
quantize: 31.8 us per 1024-row shard against ~12 us for one pass, tpu7x).
With ``ring`` (TPU_MINIMAX_M3_SP_NORM_RING), shards of 256+ rows stream
through a manual copy ring instead (`_pipelined`): the operands stay in HBM,
several copies per block are in flight, and the next blocks load while a
block computes.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem

FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0
BLOCK_ROWS = 128
# Rows of one e4m3 output tile: a block shorter than the shard keeps whole ones.
_ROW_TILE = 32
# `_pipelined`: rows per block at most, input buffers in the ring, and the
# row granule of a half block (one e4m3 tile of rows).
PIPELINE_ROWS = 256
PIPELINE_DEPTH = 3
COPY_ROWS = 32
VMEM_LIMIT = 48 << 20


def step_rows(rows: int, max_rows: int = BLOCK_ROWS) -> int | None:
    """Rows of one grid step over a ``rows``-row shard: all of them up to
    ``max_rows``, else the largest divisor of ``rows`` up to ``max_rows`` in
    whole e4m3 tiles (a 480-row SP piece: 96); None when none divides."""
    if rows <= max_rows:
        return rows
    for tm in range(max_rows - max_rows % _ROW_TILE, 0, -_ROW_TILE):
        if rows % tm == 0:
            return tm
    return None


def _kernel(
    eps, ep_rows, shard_ref, upd_ref, w_ref, res_ref, normed_ref, scale_ref, *extra
):
    r = shard_ref[...].astype(jnp.float32) + upd_ref[...].astype(jnp.float32)
    r = r.astype(jnp.bfloat16)
    res_ref[...] = r
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = (rf * jax.lax.rsqrt(var + eps) * w_ref[...]).astype(jnp.bfloat16)
    nf = normed.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(nf), axis=-1, keepdims=True), 1e-12) / FP8_MAX
    q = (nf * (1.0 / scale)).astype(FP8)
    normed_ref[...] = q
    scale_ref[...] = scale
    if ep_rows:
        (ep_ref,) = extra
        ep_ref[...] = q.reshape(ep_rows_shape(*q.shape))
    elif extra:
        (words_ref,) = extra
        words_ref[...] = pltpu.bitcast(q, jnp.int32)


def _sum_norm_quant(eps, shard, update, weight):
    """One row block's (residual, e4m3 rows, scales), as `_kernel` computes
    them. The residual is one bf16 add: the same bits as the f32 sum rounded
    to bf16 (f32 carries more than 2 x 8 + 2 significand bits). The bitcast
    round trip keeps that rounding in interpret mode, where XLA would fold
    the converts around the f32 add it computes a bf16 add in."""
    r = pltpu.bitcast(pltpu.bitcast(shard + update, jnp.uint16), jnp.bfloat16)
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = (rf * jax.lax.rsqrt(var + eps) * weight).astype(jnp.bfloat16)
    # The max of the bf16 rows: the same value as over their f32 copies.
    amax = jnp.max(jnp.abs(normed), axis=-1, keepdims=True).astype(jnp.float32)
    scale = jnp.maximum(amax, 1e-12) / FP8_MAX
    q = (normed.astype(jnp.float32) * (1.0 / scale)).astype(FP8)
    return r, q, scale


def _pipelined_kernel(eps, n, tm, extra, shard_hbm, upd_hbm, w_ref, *refs):
    """`_pipelined`'s body. ``extra``: None, "ep" or "words", the output
    beside the residual and the e4m3 rows (HBM); the scales go to a
    whole-shard VMEM output. Input blocks ride a ring of PIPELINE_DEPTH
    buffers, output blocks a double buffer. A block moves and computes as two
    halves: the first half computes while the second lands, and its outputs
    leave while the second computes."""
    outs = ("res", "rows") + ((extra,) if extra else ())
    refs = list(refs)
    out_hbm = {name: refs.pop(0) for name in outs}
    scale_ref = refs.pop(0)
    shard_buf, upd_buf = refs.pop(0), refs.pop(0)
    out_bufs = {name: refs.pop(0) for name in outs}
    in_sem, out_sem = refs
    nb, depth, half = n // tm, PIPELINE_DEPTH, tm // 2
    # Rows of one block-half in each output: a word row holds 4 e4m3 rows.
    out_half = {name: half // 4 if name == "words" else half for name in outs}

    def rows_of(b, h, size):
        return pl.ds(pl.multiple_of((2 * b + h) * size, size), size)

    def loads(b, slot, h):
        return [
            pltpu.make_async_copy(
                src.at[rows_of(b, h, half)],
                buf.at[slot, pl.ds(h * half, half)],
                in_sem.at[slot, h],
            )
            for src, buf in ((shard_hbm, shard_buf), (upd_hbm, upd_buf))
        ]

    def stores(b, slot, h):
        return [
            pltpu.make_async_copy(
                out_bufs[name].at[slot, pl.ds(h * out_half[name], out_half[name])],
                out_hbm[name].at[rows_of(b, h, out_half[name])],
                out_sem.at[slot],
            )
            for name in outs
        ]

    for b in range(min(depth - 1, nb)):
        for h in range(2):
            for c in loads(b, b, h):
                c.start()

    def body(b, carry):
        slot, ahead, oslot = b % depth, b + depth - 1, b % 2

        @pl.when(ahead < nb)
        def _():
            for h in range(2):
                for c in loads(ahead, ahead % depth, h):
                    c.start()

        @pl.when(b >= 2)
        def _():
            for h in range(2):
                for c in stores(b - 2, oslot, h):
                    c.wait()

        for h in range(2):
            for c in loads(b, slot, h):
                c.wait()
            rows = pl.ds(h * half, half)
            r, q, scale = _sum_norm_quant(
                eps, shard_buf[slot, rows], upd_buf[slot, rows], w_ref[...]
            )
            values = {"res": r, "rows": q}
            if extra == "ep":
                values["ep"] = q.reshape(ep_rows_shape(*q.shape))
            elif extra == "words":
                values["words"] = pltpu.bitcast(q, jnp.int32)
            for name in outs:
                size = out_half[name]
                out_bufs[name][oslot, pl.ds(h * size, size)] = values[name]
            scale_ref[rows_of(b, h, half), :] = scale
            for c in stores(b, oslot, h):
                c.start()
        return carry

    jax.lax.fori_loop(0, nb, body, 0)
    for b in range(max(nb - 2, 0), nb):
        for h in range(2):
            for c in stores(b, b % 2, h):
                c.wait()


def pipeline_rows(rows: int) -> int | None:
    """Rows per block of `_pipelined` for a ``rows``-row shard: a quarter of
    the shard, 128 to PIPELINE_ROWS rows, halves of COPY_ROWS multiples; None
    for a shard of fewer than two such blocks or one they do not tile (the
    grid call then runs)."""
    tm = min(PIPELINE_ROWS, max(rows // 4, 4 * COPY_ROWS))
    tm -= tm % (2 * COPY_ROWS)
    return tm if rows >= 2 * tm and rows % tm == 0 else None


def _pipelined(shard, update, weight, *, eps, tm, extra, interpret):
    n, hidden = shard.shape
    outs = ("res", "rows") + ((extra,) if extra else ())
    dtypes = {"res": jnp.bfloat16, "rows": FP8, "ep": FP8, "words": jnp.int32}
    # Each output's (rows, row shape) per `rows` shard rows.
    shapes = {
        "res": lambda rows: (rows, hidden),
        "rows": lambda rows: (rows, hidden),
        "ep": lambda rows: ep_rows_shape(rows, hidden),
        "words": lambda rows: (rows // 4, hidden),
    }
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shape = [pltpu.HBM(shapes[o](n), dtypes[o]) for o in outs]
    out_shape.append(jax.ShapeDtypeStruct((n, 1), jnp.float32))
    scratch = [pltpu.VMEM((PIPELINE_DEPTH, tm, hidden), jnp.bfloat16)] * 2
    scratch += [pltpu.VMEM((2, *shapes[o](tm)), dtypes[o]) for o in outs]
    scratch += [
        # One per half: a half's wait must count only its own copies' bytes.
        pltpu.SemaphoreType.DMA((PIPELINE_DEPTH, 2)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    res, q, *rest = tight_vmem.pallas_call(
        functools.partial(_pipelined_kernel, eps, n, tm, extra),
        in_specs=[hbm, hbm, vmem],
        out_specs=[hbm] * len(outs) + [vmem],
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        interpret=interpret,
        # One name per variant: TPU_TIGHT_VMEM picks a limit per name and
        # argument shapes, which the variants share.
        name="minimax_m3_sp_norm_ring" + (f"_{extra}" if extra else ""),
    )(
        pltpu.with_memory_space_constraint(shard, pltpu.HBM),
        pltpu.with_memory_space_constraint(update, pltpu.HBM),
        weight.reshape(1, hidden).astype(jnp.float32),
    )
    scale = rest.pop()
    return (res, q, scale, *rest)


def ep_rows_shape(rows: int, hidden: int) -> tuple[int, int, int]:
    """`add_norm_quant`'s ``ep_rows`` shape: each row as its lane blocks."""
    return rows, hidden // 128, 128


def _kernel_v2(
    eps, ep_rows, shard_ref, upd_ref, w_ref, res_ref, normed_ref, scale_ref, *extra
):
    # bf16(f32 sum) rounds twice, which equals one rounding when the wider
    # format has at least 2 * 8 + 2 significand bits (f32: 24): a bf16 add.
    r = shard_ref[...] + upd_ref[...]
    res_ref[...] = r
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = rf * jax.lax.rsqrt(var + eps) * w_ref[...]
    nf = normed.astype(jnp.bfloat16).astype(jnp.float32)
    # Rounding is monotonic: the bf16 of the f32 amax is the amax of the bf16 rows.
    amax = jnp.max(jnp.abs(normed), axis=-1, keepdims=True)
    amax = amax.astype(jnp.bfloat16).astype(jnp.float32)
    scale = jnp.maximum(amax, 1e-12) / FP8_MAX
    q = (nf * (1.0 / scale)).astype(FP8)
    normed_ref[...] = q
    scale_ref[...] = scale
    if ep_rows:
        (ep_ref,) = extra
        ep_ref[...] = q.reshape(ep_rows_shape(*q.shape))
    elif extra:
        (words_ref,) = extra
        words_ref[...] = pltpu.bitcast(q, jnp.int32)


@functools.partial(
    jax.jit,
    static_argnames=("eps", "block_rows", "interpret", "v2", "words", "ep_rows", "ring"),
)
def add_norm_quant(
    shard: jax.Array,
    update: jax.Array,
    weight: jax.Array,
    *,
    eps: float,
    block_rows: int = BLOCK_ROWS,
    interpret: bool = False,
    v2: bool = False,
    words: bool = False,
    ep_rows: bool = False,
    ring: bool = False,
) -> tuple[jax.Array, ...]:
    """(shard + update, e4m3 rows of rms_norm(shard + update) * weight, their
    f32 scales [S, 1]). ``weight`` is the f32 Gemma weight (1 + w), ``[H]``.
    ``v2`` (the served op: TPU_MINIMAX_M3_SP_NORM_V2): the bf16 add / amax
    form and `step_rows` blocks; else the earlier kernel, whose block is
    min(block_rows, rows) and must divide the rows.
    ``words`` adds the same e4m3 rows as int32 words [S / 4, H], word row i
    holding rows 4i..4i+3 (the bytes of the e4m3 array's (32, 128) tiles):
    gathered as 32-bit words, a SparseCore kernel reads them without the
    relayout an 8-bit array takes there (`ragged_gather_v2`'s ``rows_dtype``).
    ``ep_rows`` adds instead the same e4m3 rows as [S, H / 128, 128]
    (`ep_rows_shape`): each row's bytes contiguous, the shape
    `fused_ep_moe_v2` all-gathers rows in, so its gather sends them without
    XLA relaying the [S, H] rows out first. ``ring`` streams a shard that
    `pipeline_rows` tiles through the copy ring (`_pipelined`; same bits),
    ``block_rows`` then unused."""
    rows, hidden = shard.shape
    if v2:
        tm = step_rows(rows, block_rows)
        assert tm is not None, (rows, block_rows)
    else:
        tm = min(block_rows, rows)
        assert rows % tm == 0, (rows, tm)
    assert not words or tm % 32 == 0, tm
    assert not (words and ep_rows) and (not ep_rows or hidden % 128 == 0), hidden
    bf16 = shard.dtype == update.dtype == jnp.bfloat16
    if ring and bf16 and (tp := pipeline_rows(rows)):
        extra = "ep" if ep_rows else "words" if words else None
        return _pipelined(
            shard, update, weight, eps=eps, tm=tp, extra=extra, interpret=interpret
        )
    row = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    col = pl.BlockSpec((tm, 1), lambda i: (i, 0))
    w_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    out_specs = [row, row, col]
    out_shape = [
        jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, hidden), FP8),
        jax.ShapeDtypeStruct((rows, 1), jnp.float32),
    ]
    if words:
        out_specs.append(pl.BlockSpec((tm // 4, hidden), lambda i: (i, 0)))
        out_shape.append(jax.ShapeDtypeStruct((rows // 4, hidden), jnp.int32))
    if ep_rows:
        out_specs.append(pl.BlockSpec(ep_rows_shape(tm, hidden), lambda i: (i, 0, 0)))
        out_shape.append(jax.ShapeDtypeStruct(ep_rows_shape(rows, hidden), FP8))
    return pl.pallas_call(
        functools.partial(_kernel_v2 if v2 else _kernel, eps, ep_rows),
        grid=(rows // tm,),
        in_specs=[row, row, w_spec],
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 << 20
        ),
        interpret=interpret,
    )(shard, update, weight.reshape(1, hidden).astype(jnp.float32))
