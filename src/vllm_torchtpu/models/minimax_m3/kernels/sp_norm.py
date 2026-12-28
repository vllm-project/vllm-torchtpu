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
Shards of 256+ rows stream through a manual copy ring (`_pipelined`): the
operands stay in HBM, several copies per block are in flight, and the next
blocks load while a block computes.
"""

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.models.minimax_m3.kernels import fp4_rows

FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0
BLOCK_ROWS = 128
FP4_WORDS_BLOCK_ROWS = 2048
# `_pipelined`: rows per block at most, input buffers in the ring, and the
# row granule of a half block (one e4m3 tile of rows).
PIPELINE_ROWS = 256
PIPELINE_DEPTH = 3
COPY_ROWS = 32
VMEM_LIMIT = 48 << 20
# `rows_vmem` up to 6 MiB of e4m3 rows at hidden 6144 (an 8192-token step
# over 8 ranks); larger shards keep their rows in HBM.
ROWS_VMEM_MAX_ROWS = 1024


def _sum_norm_quant(eps, shard, parts, weight):
    """One row block's (residual, normed rows f32, row amax, e4m3 rows,
    scales); the caller's unused values compile away."""
    u = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)
    # One bf16 rounding of the sum: the same bits as the f32 sum rounded to
    # bf16 (f32 carries more than 2 x 8 + 2 significand bits). The bitcast
    # round trip keeps that rounding in interpret mode, where XLA would fold
    # the converts around the f32 add it computes a bf16 add in.
    r = pltpu.bitcast(pltpu.bitcast(shard + u, jnp.uint16), jnp.bfloat16)
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = (rf * jax.lax.rsqrt(var + eps) * weight).astype(jnp.bfloat16)
    nf = normed.astype(jnp.float32)
    # The max of the bf16 rows: the same value as over their f32 copies.
    amax = jnp.max(jnp.abs(normed), axis=-1, keepdims=True).astype(jnp.float32)
    scale = jnp.maximum(amax, 1e-12) / FP8_MAX
    q = (nf * (1.0 / scale)).astype(FP8)
    return r, nf, amax, q, scale


def _kernel(eps, res, rows, ep_rows, out, blocks, interpret, shard_ref, *refs):
    refs = list(refs)
    parts = [refs.pop(0)[...] for _ in range(blocks)]
    w_ref = refs.pop(0)
    r, nf, amax, q, scale = _sum_norm_quant(eps, shard_ref[...], parts, w_ref[...])
    if res:
        refs.pop(0)[...] = r
    if rows:
        normed_ref, scale_ref = refs.pop(0), refs.pop(0)
        normed_ref[...] = q
        scale_ref[...] = scale
    if ep_rows:
        refs.pop(0)[...] = q.reshape(ep_rows_shape(*q.shape))
    if out == "words":
        (words_ref,) = refs
        words_ref[...] = col_words(q, interpret=interpret)
    elif out == "fp4":
        packed_ref, s4_ref, scratch_ref = refs
        s4_ref[...] = fp4_rows.pack(nf, amax, packed_ref, scratch_ref)


def _pipelined_kernel(eps, n, tm, outs, vmem_rows, blocks, interpret, shard_hbm, *refs):
    """``outs``: the HBM outputs written, of ("res", "rows", "ep", "words");
    ``vmem_rows``: the e4m3 rows go instead to a whole-shard VMEM output,
    stored as each half is quantized. The scales go to a whole-shard VMEM
    output. Input blocks ride a ring of PIPELINE_DEPTH buffers, output blocks
    a double buffer. A block moves and computes as two halves: the first half
    computes while the second lands, and its outputs leave while the second
    computes."""
    refs = list(refs)
    upd_hbm = [refs.pop(0) for _ in range(blocks)]
    w_ref = refs.pop(0)
    out_hbm = {name: refs.pop(0) for name in outs}
    rows_ref = refs.pop(0) if vmem_rows else None
    scale_ref = refs.pop(0) if "rows" in outs or vmem_rows else None
    shard_buf = refs.pop(0)
    upd_bufs = [refs.pop(0) for _ in range(blocks)]
    out_bufs = {name: refs.pop(0) for name in outs}
    in_sem, out_sem = refs
    nb, depth, half = n // tm, PIPELINE_DEPTH, tm // 2

    def shard_rows(b, h):
        return pl.ds(pl.multiple_of(b * tm + h * half, half), half)

    def loads(b, slot, h):
        return [
            pltpu.make_async_copy(
                src.at[shard_rows(b, h)],
                buf.at[slot, pl.ds(h * half, half)],
                in_sem.at[slot, h],
            )
            for src, buf in ((shard_hbm, shard_buf), *zip(upd_hbm, upd_bufs))
        ]

    def stores(b, slot, h):
        return [
            pltpu.make_async_copy(
                out_bufs[name].at[slot, pl.ds(h * half, half)],
                out_hbm[name].at[shard_rows(b, h)],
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
            parts = [buf[slot, rows] for buf in upd_bufs]
            r, _, _, q, scale = _sum_norm_quant(
                eps, shard_buf[slot, rows], parts, w_ref[...]
            )
            values = {"res": r, "rows": q}
            if "ep" in outs:
                values["ep"] = q.reshape(ep_rows_shape(*q.shape))
            if "words" in outs:
                values["words"] = col_words(q, interpret=interpret)
            for name in outs:
                out_bufs[name][oslot, rows] = values[name]
            if rows_ref is not None:
                rows_ref[shard_rows(b, h), :] = q
            if scale_ref is not None:
                scale_ref[shard_rows(b, h), :] = scale
            for c in stores(b, oslot, h):
                c.start()
        return carry

    jax.lax.fori_loop(0, nb, body, 0)
    for b in range(max(nb - 2, 0), nb):
        for h in range(2):
            for c in stores(b, b % 2, h):
                c.wait()


def _pipeline_rows(rows: int) -> int | None:
    """Rows per block of `_pipelined` for a ``rows``-row shard: a quarter of
    the shard, 128 to PIPELINE_ROWS rows, halves of COPY_ROWS multiples; None
    for a shard of fewer than two such blocks (the grid call was faster at
    128 rows, tpu7x) or one they do not tile."""
    tm = min(PIPELINE_ROWS, max(rows // 4, 4 * COPY_ROWS))
    tm -= tm % (2 * COPY_ROWS)
    return tm if rows >= 2 * tm and rows % tm == 0 else None


def _pipelined(
    shard, blocks, weight, *, eps, tm, res, rows, rows_vmem, ep_rows, words, interpret
):
    n, hidden = shard.shape
    rows_vmem = rows and rows_vmem and n <= ROWS_VMEM_MAX_ROWS
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    outs = [
        name
        for name, on in (
            ("res", res),
            ("rows", rows and not rows_vmem),
            ("ep", ep_rows),
            ("words", words),
        )
        if on
    ]
    dtypes = {"res": jnp.bfloat16, "rows": FP8, "ep": FP8, "words": jnp.int32}
    # A row's shape in each output.
    widths = {
        "res": (hidden,),
        "rows": (hidden,),
        "ep": ep_rows_shape(1, hidden)[1:],
        "words": (hidden // 4,),
    }
    out_specs = [hbm] * len(outs)
    out_shape = [pltpu.HBM((n, *widths[o]), dtypes[o]) for o in outs]
    if rows_vmem:
        out_specs.append(vmem)
        out_shape.append(pltpu.VMEM((n, hidden), FP8))
    if rows:
        out_specs.append(vmem)
        # With the rows in VMEM, XLA would put the scales in HBM and copy
        # them back for their gather.
        scale_shape = pltpu.VMEM if rows_vmem else jax.ShapeDtypeStruct
        out_shape.append(scale_shape((n, 1), jnp.float32))
    scratch = [
        pltpu.VMEM((PIPELINE_DEPTH, tm, b.shape[1]), jnp.bfloat16)
        for b in (shard, *blocks)
    ]
    scratch += [pltpu.VMEM((2, tm, *widths[o]), dtypes[o]) for o in outs]
    scratch += [
        # One per half: a half's wait must count only its own copies' bytes.
        pltpu.SemaphoreType.DMA((PIPELINE_DEPTH, 2)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    result = tight_vmem.pallas_call(
        functools.partial(
            _pipelined_kernel,
            eps,
            n,
            tm,
            tuple(outs),
            rows_vmem,
            len(blocks),
            interpret,
        ),
        in_specs=[hbm] * (1 + len(blocks)) + [vmem],
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        interpret=interpret,
        name="minimax_m3_sp_norm_ring",
    )(
        *(pltpu.with_memory_space_constraint(x, pltpu.HBM) for x in (shard, *blocks)),
        weight.reshape(1, hidden).astype(jnp.float32),
    )
    if rows:  # the call's order: e4m3 rows, scales, ep rows, words
        result = list(result)
        scales = result.pop()
        if rows_vmem:
            result.insert(int(res), result.pop())
        result.insert(int(res) + 1, scales)
    return tuple(result)


def ep_rows_shape(rows: int, hidden: int) -> tuple[int, int, int]:
    """`add_norm_quant`'s ``ep_rows`` shape: each row as its lane blocks."""
    return rows, hidden // 128, 128


def col_words(q: jax.Array, *, interpret: bool = False) -> jax.Array:
    """e4m3 rows ``q [R, H]`` as int32 words ``[R, H / 4]``: byte j (low
    first) of word (r, c) is ``q[r, c + j * H / 4]``. A row's words are its
    own bytes, so a gather of rows reads only the rows it moves."""
    quarter = q.shape[1] // 4
    b = pltpu.bitcast(q, jnp.int8)
    planes = [b[:, j * quarter : (j + 1) * quarter].astype(jnp.int32) for j in range(4)]
    if interpret:  # pack_elementwise has no CPU lowering: the same words by shifts
        return functools.reduce(
            jnp.bitwise_or, [(p & 0xFF) << (8 * j) for j, p in enumerate(planes)]
        )
    # Packing keeps each plane's low byte (its e4m3 code) at byte j.
    return pltpu.bitcast(
        pltpu.pack_elementwise(planes, packed_dtype=jnp.int8), jnp.int32
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "eps",
        "block_rows",
        "interpret",
        "words",
        "fp4",
        "res",
        "rows",
        "rows_vmem",
        "ep_rows",
    ),
)
def add_norm_quant(
    shard: jax.Array,
    update: jax.Array | Sequence[jax.Array],
    weight: jax.Array,
    *,
    eps: float,
    block_rows: int = BLOCK_ROWS,
    interpret: bool = False,
    words: bool = False,
    fp4: bool = False,
    res: bool = True,
    rows: bool = True,
    rows_vmem: bool = False,
    ep_rows: bool = False,
) -> tuple[jax.Array, ...]:
    """(shard + update, e4m3 rows of rms_norm(shard + update) * weight, their
    f32 scales [S, 1]). ``weight`` is the f32 Gemma weight (1 + w), ``[H]``.
    ``words`` adds the e4m3 rows as int32 words [S, H / 4] (`col_words`,
    `ragged_gather_v2`'s ``rows_dtype``): an all-gather of 32-bit words
    hands a SparseCore gather the rows without the relayout an 8-bit array
    takes there. ``fp4`` adds instead the rows in `fp4_rows`' packed 4-bit
    format and their f32 row scales [S, 1] (TPU_MINIMAX_M3_SP_FP4_GATHER);
    the e4m3 rows and scales stay those of the router.
    ``ep_rows`` adds the e4m3 rows again as [S, H / 128, 128] (after the
    scales): each row's bytes contiguous, the shape `fused_ep_moe_v2`
    all-gathers rows in, so the gather sends them without relaying the
    [S, H] rows out twice first (two copies, ~9 us at 1024 rows of 6144).
    ``res`` / ``rows`` False leave out the sum / the e4m3 rows and scales: a
    call that writes only what an all-gather sends ends sooner, and the rest
    can come from a second call while the gather runs (same bits).
    ``update`` may come as column blocks ``[S, h_i]`` (128-multiple widths
    in column order, summing to H), each read through its own block spec
    and joined in VMEM: an update reduce-scattered per column block is never
    concatenated in HBM (same bits). ``rows_vmem``: a copy-ring call
    (`_pipelined`) of at most ROWS_VMEM_MAX_ROWS rows leaves the e4m3 rows
    in VMEM, for a consumer that reads them there (`ag_matmul_e4m3`): XLA
    no longer stages them from HBM in front of it. ``shard`` and ``update`` are bf16.
    ``block_rows`` sets the grid call's step; shards `_pipelined` takes use
    `_pipeline_rows`' blocks."""
    blocks = (update,) if isinstance(update, jax.Array) else tuple(update)
    n, hidden = shard.shape
    tm = _block_rows(n, block_rows)
    assert n % tm == 0, (n, tm)
    assert not (words and fp4)
    assert not words or hidden % 512 == 0, hidden
    assert not fp4 or fp4_rows.supported(tm, hidden), (tm, hidden)
    assert res or rows or ep_rows or words or fp4
    assert not ep_rows or (hidden % 128 == 0 and not fp4), hidden
    widths = [b.shape[1] for b in blocks]
    assert sum(widths) == hidden and all(b.shape[0] == n for b in blocks), widths
    assert all(x.dtype == jnp.bfloat16 for x in (shard, *blocks))
    assert len(blocks) == 1 or all(w % 128 == 0 for w in widths), widths
    row = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    col = pl.BlockSpec((tm, 1), lambda i: (i, 0))
    w_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    out_specs, out_shape = [], []
    if res:
        out_specs.append(row)
        out_shape.append(jax.ShapeDtypeStruct((n, hidden), jnp.bfloat16))
    if rows:
        out_specs += [row, col]
        out_shape += [
            jax.ShapeDtypeStruct((n, hidden), FP8),
            jax.ShapeDtypeStruct((n, 1), jnp.float32),
        ]
    if ep_rows:
        out_specs.append(pl.BlockSpec(ep_rows_shape(tm, hidden), lambda i: (i, 0, 0)))
        out_shape.append(jax.ShapeDtypeStruct(ep_rows_shape(n, hidden), FP8))
    if words:
        out_specs.append(pl.BlockSpec((tm, hidden // 4), lambda i: (i, 0)))
        out_shape.append(jax.ShapeDtypeStruct((n, hidden // 4), jnp.int32))
    if fp4:
        lanes = fp4_rows.packed_lanes(hidden)
        out_specs += [pl.BlockSpec((tm // 2, lanes), lambda i: (i, 0)), col]
        out_shape += [
            jax.ShapeDtypeStruct((n // 2, lanes), jnp.int32),
            jax.ShapeDtypeStruct((n, 1), jnp.float32),
        ]
        scratch = [pltpu.VMEM(fp4_rows.scratch_shape(tm, hidden), jnp.int32)]
    if not fp4 and (tp := _pipeline_rows(n)):
        return _pipelined(
            shard,
            blocks,
            weight,
            eps=eps,
            tm=tp,
            res=res,
            rows=rows,
            rows_vmem=rows_vmem,
            ep_rows=ep_rows,
            words=words,
            interpret=interpret,
        )
    out = "words" if words else "fp4" if fp4 else None
    return tight_vmem.pallas_call(
        functools.partial(
            _kernel, eps, res, rows, ep_rows, out, len(blocks), interpret
        ),
        grid=(n // tm,),
        in_specs=[
            row,
            *(pl.BlockSpec((tm, w), lambda i: (i, 0)) for w in widths),
            w_spec,
        ],
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch if fp4 else (),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=VMEM_LIMIT
        ),
        interpret=interpret,
        name="minimax_m3_sp_norm",
    )(shard, *blocks, weight.reshape(1, hidden).astype(jnp.float32))


def _block_rows(rows: int, block_rows: int = BLOCK_ROWS) -> int:
    return min(block_rows, rows)


def fits_fp4(rows: int, hidden: int) -> bool:
    """Whether `add_norm_quant`'s ``fp4`` output tiles a ``[rows, hidden]``
    shard."""
    return fp4_rows.supported(_block_rows(rows), hidden)


def _fp4_words_kernel(packed_ref, words_ref):
    words_ref[...] = fp4_rows.words(packed_ref[...])


@functools.partial(jax.jit, static_argnames=("block_rows", "interpret"))
def fp4_words(
    packed: jax.Array,
    *,
    block_rows: int = FP4_WORDS_BLOCK_ROWS,
    interpret: bool = False,
) -> jax.Array:
    """Gathered `fp4_rows` packed rows ``[T / 2, H / 4 + 128]`` as the
    int32 e4m3 row words ``[T, H / 4]`` (`col_words`) that ``words`` writes."""
    rows = 2 * packed.shape[0]
    hidden = fp4_rows.hidden_of(packed.shape[1])
    tm = min(block_rows, rows)
    while rows % tm:
        tm //= 2
    assert fp4_rows.supported(tm, hidden), (tm, hidden)
    return pl.pallas_call(
        _fp4_words_kernel,
        grid=(rows // tm,),
        in_specs=[pl.BlockSpec((tm // 2, packed.shape[1]), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((tm, hidden // 4), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, hidden // 4), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 << 20
        ),
        interpret=interpret,
    )(packed)
