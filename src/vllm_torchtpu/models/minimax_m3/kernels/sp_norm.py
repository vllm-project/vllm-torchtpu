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
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import fp4_rows

FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0
BLOCK_ROWS = 128
FP4_WORDS_BLOCK_ROWS = 2048


def _kernel(eps, res, rows, out, shard_ref, upd_ref, w_ref, *refs):
    refs = list(refs)
    r = shard_ref[...].astype(jnp.float32) + upd_ref[...].astype(jnp.float32)
    r = r.astype(jnp.bfloat16)
    if res:
        refs.pop(0)[...] = r
    if not (rows or out):
        return
    rf = r.astype(jnp.float32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    normed = (rf * jax.lax.rsqrt(var + eps) * w_ref[...]).astype(jnp.bfloat16)
    nf = normed.astype(jnp.float32)
    # The max of the bf16 rows: the same value as over their f32 copies.
    amax = jnp.max(jnp.abs(normed), axis=-1, keepdims=True).astype(jnp.float32)
    scale = jnp.maximum(amax, 1e-12) / FP8_MAX
    q = (nf * (1.0 / scale)).astype(FP8)
    if rows:
        normed_ref, scale_ref = refs.pop(0), refs.pop(0)
        normed_ref[...] = q
        scale_ref[...] = scale
    if out == "words":
        (words_ref,) = refs
        words_ref[...] = col_words(q)
    elif out == "fp4":
        packed_ref, s4_ref, scratch_ref = refs
        s4_ref[...] = fp4_rows.pack(nf, amax, packed_ref, scratch_ref)


def col_words(q: jax.Array) -> jax.Array:
    """e4m3 rows ``q [R, H]`` as int32 words ``[R, H / 4]``: byte j (low
    first) of word (r, c) is ``q[r, c + j * H / 4]``. A row's words are its
    own bytes, so a gather of rows reads only the rows it moves."""
    quarter = q.shape[1] // 4
    b = pltpu.bitcast(q, jnp.int8)
    words = None
    for j in range(4):
        plane = b[:, j * quarter : (j + 1) * quarter].astype(jnp.int32) & 0xFF
        plane = plane << (8 * j) if j else plane
        words = plane if words is None else words | plane
    return words


@functools.partial(
    jax.jit,
    static_argnames=("eps", "block_rows", "interpret", "words", "fp4", "res", "rows"),
)
def add_norm_quant(
    shard: jax.Array,
    update: jax.Array,
    weight: jax.Array,
    *,
    eps: float,
    block_rows: int = BLOCK_ROWS,
    interpret: bool = False,
    words: bool = False,
    fp4: bool = False,
    res: bool = True,
    rows: bool = True,
) -> tuple[jax.Array, ...]:
    """(shard + update, e4m3 rows of rms_norm(shard + update) * weight, their
    f32 scales [S, 1]). ``weight`` is the f32 Gemma weight (1 + w), ``[H]``.
    ``words`` adds the e4m3 rows as int32 words [S, H / 4] (`col_words`,
    `ragged_gather_v2`'s ``rows_dtype``): an all-gather of 32-bit words
    hands a SparseCore gather the rows without the relayout an 8-bit array
    takes there. ``fp4`` adds instead the rows in `fp4_rows`' packed 4-bit
    format and their f32 row scales [S, 1] (TPU_MINIMAX_M3_SP_FP4_GATHER);
    the e4m3 rows and scales stay those of the router.
    ``res`` / ``rows`` False leave out the sum / the e4m3 rows and scales: a
    call that writes only what an all-gather sends ends sooner, and the rest
    can come from a second call while the gather runs (same bits)."""
    n, hidden = shard.shape
    tm = _block_rows(n, block_rows)
    assert n % tm == 0, (n, tm)
    assert not (words and fp4)
    assert not words or hidden % 512 == 0, hidden
    assert not fp4 or fp4_rows.supported(tm, hidden), (tm, hidden)
    assert res or rows or words or fp4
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
    out = "words" if words else "fp4" if fp4 else None
    return pl.pallas_call(
        functools.partial(_kernel, eps, res, rows, out),
        grid=(n // tm,),
        in_specs=[row, row, w_spec],
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch if fp4 else (),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 << 20
        ),
        interpret=interpret,
    )(shard, update, weight.reshape(1, hidden).astype(jnp.float32))


def _into_kernel(eps, piece_ref, shard_ref, upd_ref, w_ref, q_in, scale_in, *outs):
    del piece_ref, q_in, scale_in  # the block offset; the outputs' buffers
    _kernel(eps, True, True, None, shard_ref, upd_ref, w_ref, *outs)


@functools.partial(
    jax.jit, static_argnames=("eps", "piece", "pieces", "block_rows", "interpret")
)
def add_norm_quant_into(
    shard: jax.Array,
    update: jax.Array,
    weight: jax.Array,
    q: jax.Array,
    scale: jax.Array,
    *,
    eps: float,
    piece: int,
    pieces: int,
    block_rows: int = BLOCK_ROWS,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`add_norm_quant` of row piece ``piece`` of ``pieces`` (rows ``[piece *
    P, (piece + 1) * P)``, ``P = S / pieces``) of ``shard [S, H]`` plus that
    piece's ``update [P, H]``,
    written over those rows of ``shard`` (the new residual, in place) and of
    the full-shard e4m3 rows ``q`` and scales ``scale``; every buffer is
    aliased, so the other rows are kept and the pieces of an update fill one
    set of outputs with no concatenation after the last. The piece's block
    offset is an operand, so every piece runs the same kernel (same bits
    per row as `add_norm_quant`)."""
    p, hidden = update.shape
    n = shard.shape[0]
    tm = _block_rows(p, block_rows)
    assert p % tm == 0, (p, tm)
    assert p * pieces == n and 0 <= piece < pieces, (piece, pieces, p, n)
    blocks = p // tm

    def at(i, off_ref):
        return (i + off_ref[0], 0)

    row = pl.BlockSpec((tm, hidden), at)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(blocks,),
        in_specs=[
            row,
            pl.BlockSpec((tm, hidden), lambda i, off_ref: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i, off_ref: (0, 0)),
            any_spec,
            any_spec,
        ],
        out_specs=[row, row, pl.BlockSpec((tm, 1), at)],
    )
    return pl.pallas_call(
        functools.partial(_into_kernel, eps),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((n, hidden), shard.dtype),
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(scale.shape, scale.dtype),
        ],
        # Operand 0 is the block offset.
        input_output_aliases={1: 0, 4: 1, 5: 2},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 << 20
        ),
        interpret=interpret,
    )(
        jnp.full((1,), piece * blocks, jnp.int32),
        shard,
        update,
        weight.reshape(1, hidden).astype(jnp.float32),
        q,
        scale,
    )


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
