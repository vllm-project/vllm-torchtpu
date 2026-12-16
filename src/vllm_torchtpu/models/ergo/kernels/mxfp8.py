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
"""MXFP8 quantize-dequantize of BF16 rows as one Pallas pass.

Computes what `routed_experts.mxfp8_quant_dequant` computes, bit for bit, in
one read and one write of the rows. Each [rows, 128] chunk is transposed so
that every 32-value block lies along sublanes: its amax is a sublane
reduction and the scale is worked out once per block instead of once per
value. The transposes move the packed 16-bit rows (half the vregs of FP32)
and set each chunk's critical path, so the chunk loops are unrolled to
overlap neighbouring chunks.
"""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MXFP8_BLOCK = 32
_LANES = 128
BLOCK_ROWS = 1024
BLOCK_COLS = 1024
# Chunk-loop steps per unrolled iteration (4 measured fastest of 1, 2, 4 on tpu7x).
_UNROLL = 4


def _pow2(e: jax.Array) -> jax.Array:
    """`2.0 ** e` in FP32 for int32 `e` in [-127, 127] (2**-127 is subnormal)."""
    bits = jnp.where(e >= -126, (e + 127) << 23, 0x00400000)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _chunk(x: jax.Array, out_dtype: jnp.dtype, *, relu2: bool = False) -> jax.Array:
    rows = x.shape[0]
    v = x.T.astype(jnp.float32)
    if relu2:
        # relu(x)**2 of a BF16 x is exact in FP32. XLA keeps it in FP32 into
        # the quantization (`relu2`'s BF16 rounding is dropped as excess
        # precision), and so does this, to match the served program.
        v = jnp.maximum(v, 0.0)
        v = v * v
    blocks = v.reshape(_LANES // MXFP8_BLOCK, MXFP8_BLOCK, rows)
    amax = jnp.max(jnp.abs(blocks), axis=1, keepdims=True)
    amax = jnp.maximum(amax, jnp.finfo(jnp.float32).tiny)
    # ceil(log2(amax / 448)) from amax = m * 2**E and 448 = 1.75 * 2**8; exact
    # when m has at most 16 significant bits (a BF16 value or its square):
    # m / 1.75 is then never within an FP32 ulp of 1 or 2.
    bits = jax.lax.bitcast_convert_type(amax, jnp.int32)
    exponent = ((bits >> 23) & 0xFF) - 127 - 8
    exponent += ((bits & 0x7FFFFF) > 0x600000).astype(jnp.int32)
    exponent = jnp.clip(exponent, -127, 127)
    values = (blocks * _pow2(-exponent)).astype(jnp.float8_e4m3fn)
    out = (values.astype(jnp.float32) * _pow2(exponent)).astype(out_dtype)
    return out.reshape(_LANES, rows).T


def quantize_rows(x_ref, o_ref, *, relu2: bool = False) -> None:
    """`_chunk` over every 128-lane chunk of `x_ref`, into `o_ref`.

    Fewer than 128 rows would leave the transposed chunk lane-sparse, so
    `128 // rows` chunks are stacked into one [128, 128] transpose.
    """
    rows, cols = x_ref.shape
    group = max(1, _LANES // rows)
    width = group * _LANES

    def body(c, carry):
        base = pl.multiple_of(c * width, width)
        lanes = [pl.ds(base + j * _LANES, _LANES) for j in range(group)]
        x = jnp.concatenate([x_ref[:, cs] for cs in lanes], axis=0)
        out = _chunk(x, o_ref.dtype, relu2=relu2)
        for j, cs in enumerate(lanes):
            o_ref[:, cs] = out[j * rows : (j + 1) * rows]
        return carry

    steps = cols // width
    jax.lax.fori_loop(0, steps, body, 0, unroll=math.gcd(steps, _UNROLL))


def _kernel(x_ref, o_ref):
    quantize_rows(x_ref, o_ref)


# Sublanes of a BF16 tile.
_BF16_ROWS = 16
_MIB = 1024 * 1024


def small_vmem_limit(buffer_bytes: int) -> int:
    """Scoped VMEM for a kernel whose buffers take `buffer_bytes`: twice that,
    at least 4 MiB. Without a limit a call reserves the default 32 MiB, which
    XLA then cannot use to prefetch the next layer's weights across it."""
    return max(4 * _MIB, -(-2 * buffer_bytes // _MIB) * _MIB)


def _block_shape(rows: int, cols: int) -> tuple[int, int] | None:
    """The kernel's block for a BF16 [rows, cols] array, or None if it does not
    tile. A decode bucket (rows dividing 128) is one block, so the call is a
    single grid step."""
    if cols % BLOCK_COLS:
        return None
    if rows % BLOCK_ROWS == 0:
        return BLOCK_ROWS, BLOCK_COLS
    if (
        rows % _BF16_ROWS == 0
        and _LANES % rows == 0
        and rows * cols <= BLOCK_ROWS * BLOCK_COLS
    ):
        return rows, cols
    return None


def fits(x: jax.Array) -> bool:
    """Whether `mxfp8_quant_dequant` takes `x`."""
    return (
        x.ndim == 2 and x.dtype == jnp.bfloat16 and _block_shape(*x.shape) is not None
    )


@jax.jit
def mxfp8_quant_dequant(x: jax.Array) -> jax.Array:
    """`routed_experts.mxfp8_quant_dequant` of a BF16 [R, C] array that `fits`."""
    assert fits(x), (x.dtype, x.shape)
    block_rows, block_cols = _block_shape(*x.shape)
    spec = pl.BlockSpec((block_rows, block_cols), lambda i, j: (i, j))
    vmem_limit = None
    if block_rows < BLOCK_ROWS:  # a decode bucket: in and out, double-buffered
        vmem_limit = small_vmem_limit(4 * block_rows * block_cols * x.dtype.itemsize)
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // block_rows, x.shape[1] // block_cols),
        in_specs=[spec],
        out_specs=spec,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit),
        name="ergo_mxfp8_qdq",
    )(x)


# [512, 4096] BF16 blocks, double-buffered in and out, fill half of the
# default 32 MiB scoped VMEM.
_RELU2_BLOCK_ROWS = 512
_RELU2_BLOCK_COLS = 4096


def _relu2_kernel(num_rows_ref, x_ref, o_ref):
    @pl.when(pl.program_id(0) * x_ref.shape[0] < num_rows_ref[0])
    def _():
        quantize_rows(x_ref, o_ref, relu2=True)


# A decode bucket has a few hundred sorted rows, of which a rank computes a
# few dozen: those are copied through VMEM in blocks of this many rows.
_RELU2_SMALL_BLOCK_ROWS = 32


def _relu2_small_kernel(num_rows_ref, x_hbm, o_hbm, buf):
    del x_hbm  # aliased to o_hbm
    block_rows = buf.shape[0]

    def body(b, carry):
        rows = pl.ds(pl.multiple_of(b * block_rows, block_rows), block_rows)
        pltpu.sync_copy(o_hbm.at[rows], buf)
        quantize_rows(buf, buf, relu2=True)
        pltpu.sync_copy(buf, o_hbm.at[rows])
        return carry

    jax.lax.fori_loop(0, pl.cdiv(num_rows_ref[0], block_rows), body, 0)


def _relu2_small_fits(x: jax.Array) -> bool:
    return x.shape[0] < BLOCK_ROWS and x.shape[0] % _RELU2_SMALL_BLOCK_ROWS == 0


def relu2_fits(x: jax.Array) -> bool:
    """Whether `relu2_quant_dequant_rows` takes `x`."""
    return (
        x.ndim == 2
        and x.dtype == jnp.bfloat16
        and x.shape[1] <= _RELU2_BLOCK_COLS
        and x.shape[1] % BLOCK_COLS == 0
        and (x.shape[0] % BLOCK_ROWS == 0 or _relu2_small_fits(x))
    )


@jax.jit
def relu2_quant_dequant_rows(x: jax.Array, num_rows: jax.Array) -> jax.Array:
    """`mxfp8_quant_dequant(relu2(x))` of the row blocks of BF16 `x` [R, C] that
    hold its leading `num_rows` (0-d int32) rows, in place; the rows after
    them keep their contents."""
    assert relu2_fits(x), (x.dtype, x.shape)
    num_rows = jnp.reshape(num_rows, (1,)).astype(jnp.int32)
    if _relu2_small_fits(x):
        return pl.pallas_call(
            _relu2_small_kernel,
            out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.VMEM((_RELU2_SMALL_BLOCK_ROWS, x.shape[1]), x.dtype)],
            input_output_aliases={1: 0},
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=small_vmem_limit(
                    _RELU2_SMALL_BLOCK_ROWS * x.shape[1] * x.dtype.itemsize
                )
            ),
            name="ergo_relu2_mxfp8_qdq_rows",
        )(num_rows, pltpu.with_memory_space_constraint(x, pltpu.HBM))

    def index_map(i, num_rows_ref):
        # Past the last computed block, stay on it: no fetch, no new write.
        last = jnp.maximum(pl.cdiv(num_rows_ref[0], _RELU2_BLOCK_ROWS) - 1, 0)
        return jnp.minimum(i, last), 0

    spec = pl.BlockSpec((_RELU2_BLOCK_ROWS, x.shape[1]), index_map)
    return pl.pallas_call(
        _relu2_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(x.shape[0] // _RELU2_BLOCK_ROWS,),
            in_specs=[spec],
            out_specs=spec,
        ),
        input_output_aliases={1: 0},
        name="ergo_relu2_mxfp8_qdq",
    )(num_rows, x)
