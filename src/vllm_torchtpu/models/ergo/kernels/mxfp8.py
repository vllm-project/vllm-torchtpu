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

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MXFP8_BLOCK = 32
_LANES = 128
BLOCK_ROWS = 1024
BLOCK_COLS = 1024
# Chunks per unrolled loop step (4 measured fastest of 1, 2, 4 on tpu7x).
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


def _kernel(x_ref, o_ref):
    def body(c, carry):
        cols = pl.ds(pl.multiple_of(c * _LANES, _LANES), _LANES)
        o_ref[:, cols] = _chunk(x_ref[:, cols], o_ref.dtype)
        return carry

    jax.lax.fori_loop(0, x_ref.shape[1] // _LANES, body, 0, unroll=_UNROLL)


def fits(x: jax.Array) -> bool:
    """Whether `mxfp8_quant_dequant` takes `x`."""
    return (
        x.ndim == 2
        and x.dtype == jnp.bfloat16
        and x.shape[0] % BLOCK_ROWS == 0
        and x.shape[1] % BLOCK_COLS == 0
    )


@jax.jit
def mxfp8_quant_dequant(x: jax.Array) -> jax.Array:
    """`routed_experts.mxfp8_quant_dequant` of a BF16 [R, C] array that `fits`."""
    assert fits(x), (x.dtype, x.shape)
    spec = pl.BlockSpec((BLOCK_ROWS, BLOCK_COLS), lambda i, j: (i, j))
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // BLOCK_ROWS, x.shape[1] // BLOCK_COLS),
        in_specs=[spec],
        out_specs=spec,
        name="ergo_mxfp8_qdq",
    )(x)


# [512, 4096] BF16 blocks, double-buffered in and out, fill half of the
# default 32 MiB scoped VMEM.
_RELU2_BLOCK_ROWS = 512
_RELU2_BLOCK_COLS = 4096


def _relu2_kernel(num_rows_ref, x_ref, o_ref):
    @pl.when(pl.program_id(0) * x_ref.shape[0] < num_rows_ref[0])
    def _():
        def body(c, carry):
            cols = pl.ds(pl.multiple_of(c * _LANES, _LANES), _LANES)
            o_ref[:, cols] = _chunk(x_ref[:, cols], o_ref.dtype, relu2=True)
            return carry

        jax.lax.fori_loop(0, x_ref.shape[1] // _LANES, body, 0, unroll=_UNROLL)


def relu2_fits(x: jax.Array) -> bool:
    """Whether `relu2_quant_dequant_rows` takes `x`."""
    return fits(x) and x.shape[1] <= _RELU2_BLOCK_COLS


@jax.jit
def relu2_quant_dequant_rows(x: jax.Array, num_rows: jax.Array) -> jax.Array:
    """`mxfp8_quant_dequant(relu2(x))` of the row blocks of BF16 `x` [R, C] that
    hold its leading `num_rows` (0-d int32) rows, in place; the rows after
    them keep their contents."""
    assert relu2_fits(x), (x.dtype, x.shape)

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
    )(jnp.reshape(num_rows, (1,)).astype(jnp.int32), x)
