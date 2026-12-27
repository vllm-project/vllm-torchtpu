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
"""TensorCore bf16 row gather by row pairs: out[r] = x[idx[r]], bit for bit.

The MoE permute of non-EP steps (TPU_MOE_NONEP_ROWS "permute"): every routed
row is a copy of its token's row. Packed bf16 rows pair up in one sublane (the
smallest DMA unit), so each output row DMAs its source row's pair into VMEM:
output rows 2q and 2q + 1 land in two buffers at pair slot q. The output tile
is then made with integer ops only: in the uint32 view of a pair the even row
is the low half (`pltpu.bitcast`), so a shift and a mask take the wanted row
of each pair and pack two of them into the output words. No arithmetic touches
the values (-0 and NaN rows stay as they are). It moves 2x the gathered bytes.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Output rows per grid step.
BLOCK_ROWS = 256
# DMA issues per loop iteration: overlaps their address arithmetic.
_UNROLL = 8
# Output columns per select chunk (keeps the live values to a few dozen vregs).
_COLS = 2048
# Output u32 rows (= bf16 row pairs) per select chunk.
_SUB = 16
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024
# Source pair indices are scalar-prefetched, one int32 per output row: 256 KiB
# of SMEM at the cap, as pair_combine's two per route at its cap.
MAX_ROWS = 65536


def supported(num_src: int, num_out: int, hidden: int, dtype) -> bool:
    if dtype != jnp.bfloat16 or hidden % 128:
        return False
    if num_src % 16 or num_out % BLOCK_ROWS or not 0 < num_out <= MAX_ROWS:
        return False
    cols = min(_COLS, hidden)
    if hidden % cols:
        return False
    bufs = 2 * 2 * 2 * (BLOCK_ROWS // 2) * hidden * 2
    out = 2 * BLOCK_ROWS * hidden * 2
    return bufs + out <= _VMEM_LIMIT_BYTES - 8 * 1024 * 1024


def _kernel(
    pair_ref,  # SMEM [M]: the source row pair of each output row
    par_ref,  # VMEM [TB / 2, 2] int32: parity of output rows (2q, 2q + 1)
    x_hbm,  # ANY [T / 16, 16, H]
    out_ref,  # VMEM [TB, H]
    buf,  # VMEM [2 (even / odd output row), 2 (slot), TB, H]
    sems,  # DMA [2]
):
    b = pl.program_id(0)
    nb = pl.num_programs(0)
    tb, hidden = out_ref.shape
    half = tb // 2

    def copy(block, r, slot):
        # Output row r of `block` -> buf[r % 2, slot, 2 * (r // 2) : + 2].
        p = pair_ref[block * tb + r]
        q = r // 2
        return pltpu.make_async_copy(
            x_hbm.at[p // 8, pl.ds(pl.multiple_of(2 * (p % 8), 2), 2)],
            buf.at[r % 2, slot, pl.ds(pl.multiple_of(2 * q, 2), 2)],
            sems.at[slot],
        )

    def issue(block):
        slot = block % 2

        def body(i, c):
            for u in range(_UNROLL):
                copy(block, i * _UNROLL + u, slot).start()
            return c

        lax.fori_loop(0, tb // _UNROLL, body, 0)

    @pl.when(b == 0)
    def _():
        issue(0)

    @pl.when(b + 1 < nb)
    def _():
        issue(b + 1)

    slot = b % 2

    def wait(i, c):
        for _ in range(_UNROLL):
            copy(b, 0, slot).wait()
        return c

    lax.fori_loop(0, tb // _UNROLL, wait, 0)

    lo_mask = jnp.uint32(0xFFFF)
    hi_mask = jnp.uint32(0xFFFF0000)
    cols = min(_COLS, hidden)
    for s in range(half // _SUB):
        par = par_ref[s * _SUB : (s + 1) * _SUB, :]
        even_odd = par[:, 0:1] != 0
        odd_odd = par[:, 1:2] != 0
        rows = pl.ds(2 * s * _SUB, 2 * _SUB)
        for c in range(hidden // cols):
            cs = pl.ds(c * cols, cols)
            we = pltpu.bitcast(buf[0, slot, rows, cs], jnp.uint32)
            wo = pltpu.bitcast(buf[1, slot, rows, cs], jnp.uint32)
            lo = jnp.where(even_odd, jnp.right_shift(we, 16), we & lo_mask)
            hi = jnp.where(odd_odd, wo & hi_mask, jnp.left_shift(wo, 16))
            out_ref[rows, cs] = pltpu.bitcast(lo | hi, out_ref.dtype)


@functools.partial(jax.jit, static_argnames=("interpret",))
def pair_gather(x: jax.Array, idx: jax.Array, *, interpret: bool = False) -> jax.Array:
    """``x[idx]`` for bf16 ``x`` [T, H] and int32 ``idx`` [M] in [0, T).
    Callers check `supported` first."""
    num_src, hidden = x.shape
    num_out = idx.shape[0]
    tb = BLOCK_ROWS
    idx = idx.astype(jnp.int32)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(num_out // tb,),
        in_specs=[
            pl.BlockSpec((tb // 2, 2), lambda b, *_: (b, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((tb, hidden), lambda b, *_: (b, 0)),
        scratch_shapes=[
            pltpu.VMEM((2, 2, tb, hidden), x.dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    return pl.pallas_call(
        _kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((num_out, hidden), x.dtype),
        compiler_params=pltpu.CompilerParams(
            # Each step issues the next step's DMAs: steps run in order.
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            # Every pair index comes from a row index in [0, T).
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name="pair_row_gather",
    )(
        idx // 2,
        (idx % 2).reshape(num_out // 2, 2),
        # Whole bf16 tiles of 16 rows: a bitcast of x's tiled layout.
        x.reshape(num_src // 16, 16, hidden),
    )
