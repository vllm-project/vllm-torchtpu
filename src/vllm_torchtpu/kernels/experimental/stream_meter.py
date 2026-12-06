# SPDX-License-Identifier: Apache-2.0
"""Rate at which a TensorCore reads an HBM operand into VMEM, by the decode
megakernel's own copy shapes, and nothing else: no compute on what lands.

Two forms over an expert weight array [experts, rows, cols]:

  whole   each copy is one expert, x[e] whole: the megakernel's w13 read
          (a [6144, 256] e4m3 expert is 1,572,864 B, one span).
  window  each copy is a [rows, width] window of x[e], columns
          [j * width, (j + 1) * width): the megakernel's w2 read
          ([128, 256] of a [128, 6144] e4m3 expert, in T(32,128)(4,1)
          four spans of 8 KiB).

Copies cycle over experts 0, 1, ..., experts - 1 (and over the windows of each
expert) for ``copies`` copies, ``depth`` in flight in a ring of VMEM slots, as
the megakernel's weight ring keeps them. The output is one int32 word that the
last slot's first byte sets, so the call has a result to wait on.

The same function runs in a JAX process and, wrapped as a torch_tpu op by the
megakernel's adapter (runner/mk_program.py, TPU_MK_CUT_METER), as an eager call
on an engine tensor, so the two settings run one kernel.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def copy_bytes(shape, dtype, form: str, width: int) -> int:
    """Bytes one copy moves."""
    e, r, c = shape
    del e
    item = jnp.dtype(dtype).itemsize
    return r * (c if form == "whole" else width) * item


@functools.partial(
    jax.jit, static_argnames=("form", "copies", "depth", "width", "interpret")
)
def stream_meter(
    x,
    *,
    form: str,
    copies: int,
    depth: int = 4,
    width: int = 256,
    interpret: bool = False,
):
    """``copies`` copies of x's experts (``form`` "whole") or of their
    [rows, width] windows (``form`` "window") from HBM into a VMEM ring of
    ``depth`` slots; returns int32[1, 128]."""
    assert form in ("whole", "window") and copies >= depth >= 1
    n_exp, rows, cols = x.shape
    nwin = cols // width if form == "window" else 1
    assert form == "whole" or cols % width == 0
    slot_shape = (rows, cols) if form == "whole" else (rows, width)

    def kernel(x_hbm, o_ref, buf, sem):
        def copy(i, slot):
            e = lax.rem(lax.div(i, nwin), n_exp)
            if form == "whole":
                s = x_hbm.at[e]
            else:
                j = pl.multiple_of(lax.rem(i, nwin) * width, width)
                s = x_hbm.at[e, :, pl.ds(j, width)]
            return pltpu.make_async_copy(s, buf.at[slot], sem.at[slot])

        for s in range(depth):
            copy(s, s).start()

        def body(i, carry):
            slot = lax.rem(i, depth)
            copy(i, slot).wait()

            @pl.when(i + depth < copies)
            def _():
                copy(i + depth, slot).start()

            return carry

        lax.fori_loop(0, copies, body, 0)
        o_ref[...] = jnp.full(o_ref.shape, copies, jnp.int32)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((1, 128), jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.VMEM((depth,) + slot_shape, x.dtype),
            pltpu.SemaphoreType.DMA((depth,)),
        ],
        interpret=pltpu.InterpretParams() if interpret else False,
    )(x)
