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
"""SparseCore ragged gather of 16-bit rows handed over as column pairs.

`split_dense.to_pairs` packs each row's columns c and c + W/2 into one 32-bit
word, so a row is W/2 contiguous words: the gather reads only the bytes of
the rows it takes. (A 16-bit array's own words pair two rows, so gathering
one row of it reads both.) The output is the rows' 16-bit array, as
`ragged_gather_v2` writes it: each pair of output rows is re-packed into the
words of a 16-bit array.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

# Columns per vector op of the re-pack.
_COL_CHUNK = 128


def _kernel(
    start_ref,
    end_ref,
    pairs_hbm,
    indices_hbm,
    out_hbm,
    start_vmem,
    end_vmem,
    idx_vmem,
    sem,
    *,
    max_steps: int,
    half_width: int,
):
    lanes = pltpu.get_tpu_info().sparse_core.num_lanes
    num_cores = lax.axis_size(("core", "subcore"))
    copies = (
        pltpu.make_async_copy(start_ref, start_vmem.at[:1], sem.at[0]),
        pltpu.make_async_copy(end_ref, end_vmem.at[:1], sem.at[0]),
    )
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()
    start = start_vmem[...][0]
    end = end_vmem[...][0]
    # [start, end) in whole steps of `lanes` rows, one contiguous run of
    # steps per subcore through one pipeline, its indices staged once.
    first_step = start // lanes
    num_steps = jnp.maximum(pl.cdiv(end, lanes) - first_step, 0)
    per_core = pl.cdiv(num_steps, num_cores)
    core = lax.axis_index(("core", "subcore"))
    my_first = first_step + core * per_core
    my_steps = jnp.clip(num_steps - core * per_core, 0, per_core)
    # The run's indices, read as one window that ends inside the array.
    read_start = jnp.minimum(my_first * lanes, indices_hbm.shape[0] - max_steps * lanes)
    offset = my_first * lanes - read_start
    idx_copy = pltpu.make_async_copy(
        indices_hbm.at[pl.ds(read_start, max_steps * lanes)], idx_vmem, sem.at[0]
    )

    @pl.when(my_steps > 0)
    def _():
        idx_copy.start()
        idx_copy.wait()

    out_words = out_hbm.bitcast(jnp.int32)
    low = jnp.int32(0xFFFF)
    high = jnp.int32(-0x10000)

    def repack(gathered, out):
        @plsc.parallel_loop(0, half_width, step=_COL_CHUNK)
        def _(col):
            first = pl.ds(col, _COL_CHUNK)
            second = pl.ds(half_width + col, _COL_CHUNK)
            for i in range(lanes // 2):
                even = gathered[pl.ds(2 * i, 1), first]
                odd = gathered[pl.ds(2 * i + 1, 1), first]
                out[pl.ds(i, 1), first] = jnp.bitwise_or(
                    jnp.bitwise_and(even, low), jnp.left_shift(odd, 16)
                )
                out[pl.ds(i, 1), second] = jnp.bitwise_or(
                    lax.shift_right_logical(even, 16), jnp.bitwise_and(odd, high)
                )

    pltpu.emit_pipeline(
        repack,
        grid=(my_steps,),
        in_specs=pl.BlockSpec(
            (pl.Indirect(lanes), half_width),
            lambda r: (idx_vmem[pl.ds(offset + r * lanes, lanes)], 0),
        ),
        out_specs=pl.BlockSpec(
            (lanes // 2, 2 * half_width), lambda r: (my_first + r, 0)
        ),
    )(pairs_hbm, out_words)


@functools.partial(jax.jit, static_argnames=("dtype",))
def ragged_gather_col_pairs(
    pairs: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    *,
    dtype: jnp.dtype,
) -> jax.Array:
    """`ragged_gather_v2` of 16-bit `dtype` rows [rows, W] handed over as int32
    column pairs [rows, W / 2] (`split_dense.to_pairs`: word c of a row holds
    column c in its low half, column c + W / 2 in its high half). Rows
    `indices[start[0]:end[0]]` land at those positions of the [indices.size,
    W] output, in whole steps of SIMD-lane-count rows (a `start` that is not
    a multiple of it writes the step's rows before it too); later output rows
    are left unwritten."""
    assert pairs.ndim == 2 and pairs.dtype == jnp.int32 and indices.ndim == 1
    if jax.dtypes.itemsize_bits(dtype) != 16:
        raise ValueError(f"column pairs hold 16-bit columns, not {dtype}")
    sc_info = get_sparse_core_info()
    assert sc_info is not None, "needs the SparseCore"
    half_width = pairs.shape[1]
    assert half_width % _COL_CHUNK == 0, half_width
    lanes = sc_info.num_lanes
    num_cores = sc_info.num_cores * sc_info.num_subcores
    out_size = indices.size
    # Whole word rows of whole steps.
    padded = pl.cdiv(out_size, 2 * lanes) * 2 * lanes
    indices = jnp.pad(indices, (0, padded - out_size))
    max_steps = pl.cdiv(padded // lanes, num_cores)
    assert max_steps * lanes <= padded
    # A step's gathered rows and re-packed word rows, both double-buffered,
    # and a subcore's staged indices fit its VMEM.
    vmem_bytes = 4 * (2 * (lanes * half_width + lanes * half_width) + max_steps * lanes)
    assert vmem_bytes <= sc_info.vmem_capacity_bytes * 0.8, (vmem_bytes, half_width)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = core_map_helper.kernel(
        functools.partial(_kernel, max_steps=max_steps, half_width=half_width),
        out_type=jax.ShapeDtypeStruct((padded, 2 * half_width), dtype),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=[
            pltpu.VMEM((lanes,), jnp.int32),
            pltpu.VMEM((lanes,), jnp.int32),
            pltpu.VMEM((max_steps * lanes,), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        mesh=mesh,
        name="sc_ragged_gather_col_pairs",
    )(start, end, pairs, indices)
    return out[:out_size]
