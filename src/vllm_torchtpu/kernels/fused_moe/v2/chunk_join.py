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
"""Write a dispatch chunk's gathered rows into the activation buffer.

As a dynamic-update-slice this HBM-to-HBM copy holds the TensorCore: 31 us for
half of a 2,048-row step at EP8. Here the SparseCore makes it, in place, while
the TensorCore routes the step.
"""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

# Copies in flight, and the rows of each: 5 MiB of the SparseCore's shared
# memory at 5,120-byte rows, of the 8 MiB a kernel may allocate.
_SLOTS = 8
_SLOT_ROWS = 128


def write_rows(buffer: jax.Array, rows: jax.Array, start: int) -> jax.Array:
    """`buffer` with `rows` written at rows [start, start + len(rows))."""
    blocks, rest = divmod(rows.shape[0], _SLOTS * _SLOT_ROWS)
    if rest or jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        return lax.dynamic_update_slice_in_dim(buffer, rows, start, 0)

    def body(source, target, read, write, staged):
        @pl.loop(0, blocks)
        def copy_block(block):
            at = [(block * _SLOTS + slot) * _SLOT_ROWS for slot in range(_SLOTS)]
            reads = [
                pltpu.async_copy(
                    source.at[pl.ds(at[slot], _SLOT_ROWS)],
                    staged.at[slot],
                    read.at[slot],
                )
                for slot in range(_SLOTS)
            ]
            writes = []
            for slot in range(_SLOTS):
                reads[slot].wait()
                writes.append(
                    pltpu.async_copy(
                        staged.at[slot],
                        target.at[pl.ds(start + at[slot], _SLOT_ROWS)],
                        write.at[slot],
                    )
                )
            for copy in writes:
                copy.wait()

    owner = jax.new_ref(buffer)
    pl.kernel(
        body,
        mesh=plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1),
        scratch_types=[
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.VMEM_SHARED((_SLOTS, _SLOT_ROWS, *rows.shape[1:]), rows.dtype),
        ],
        # The TensorCore kernel reads the buffer in its own tiling.
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        name="moe_chunk_join",
    )(rows, owner)
    return jax.freeze(owner)
