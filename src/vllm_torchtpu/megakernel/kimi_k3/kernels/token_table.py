# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Kimi-K3.1's token table: FP8 latent rows ``[S, 640]`` (latent 512 | rope
64 | zero 64) as the int32 byte planes the sparse MLA prefill's SparseCore
key gather reads (``mla_sparse_prefill.token_keys``). Every byte is copied
as it is."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 640  # latent 512 | rope 64 | zero 64
LATENT = 512
USED = 576
ROPE_PLANE = (USED - LATENT) // 4  # rope lanes per byte plane


def _delta_swap(x, y, shift: int, mask: int):
    t = (jax.lax.shift_right_logical(x, shift) ^ y) & mask
    return x ^ (t << shift), y ^ t


def byte_planes(words):
    """The 4 x 4 byte transpose of four int32 arrays: byte ``k`` of output
    ``b`` is byte ``b`` of input ``k``."""
    d0, d1, d2, d3 = words
    d0, d2 = _delta_swap(d0, d2, 16, 0xFFFF)
    d1, d3 = _delta_swap(d1, d3, 16, 0xFFFF)
    d0, d1 = _delta_swap(d0, d1, 8, 0x00FF00FF)
    d2, d3 = _delta_swap(d2, d3, 8, 0x00FF00FF)
    return d0, d1, d2, d3


def scratch_shapes(block: int, dtype):
    """VMEM of :func:`copy_rows` for copies of ``block`` FP8 (``dtype``)
    rows: two input and two output slots, and their DMA semaphores."""
    return (pltpu.VMEM((2, block, LANES), dtype), pltpu.VMEM((2, block, 128), jnp.int32),
            pltpu.VMEM((2, block // 4, 128), jnp.int32), pltpu.SemaphoreType.DMA((3, 2)))


def _relayout(inp, latent, rope, slot, rows):
    """Slot ``slot``'s ``rows`` FP8 rows: each word row's four tokens
    byte-transposed into their latent rows and rope units."""
    quarter = rows // 4

    def words(lane):
        return pltpu.bitcast(inp[slot, pl.ds(0, rows), pl.ds(lane, 128)], jnp.int32)

    planes = byte_planes([words(128 * b) for b in range(4)])
    for k in range(4):
        latent[slot, pl.ds(k, quarter, stride=4), :] = planes[k]
    tail = words(LATENT)
    ropes = byte_planes([tail if b == 0 else pltpu.roll(tail, 128 - ROPE_PLANE * b, 1) for b in range(4)])
    lane = jax.lax.broadcasted_iota(jnp.int32, tail.shape, 1) // ROPE_PLANE
    units = ropes[0]
    for k in range(1, 4):
        units = jnp.where(lane == k, pltpu.roll(ropes[k], ROPE_PLANE * k, 1), units)
    rope[slot, pl.ds(0, quarter)] = units


def copy_rows(source, count, dest, rows, latent_hbm, rope_hbm, scratch, landed=None):
    """``count`` copies of ``rows`` FP8 rows (``source(q)``, an HBM ref) into
    the token table ``(latent_hbm, rope_hbm)`` from row ``dest(q)``, each
    byte-transposed in VMEM (``scratch``, :func:`scratch_shapes`) and written
    back while the next copy is in flight; ``landed(q)`` (given) runs once
    copy ``q``'s rows are in the table."""
    inp, latent, rope, sems = scratch
    quarter = rows // 4

    def read(q, slot):
        return pltpu.make_async_copy(source(q), inp.at[slot, pl.ds(0, rows)], sems.at[0, slot])

    def write(q, slot):
        at = dest(q)
        return (pltpu.make_async_copy(latent.at[slot, pl.ds(0, rows)], latent_hbm.at[pl.ds(at, rows)],
                                      sems.at[1, slot]),
                pltpu.make_async_copy(rope.at[slot, pl.ds(0, quarter)],
                                      rope_hbm.at[pl.ds(pl.multiple_of(at // 4, 8), quarter)],
                                      sems.at[2, slot]))

    def finish(q, slot):
        for copy in write(q, slot):
            copy.wait()
        if landed is not None:
            landed(q)

    @pl.when(count > 0)
    def _():
        read(0, 0).start()

    @pl.loop(0, count)
    def _(q):
        slot = q % 2
        read(q, slot).wait()

        @pl.when(q + 1 < count)
        def _():
            read(q + 1, 1 - slot).start()

        @pl.when(q >= 2)
        def _():
            finish(q - 2, slot)

        _relayout(inp, latent, rope, slot, rows)
        for copy in write(q, slot):
            copy.start()

    @pl.when(count >= 2)
    def _():
        finish(count - 2, count % 2)

    @pl.when(count >= 1)
    def _():
        finish(count - 1, (count - 1) % 2)
