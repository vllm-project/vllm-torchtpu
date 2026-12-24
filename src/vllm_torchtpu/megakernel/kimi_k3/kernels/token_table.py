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
64 | zero 64) as the int32 words the sparse MLA prefill's SparseCore key
gather reads (``mla_sparse_prefill.token_keys``): each token's latent in one
128-word row (word ``j`` its FP8 lanes ``[4 j, 4 j + 4)``, little-endian),
then every token's 16 rope words (lanes ``[512, 576)``) in rows of eight
tokens after the latent rows. Every byte of lanes ``[0, 576)`` is copied as
it is."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 640  # latent 512 | rope 64 | zero 64
LATENT = 512
USED = 576
ROW_WORDS = USED // 4  # a token's words: latent 128 | rope 16
ROPE_UNIT = ROW_WORDS - 128  # a token's rope words
GRANULE = 64  # tokens whose rows (and rope rows) fill whole 8-row tiles: copies start and end at multiples of it


def rows_of(tokens: int) -> int:
    """The 128-lane int32 rows of a token table of ``tokens`` tokens."""
    return tokens * ROW_WORDS // 128


def regions(table_hbm, token, count: int):
    """Tokens ``[token, token + count)`` of the token table ``table_hbm``
    (``token`` and ``count`` multiples of :data:`GRANULE`): their latent rows
    and their rope rows."""
    tokens = table_hbm.shape[0] * 128 // ROW_WORDS
    rope = pl.multiple_of(tokens + token // (128 // ROPE_UNIT), 8)
    return (table_hbm.at[pl.ds(pl.multiple_of(token, 8), count)],
            table_hbm.at[pl.ds(rope, count // (128 // ROPE_UNIT))])


def scratch_shapes(block: int, dtype):
    """VMEM of :func:`copy_rows` for copies of ``block`` FP8 (``dtype``)
    rows: two input slots, a slot's natural words (rope lanes first), two
    output slots (latent rows, then rope rows), and their DMA semaphores."""
    return (pltpu.VMEM((2, block, LANES), dtype), pltpu.VMEM((block, 128), jnp.int32),
            pltpu.VMEM((2, rows_of(block), 128), jnp.int32), pltpu.SemaphoreType.DMA((3, 2)))


def _relayout(inp, words, out, slot, rows):
    """Slot ``slot``'s ``rows`` FP8 rows as token table words: each token's
    latent row (from the rows' FP8 then 32-bit transposes), then its rope
    words, token ``8 i + m``'s at lanes ``[16 m, 16 m + 16)`` of rope row
    ``i``. ``words``: VMEM for the rows' rope words, whose rows of every
    eighth token load apart (strided loads)."""
    lanes = pltpu.bitcast(inp[slot, pl.ds(0, rows)].T, jnp.int32)  # [160, rows]: word j of token t at (j, t)
    out[slot, pl.ds(0, rows)] = lanes[:128].T
    words[pl.ds(0, rows)] = jnp.concatenate((lanes[128:], jnp.zeros((256 - lanes.shape[0], rows), jnp.int32))).T
    eighth = rows // 8
    lane = jax.lax.broadcasted_iota(jnp.int32, (eighth, 128), 1)
    rope = jnp.zeros((eighth, 128), jnp.int32)
    for m in range(128 // ROPE_UNIT):
        unit = words[pl.ds(m, eighth, stride=128 // ROPE_UNIT)]
        rope = jnp.where(lane // ROPE_UNIT == m, pltpu.roll(unit, ROPE_UNIT * m, 1) if m else unit, rope)
    out[slot, pl.ds(rows, eighth)] = rope


def copy_rows(source, count, dest, rows, table_hbm, scratch, landed=None):
    """``count`` copies of ``rows`` FP8 rows (``source(q)``, an HBM ref) into
    the token table ``table_hbm`` from token ``dest(q)`` (a multiple of
    :data:`GRANULE`; ``rows`` one too),
    each laid out in VMEM (``scratch``, :func:`scratch_shapes`) and
    written back while the next copy is in flight; ``landed(q)`` (given) runs
    once copy ``q``'s rows are in the table."""
    inp, words, out, sems = scratch
    written = rows_of(rows)

    def read(q, slot):
        return pltpu.make_async_copy(source(q), inp.at[slot, pl.ds(0, rows)], sems.at[0, slot])

    def write(q, slot):
        latent, rope = regions(table_hbm, dest(q), rows)
        return (pltpu.make_async_copy(out.at[slot, pl.ds(0, rows)], latent, sems.at[1, slot]),
                pltpu.make_async_copy(out.at[slot, pl.ds(rows, written - rows)], rope, sems.at[2, slot]))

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

        _relayout(inp, words, out, slot, rows)
        for copy in write(q, slot):
            copy.start()

    @pl.when(count >= 2)
    def _():
        finish(count - 2, count % 2)

    @pl.when(count >= 1)
    def _():
        finish(count - 1, (count - 1) % 2)
