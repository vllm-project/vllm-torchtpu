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
# Source: src/vllm_torchtpu/models/minimax_m3/kernels/fp4_rows.py
# at 2ad8dfb805 (D tree).
"""A 4-bit wire format for an SP step's FFN all-gather rows
(knob ``sp_fp4_gather``): `sp_norm.add_norm_quant` packs it and
`sp_norm.fp4_words` unpacks it to the e4m3 row words the consumers read.

Values. A row ``x [H]`` is sent as e2m1 values with one power-of-two scale
``2^k`` per block, under the row scale ``s4 = amax / 384``:
``x[c] ~ e2m1[c] * 2^k * s4``. ``k`` is the smallest power that fits the
block maximum under e2m1's 6, clamped to ``[-8, 6]``; every ``e2m1 * 2^k``
is then an e4m3 value (subnormals included) of at most ``6 * 2^6 = 384``,
so the unpack to e4m3 is exact and the e4m3 rows with ``s4`` as their row
scale feed the e4m3 consumers unchanged.

Layout. Split the row into its four quarters, ``x[j * W + c]`` with
``W = H / 4`` (the byte planes of `sp_norm.col_words`), and stack them as
rows ``4r + j`` of an array ``F [4T, W]``. A block is one F row's columns
``c + 128 i`` (``c < 128``): ``W / 128`` values, 12 for H = 6144. Packed
rows are ``[T / 2, W + 128]`` int32: lanes ``[0, W)`` the e2m1 ``F`` and
lanes ``[W, W + 128)`` the int4 ``k [4T, 128]``, each as the width-changing
bitcast of the 4-bit array (8 F rows per word). The unpack is then
elementwise: the e4m3 ``F`` bitcast to int32 ``[T, W]`` is ``col_words``.
One array, so one all-gather moves both, and a gather of row-major shards
over ranks keeps the rows in order.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import byte_transpose

F4 = jnp.float4_e2m1fn
LANES = 128
F_ROWS_PER_WORD = 8
E2M1_MAX = 6.0
K_MIN, K_MAX = -8, 6
ROW_TOP = E2M1_MAX * 2.0**K_MAX  # s4 = amax / ROW_TOP, as amax * S4_PER_AMAX
S4_PER_AMAX = 1.0 / ROW_TOP


def packed_lanes(hidden: int) -> int:
    return hidden // 4 + LANES


def hidden_of(lanes: int) -> int:
    return (lanes - LANES) * 4


def supported(rows: int, hidden: int) -> bool:
    """Whether a block of ``rows`` rows of ``hidden`` packs (whole int32
    tiles: 16 rows to 8 word rows)."""
    return hidden % (4 * LANES) == 0 and rows % 16 == 0


def _pow2(k: jax.Array) -> jax.Array:
    """``2^k`` as f32 for int32 ``k`` in the normal range."""
    return pltpu.bitcast((k + 127) << 23, jnp.float32)


def _ceil_log2(y: jax.Array) -> jax.Array:
    """``ceil(log2(y))`` of non-negative finite f32 ``y`` (0 maps below K_MIN)."""
    bits = pltpu.bitcast(y, jnp.int32)
    exp = (bits >> 23) - 127
    return exp + ((bits & 0x7FFFFF) != 0).astype(jnp.int32)


def _f_words(planes: list[jax.Array]) -> tuple[jax.Array, ...]:
    """The 4-bit words of the four quarters (``planes[j]``: int32
    ``[R / 8, L]``, word m nibble t = row 8m + t of quarter j) as the words of
    ``F`` (word R' nibble i = row 2R' + i // 4 of quarter i % 4): F word
    4m + b is the b-th result's word m. Word m's byte b holds rows 8m + 2b and
    8m + 2b + 1, so this is a byte transpose of the quarters' nibble pairs."""
    lo = [p & 0x0F0F0F0F for p in planes]
    hi = [jax.lax.shift_right_logical(p, 4) & 0x0F0F0F0F for p in planes]
    return byte_transpose(
        lo[0] | (lo[1] << 4),
        lo[2] | (lo[3] << 4),
        hi[0] | (hi[1] << 4),
        hi[2] | (hi[3] << 4),
    )


def scratch_shape(rows: int, hidden: int) -> tuple[int, int, int]:
    """`pack`'s VMEM scratch (int32) for a block of ``rows`` rows."""
    return (packed_lanes(hidden) // LANES, rows // 2, LANES)


def pack(nf: jax.Array, amax: jax.Array, packed_ref, scratch_ref) -> jax.Array:
    """In-kernel: f32 rows ``nf [R, H]`` with row maxima ``amax [R, 1]``
    packed into ``packed_ref`` (int32 ``[R / 2, H / 4 + 128]``); returns their
    f32 row scales ``s4 [R, 1]``. ``scratch_ref``: `scratch_shape`. F's word
    rows interleave four arrays; sublane-strided stores into lane-tile slabs
    of the scratch do that without vector work."""
    hidden = nf.shape[1]
    width = hidden // 4
    s4 = jnp.maximum(amax, 1e-12) * S4_PER_AMAX
    inv_s4 = 1.0 / s4
    fit = 1.0 / (E2M1_MAX * s4)
    q_planes, k_planes = [], []
    for j in range(4):
        tiles = [
            nf[:, j * width + i : j * width + i + LANES] for i in range(0, width, LANES)
        ]
        bmax = functools.reduce(jnp.maximum, [jnp.abs(t) for t in tiles])
        k = jnp.clip(_ceil_log2(bmax * fit), K_MIN, K_MAX)
        inv = _pow2(-k) * inv_s4
        q4 = jnp.concatenate([(t * inv).astype(F4) for t in tiles], axis=1)
        q_planes.append(pltpu.bitcast(q4, jnp.int32))
        k_planes.append(pltpu.bitcast(k.astype(jnp.int4), jnp.int32))
    word_rows = nf.shape[0] // 8
    slab = 0
    for planes in (q_planes, k_planes):
        out = _f_words(planes)
        for c in range(0, planes[0].shape[1], LANES):
            for b, words_b in enumerate(out):
                scratch_ref.at[slab][pl.ds(b, word_rows, stride=4), :] = words_b[
                    :, c : c + LANES
                ]
            slab += 1
    for t in range(slab):
        packed_ref[:, t * LANES : (t + 1) * LANES] = scratch_ref[t]
    return s4


def words(packed: jax.Array) -> jax.Array:
    """In-kernel: packed ``[R / 2, H / 4 + 128]`` as the e4m3 rows' int32
    words ``[R, H / 4]`` (`sp_norm.col_words`; exact)."""
    width = packed.shape[1] - LANES
    f = pltpu.bitcast(packed[:, :width], F4).astype(jnp.bfloat16)
    k = pltpu.bitcast(packed[:, width:], jnp.int4).astype(jnp.int32)
    scale = _pow2(k).astype(jnp.bfloat16)
    e4m3 = jnp.concatenate(
        [
            (f[:, i : i + LANES] * scale).astype(jnp.float8_e4m3fn)
            for i in range(0, width, LANES)
        ],
        axis=1,
    )
    return pltpu.bitcast(e4m3, jnp.int32)
