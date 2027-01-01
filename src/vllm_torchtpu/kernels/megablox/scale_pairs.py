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
"""Block scales stored as bf16 pairs (MOE_REQUANTIZE_SCALE_DTYPE=bfloat16).

gmm_v2's rhs scale layout is [..., num_blocks, 1, N] f32. Here column n and
column n + N / 2 of a block share an int32 word, column n in the low half:
[..., num_blocks, 1, N / 2] int32, half the bytes. A 32-bit container keeps the
f32 tensor's HBM layout and DMA shapes (a bf16 array would pack the size-1
axis), and widening a half back to f32 is exact, so a kernel that unpacks in
VMEM computes with the same scale values as one fed their f32 copy. Pairing
columns half a row apart keeps each half lane-aligned: unpacking is a shift or
a mask per word, with no relayout.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Reserved for this format: kernels read any int32 block scale as bf16 pairs.
PACKED_DTYPE = jnp.int32
# Columns per row must split into two lane-aligned halves.
COLUMN_ALIGN = 256


def is_packed(scale) -> bool:
    return scale.dtype == PACKED_DTYPE


def columns(scale) -> int:
    """Scale columns N of a [..., num_blocks, 1, N] f32 or packed scale."""
    return scale.shape[-1] * (2 if is_packed(scale) else 1)


def pack(scale: jax.Array) -> jax.Array:
    """[..., B, 1, N] bf16-exact values -> [..., B, 1, N / 2] int32."""
    n = scale.shape[-1]
    assert n % COLUMN_ALIGN == 0 and scale.shape[-2] == 1, scale.shape
    halves = lax.bitcast_convert_type(scale.astype(jnp.bfloat16), jnp.uint16)
    lo, hi = halves[..., : n // 2].astype(jnp.uint32), halves[..., n // 2 :]
    return lax.bitcast_convert_type(lo | (hi.astype(jnp.uint32) << 16), PACKED_DTYPE)


def unpack_half(words: jax.Array, high: bool | int | jax.Array) -> jax.Array:
    """f32 values of the low (columns < N / 2) or high halves of int32 words;
    ``high`` a bool, int 0 / 1, or traced 0 / 1 (the same bits either way)."""
    if isinstance(high, (bool, int)):
        bits = (
            words & jnp.int32(-65536) if high else lax.shift_left(words, jnp.int32(16))
        )
    else:
        low = (1 - high).astype(jnp.int32)
        bits = lax.shift_left(words, jnp.int32(16) * low) & jnp.int32(-65536)
    return lax.bitcast_convert_type(bits, jnp.float32)


def widen_into(words_ref, out_ref) -> None:
    """Stores unpack(words_ref[...]) into the f32 ref out_ref.

    The halves go in as shifted words through an int32 view of out_ref: a
    vector bitcast or lane concat of a [B, 1, N] block asks for another vreg
    layout than the block's loads and stores, and the compiler relays the
    whole block out and back for it on every call.
    """
    h = words_ref.shape[-1]
    assert out_ref.shape[-1] == 2 * h, (words_ref.shape, out_ref.shape)
    out = out_ref.bitcast(PACKED_DTYPE)
    words = words_ref[...]
    out[..., :h] = lax.shift_left(words, jnp.int32(16))
    out[..., h:] = words & jnp.int32(-65536)


def widen_half_into(words_ref, out_ref, high: bool) -> None:
    """Stores unpack_half(words_ref[...], high) into the f32 ref out_ref of
    the same shape, through an int32 view of it (as widen_into)."""
    assert out_ref.shape == words_ref.shape, (words_ref.shape, out_ref.shape)
    words = words_ref[...]
    bits = words & jnp.int32(-65536) if high else lax.shift_left(words, jnp.int32(16))
    out_ref.bitcast(PACKED_DTYPE)[...] = bits


def unpack(packed: jax.Array) -> jax.Array:
    """[..., B, 1, N / 2] int32 -> [..., B, 1, N] f32."""
    return jnp.concatenate([unpack_half(packed, False), unpack_half(packed, True)], -1)


def _unpack_kernel(w_hbm, o_hbm, buf, out, sems):
    """Expert by expert: DMA its words in, widen both halves, DMA each half to its
    lanes of the f32 rows; the next expert's words load under this one's."""
    g, h = w_hbm.shape[0], w_hbm.shape[-1]

    def load(e, slot):
        return pltpu.make_async_copy(w_hbm.at[e, :, 0], buf.at[slot], sems.at[0, slot])

    def store(e, slot, half):
        dst = o_hbm.at[e, :, 0, pl.ds(half * h, h)]
        return pltpu.make_async_copy(out.at[slot, half], dst, sems.at[1 + half, slot])

    load(0, 0).start()

    def body(e, carry):
        slot = e % 2

        @pl.when(e + 1 < g)
        def _():
            load(e + 1, 1 - slot).start()

        load(e, slot).wait()

        @pl.when(e >= 2)
        def _():
            for half in (0, 1):
                store(e - 2, slot, half).wait()

        words = buf[slot]
        for half in (0, 1):
            out[slot, half] = unpack_half(words, high=half == 1)
            store(e, slot, half).start()
        return carry

    lax.fori_loop(0, g, body, 0)
    for e in range(max(g - 2, 0), g):
        for half in (0, 1):
            store(e, e % 2, half).wait()


def unpack_experts(packed: jax.Array, interpret: bool = False) -> jax.Array:
    """unpack() of a [G, B, 1, N / 2] scale as one Pallas call: XLA splits the
    widening and the lane concat into separate passes over the scales."""
    g, b, one, h = packed.shape
    assert one == 1, packed.shape
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        _unpack_kernel,
        out_shape=jax.ShapeDtypeStruct((g, b, 1, 2 * h), jnp.float32),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=[
            pltpu.VMEM((2, b, h), PACKED_DTYPE),
            pltpu.VMEM((2, 2, b, h), jnp.float32),
            pltpu.SemaphoreType.DMA((3, 2)),
        ],
        name=f"unpack_bf16_scale_pairs-g_{g}-b_{b}-n_{2 * h}",
        **extra,
    )(packed)
