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
"""q38 UAUNPACK: the union tile body reads its ring slot with full-vreg strided loads.

`VLLM_TPU_MK_UNION_UNPACK` selects the indexed block option `union_unpack` (lean
class, `qsa_full_lean`): `union_attn.attend_request`'s tile body takes its FP8 K / V
`[TILE, 256]` from `unpack_kv` instead of `qsa_attn.block._unpack_kv`.

A ring slot is `[TILE, 1, 4, 256]` FP8, each token's row packing `[K0, V0, K1, V1]`
(pack row `c` in byte `c` of one 32-bit word per lane). `_unpack_kv` loads the slot
as `[TILE, 256]` u32 with one sublane per token. As the stock batched RPA kernel does
(`strided_load_bkv`), `unpack_kv` flattens the words to `[2 TILE, 128]` and loads
lane half `h` of every token as `pl.ds(h, TILE, stride=2)`: 8 tokens per full-vreg
load.

The served pool is unpaired (`QWEN4_EXP_PACK_MAIN_KV=0`): every QSA layer's head
pair is pair 0 (K byte 0, V byte 1), so only the static offset 0 is accepted; the
whole-step call refuses a pool layout with a non-zero main slot. Exact: the same FP8
bytes in the same order as `_unpack_kv(slot, 0)`. Interpret mode has no ref
bitcast / reshape, so there the slot is loaded whole and the same strided row
selection runs on the value.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.modules.qsa_attn.block import TILE

F8 = jnp.float8_e4m3fn
LANES = 128  # lanes per vreg row
HALVES = 256 // LANES  # 128-lane rows per token in the u32 view (the load stride)


def check_offset(off: Any) -> None:
    """UAUNPACK reads head pair 0 (K byte 0, V byte 1): only the static offset 0."""
    assert isinstance(off, int) and not isinstance(off, bool) and off == 0, (
        f"union_unpack reads head pair 0 only (unpaired pool); got offset {off!r}"
    )


def ring_words(slot_ref: Any, interpret: bool) -> jax.Array:
    """`[TILE, 256]` u32 words of a `[TILE, 1, 4, 256]` FP8 slot, read as `HALVES`
    sublane-strided loads of the slot's 128-lane rows."""
    if interpret:
        raw = slot_ref[...]
        flat = pltpu.bitcast(raw.reshape(-1, raw.shape[-1]), jnp.uint32).reshape(
            -1, LANES
        )

        def read(start: int, size: int, stride: int) -> jax.Array:
            return jax.lax.slice_in_dim(
                flat, start, start + (size - 1) * stride + 1, stride
            )

    else:
        words_ref = slot_ref.bitcast(jnp.uint32).reshape(-1, slot_ref.shape[-1])
        # No memory dependency between the ring's DMA-in and these loads beyond the
        # slot's wait.
        words_ref = pltpu.annotate(words_ref, no_hazard_no_deps=True)
        flat_ref = words_ref.reshape(-1, LANES)

        def read(start: int, size: int, stride: int) -> jax.Array:
            return flat_ref[pl.ds(start, size, stride)]

    halves = [read(h, TILE, HALVES) for h in range(HALVES)]
    return jnp.concatenate(halves, axis=1)


def unpack_kv(slot_ref: Any, off: Any, interpret: bool) -> tuple[jax.Array, jax.Array]:
    """FP8 K / V `[TILE, 256]` of head pair 0 from a `[TILE, 1, 4, 256]` slot: the
    values of `qsa_attn.block._unpack_kv(slot, 0)`, read with strided loads."""
    check_offset(off)
    words = ring_words(slot_ref, interpret)
    pair = words.astype(jnp.uint16)  # bytes 0-1: (K, V) of head pair 0
    k8 = pltpu.bitcast(pair.astype(jnp.uint8), F8)  # byte 0
    hi = pltpu.bitcast(pltpu.bitcast(pair, jnp.uint32) >> 8, jnp.uint16)
    v8 = pltpu.bitcast(hi.astype(jnp.uint8), F8)  # byte 1
    return k8, v8
