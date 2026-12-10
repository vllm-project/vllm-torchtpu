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
"""Prefill-sized PLE short-convolution kernel.

``VLLM_TPU_PLE_PREFILL_CONV``: ``short_conv`` (request-owned history) builds
its pre-activation from static row shifts in ``conv_pre_static`` and patches
only the first ``state_len`` tokens of each request, which read history, with
rows computed by the stock equations (``boundary_pre``). Every live token's
output is the stock function's, bit for bit, where the f32 tap products and
sums round alike in Mosaic and XLA.

Applies to steps of at least ``MIN_TOKENS`` tokens whose count the tile
divides; other steps take the stock code.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .. import envs

# Decode buckets (<= 512 tokens) keep the stock code.
MIN_TOKENS = 1024
# Rows before a conv tile that its taps can reach; a multiple of the bf16
# sublane tile (16) at least as large as the history length.
HALO = 16
_VMEM_LIMIT = 48 * 1024 * 1024


def prefill_conv_enabled() -> bool:
    return bool(envs.VLLM_TPU_PLE_PREFILL_CONV)


def _row_tile(token_count: int, preferred: int) -> int:
    """Largest tile <= ``preferred`` among powers of two >= HALO dividing
    ``token_count``, or 0."""
    tile = preferred
    while tile >= HALO:
        if token_count % tile == 0:
            return tile
        tile //= 2
    return 0


def conv_tiles(
    token_count: int, channels: int, state_len: int
) -> tuple[int, int] | None:
    """(row tile, channel tile) of ``conv_pre_static``, or None for the stock path."""
    if token_count < MIN_TOKENS or state_len > HALO:
        return None
    tm = _row_tile(token_count, 256)
    tc = next(
        (c for c in (2560, 2048, 1280, 1024, 512, 256, 128) if channels % c == 0), 0
    )
    if not tm or not tc:
        return None
    return tm, tc


def conv_pre_static(x, weight, *, dilation: int, tm: int, tc: int):
    """bf16 of sum over taps of f32(x[t - distance]) * f32(weight[:, tap]), every row.

    ``distance = state_len - tap * dilation`` with ``state_len = (taps - 1) *
    dilation``, the tap order and f32 operations of ``short_conv``. Rows whose
    taps reach before row 0 read rows of the first tile instead; every such
    row is among a request's first ``state_len`` tokens, which the caller
    replaces.
    """
    token_count, channels = x.shape
    taps = weight.shape[-1]
    state_len = (taps - 1) * dilation
    assert state_len <= HALO and token_count % tm == 0 and tm % HALO == 0, (
        state_len,
        token_count,
        tm,
    )
    assert channels % tc == 0, (channels, tc)
    wt = weight.astype(jnp.float32).T  # [taps, C]
    halo_blocks = tm // HALO

    def kernel(prev_ref, cur_ref, w_ref, out_ref):
        cur = cur_ref[...].astype(jnp.float32)
        prev = prev_ref[...].astype(jnp.float32)
        top_row = jax.lax.broadcasted_iota(jnp.int32, (HALO, tc), 0)
        accum = jnp.zeros((tm, tc), jnp.float32)
        for tap in range(taps):
            distance = state_len - tap * dilation
            if distance == 0:
                value = cur
            else:
                # value[k] = x[t0 + k - distance]: cur rotated down, its first
                # `distance` rows taken from the end of the previous tile.
                rolled = pltpu.roll(cur, shift=distance, axis=0)
                carried = pltpu.roll(prev, shift=distance, axis=0)
                top = jnp.where(top_row < distance, carried, rolled[:HALO])
                value = jnp.concatenate([top, rolled[HALO:]], axis=0)
            accum = accum + value * w_ref[tap : tap + 1, :]
        out_ref[...] = accum.astype(jnp.bfloat16)

    return pl.pallas_call(
        kernel,
        grid=(token_count // tm, channels // tc),
        in_specs=[
            pl.BlockSpec(
                (HALO, tc), lambda i, j: (jnp.maximum(i * halo_blocks - 1, 0), j)
            ),
            pl.BlockSpec((tm, tc), lambda i, j: (i, j)),
            pl.BlockSpec((taps, tc), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((tm, tc), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((token_count, channels), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_VMEM_LIMIT,
        ),
        name=f"ple_conv_pre_t{tm}_c{tc}",
    )(x, x, wt)


def boundary_pre(x, weight, history_at, starts, safe_slots, initial, *, dilation: int):
    """``short_conv``'s bf16 pre-activation for each request's first state_len tokens.

    Returns ([R, state_len, C] rows, [R, state_len] destinations): token
    ``starts[r] + j`` for ``j`` below the request's length, else
    ``token_count`` (dropped by the caller's scatter). Same taps, masks and
    f32 order as ``short_conv`` with ``req = r``, ``relative = j``.
    """
    token_count, channels = x.shape
    requests = starts.shape[0] - 1
    taps = weight.shape[-1]
    state_len = (taps - 1) * dilation
    j = jnp.arange(state_len, dtype=jnp.int32)
    t = starts[:-1, None] + j[None]
    accum = jnp.zeros((requests, state_len, channels), jnp.float32)
    for tap in range(taps):
        distance = state_len - tap * dilation
        position = j - distance
        past = history_at(
            jnp.broadcast_to(safe_slots[:, None], (requests, state_len)),
            jnp.broadcast_to(
                jnp.clip(position + state_len, 0, state_len - 1)[None],
                (requests, state_len),
            ),
        )
        past = jnp.where(initial[:, None, None], past, 0)
        current = x[jnp.clip(t - distance, 0, token_count - 1)]
        value = jnp.where((position >= 0)[None, :, None], current, past)
        accum = accum + value.astype(jnp.float32) * weight[:, tap].astype(jnp.float32)
    lengths = starts[1:] - starts[:-1]
    targets = jnp.where(j[None] < lengths[:, None], t, token_count)
    return jax.lax.optimization_barrier(accum.astype(jnp.bfloat16)), targets


def short_conv_pre(
    x, weight, history_at, starts, safe_slots, initial, *, dilation, tiles
):
    """``short_conv``'s bf16 pre-activation [T, C] of a prefill step (module doc)."""
    token_count, channels = x.shape
    tm, tc = tiles
    pre = conv_pre_static(x, weight, dilation=dilation, tm=tm, tc=tc)
    rows, targets = boundary_pre(
        x, weight, history_at, starts, safe_slots, initial, dilation=dilation
    )
    return pre.at[targets.reshape(-1)].set(
        rows.reshape(-1, channels), mode="drop", unique_indices=True
    )
