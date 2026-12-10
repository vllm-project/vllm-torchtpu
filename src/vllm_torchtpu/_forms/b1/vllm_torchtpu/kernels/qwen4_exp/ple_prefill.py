# SPDX-License-Identifier: Apache-2.0
"""Prefill-sized PLE kernels: the short conv's taps, the gated values and their norms.

``VLLM_TPU_PLE_PREFILL_CONV``: ``short_conv`` (request-owned history) builds
its pre-activation from static row shifts in ``conv_pre_static`` and patches
only the first ``state_len`` tokens of each request, which read history, with
rows computed by the stock equations (``boundary_pre``). Every live token's
output is the stock function's, bit for bit, where the f32 tap products and
sums round alike in Mosaic and XLA.

``VLLM_TPU_PLE_PREFILL_GATE``: ``ple_gate`` computes the PLE gated values and
their conv norm in one pass per HC stream, in place of the upstream torch
code's f32 [T, hc, H] intermediates. It follows the torch rounding points
(bf16 after each torch op), with Mosaic's reductions and transcendentals.

Both apply to steps of at least ``MIN_TOKENS`` tokens whose count the tile
divides; other steps take the stock code.
"""

import math

import jax
import jax.numpy as jnp
import ml_dtypes
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs

# Decode buckets (<= 512 tokens) keep the stock code.
MIN_TOKENS = 1024
# Rows before a conv tile that its taps can reach; a multiple of the bf16
# sublane tile (16) at least as large as the history length.
HALO = 16
_VMEM_LIMIT = 48 * 1024 * 1024
# gated_values' clamp_min(1e-6) on a bf16 tensor, as a bf16 value.
_GATE_FLOOR = float(ml_dtypes.bfloat16(1e-6))


def prefill_conv_enabled() -> bool:
    return bool(envs.VLLM_TPU_PLE_PREFILL_CONV)


def prefill_gate_enabled() -> bool:
    return bool(envs.VLLM_TPU_PLE_PREFILL_GATE)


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


# Every row tile gate_tile can return (_row_tile's powers of two from HALO to 128).
GATE_ROW_TILES = (16, 32, 64, 128)


def gate_tile(token_count: int, channels: int, hidden_size: int) -> int:
    """Row tile of ``ple_gate`` for a step, or 0 for the stock path."""
    if token_count < MIN_TOKENS or channels % hidden_size or hidden_size % 128:
        return 0
    return _row_tile(token_count, 128)


def ple_gate(hidden, key, value, norm_weights, *, eps: float, tm: int):
    """(gated, normed) of ``Qwen4ExpPLELayer.gated_values`` and ``norm_conv``.

    ``hidden`` and ``key`` are [T, hc * H], ``value`` [T, H] (bf16);
    ``norm_weights`` stacks the query, key and conv norm weights, [3, hc * H].
    One grid step is ``tm`` tokens of one HC stream: its query and key norms,
    their dot, the gate, the stream's gated values and their conv norm. bf16
    rounding follows the served graph: each norm's output, the key-query
    product, the dot, each gate op, the sigmoid and the gated value. The
    division by sqrt(H) is a multiply by its bf16 reciprocal, as torch_tpu
    lowers ``dot / math.sqrt(hidden_size)``.
    """
    token_count, channels = hidden.shape
    hidden_size = value.shape[-1]
    streams = channels // hidden_size
    assert channels == streams * hidden_size and token_count % tm == 0
    weights = norm_weights.astype(jnp.float32)
    inv_root = float(ml_dtypes.bfloat16(1.0 / math.sqrt(hidden_size)))

    def norm(x, w):
        variance = jnp.mean(x * x, axis=-1, keepdims=True)
        return ((x * jax.lax.rsqrt(variance + eps)) * (1.0 + w)).astype(jnp.bfloat16)

    def kernel(h_ref, k_ref, v_ref, w_ref, gated_ref, normed_ref):
        w = w_ref[...]
        query = norm(h_ref[...].astype(jnp.float32), w[0:1])
        keyn = norm(k_ref[...].astype(jnp.float32), w[1:2])
        product = (keyn.astype(jnp.float32) * query.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        dot = jnp.sum(product.astype(jnp.float32), axis=-1, keepdims=True).astype(
            jnp.bfloat16
        )
        gate = (dot.astype(jnp.float32) * inv_root).astype(jnp.bfloat16)
        magnitude = jnp.maximum(jnp.abs(gate.astype(jnp.float32)), _GATE_FLOOR).astype(
            jnp.bfloat16
        )
        root = jnp.sqrt(magnitude.astype(jnp.float32)).astype(jnp.bfloat16)
        gate = (root.astype(jnp.float32) * jnp.sign(gate.astype(jnp.float32))).astype(
            jnp.bfloat16
        )
        sig = jax.nn.sigmoid(gate.astype(jnp.float32)).astype(jnp.bfloat16)
        gated = (sig.astype(jnp.float32) * v_ref[...].astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        gated_ref[...] = gated
        normed_ref[...] = norm(gated.astype(jnp.float32), w[2:3])

    out = jax.ShapeDtypeStruct((token_count, channels), jnp.bfloat16)
    return pl.pallas_call(
        kernel,
        grid=(token_count // tm, streams),
        in_specs=[
            pl.BlockSpec((tm, hidden_size), lambda i, g: (i, g)),
            pl.BlockSpec((tm, hidden_size), lambda i, g: (i, g)),
            pl.BlockSpec((tm, hidden_size), lambda i, g: (i, 0)),
            pl.BlockSpec((3, hidden_size), lambda i, g: (0, g)),
        ],
        out_specs=[
            pl.BlockSpec((tm, hidden_size), lambda i, g: (i, g)),
            pl.BlockSpec((tm, hidden_size), lambda i, g: (i, g)),
        ],
        out_shape=(out, out),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=_VMEM_LIMIT,
        ),
        name=f"ple_gate_t{tm}",
    )(hidden, key, value, weights)
