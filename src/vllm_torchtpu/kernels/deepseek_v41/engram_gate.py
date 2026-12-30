# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 Engram gate and residual add in one pass over the flat rows.

Computes ``Engram.forward`` after ``wkv``: per token and stream, the gate is
the sigmoid of the signed square root of the RMS-normalized dot product of
the stream with its key, and the stream gains ``gate * value``. XLA runs
this as several FP32 passes over a ``[T, 4, D]`` relayout of the residual;
here each token tile is read once (hidden and kv) and written once.

Arithmetic is FP32 in the module's operation order, with two
reassociations: ``q_weight * k_weight`` is formed once rather than applied
to the stream one after the other, and the sums over D run as lane-partial
sums and then one cross-lane sum.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.cost_estimates import latency_cost_estimate

LANES = 128
# Rows per register block: one packed BF16 vreg.
ROWS = 16
# Rows per grid step. Two buffers of hidden, kv and output rows take 34 MiB
# at 128 rows (D = 5120, four streams); 256 rows exceed VMEM.
TOKEN_TILE = 128
# Measured call time on v7: fixed part and per-token part (us).
_US_FIXED = 1.5
_US_PER_ROW = 0.048


def _kernel(
    hidden_ref,
    kv_ref,
    q_ref,
    k_ref,
    *refs,
    heads: int,
    dim: int,
    rows: int,
    eps: float,
    clamp: float,
    masked: bool,
):
    if masked:
        mask_ref, out_ref, qk_ref, h32_ref = refs
    else:
        mask_ref, (out_ref, qk_ref, h32_ref) = None, refs
    groups = dim // LANES

    # q_weight * k_weight in FP32, broadcast to a register block's rows once.
    @pl.when(pl.program_id(0) == 0)
    def _():
        for s in range(heads):
            for g in range(groups):
                lanes = pl.ds(g * LANES, LANES)
                qk = q_ref[pl.ds(s, 1), lanes].astype(jnp.float32) * k_ref[
                    pl.ds(s, 1), lanes
                ].astype(jnp.float32)
                qk_ref[s, :, lanes] = jnp.broadcast_to(qk, (rows, LANES))

    def block(r, carry):
        rs = pl.ds(pl.multiple_of(r * rows, rows), rows)
        if mask_ref is not None:
            keep = jnp.broadcast_to(mask_ref[rs, :], (rows, LANES))
        gates = []
        for s in range(heads):
            # Three lane-partial sums stay in registers across the stream.
            dot = h_sq = k_sq = jnp.zeros((rows, LANES), jnp.float32)
            for g in range(groups):
                col = pl.ds(s * dim + g * LANES, LANES)
                lanes = pl.ds(g * LANES, LANES)
                h = hidden_ref[rs, col].astype(jnp.float32)
                h32_ref[:, col] = h
                key = kv_ref[rs, col].astype(jnp.float32)
                dot = dot + h * qk_ref[s, :, lanes] * key
                h_sq = h_sq + h * h
                k_sq = k_sq + key * key
            d = jnp.sum(dot, axis=1, keepdims=True)
            # mean(-1) as the module lowers it: the sum times 1 / D.
            mean_h = jnp.sum(h_sq, axis=1, keepdims=True) * (1.0 / dim)
            mean_k = jnp.sum(k_sq, axis=1, keepdims=True) * (1.0 / dim)
            d = d * jax.lax.rsqrt(mean_h + eps)
            d = d * (jax.lax.rsqrt(mean_k + eps) * dim**-0.5)
            magnitude = jnp.sqrt(jnp.maximum(jnp.abs(d), clamp))
            gate = jax.nn.sigmoid(jnp.where(d < 0, -magnitude, magnitude))
            gate = jnp.broadcast_to(gate, (rows, LANES))
            gates.append(gate if mask_ref is None else gate * keep)
        for g in range(groups):
            value = kv_ref[rs, pl.ds(heads * dim + g * LANES, LANES)].astype(
                jnp.float32
            )
            for s in range(heads):
                col = pl.ds(s * dim + g * LANES, LANES)
                out_ref[rs, col] = (h32_ref[:, col] + gates[s] * value).astype(
                    out_ref.dtype
                )
        return carry

    jax.lax.fori_loop(0, hidden_ref.shape[0] // rows, block, 0)


def _token_tile(tokens: int, token_tile: int) -> int:
    """Rows per grid step: all of a short input, else the largest multiple of
    ROWS that divides ``tokens`` (no ragged last tile), up to ``token_tile``
    and to half the input, so a short input's DMAs overlap compute."""
    if tokens <= ROWS:
        return tokens
    cap = min(token_tile, max(ROWS, tokens // 2))
    for tile in range(cap // ROWS * ROWS, 0, -ROWS):
        if tokens % tile == 0:
            return tile
    return cap // ROWS * ROWS


@functools.partial(jax.jit, static_argnames=("eps", "clamp", "token_tile", "interpret"))
def engram_gate(
    hidden: jax.Array,
    kv: jax.Array,
    q_weight: jax.Array,
    k_weight: jax.Array,
    mask: jax.Array | None = None,
    *,
    eps: float,
    clamp: float,
    token_tile: int = TOKEN_TILE,
    interpret: bool = False,
) -> jax.Array:
    """Engram's gated residual over flat rows.

    ``hidden`` [T, H * D] holds the H residual streams of each token side by
    side; ``kv`` [T, (H + 1) * D] is ``wkv``'s output, H keys then the value;
    ``q_weight`` and ``k_weight`` are [H, D]; ``mask`` [T] (any dtype, nonzero
    keeps the token) zeroes the gate of masked tokens. Returns [T, H * D] in
    ``hidden``'s dtype.
    """
    tokens, width = hidden.shape
    heads, dim = q_weight.shape
    if (
        width != heads * dim
        or kv.shape != (tokens, (heads + 1) * dim)
        or k_weight.shape != (heads, dim)
        or dim % LANES
    ):
        raise ValueError(
            "Engram gate needs hidden [T, H * D], kv [T, (H + 1) * D], q_weight "
            f"and k_weight [H, D] with D a multiple of {LANES}; got "
            f"{hidden.shape}, {kv.shape}, {q_weight.shape}, {k_weight.shape}"
        )
    if tokens == 0:
        return hidden
    tile = _token_tile(tokens, token_tile)
    rows = min(ROWS, tile)

    def row_block(columns):
        return pl.BlockSpec((tile, columns), lambda i: (i, 0))

    whole = pl.BlockSpec((heads, dim), lambda i: (0, 0))
    in_specs = [row_block(width), row_block(kv.shape[1]), whole, whole]
    operands = [hidden, kv, q_weight, k_weight]
    if mask is not None:
        in_specs.append(row_block(1))
        operands.append(mask.astype(jnp.float32).reshape(tokens, 1))
    # Double-buffered hidden, kv and output tiles, with room to spare.
    tile_bytes = tile * (
        2 * width * hidden.dtype.itemsize + kv.shape[1] * kv.dtype.itemsize
    )
    vmem_limit = max(32 * 2**20, 2 * tile_bytes + 8 * 2**20)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            heads=heads,
            dim=dim,
            rows=rows,
            eps=eps,
            clamp=clamp,
            masked=mask is not None,
        ),
        out_shape=jax.ShapeDtypeStruct(hidden.shape, hidden.dtype),
        grid=(pl.cdiv(tokens, tile),),
        in_specs=in_specs,
        out_specs=row_block(width),
        scratch_shapes=[
            pltpu.VMEM((heads, rows, dim), jnp.float32),
            pltpu.VMEM((rows, width), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit
        ),
        cost_estimate=latency_cost_estimate(_US_FIXED + _US_PER_ROW * tokens),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="engram_gate",
    )(*operands)
