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

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# bf16 tiles are (16, 128); keep token blocks sublane-aligned.
SUBLANE = 16

# Explicit scoped-VMEM budget, repo convention (mla/v1, deepseek_v4 and
# fused_moe use the same constant). Never rely on the backend default —
# it varies by Mosaic version.
DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024


# Decode seams of the gated kernels (one block of at most this many tokens)
# declare only what they need, plus this margin, so XLA's memory-space
# assignment can keep the next sublayer's projection weights in VMEM across
# the call. Their device time at decode is mostly the Sinkhorn chain's
# latency, which a FLOP count does not show, so their cost estimate states it
# directly: ~5.5 us per decode seam, as bf16 MXU-equivalent FLOPs. Measured
# on tpu7x only; on a chip with a slower MXU the same count overstates it.
DECODE_SEAM_TOKENS = 64
DECODE_SEAM_VMEM_MARGIN_BYTES = 8 * 1024 * 1024
DECODE_SEAM_COST_FLOPS = 6 * 10**9


def decode_seam_params(
    num_tokens: int, vmem_need: int, vmem_limit_bytes: int, bytes_accessed: int
) -> tuple[int, pl.CostEstimate | None]:
    """(declared VMEM, cost estimate) of a gated mHC kernel call.

    Larger calls keep ``vmem_limit_bytes`` and no estimate.
    """
    if num_tokens > DECODE_SEAM_TOKENS:
        return vmem_limit_bytes, None
    declared = min(vmem_limit_bytes, vmem_need + DECODE_SEAM_VMEM_MARGIN_BYTES)
    cost = pl.CostEstimate(
        flops=DECODE_SEAM_COST_FLOPS,
        transcendentals=0,
        bytes_accessed=bytes_accessed,
    )
    return declared, cost


def round_up(x: int, multiple: int) -> int:
    return (x + multiple - 1) // multiple * multiple


def select_token_block(
    num_tokens: int,
    token_block_size: int,
    *,
    vmem_need: Callable[[int], int] | None = None,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> tuple[int, int]:
    """Grid token block, and the token count padded to a multiple of it.

    ``vmem_need(tb)`` estimates a kernel's VMEM footprint for a block of
    ``tb`` tokens. When supplied, the block halves until it fits within
    ``vmem_limit_bytes`` — degrading to a smaller block instead of a
    compile-time VMEM OOM — with ``SUBLANE`` as the floor.

    Returns (token_block, padded_tokens).
    """
    tb = min(token_block_size, round_up(num_tokens, SUBLANE))
    if vmem_need is not None:
        while tb > SUBLANE and vmem_need(tb) > vmem_limit_bytes:
            tb //= 2
    return tb, round_up(num_tokens, tb)


def pad_to(padded_tokens: int, *arrays: jax.Array) -> tuple[jax.Array, ...]:
    """Zero-pad the leading (token) axis of each array to ``padded_tokens``."""
    pad = padded_tokens - arrays[0].shape[0]
    if pad == 0:
        return arrays
    return tuple(jnp.pad(a, ((0, pad), (0, 0))) for a in arrays)


def trim_to(num_tokens: int, *arrays: jax.Array) -> tuple[jax.Array, ...]:
    """Inverse of ``pad_to``: drop the rows the padding added."""
    if arrays[0].shape[0] == num_tokens:
        return arrays
    return tuple(a[:num_tokens] for a in arrays)


def split_fn3(fn: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """3-chunk bf16 split of fn (8 mantissa bits each = f32's 24).

    Computed in XLA outside the kernel; the chunks are what stays
    VMEM-resident. Chunks MUST be built with reduce_precision, not dtype
    round-trips: XLA's excess-precision simplification folds
    f32->bf16->f32 into the identity, which silently zeroes the mid/lo
    chunks.
    """
    fn_hi = jax.lax.reduce_precision(fn, 8, 7)
    rem = fn - fn_hi
    fn_mid = jax.lax.reduce_precision(rem, 8, 7)
    fn_lo = jax.lax.reduce_precision(rem - fn_mid, 8, 7)
    return cast(
        tuple[jax.Array, jax.Array, jax.Array],
        tuple(t.astype(jnp.bfloat16) for t in (fn_hi, fn_mid, fn_lo)),
    )


def mhc_pre_gates(
    mixes: jax.Array,
    sqrsum: jax.Array,
    hc_mult: int,
    hidden_size: int,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gating / softmax / Sinkhorn on the tiny (T, hc_mult3) mix logits.

    Shared by the Pallas ``pre_kernel`` and the fused seam op.
    Returns (pre_mix (T, M), post_mix (T, M), comb_mix (T, M, M)).
    """
    num_tokens = mixes.shape[0]

    mixes = mixes * jax.lax.rsqrt(sqrsum / (hc_mult * hidden_size) + rms_eps)

    pre_logits = mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]
    pre_mix = jax.nn.sigmoid(pre_logits) + hc_pre_eps

    post_logits = (
        mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    post_mix = jax.nn.sigmoid(post_logits) * hc_post_mult_value

    comb_logits = mixes[:, 2 * hc_mult :].reshape(
        num_tokens, hc_mult, hc_mult
    ) * hc_scale[2] + hc_base[2 * hc_mult :].reshape(1, hc_mult, hc_mult)
    comb_mix = jax.nn.softmax(comb_logits, axis=-1) + hc_sinkhorn_eps
    comb_mix = comb_mix / (jnp.sum(comb_mix, axis=-2, keepdims=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_mix = comb_mix / (
            jnp.sum(comb_mix, axis=-1, keepdims=True) + hc_sinkhorn_eps
        )
        comb_mix = comb_mix / (
            jnp.sum(comb_mix, axis=-2, keepdims=True) + hc_sinkhorn_eps
        )
    return pre_mix, post_mix, comb_mix


def stack_fn3(fn: jax.Array) -> jax.Array:
    """``split_fn3``'s chunks as one (3 * hc_mult3, K) bf16 weight, rows
    [hi; mid; lo]: the gated kernels' mix GEMM weight (``mixes_from_stack``).
    """
    return jnp.concatenate(split_fn3(fn), axis=0)


def mixes_from_stack(x_bf16: jax.Array, fn_stack: jax.Array) -> jax.Array:
    """``x @ fn.T`` (tb, hc_mult3) f32 from the ``stack_fn3`` weight.

    One MXU pass over all three chunks: hc_mult3 columns per chunk fill a
    small part of the MXU's width, so three chunks cost what one did. Each
    chunk's product accumulates on its own and they add as (hi + mid) + lo.
    """
    m3 = fn_stack.shape[0] // 3
    dn = (((1,), (1,)), ((), ()))
    r = jax.lax.dot_general(x_bf16, fn_stack, dn, preferred_element_type=jnp.float32)
    return r[:, :m3] + r[:, m3 : 2 * m3] + r[:, 2 * m3 :]


def mixes_from_stack_t(x_bf16: jax.Array, fn_stack: jax.Array) -> jax.Array:
    """``mixes_from_stack`` transposed: (hc_mult3, tb) f32, the tokens on lanes.

    hc_mult3 is a multiple of the f32 sublane tile, so each chunk's product is
    whole vregs here and the chunks add without the lane rotations
    ``mixes_from_stack`` pays. The same sums, bitwise.
    """
    m3 = fn_stack.shape[0] // 3
    dn = (((1,), (1,)), ((), ()))
    r = jax.lax.dot_general(x_bf16, fn_stack, dn, preferred_element_type=jnp.float32).T
    return r[:m3] + r[m3 : 2 * m3] + r[2 * m3 :]


# Rows of the lane-dense gate table the in-block gates read.
GATE_TABLE_SCALE_ROW = 0
GATE_TABLE_BASE_ROW = 1
GATE_TABLE_SHAPE = (8, 128)


def gate_table(hc_scale: jax.Array, hc_base: jax.Array, hc_mult: int) -> jax.Array:
    """Pack ``hc_scale`` / ``hc_base`` into one (8, 128) f32 tile.

    Row ``GATE_TABLE_SCALE_ROW`` holds each mix column's logit scale (the
    pre, post and comb entries of ``hc_scale`` spread over their columns),
    row ``GATE_TABLE_BASE_ROW`` the bias ``hc_base``. A weight-only
    transform: build it once at load, so no per-step slicing of the two
    tiny parameters runs. The reference for the load-time torch version,
    ``deepseek_v4_mhc_op.prepare_mhc_weights``.
    """
    hc_mult3 = hc_base.shape[0]
    assert hc_mult3 == (2 + hc_mult) * hc_mult <= GATE_TABLE_SHAPE[1], hc_mult3
    group = jnp.array([0] * hc_mult + [1] * hc_mult + [2] * (hc_mult * hc_mult))
    table = jnp.zeros(GATE_TABLE_SHAPE, jnp.float32)
    table = table.at[GATE_TABLE_SCALE_ROW, :hc_mult3].set(
        hc_scale.astype(jnp.float32)[group]
    )
    return table.at[GATE_TABLE_BASE_ROW, :hc_mult3].set(hc_base.astype(jnp.float32))


def _sum(values: list[jax.Array]) -> jax.Array:
    total = values[0]
    for v in values[1:]:
        total = total + v
    return total


def _rows_at_sublane_zero(x: jax.Array) -> list[jax.Array]:
    """Each row of `x` as a (1, n) value rotated to sublane 0 of its own vreg.

    A plain row slice keeps its sublane, so every op between two rows of
    different sublanes pays a sublane rotate; rotating each row once up
    front leaves the ops on them rotate-free.
    """
    assert x.dtype == jnp.float32, x.dtype  # 8 sublanes per vreg
    tile = 8
    rows = []
    for k in range(x.shape[0]):
        base, off = k - k % tile, k % tile
        if off == 0 or base + tile > x.shape[0]:
            rows.append(x[k : k + 1])
        else:
            rows.append(pltpu.roll(x[base : base + tile], tile - off, 0)[0:1])
    return rows


def _sinkhorn_tokens_on_lanes(
    logits_t: jax.Array, hc_mult: int, eps: float, sinkhorn_repeat: int
) -> jax.Array:
    """``mhc_pre_gates``' softmax + Sinkhorn on (hc_mult**2, tb) logits.

    Each (i, j) entry is its own (1, tb) row with the tokens on lanes, so
    every row/column sum of the 20-step serial chain is plain VPU adds
    instead of a cross-lane move per step. Returns the same layout.
    """
    m = hc_mult
    tokens = logits_t.shape[1]
    # More than one lane tile of tokens: fold them onto sublanes, so each op of
    # the chain covers an entry in tokens / 1024 vregs instead of tokens / 128.
    lane_tiles = tokens // 128 if tokens > 128 and tokens % 128 == 0 else 1
    rows = [
        jnp.concatenate([r[:, t * 128 : (t + 1) * 128] for t in range(lane_tiles)])
        if lane_tiles > 1
        else r
        for r in _rows_at_sublane_zero(logits_t)
    ]
    c = [[rows[i * m + j] for j in range(m)] for i in range(m)]

    def col_norm(c):
        s = [_sum([c[i][j] for i in range(m)]) + eps for j in range(m)]
        return [[c[i][j] / s[j] for j in range(m)] for i in range(m)]

    # Row softmax (+ eps), then the first column normalization.
    soft = []
    for row in c:
        row_max = row[0]
        for v in row[1:]:
            row_max = jnp.maximum(row_max, v)
        e = [jnp.exp(v - row_max) for v in row]
        s = _sum(e)
        soft.append([v / s + eps for v in e])
    c = col_norm(soft)
    for _ in range(sinkhorn_repeat - 1):
        row_sums = [_sum(row) + eps for row in c]
        c = col_norm([[v / s for v in row] for row, s in zip(c, row_sums)])
    if lane_tiles > 1:
        c = [
            [
                jnp.concatenate([v[t : t + 1] for t in range(lane_tiles)], axis=1)
                for v in row
            ]
            for row in c
        ]
    return jnp.concatenate([v for row in c for v in row], axis=0)


def mhc_gates_in_block(
    mixes: jax.Array,
    sqrsum: jax.Array,
    gate_table_block: jax.Array,
    hc_mult: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``mhc_pre_gates`` inside a Pallas kernel, on one token block.

    ``mixes`` (tb, hc_mult3) f32 raw mix logits, ``sqrsum`` (tb, 1) f32,
    ``gate_table_block`` the (8, 128) ``gate_table`` value. Returns
    (pre_mix (tb, M), post_mix (tb, M), comb_mix (tb, M * M) row-major).
    """
    pre_mix, post_mix, comb_logits = mhc_gate_logits_in_block(
        mixes,
        sqrsum,
        gate_table_block,
        hc_mult,
        hidden_size,
        rms_eps,
        hc_pre_eps,
        hc_post_mult_value,
    )
    return (
        pre_mix,
        post_mix,
        comb_sinkhorn_in_block(comb_logits, hc_mult, hc_sinkhorn_eps, sinkhorn_repeat),
    )


def mhc_gate_logits_in_block(
    mixes: jax.Array,
    sqrsum: jax.Array,
    gate_table_block: jax.Array,
    hc_mult: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``mhc_gates_in_block`` up to the Sinkhorn: (pre_mix (tb, M),
    post_mix (tb, M), the comb logits (tb, M * M)), for
    ``comb_sinkhorn_in_block``."""
    m = hc_mult
    hc_mult3 = mixes.shape[1]
    scaled = mixes * jax.lax.rsqrt(sqrsum / (m * hidden_size) + rms_eps)
    logits = (
        scaled
        * gate_table_block[GATE_TABLE_SCALE_ROW : GATE_TABLE_SCALE_ROW + 1, :hc_mult3]
        + gate_table_block[GATE_TABLE_BASE_ROW : GATE_TABLE_BASE_ROW + 1, :hc_mult3]
    )
    pre_mix = jax.nn.sigmoid(logits[:, :m]) + hc_pre_eps
    post_mix = jax.nn.sigmoid(logits[:, m : 2 * m]) * hc_post_mult_value
    return pre_mix, post_mix, logits[:, 2 * m :]


def mhc_gate_logits_t(
    mixes_t: jax.Array,
    sqrsum: jax.Array,
    gate_table_block: jax.Array,
    hc_mult: int,
    hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``mhc_gate_logits_in_block`` on ``mixes_from_stack_t``'s (hc_mult3, tb)
    mixes: (pre_mix (tb, M), post_mix (tb, M), the comb logits (M * M, tb)
    with the tokens on lanes, for ``comb_sinkhorn_t``). The same ops per
    element, so bitwise the same values."""
    m = hc_mult
    hc_mult3, tokens = mixes_t.shape
    inv_rms = jax.lax.rsqrt(sqrsum / (m * hidden_size) + rms_eps)
    inv_rms_t = jnp.broadcast_to(inv_rms, (tokens, GATE_TABLE_SHAPE[1])).T[:1]
    table_t = gate_table_block.T
    scale_t = table_t[:hc_mult3, GATE_TABLE_SCALE_ROW : GATE_TABLE_SCALE_ROW + 1]
    base_t = table_t[:hc_mult3, GATE_TABLE_BASE_ROW : GATE_TABLE_BASE_ROW + 1]
    logits_t = mixes_t * inv_rms_t * scale_t + base_t
    gates = jnp.concatenate(
        [
            jax.nn.sigmoid(logits_t[:m]) + hc_pre_eps,
            jax.nn.sigmoid(logits_t[m : 2 * m]) * hc_post_mult_value,
        ]
    ).T
    return gates[:, :m], gates[:, m:], logits_t[2 * m :]


def comb_sinkhorn_t(
    comb_logits_t: jax.Array,
    hc_mult: int,
    hc_sinkhorn_eps: float,
    sinkhorn_repeat: int,
) -> jax.Array:
    """The comb mix (tb, M * M) row-major from its (M * M, tb) logits."""
    return _sinkhorn_tokens_on_lanes(
        comb_logits_t, hc_mult, hc_sinkhorn_eps, sinkhorn_repeat
    ).T


def comb_sinkhorn_in_block(
    comb_logits: jax.Array, hc_mult: int, hc_sinkhorn_eps: float, sinkhorn_repeat: int
) -> jax.Array:
    """The comb mix (tb, M * M) row-major from its logits, the Sinkhorn
    with the tokens on lanes."""
    return comb_sinkhorn_t(comb_logits.T, hc_mult, hc_sinkhorn_eps, sinkhorn_repeat)


def rms_norm_in_block(x_bf16: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """Weighted RMSNorm of a bf16 (tb, H) block, all in f32, cast once to bf16.

    Same rounding points as ``layers/adapter/ir_ops.py:rms_norm``, but not
    dispatched through ``ir_op_priority``: that knob does not reach it.
    """
    xf = x_bf16.astype(jnp.float32)
    variance = jnp.sum(xf * xf, axis=-1, keepdims=True) / xf.shape[-1]
    return (xf * jax.lax.rsqrt(variance + eps) * weight).astype(jnp.bfloat16)
