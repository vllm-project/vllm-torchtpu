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
"""Bitwise repacks of QSA prefill glue (default off; prefill steps only).

G2 RING-PRODUCER (VLLM_TPU_QSA_PREFILL_RING_PRODUCER): ``ring_producer`` writes
    the three gathers of ``qsa._indexer_updates``' ring update (non-SHIFT path)
    -- current group members ``raw[clip(chunk)]``, previous members
    ``ring[slot, members % rows]`` and the group's old position
    ``tags[slot, group_start % rows, 0]`` -- in one Pallas TensorCore kernel.
G2b (same key): ``value_shift`` computes ``compressed_pairs``' value gather
    ``keys[clip(local)]`` in one small Pallas kernel from 32-bit row images.
G3 EPI-FOLD (VLLM_TPU_QSA_PREFILL_EPI_FOLD): folds the union walk's
    ``lengths > 0`` mask inside its walked / served branches (``fold_mask``)
    and drops the zero-prefix route's redundant in-place mask.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental import envs

MIN_ROWS = 1024
_HI = 0xFFFF0000


def prefill_step(tokens: int, requests: int, max_query_len: int) -> bool:
    """True for prefill-sized steps: rows > slots * max_query_len and >= 1024."""
    return int(tokens) >= MIN_ROWS and int(tokens) > int(requests) * int(max_query_len)


def engaged(edit: str, message: str, *args) -> None:
    """Log one INFO line per traced use."""
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info("QSA GLUEB %s ENGAGED: " + message, edit, *args)


def ring_producer_applies(
    raw,
    ring,
    tags,
    ratio: int,
    prefill_rows: bool,
    *,
    update_shift: bool = False,
) -> bool:
    return bool(
        envs.VLLM_TPU_QSA_PREFILL_RING_PRODUCER
        and prefill_rows
        and not update_shift
        and ratio == 4
        and raw.ndim == 2
        and raw.dtype == jnp.bfloat16
        and raw.shape[1] == 128
        and len(raw) % 128 == 0
        and ring.ndim == 3
        and ring.dtype == jnp.bfloat16
        and ring.shape[1] == 8
        and ring.shape[2] == raw.shape[1]
        and tuple(tags.shape) == (ring.shape[0], ring.shape[1], 2)
    )


def value_shift_applies(keys, ratio: int, prefill_rows: bool) -> bool:
    return bool(
        envs.VLLM_TPU_QSA_PREFILL_RING_PRODUCER
        and prefill_rows
        and ratio == 4
        and keys.ndim == 2
        and keys.dtype == jnp.bfloat16
        and keys.shape[1] % 128 == 0
        and len(keys) % 128 == 0
    )


def epi_fold() -> bool:
    return bool(envs.VLLM_TPU_QSA_PREFILL_EPI_FOLD)


def fold_mask(live, x):
    """G3's inner mask (``where(live, x, 0)``), before final RNE."""
    return jnp.where(live, x, 0)


_PAD = 8
_HALF_BITS = 16


def _req_of(starts_ref, t, slots: int):
    c = jnp.int32(0)
    for k in range(1, slots + 1):
        c = c + (starts_ref[k] <= t).astype(jnp.int32)
    return jnp.minimum(c, slots - 1)


def _req_bounds(starts_ref, r, slots: int):
    imin, imax = jnp.int32(-(2**31)), jnp.int32(2**31 - 1)
    lo = jnp.where(r > 0, starts_ref[r], imin)
    hi = jnp.where(r < slots - 1, starts_ref[jnp.minimum(r + 1, slots)], imax)
    return lo, hi


def _row_image(src_ref, ru_ref, tokens: int):
    """32-bit image (bits << 16) of ``src[clip(x, 0, tokens - 1)]``."""
    lanes = src_ref.shape[1]
    chunk = 128

    def body(k, carry):
        r0 = pl.multiple_of(k * chunk, chunk)
        x = src_ref[pl.ds(r0, chunk), :].astype(jnp.float32)
        ru_ref[pl.ds(r0 + _PAD, chunk), :] = lax.bitcast_convert_type(x, jnp.uint32)
        return carry

    lax.fori_loop(0, tokens // chunk, body, 0)
    head = ru_ref[pl.ds(_PAD, 8), :]
    ru_ref[pl.ds(0, _PAD), :] = jnp.broadcast_to(head[0:1], (_PAD, lanes))
    tail = ru_ref[pl.ds(tokens, 8), :]
    ru_ref[pl.ds(tokens + _PAD, _PAD), :] = jnp.broadcast_to(tail[7:8], (_PAD, lanes))


def _views(ru_ref, t0, bt: int, ds):
    """Shifted 32-bit row image views for offsets ``d`` in ``ds`` (``|d| <= 8``)."""
    base = pl.multiple_of(t0 + _PAD - 8, 8)
    win = ru_ref[pl.ds(base, bt + 16), :]
    out = {}
    for d in ds:
        sh = (bt + 16 - (8 + d)) % (bt + 16)
        out[d] = (pltpu.roll(win, sh, 0) if sh else win)[:bt]
    return out


def _pack(lo, hi):
    """Pack two row images into one 32-bit word (low half = lo, high half = hi)."""
    return (lo >> _HALF_BITS) | (hi & jnp.uint32(_HI))


def _per_request(starts_ref, ctx_ref, t0, tv, slots: int, body, init, axis=0):
    """Fold ``body(r, mask, logical, carry)`` over requests overlapping block."""
    r_lo = _req_of(starts_ref, t0, slots)
    r_hi = _req_of(starts_ref, t0 + tv.shape[axis] - 1, slots)

    def step(r, carry):
        lo, hi = _req_bounds(starts_ref, r, slots)
        m = (tv >= lo) & (tv < hi)
        logical = ctx_ref[r] + tv - starts_ref[r]
        return body(r, m, logical, carry)

    return lax.fori_loop(r_lo, r_hi + 1, step, init)


def _ring_producer_kernel(
    starts_ref,
    ctx_ref,
    slot_ref,
    tags_ref,
    raw_ref,
    ring_ref,
    cur_ref,
    prev_ref,
    old_ref,
    ru_ref,
    rw_ref,
    cst_ref,
    pst_ref,
    *,
    tokens,
    slots,
    bt,
    rows,
):
    i = pl.program_id(0)
    lanes = raw_ref.shape[1]

    @pl.when(i == 0)
    def _prologue():
        _row_image(raw_ref, ru_ref, tokens)
        rw_ref[...] = pltpu.bitcast(ring_ref[...], jnp.uint32)
        tl = lax.broadcasted_iota(
            jnp.int32, old_ref.shape, 0
        ) * 128 + lax.broadcasted_iota(jnp.int32, old_ref.shape, 1)
        out = jnp.zeros(old_ref.shape, jnp.int32)
        for r in range(slots):
            lo, hi = _req_bounds(starts_ref, jnp.int32(r), slots)
            m = (tl >= lo) & (tl < hi)
            logical = ctx_ref[r] + tl - starts_ref[r]
            s = slot_ref[r]
            out = jnp.where(
                m, jnp.where((logical & 4) == 0, tags_ref[s], tags_ref[slots + s]), out
            )
        old_ref[...] = out

    t0 = pl.multiple_of(i * bt, bt)
    tv = t0 + lax.broadcasted_iota(jnp.int32, (bt, lanes), 0)

    def body(r, m, logical, carry):
        phase, qlo, qhi = carry
        w = slot_ref[r] * (rows // 2)
        h0 = (logical & 4) == 0
        phase = jnp.where(m, logical & 3, phase)
        qlo = jnp.where(
            m, jnp.where(h0, rw_ref[pl.ds(w, 1), :], rw_ref[pl.ds(w + 2, 1), :]), qlo
        )
        qhi = jnp.where(
            m,
            jnp.where(h0, rw_ref[pl.ds(w + 1, 1), :], rw_ref[pl.ds(w + 3, 1), :]),
            qhi,
        )
        return phase, qlo, qhi

    zeros_u = jnp.zeros((bt, lanes), jnp.uint32)
    phase, qlo, qhi = _per_request(
        starts_ref,
        ctx_ref,
        t0,
        tv,
        slots,
        body,
        (jnp.zeros((bt, lanes), jnp.int32), zeros_u, zeros_u),
    )
    v = _views(ru_ref, t0, bt, range(-3, 4))
    pair = {d: _pack(v[d], v[d + 1]) for d in range(-3, 3)}
    clo, chi = pair[0], pair[2]
    for p in range(1, 4):
        clo = jnp.where(phase == p, pair[-p], clo)
        chi = jnp.where(phase == p, pair[2 - p], chi)

    cst_ref[pl.ds(0, bt, stride=2), :] = clo
    cst_ref[pl.ds(1, bt, stride=2), :] = chi
    pst_ref[pl.ds(0, bt, stride=2), :] = qlo
    pst_ref[pl.ds(1, bt, stride=2), :] = qhi
    cur_ref[...] = pltpu.bitcast(cst_ref[...], jnp.bfloat16)
    prev_ref[...] = pltpu.bitcast(pst_ref[...], jnp.bfloat16)


def _block_tokens(tokens: int) -> int:
    for bt in (256, 128):
        if tokens % bt == 0:
            return bt
    raise ValueError("GLUEB kernels: tokens must be a multiple of 128")


def ring_producer(raw, ring, tags, starts, context, safe_slots):
    """Compute ``(current [T, 4, D], previous [T, 4, D], old_position [T])``."""
    tokens, lanes = raw.shape
    slots, rows = ring.shape[0], ring.shape[1]
    bt = _block_tokens(tokens)
    kernel = functools.partial(
        _ring_producer_kernel, tokens=tokens, slots=slots, bt=bt, rows=rows
    )
    member_shape = (4 * tokens, lanes)
    member_block = (4 * bt, lanes)
    tag_pick = jnp.concatenate([tags[:, 0, 0], tags[:, 4, 0]]).astype(jnp.int32)
    cur, prev, old = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(tokens // bt,),
            in_specs=[
                pl.BlockSpec((tokens, lanes), lambda i, *_: (0, 0)),
                pl.BlockSpec((slots * rows, lanes), lambda i, *_: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec(member_block, lambda i, *_: (i, 0)),
                pl.BlockSpec(member_block, lambda i, *_: (i, 0)),
                pl.BlockSpec((tokens // 128, 128), lambda i, *_: (0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((tokens + 2 * _PAD, lanes), jnp.uint32),
                pltpu.VMEM((slots * rows // 2, lanes), jnp.uint32),
                pltpu.VMEM((2 * bt, lanes), jnp.uint32),
                pltpu.VMEM((2 * bt, lanes), jnp.uint32),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(member_shape, jnp.bfloat16),
            jax.ShapeDtypeStruct(member_shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((tokens // 128, 128), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024
        ),
        name="q38_glueb_ring_producer",
    )(
        starts.astype(jnp.int32),
        context.astype(jnp.int32),
        safe_slots.astype(jnp.int32),
        tag_pick,
        raw,
        ring.reshape(slots * rows, lanes),
    )
    return (
        cur.reshape(tokens, 4, lanes),
        prev.reshape(tokens, 4, lanes),
        old.reshape(tokens),
    )


def _value_shift_kernel(
    starts_ref, ctx_ref, keys_ref, out_ref, ru_ref, *, tokens, slots, bt
):
    i = pl.program_id(0)
    lanes = keys_ref.shape[1]

    @pl.when(i == 0)
    def _prologue():
        _row_image(keys_ref, ru_ref, tokens)

    t0 = pl.multiple_of(i * bt, bt)
    tv = t0 + lax.broadcasted_iota(jnp.int32, (bt, lanes), 0)

    def body(r, m, logical, r8):
        return jnp.where(m, logical & 7, r8)

    r8 = _per_request(
        starts_ref, ctx_ref, t0, tv, slots, body, jnp.zeros((bt, lanes), jnp.int32)
    )
    v = _views(ru_ref, t0, bt, range(-4, 8))
    word = _pack(v[3], v[7])
    for r in range(1, 8):
        word = jnp.where(r8 == r, _pack(v[3 - r], v[7 - r]), word)
    out_ref[...] = pltpu.bitcast(word, jnp.bfloat16)


G2B_FORM = "tmin"


def _value_shift_t_kernel(
    starts_ref, ctx_ref, kt_ref, out_ref, ru_ref, *, tokens, slots, bt
):
    """G2b on ``keys.T`` (``[D, T]``, tokens along lanes)."""
    i = pl.program_id(0)
    feats = kt_ref.shape[0]
    lp = 128

    @pl.when(i == 0)
    def _prologue():
        def body(k, carry):
            c0 = pl.multiple_of(k * 128, 128)
            x = kt_ref[:, pl.ds(c0, 128)].astype(jnp.float32)
            ru_ref[:, pl.ds(c0 + lp, 128)] = lax.bitcast_convert_type(x, jnp.uint32)
            return carry

        lax.fori_loop(0, tokens // 128, body, 0)
        head = ru_ref[:, pl.ds(lp, 128)]
        ru_ref[:, pl.ds(0, lp)] = jnp.broadcast_to(head[:, 0:1], (feats, lp))
        tail = ru_ref[:, pl.ds(tokens, 128)]
        ru_ref[:, pl.ds(tokens + lp, lp)] = jnp.broadcast_to(
            tail[:, 127:128], (feats, lp)
        )

    t0 = pl.multiple_of(i * bt, bt)
    tv = t0 + lax.broadcasted_iota(jnp.int32, (feats, bt), 1)

    def body(r, m, logical, r8):
        return jnp.where(m, logical & 7, r8)

    r8 = _per_request(
        starts_ref,
        ctx_ref,
        t0,
        tv,
        slots,
        body,
        jnp.zeros((feats, bt), jnp.int32),
        axis=1,
    )
    win = ru_ref[:, pl.ds(t0, bt + 2 * lp)]
    wn = bt + 2 * lp
    v = {}
    for d in range(-4, 8):
        sh = (wn - d) % wn
        v[d] = (pltpu.roll(win, sh, 1) if sh else win)[:, lp : lp + bt]
    word = _pack(v[3], v[7])
    for r in range(1, 8):
        word = jnp.where(r8 == r, _pack(v[3 - r], v[7 - r]), word)
    out_ref[...] = pltpu.bitcast(word.T, jnp.bfloat16)


def value_shift(keys, starts, context):
    """Compute ``compressed_pairs`` values ``keys[clip(local)]`` (``[T, 2, D]``)."""
    if G2B_FORM == "tmin":
        return _value_shift_t(keys, starts, context)
    return _value_shift_rows(keys, starts, context)


def _value_shift_rows(keys, starts, context):
    tokens, lanes = keys.shape
    slots = len(context)
    bt = _block_tokens(tokens)
    out = pl.pallas_call(
        functools.partial(_value_shift_kernel, tokens=tokens, slots=slots, bt=bt),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(tokens // bt,),
            in_specs=[pl.BlockSpec((tokens, lanes), lambda i, *_: (0, 0))],
            out_specs=pl.BlockSpec((2 * bt, lanes), lambda i, *_: (i, 0)),
            scratch_shapes=[pltpu.VMEM((tokens + 2 * _PAD, lanes), jnp.uint32)],
        ),
        out_shape=jax.ShapeDtypeStruct((2 * tokens, lanes), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024
        ),
        name="q38_glueb_value_shift",
    )(starts.astype(jnp.int32), context.astype(jnp.int32), keys)
    return out.reshape(tokens, 2, lanes)


def _value_shift_t(keys, starts, context):
    tokens, feats = keys.shape
    slots = len(context)
    bt = _block_tokens(tokens)
    out = pl.pallas_call(
        functools.partial(_value_shift_t_kernel, tokens=tokens, slots=slots, bt=bt),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(tokens // bt,),
            in_specs=[pl.BlockSpec((feats, tokens), lambda i, *_: (0, 0))],
            out_specs=pl.BlockSpec((2 * bt, feats), lambda i, *_: (i, 0)),
            scratch_shapes=[pltpu.VMEM((feats, tokens + 256), jnp.uint32)],
        ),
        out_shape=jax.ShapeDtypeStruct((2 * tokens, feats), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024
        ),
        name="q38_glueb_value_shift",
    )(starts.astype(jnp.int32), context.astype(jnp.int32), keys.T)
    return out.reshape(tokens, 2, feats)
