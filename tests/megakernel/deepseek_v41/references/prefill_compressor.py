# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/prefill_compressor.py``: publications and a whole window."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels import compressor as cp
from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    dot_f32,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.prefill_compressor import (
    BF16,
    F32,
    KEY_FIELDS,
    LANES,
    RECORD_ROWS,
    RING_ROWS,
    SCALE_ROW,
    SLOTS,
    PrefillCompressorSpec,
)

from . import compressor as compressor_ref
from . import xla_forms as xla_forms_ref


def _bf16_round(x):
    """BF16 rounding kept by XLA (an astype pair is dropped by excess precision)."""
    return lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)


def reference_key_norm(x, weight, eps):
    """``xla_forms.native_rms_norm`` over 128 lanes in plain JAX (the stock
    index-key norm)."""
    return xla_forms_ref.reference_rms_norm(jnp.asarray(x).astype(F32), weight, eps)


def reference_publication(resid, pre, weight, eps, rows: int | None = None):
    """Layer 20's publication input in plain JAX (the kernel's forms):
    ``resid`` BF16 [n, 4 * hidden] copy-major, ``pre`` FP32 [n, 4],
    ``weight`` BF16 [hidden] -> BF16 [n, hidden]; ``rows``: the stock
    norm's row count (default ``n``)."""
    n, hidden = resid.shape[0], resid.shape[1] // 4
    rows = n if rows is None else rows
    x = jnp.asarray(resid).reshape(n, 4, hidden).astype(F32)
    pre = jnp.asarray(pre, F32)
    c = [_bf16_round(x[:, k] * pre[:, k : k + 1]) for k in range(4)]
    values = _bf16_round((c[0] + c[1]) + (c[2] + c[3]))
    return xla_forms_ref.reference_rms_norm(values, jnp.asarray(weight), eps, rows)


def reference_window(
    spec: PrefillCompressorSpec,
    window,
    x,
    rope,
    weight,
    norms,
    wk,
    key_pool,
    scale_pool,
    blocks,
    ring_states=None,
    ring_base=None,
):
    """Expected outputs of every rank (one copy) for ``window`` (a
    ``prefill_plan.Window``): ``x`` [W, hidden], ``rope`` [W, 64] at group
    positions, ``weight`` [hidden, width], ``norms`` [16, 512], ``wk`` [512,
    128]; ``ring_states`` FP32 [records, 1024] and ``ring_base`` [16] (ratio 2);
    ``blocks`` [16, block_columns]; the pools as passed to the kernel."""
    r, w_rows = spec.ratio, spec.window
    positions = window.positions()
    slots = window.row_slots()
    cspec = cp.CompressorSpec(rows=w_rows, ratio=r, hidden=spec.hidden, eps=spec.eps)
    product = np.concatenate(
        [
            np.asarray(
                dot_f32(jnp.asarray(x[i : i + 128], BF16), jnp.asarray(weight, BF16))
            )
            for i in range(0, w_rows, 128)
        ]
    )
    ref = compressor_ref.reference(
        cspec,
        x,
        weight,
        norms,
        wk,
        rope,
        jnp.asarray(positions),
        jnp.asarray(slots),
        None if ring_states is None else jnp.asarray(ring_states),
        None if ring_base is None else jnp.asarray(ring_base),
        key_norm=reference_key_norm,
    )
    return window_outputs(
        spec,
        window,
        np.asarray(ref["words"]),
        np.asarray(ref["scales"])[:, 0],
        np.asarray(ref["keys"]),
        np.asarray(product),
        key_pool,
        scale_pool,
        blocks,
    )


def window_outputs(
    spec: PrefillCompressorSpec,
    window,
    words,
    scales,
    keys,
    product,
    key_pool,
    scale_pool,
    blocks,
):
    """Every rank's outputs (one copy) for ``window`` from the per-row
    results: ``words`` int32 [W, 128] and ``scales`` FP32 [W] (the records of
    the emitting rows), ``keys`` int32 [33, W] (index-key fields), ``product``
    FP32 [W, width] (the ring rows, ratio 2); the pools as passed to the
    kernel."""
    r, w_rows = spec.ratio, spec.window
    emits = np.zeros(w_rows, bool)
    for k, piece in enumerate(window.pieces):
        offset = window.offsets[k]
        for i in range(piece.length):
            p = piece.start + i
            emits[offset + i] = (p + 1) % r == 0 and p >= piece.first_emitting
    win_rec = np.zeros((spec.slots, LANES), np.int32)
    xp = np.zeros((spec.slots, LANES), np.int32)
    for w in np.nonzero(emits)[0]:
        j = w // r
        win_rec[j] = words[w]
        xp[j, :KEY_FIELDS] = keys[:KEY_FIELDS, w]
        xp[j, SCALE_ROW] = np.float32(scales[w]).view(np.int32)
    desc = window.descriptor()
    field = {n: i for i, n in enumerate(spec.fields)}
    win_key = np.zeros((spec.key_pages, spec.key_rows, LANES), np.int32)
    parts, page_ids = spec.parts, spec.page_ids
    key_pool = np.asarray(key_pool)
    scale_pool = np.asarray(scale_pool, np.float32).reshape(-1)
    for k in range(len(window.pieces)):
        lo, hi = desc[field[f"lo{r}"], k], desc[field[f"hi{r}"], k]
        shift = desc[field[f"shift{r}"], k]
        pg, pn, pb = (desc[field[f"{n}{r}"], k] for n in ("pg", "pn", "pb"))
        for m in range(pn):
            pagebuf = np.zeros((spec.key_rows, LANES), np.int32)
            block = blocks[k, pg + m]
            if m == 0 and lo % page_ids:
                base = block * spec.key_stride + spec.key_offset
                pagebuf[: KEY_FIELDS * parts] = key_pool[
                    base : base + KEY_FIELDS * parts
                ]
                s0 = block * spec.rec_stride + spec.rec_offset
                for h in range(parts):
                    pagebuf[KEY_FIELDS * parts + h] = scale_pool[
                        s0 + h * LANES : s0 + (h + 1) * LANES
                    ].view(np.int32)
            for h in range(parts):
                ids = (pg + m) * page_ids + h * LANES + np.arange(LANES)
                in_window = (ids >= lo) & (ids < hi)
                keep = ids < lo
                rows = [f * parts + h for f in range(KEY_FIELDS)] + [
                    KEY_FIELDS * parts + h
                ]
                src = np.zeros((KEY_FIELDS + 1, LANES), np.int32)
                sl = np.clip(ids - shift, 0, spec.slots - 1)
                src[:, :] = xp[sl, : KEY_FIELDS + 1].T
                old = pagebuf[rows]
                pagebuf[rows] = np.where(in_window, src, np.where(keep, old, 0))
            win_key[pb + m] = pagebuf
    out = {
        "win_rec": win_rec,
        "win_rec_scale": xp[:, SCALE_ROW].view(np.float32).reshape(-1, LANES),
        "xp_key": xp,
        "win_key": win_key,
    }
    if r == 2:
        win_ring = np.zeros((SLOTS, RING_ROWS, RECORD_ROWS, LANES), np.float32)
        for k, piece in enumerate(window.pieces):
            offset = window.offsets[k]
            for p in range(piece.ring_first, piece.end):
                win_ring[k, p % RING_ROWS] = product[offset + p - piece.start].reshape(
                    RECORD_ROWS, LANES
                )
        out["win_ring"] = win_ring
    return out
