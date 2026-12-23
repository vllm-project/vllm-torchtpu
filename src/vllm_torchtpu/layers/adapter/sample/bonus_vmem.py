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
"""TPU_SAMPLER_BONUS_VMEM_KERNEL: the keyed bonus sample of one vocab row
(`rejection_sampler.sample_bonus` with top-p, no top-k) in one Pallas call.

XLA runs the one-row sample as a chain of fusions over ``[1, vocab]``
operands laid out one row per (8, 128) tile, so every elementwise pass
(probabilities, mask, the keyed Gumbel noise, the argmax) touches 8x the
row's data, with a launch gap between links. Here the row is a dense
``[vocab / 128, 128]`` slab in VMEM and the passes run back to back:

  1. ``scaled = bf16(f32(logits) / t)`` and
     ``probs = bf16(exp(f32(scaled) - max) * (1 / sum))`` (``max`` and
     ``sum``, the softmax's reductions, come from XLA);
  2. the 17-step bf16 top-p threshold search in XLA's reduce order
     (`topp_vmem._kernel_1row`);
  3. ``where(probs >= thr, scaled, -1e12)``, the keyed uniforms
     (`rejection_sampler.keyed_uniform`), ``-log(-log(u))``, the greedy
     select and a lowest-index argmax.

Every step is elementwise on the same values with the same f32/bf16 ops
(Mosaic's exp, log and f32 divide give XLA's bits; checked on v7x), the
search keeps XLA's sum order, and a lowest-index argmax does not depend on
the order it visits the values: the same token bit for bit.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.layers.adapter.sample import topp_vmem

LANES = 128
CHUNK = 16  # rows per step: one bf16 vreg tile
MASKED_LOGIT = -1e12  # top_k_top_p.MASKED_LOGIT_VALUE
_TINY = float(np.finfo(np.float32).tiny)
_EPS = float(np.finfo(np.float32).eps)
# rejection_sampler.keyed_uniform's hash (top_p_sample.ID_MULT, HASH_MULTS).
_ID_MULT = -2048144789
_HASH_MULTS = (0x7FEB352D, -2073254261)
_INT_MAX = 2**31 - 1
# Scalar operands, one row per bonus row.
F_TEMP, F_TOP_P, F_MAX, F_INV_SUM = range(4)
I_KEY, I_GREEDY, I_TOP_P = range(3)


# Rows per call: the window search keeps every row's thresholds in one vreg.
MAX_ROWS = 2


def order_known(rows: int, vocab: int) -> bool:
    """Whether ``rows`` fit one call and the served search for them runs
    `topp_vmem`'s kernel, whose order this kernel keeps
    (`top_k_top_p._topp_vmem_applies`)."""
    return (
        rows <= MAX_ROWS
        and rows in topp_vmem.SERVE_ROWS
        and topp_vmem.xla_order_known(rows, vocab)
    )


def slab_rows(vocab: int) -> int:
    """Rows of the ``[rows, 128]`` slab: the one-row search's tiles."""
    ntiles = topp_vmem.one_row_tiles(vocab)
    if ntiles is None:
        raise ValueError(f"no XLA reduce order for a one-row bf16 search over {vocab}")
    return 8 * ntiles


def _sra(x, n: int):
    return lax.shift_right_arithmetic(x, jnp.int32(n))


def keyed_uniform(ids, key):
    """`rejection_sampler.keyed_uniform` (int32 wrapping multiplies,
    arithmetic shifts then masks, as the torch ops run)."""
    x = ids * jnp.int32(_ID_MULT) + key
    x = x ^ (_sra(x, 16) & 0xFFFF)
    x = x * jnp.int32(_HASH_MULTS[0])
    x = x ^ (_sra(x, 15) & 0x1FFFF)
    x = x * jnp.int32(_HASH_MULTS[1])
    x = x ^ (_sra(x, 16) & 0xFFFF)
    return (_sra(x, 8) & 0xFFFFFF).astype(jnp.float32) * jnp.float32(1.0 / 16777216.0)


def _order_key(v):
    """int32 key whose order is torch.argmax's on f32 ``v``: -0 == +0, NaN
    above everything and equal to every NaN."""
    b = lax.bitcast_convert_type(v + jnp.float32(0.0), jnp.int32)  # -0 -> +0
    k = b ^ (_sra(b, 31) & jnp.int32(_INT_MAX))
    return jnp.where(v != v, jnp.int32(_INT_MAX), k)


def _kernel(
    f_ref, i_ref, x_ref, o_ref, scaled_ref, packed_ref, p_ref, thr_ref, *, vocab, unroll
):
    n, rows, _ = x_ref.shape
    nchunks = rows // CHUNK

    def ids_of(c):
        row = lax.broadcasted_iota(jnp.int32, (CHUNK, LANES), 0) + c * CHUNK
        return row * LANES + lax.broadcasted_iota(jnp.int32, (CHUNK, LANES), 1)

    def rows_of(c):
        return pl.ds(pl.multiple_of(c * CHUNK, CHUNK), CHUNK)

    for r in range(n):
        t = f_ref[r, F_TEMP]
        m = f_ref[r, F_MAX]
        inv = f_ref[r, F_INV_SUM]

        def probs_pass(c, carry, r=r, t=t, m=m, inv=inv):
            rs = rows_of(c)
            scaled = (x_ref[r, rs, :].astype(jnp.float32) / t).astype(jnp.bfloat16)
            scaled_ref[r, rs, :] = scaled
            e = jnp.exp(scaled.astype(jnp.float32) - m)
            probs = (e * inv).astype(jnp.bfloat16)
            pf = jnp.where(ids_of(c) < vocab, probs.astype(jnp.float32), 0.0)
            hi = lax.bitcast_convert_type(pf, jnp.uint32) >> 16
            packed_ref[r, rs, :] = hi * jnp.uint32(0x10001)  # topp_vmem.pack_rows
            return carry

        lax.fori_loop(0, nchunks, probs_pass, 0, unroll=unroll)
        p_ref[r : r + 1, :] = jnp.full((1, LANES), f_ref[r, F_TOP_P], jnp.float32)

    if n == 1:
        topp_vmem._kernel_1row(
            p_ref,
            packed_ref.at[0],
            thr_ref,
            ntiles=rows // 8,
            **topp_vmem.ONE_ROW_DEFAULTS,
        )
    else:
        p = p_ref[...]
        win = topp_vmem.window_tiles(n, vocab)
        thr_ref[...] = topp_vmem.spec_search(
            (n, LANES),
            lambda thrs: [
                mass < p
                for mass in _masses_window(packed_ref, thrs, vocab // LANES, win)
            ],
            _window_depth(n),
        )
    masked_logit = jnp.float32(jnp.bfloat16(MASKED_LOGIT))

    for r in range(n):
        key = i_ref[r, I_KEY]
        greedy = i_ref[r, I_GREEDY] != 0
        apply_top_p = i_ref[r, I_TOP_P] != 0
        thr = thr_ref[r : r + 1, :]

        def sample_pass(
            c, carry, r=r, key=key, greedy=greedy, apply_top_p=apply_top_p, thr=thr
        ):
            best, best_id = carry
            rs = rows_of(c)
            ids = ids_of(c)
            scaled = scaled_ref[r, rs, :].astype(jnp.float32)
            probs = lax.bitcast_convert_type(packed_ref[r, rs, :] << 16, jnp.float32)
            topp = jnp.where(probs >= thr, scaled, masked_logit)
            masked = jnp.where(apply_top_p, topp, scaled)
            u = jnp.clip(keyed_uniform(ids, key), _TINY, 1.0 - _EPS)
            noisy = masked + (-jnp.log(-jnp.log(u)))
            final = jnp.where(greedy, x_ref[r, rs, :].astype(jnp.float32), noisy)
            k = jnp.where(ids < vocab, _order_key(final), jnp.int32(-_INT_MAX - 1))
            take = k > best  # ascending ids per position: ties keep the first
            return jnp.where(take, k, best), jnp.where(take, ids, best_id)

        init = (
            jnp.full((CHUNK, LANES), -_INT_MAX - 1, jnp.int32),
            jnp.zeros((CHUNK, LANES), jnp.int32),
        )
        best, best_id = lax.fori_loop(0, nchunks, sample_pass, init, unroll=unroll)
        top = jnp.max(best)
        token = jnp.min(jnp.where(best == top, best_id, jnp.int32(_INT_MAX)))
        o_ref[r, :, :] = jnp.full((8, LANES), token, jnp.int32)


def _window_depth(n: int) -> int:
    """Search steps per pass when ``n`` rows share one vreg of 16
    threshold slots: ``2**depth - 1`` thresholds per row."""
    return (16 // n + 1).bit_length() - 1


def _masses_window(x_ref, thrs, ntiles: int, win: int):
    """`topp_vmem._masses`' multi-row order (packed bf16 adds) for rows held
    as slabs (``x_ref`` [n, rows, 128] `pack_rows` words, tile ``k`` = slab
    row ``k``). Every (row, threshold) chain runs in its own half of a
    sublane, on its row's tile broadcast there, so all of them share one
    vreg. Per chain the same adds in the same order: windows of ``win``
    tiles each summed in ascending order from its first tile, the windows'
    partials folded in order, then `topp_vmem._lane_reduce`. ``thrs``: f32
    ``[n, 128]`` per threshold (row ``r`` in sublane ``r``); masses alike."""
    n = x_ref.shape[0]
    nt = len(thrs)
    per = 16 // n
    if nt > per:
        raise ValueError(f"{nt} thresholds for {n} rows: at most {per} per row")
    sub = lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
    slots = [None] * 16
    for r in range(n):
        for i in range(per):
            t = thrs[min(i, nt - 1)][r : r + 1, :]
            slots[r * per + i] = jnp.broadcast_to(t, (8, LANES))
    hi, lo = slots[0], slots[1]
    for s_ in range(1, 8):
        hi = jnp.where(sub == s_, slots[2 * s_], hi)
        lo = jnp.where(sub == s_, slots[2 * s_ + 1], lo)
    words = topp_vmem._bf16_ceil_bits(hi) | (topp_vmem._bf16_ceil_bits(lo) >> 16)
    ts = pltpu.bitcast(words, jnp.bfloat16)
    row_of_sub = sub // (8 // n)  # sublane s holds slots 2s, 2s+1: row (2s) // per

    def load(k):
        x = jnp.broadcast_to(x_ref[0, pl.ds(k, 1), :], (8, LANES))
        for r in range(1, n):
            xr = jnp.broadcast_to(x_ref[r, pl.ds(k, 1), :], (8, LANES))
            x = jnp.where(row_of_sub == r, xr, x)
        return pltpu.bitcast(x, jnp.bfloat16)

    def sel(x):
        return jnp.where(x >= ts, x, jnp.zeros_like(x))

    starts = list(range(0, ntiles, win))
    lens = [min(win, ntiles - st) for st in starts]
    accs = tuple(sel(load(st)) for st in starts)

    def body(ws):
        def f(i, accs):
            accs = list(accs)
            for w in ws:
                accs[w] = accs[w] + sel(load(starts[w] + i))
            return tuple(accs)

        return f

    short = min(lens)
    accs = lax.fori_loop(1, short, body(range(len(starts))), accs, unroll=8)
    longer = [w for w in range(len(starts)) if lens[w] > short]
    if longer:
        accs = lax.fori_loop(short, max(lens), body(longer), accs)
    total = accs[0]
    for w in range(1, len(starts)):
        total = total + accs[w]
    halves = [topp_vmem._lane_reduce(h)[:, :1] for h in topp_vmem._unpack_halves(total)]
    out = []
    for i in range(nt):
        cols = []
        for r in range(n):
            slot = r * per + i
            cols.append(halves[slot % 2][slot // 2 : slot // 2 + 1])
        m = cols[0] if n == 1 else jnp.concatenate(cols, axis=0)
        out.append(jnp.broadcast_to(m, (n, LANES)))
    return out


def bonus_sample(
    slab: jax.Array,
    fscal: jax.Array,
    iscal: jax.Array,
    *,
    vocab: int,
    unroll: int = 2,
    interpret: bool = False,
) -> jax.Array:
    """int32 ``[n]`` tokens of ``n`` bonus rows.

    slab: bf16 ``[n, slab_rows(vocab), 128]``, each row's logits in vocab
    order (values past ``vocab`` are ignored). fscal: f32 ``[n, 4]``
    (temperature as f32, top_p, the scaled logits' max as f32, 1 / the
    softmax's f32 sum). iscal: int32 ``[n, 3]`` (`STREAM_BONUS` key, greedy
    flag, top-p flag). The top-p search keeps the order `topp_vmem` serves
    for ``n`` rows (`order_known`)."""
    n, rows, lanes = slab.shape
    if lanes != LANES or rows != slab_rows(vocab) or slab.dtype != jnp.bfloat16:
        raise ValueError(f"bonus slab {slab.shape} {slab.dtype} for vocab {vocab}")
    if not order_known(n, vocab):
        raise ValueError(f"no served top-p order for {n} bf16 rows of {vocab}")
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = pl.pallas_call(
        functools.partial(_kernel, vocab=vocab, unroll=unroll),
        in_specs=[smem, smem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((n, 8, LANES), jnp.int32),
        scratch_shapes=[
            pltpu.VMEM((n, rows, LANES), jnp.bfloat16),
            pltpu.VMEM((n, rows, LANES), jnp.uint32),
            pltpu.VMEM((n, LANES), jnp.float32),
            pltpu.VMEM((n, LANES), jnp.float32),
        ],
        # The slab, its packed copy and the bf16 scratch plus 2 MiB (3 MiB
        # compiles at 2 rows). Without a limit the call takes the default
        # scoped VMEM, which XLA then cannot use to keep the drafter's weight
        # prefetches live across the call.
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=n * rows * LANES * (2 + 4 + 2) + (2 << 20)
        ),
        interpret=interpret,
    )(fscal, iscal, slab)
    return out[:, 0, 0]
