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
"""Write Qwen3.8 GDN verify checkpoints into the unified pool with manual DMAs.

`scatter_gdn_ckpts_fast` has the contract of `qwen38_gdn_state.scatter_gdn_ckpts`
but writes only the bytes that change: per checkpoint the 384 rows of the f32
recurrent state and the 16 conv rows after them (any kernel block size), into the
aliased pool (HBM refs, no BlockSpec windows), through a ring of VMEM
staging buffers so several copies are in flight. The region adapters instead
rewrite whole 512-token manager blocks once per region (full-write rule).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_gdn_pool import (  # noqa: E501
    CONV_ROWS,
    SSM_BLOCKS,
    SSM_ROWS,
    pool_rows,
)

from .qwen38_gdn_state import Qwen38GdnPoolLayout

RING = 4
# Deep prefetch for large calls (j-0158b3f2, 64 rows = 192 checkpoints: 132.6 -> 63.3 us
# at ring 12 /
# prefetch 6); at <= 32 rows it buys nothing, so small calls keep ring 4 / prefetch 1. A
# load-in-flight
# depth close to the ring starves the pool writes (prefetch = ring - 2 lost at every
# size).
AUTO_MIN_CKPTS = 144
AUTO_RING, AUTO_PREFETCH = 12, 6
# VLLM_TPU_MK_SCATTER_DEEP: the whole-step call scatters 33 GDN layers' checkpoints
# (132 at 4 rows, 528 at 16). j-eaee59c4 (NL 33): 4 rows r4/p1 96 us -> r16/p12 46;
# 16 rows r12/p6 156 -> r16/p12 140. Deep ring from 64 checkpoints.
DEEP_MIN_CKPTS, DEEP_RING, DEEP_PREFETCH = 64, 16, 12


def _store_typed(ref: Any, vals: Any, interpret: bool) -> None:
    """f32 `vals` (row-major, 128 lanes) -> whole FP8 byte ref `[rows, 1, 4, 256]`."""
    if interpret:
        rows, _, pack, lanes = ref.shape
        words = vals.reshape(-1, lanes)
        ref[...] = pltpu.bitcast(words, ref.dtype).reshape(ref.shape)
        return
    view = ref.bitcast(jnp.float32)
    view.reshape(-1, vals.shape[-1])[...] = vals


def scatter_gdn_ckpts_fast(
    pool: Any,
    conv_ckpt: Any,
    rec_ckpt: Any,
    write_blocks: Any,
    *,
    layout: Qwen38GdnPoolLayout,
    interpret: bool = False,
    ring: int | None = None,
    prefetch: int | None = None,
) -> Any:
    """Same contract as `scatter_gdn_ckpts` (per-rank arrays); returns the pool.

    `ring` staging slots: checkpoints `i + 1 .. i + prefetch` are loaded while `i` is
    converted, and up to `ring` pool writes are in flight (`prefetch < ring`; 1 keeps
    one
    load in flight, which leaves each step waiting on its own load's latency). Unset:
    ring 4 /
    prefetch 1 below `AUTO_MIN_CKPTS` checkpoints, `AUTO_RING` / `AUTO_PREFETCH` from
    there. Checkpoints addressed to the
    null block 0 (rows with no request, every row of a shadow call) are not
    written, as the stock pooled GDN kernel moves no bytes for padded rows:
    the null block's pages are also read (masked) as KV, and f32 state bytes
    there would carry FP8 NaN encodings.
    """
    NL, NS, T = write_blocks.shape
    n = NL * NS * T
    vh, KD, VD, QKV = layout.n_v, layout.d_k, layout.d_v, layout.conv_dim
    rec = rec_ckpt.reshape(n, vh, KD, VD)  # row block (l, s, t), [layout: (s*T+t)*vh]
    # The conv window of checkpoint (l, s, t) is history rows t+1 .. t+3 of
    # conv[l, s]; the kernel loads the request's history and cuts the window.
    row52_fast = bool(getattr(envs, "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER", False))
    row53_fast = bool(getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST", False))
    bs4_fast = (
        (bool(getattr(envs, "VLLM_TPU_MK_WHOLESTEP_BS4_FAST", False)) or row52_fast)
        and n > 0
        and int(NS * T) <= (32 if row52_fast else 16)
    )
    bf16_max_rows = 16
    bf16_trim = (
        bool(envs.VLLM_TPU_MK_SCATTER_BF16_TRIM)
        or (bs4_fast and int(NS * T) <= bf16_max_rows)
    ) and n > 0
    conv = conv_ckpt if bf16_trim else conv_ckpt.astype(jnp.float32)
    HR = conv.shape[2]
    assert conv.shape[:2] == (NL, NS) and HR >= T + 3, (conv.shape, (NL, NS, T))
    dual_core = (
        bool(envs.VLLM_TPU_MK_SCATTER_DUAL_CORE)
        and n > 0
        and not ((bs4_fast and n <= 528) or (row53_fast and int(NS * T) <= 8))
    )
    chunk = ((NL * NS + 1) // 2) * T
    max_per_core = min(n, chunk)
    max_slots = max(1, max_per_core if dual_core else n)
    if dual_core and ring is None and prefetch is None:
        pool_row_bytes = (
            int(pool.shape[2] * pool.shape[3] * pool.shape[4])
            * jnp.dtype(pool.dtype).itemsize
        )
        conv_itemsize = jnp.dtype(conv.dtype).itemsize if bf16_trim else 4
        slot_bytes = (
            vh * KD * VD * jnp.dtype(rec.dtype).itemsize
            + HR * QKV * conv_itemsize
            + (SSM_BLOCKS * SSM_ROWS + CONV_ROWS) * pool_row_bytes
        )
        max_ring_vmem = max(RING, (15 << 20) // max(1, slot_bytes))
        ring = min(DEEP_RING, max_ring_vmem, max(RING, max_per_core))
        prefetch = min(DEEP_PREFETCH, max(1, min(max_per_core - 1, ring - 1)))
    if (
        ring is None
        and prefetch is None
        and envs.VLLM_TPU_MK_SCATTER_DEEP
        and n >= DEEP_MIN_CKPTS
    ):
        ring, prefetch = DEEP_RING, DEEP_PREFETCH
    if ring is None and prefetch is None:
        ring, prefetch = (
            (AUTO_RING, AUTO_PREFETCH) if n >= AUTO_MIN_CKPTS else (RING, 1)
        )
    RING_ = RING if ring is None else ring
    P = 1 if prefetch is None else prefetch
    assert 1 <= P < RING_, (prefetch, ring)
    ids = write_blocks.reshape(-1).astype(jnp.int32)
    has_any = jnp.any(ids != 0).reshape(1).astype(jnp.int32) if bs4_fast else None
    per = QKV // 256
    f8 = pool.dtype

    def kernel(*k_args):
        if bs4_fast:
            (
                ids_ref,
                has_any_ref,
                rec_ref,
                conv_ref,
                pool_in,
                pool_out,
                vin,
                cin,
                vout,
                cout,
                sin,
                sout,
                *extra_scratch,
            ) = k_args
        else:
            (
                ids_ref,
                rec_ref,
                conv_ref,
                pool_in,
                pool_out,
                vin,
                cin,
                vout,
                cout,
                sin,
                sout,
                *extra_scratch,
            ) = k_args
            has_any_ref = None
        del pool_in

        def out_copies(slot, m):
            cps = [
                pltpu.make_async_copy(
                    vout.at[slot, j],
                    pool_rows(pool_out, m, j * SSM_ROWS, SSM_ROWS),
                    sout.at[slot, j],
                )
                for j in range(SSM_BLOCKS)
            ]
            cps.append(
                pltpu.make_async_copy(
                    cout.at[slot],
                    pool_rows(pool_out, m, SSM_BLOCKS * SSM_ROWS, CONV_ROWS),
                    sout.at[slot, SSM_BLOCKS],
                )
            )
            return cps

        def in_copies(i, slot):
            layer, s = i // (NS * T), lax.rem(i // T, NS)
            return (
                pltpu.make_async_copy(rec_ref.at[i], vin.at[slot], sin.at[slot, 0]),
                pltpu.make_async_copy(
                    conv_ref.at[layer, s], cin.at[slot], sin.at[slot, 1]
                ),
            )

        def convert_slot(slot, g):
            vals = vin[slot].astype(jnp.float32).reshape(vh * KD, VD)
            rows = vals.shape[0] // SSM_BLOCKS
            for j in range(SSM_BLOCKS):
                _store_typed(
                    vout.at[slot, j], vals[j * rows : (j + 1) * rows], interpret
                )
            t = lax.rem(g, T)
            if bf16_trim:
                c_slot = cin[slot].astype(jnp.float32)
                for tt in range(T):

                    @pl.when(t == tt)
                    def _(tt=tt):
                        crow = jnp.concatenate(
                            [
                                c_slot[
                                    tt + 1 + r : tt + 2 + r,
                                    c * 256 : (c + 1) * 256,
                                ]
                                for r in range(3)
                                for c in range(per)
                            ]
                            + [jnp.zeros((CONV_ROWS - 3 * per, 256), jnp.float32)],
                            axis=0,
                        )
                        _store_typed(cout.at[slot], crow, interpret)

                return
            # One branch per t, so the window's unaligned sublane offset is static.
            for tt in range(T):

                @pl.when(t == tt)
                def _(tt=tt):
                    cv = cin[slot, tt + 1 : tt + 4]
                    # 256-lane rows of the conv window in row-major order, padded to 16.
                    crow = jnp.concatenate(
                        [
                            cv[r : r + 1, c * 256 : (c + 1) * 256]
                            for r in range(3)
                            for c in range(per)
                        ]
                        + [jnp.zeros((CONV_ROWS - 3 * per, 256), jnp.float32)],
                        axis=0,
                    )
                    _store_typed(cout.at[slot], crow, interpret)

        if bf16_trim:

            def _run_trim():
                act_ref = extra_scratch[0]
                if dual_core:
                    pid = pl.program_id(0)
                    start = jnp.asarray(pid * chunk, jnp.int32)
                    end = jnp.minimum(jnp.int32(n), start + jnp.int32(chunk))
                    cnt = jnp.maximum(jnp.int32(0), end - start)
                else:
                    start = jnp.int32(0)
                    cnt = jnp.int32(n)

                def compact_body(loc, w):
                    g = jnp.asarray(start + loc, jnp.int32)
                    act_ref[jnp.minimum(w, jnp.int32(max_slots - 1))] = g
                    return w + (ids_ref[g] != 0).astype(jnp.int32)

                act_cnt = lax.fori_loop(jnp.int32(0), cnt, compact_body, jnp.int32(0))

                for k in range(min(P, max_slots)):

                    @pl.when(k < act_cnt)
                    def _(k=k):
                        gk = act_ref[k]
                        for c in in_copies(gk, k):
                            c.start()

                def body_trim(loc, carry):
                    slot = lax.rem(loc, RING_)
                    ahead = loc + P
                    nslot = lax.rem(ahead, RING_)

                    @pl.when(ahead >= RING_)
                    def _():
                        pidx = jnp.clip(ahead - RING_, 0, max_slots - 1)
                        pg = act_ref[pidx]
                        pm = ids_ref[jnp.clip(pg, 0, n - 1)]
                        for c in out_copies(nslot, pm):
                            c.wait()

                    @pl.when(ahead < act_cnt)
                    def _():
                        ag = act_ref[jnp.minimum(ahead, max_slots - 1)]
                        for c in in_copies(ag, nslot):
                            c.start()

                    g = act_ref[loc]
                    for c in in_copies(g, slot):
                        c.wait()
                    convert_slot(slot, g)
                    for c in out_copies(slot, ids_ref[g]):
                        c.start()

                    return carry

                lax.fori_loop(jnp.int32(0), act_cnt, body_trim, jnp.int32(0))

                def drain_trim(loc, carry):
                    g = act_ref[loc]
                    slot = lax.rem(loc, RING_)
                    for c in out_copies(slot, ids_ref[g]):
                        c.wait()
                    return carry

                drain_start = jnp.maximum(jnp.int32(0), act_cnt - RING_ + P)
                lax.fori_loop(drain_start, act_cnt, drain_trim, jnp.int32(0))

            if bs4_fast:
                pl.when(has_any_ref[0] != 0)(_run_trim)
            else:
                _run_trim()
            return

        def _run_full():
            if dual_core:
                pid = pl.program_id(0)
                start = pid * chunk
                end = jnp.minimum(n, start + chunk)
                cnt = jnp.maximum(0, end - start)

                for k in range(min(P, max_per_core)):

                    @pl.when(k < cnt)
                    def _(k=k):
                        gk = jnp.minimum(start + k, n - 1)

                        @pl.when(ids_ref[gk] != 0)
                        def _():
                            for c in in_copies(gk, k):
                                c.start()

                def body_dual(loc, carry):
                    g = start + loc
                    slot = lax.rem(loc, RING_)
                    ahead = loc + P
                    nslot = lax.rem(ahead, RING_)
                    prev = ids_ref[jnp.clip(start + ahead - RING_, 0, n - 1)]

                    @pl.when((ahead >= RING_) & (ahead < cnt + RING_) & (prev != 0))
                    def _():
                        for c in out_copies(nslot, prev):
                            c.wait()

                    ag = jnp.minimum(start + ahead, n - 1)

                    @pl.when((ahead < cnt) & (ids_ref[ag] != 0))
                    def _():
                        for c in in_copies(ag, nslot):
                            c.start()

                    @pl.when(ids_ref[g] != 0)
                    def _():
                        for c in in_copies(g, slot):
                            c.wait()
                        convert_slot(slot, g)
                        for c in out_copies(slot, ids_ref[g]):
                            c.start()

                    return carry

                lax.fori_loop(0, cnt, body_dual, 0)

                def drain_dual(loc, carry):
                    g = start + loc
                    slot = lax.rem(loc, RING_)

                    @pl.when(ids_ref[g] != 0)
                    def _():
                        for c in out_copies(slot, ids_ref[g]):
                            c.wait()

                    return carry

                lax.fori_loop(jnp.maximum(0, cnt - RING_ + P), cnt, drain_dual, 0)
                return

            for k in range(min(P, n)):
                for c in in_copies(k, k):
                    c.start()

            def body(i, carry):
                slot = lax.rem(i, RING_)
                ahead = i + P
                nslot = lax.rem(ahead, RING_)

                # Slot `nslot` is reused by checkpoint i + P: its write from
                # i + P - RING must have landed before the prefetch overwrites it.
                prev = ids_ref[jnp.clip(ahead - RING_, 0, n - 1)]

                @pl.when((ahead >= RING_) & (ahead < n + RING_) & (prev != 0))
                def _():
                    for c in out_copies(nslot, prev):
                        c.wait()

                @pl.when(ahead < n)
                def _():
                    for c in in_copies(jnp.minimum(ahead, n - 1), nslot):
                        c.start()

                for c in in_copies(i, slot):
                    c.wait()
                convert_slot(slot, i)

                @pl.when(ids_ref[i] != 0)
                def _():
                    for c in out_copies(slot, ids_ref[i]):
                        c.start()

                return carry

            lax.fori_loop(0, n, body, 0)
            # Writes not yet waited on: the last RING - P checkpoints (the loop waits
            # for i + P - RING when it reuses a slot).
            for k in range(max(0, n - RING_ + P), n):

                @pl.when(ids_ref[k] != 0)
                def _(k=k):
                    for c in out_copies(k % RING_, ids_ref[k]):
                        c.wait()

        if bs4_fast:
            pl.when(has_any_ref[0] != 0)(_run_full)
        else:
            _run_full()

    any_ = pltpu.HBM
    call_kw: dict[str, Any] = {}
    if dual_core:
        call_kw["compiler_params"] = pltpu.CompilerParams(
            dimension_semantics=("parallel",)
        )
    scratch_shapes: list[Any] = [
        pltpu.VMEM((RING_, vh, KD, VD), rec.dtype),
        pltpu.VMEM((RING_, HR, QKV), conv.dtype if bf16_trim else jnp.float32),
        pltpu.VMEM((RING_, SSM_BLOCKS, SSM_ROWS) + tuple(pool.shape[2:]), f8),
        pltpu.VMEM((RING_, CONV_ROWS) + tuple(pool.shape[2:]), f8),
        pltpu.SemaphoreType.DMA((RING_, 2)),
        pltpu.SemaphoreType.DMA((RING_, SSM_BLOCKS + 1)),
    ]
    if bf16_trim:
        scratch_shapes.append(pltpu.SMEM((max_slots,), jnp.int32))
    n_scalars = 2 if bs4_fast else 1
    pcall = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_scalars,
            grid=(2,) if dual_core else (),
            in_specs=[
                pl.BlockSpec(memory_space=any_),
                pl.BlockSpec(memory_space=any_),
                pl.BlockSpec(memory_space=any_),
            ],
            out_specs=pl.BlockSpec(memory_space=any_),
            scratch_shapes=scratch_shapes,
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={n_scalars + 2: 0},
        interpret=interpret,
        **call_kw,
    )
    return (
        pcall(ids, has_any, rec, conv, pool)
        if bs4_fast
        else pcall(ids, rec, conv, pool)
    )
