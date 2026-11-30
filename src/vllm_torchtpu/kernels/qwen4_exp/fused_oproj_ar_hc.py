# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Fused OProj + TP8 Hierarchical All-Reduce + HC Combine-Mix Pallas TPU kernel.

Replaces three consecutive decode-step boundaries on every Qwen3.8-Flash
attention layer (32 GDN + 16 QSA = 48 layers/step):
  1. Attention output projection (BF16 K-major/N-major or FP8 per-channel K-major)
  2. TP8 hierarchical all-reduce (H8: die-to-die pair sum -> 4-chip reduce ->
     all-gather directly into VMEM, zero HBM roundtrip for partials or AR output)
  3. Hyper-connection combine prologue + per-branch GemmaRMSNorm + VPU injection
     gate (strictly fold=False, exact hc_decode_wide.py mode 1 numerics) +
     w_down/SiLU + w_up/sigmoid branch mean.

Stage 3 processes rows in tiles of at most HC_ROW_TILE=128 rows so total VMEM
stays <= 21 MiB / 64 MiB at M=384, H=2560, branches=4, R=128, K_in=1024 while
producing bit-identical results to full-M hc_decode_wide(mode=1, fold=False).
"""

from __future__ import annotations

import functools
import math

# Module-scope jax import: `from __future__ import annotations` stores fn's
# annotations as 'jax.Array' strings evaluated by torch_tpu jax_op in this
# module's globals (see tp8_ar_decode_fn.py).
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.tp8_hier_all_reduce import (
    DEFAULT_PAIRS,
    N_CHIPS,
    N_CORES,
    N_MEMBERS,
    WIRES,
    check_pairs,
    shard_table,
)

# Distinct barrier collective_id (0: fused_moe_decode, 6: dma_all_gather, 7: tp8_hier_all_reduce).
COLLECTIVE_ID = 8
MAX_ROWS = 384
HC_ROW_TILE = 128
N_TILE_MAX = 512
SERVED_PIECE = 16
LANES = 128
VMEM_LIMIT = 64 << 20
_MESH = pl.DeviceIdType.MESH


def _oproj_n_tile(hidden: int) -> int:
    """Output-column tile for Stage 1 OProj: largest divisor of hidden <= 512
    that is a multiple of 128 (hidden=2560 -> 512)."""
    for cand in (512, 384, 256, 128):
        if hidden % cand == 0:
            return cand
    raise ValueError(f"hidden {hidden} must be a multiple of 128")


def hc_row_blocks(rows: int, tile: int = HC_ROW_TILE) -> tuple[tuple[int, int], ...]:
    """Split ``rows`` (multiple of 16) into contiguous (offset, count) blocks
    each <= ``tile`` (multiple of 16)."""
    if rows <= 0 or rows % SERVED_PIECE != 0:
        raise ValueError(f"rows must be a positive multiple of {SERVED_PIECE}: {rows}")
    return tuple((r0, min(tile, rows - r0)) for r0 in range(0, rows, tile))


def supports(
    rows: int,
    k_in: int,
    hidden: int,
    branches: int,
    lowrank: int,
    weight_dtype,
    *,
    max_rows: int = MAX_ROWS,
    wire: str = "bf16",
) -> bool:
    """Whether a traced bucket shape is served by the fused Pallas kernel."""
    if wire not in WIRES:
        return False
    wdt = jnp.dtype(weight_dtype)
    if wdt not in (jnp.bfloat16, jnp.float8_e4m3fn):
        return False
    if not (0 < rows <= max_rows) or rows % SERVED_PIECE != 0:
        return False
    if k_in <= 0 or k_in % LANES != 0:
        return False
    if branches <= 0 or lowrank <= 0 or lowrank % SERVED_PIECE != 0:
        return False
    try:
        shard_table(hidden)
        _oproj_n_tile(hidden)
    except ValueError:
        return False
    return True


def vmem_bytes(
    rows: int,
    k_in: int,
    hidden: int,
    branches: int = 4,
    lowrank: int = 128,
    weight_dtype=jnp.bfloat16,
    *,
    wire: str = "bf16",
    inject: bool = True,
) -> int:
    """Exact scratch VMEM bytes per core for a single fused_oproj_ar_hc call."""
    if wire not in WIRES:
        raise ValueError(f"wire must be one of {WIRES}: {wire!r}")
    table = shard_table(hidden)
    n_tile = _oproj_n_tile(hidden)
    half = hidden // 2
    wmax = max(w for row in table for _, w in row)
    wdt_bytes = 2 if wire == "bf16" else 4
    wt = jnp.dtype(weight_dtype)
    is_fp8 = wt == jnp.float8_e4m3fn
    wt_bytes = wt.itemsize
    hc_rows = min(rows, HC_ROW_TILE)
    width = branches * hidden

    # Stage 1: OProj
    stage1 = (
        rows * k_in * 2  # x_in_vm (bf16)
        + k_in * n_tile * wt_bytes  # w_o_vm (column-chunked)
        + rows * hidden * 2  # partial_vm (bf16)
    )
    if is_fp8:
        stage1 += (
            rows * k_in * 1  # x_q_vm (fp8)
            + rows * LANES * 4  # x_sc_vm (f32 row scales broadcast to 128 lanes)
            + hidden * 4  # w_sc_vm (f32 per-channel scales)
        )

    # Stage 2: H8 hierarchical all-reduce into VMEM blk_vm
    stage2 = (
        rows * half * 2  # r1 (bf16)
        + rows * half * wdt_bytes  # ps (wdt)
        + N_CHIPS * rows * wmax * wdt_bytes  # r2 (wdt)
        + rows * wmax * 2  # fin (bf16)
        + rows * hidden * 2  # blk_vm (bf16)
    )

    # Stage 3: Tiled HC combine-mix (fold=False strictly)
    stage3 = (
        hc_rows * width * 2  # res_vm (bf16)
        + hc_rows * width * 2  # xn_vm (bf16)
        + hc_rows * hidden * 2  # mixed_vm (bf16)
        + rows * branches * 4  # pinj_vm (f32)
        + width * 2  # w_vm (bf16)
        + lowrank * width * 2  # dn_vm (bf16)
        + width * lowrank * 2  # up_vm (bf16)
    )
    if inject:
        stage3 += (
            hc_rows * branches * 4  # injo_vm (f32)
            + branches * width * 2  # injw_vm (bf16)
        )

    return stage1 + stage2 + stage3


def _lane_column(values, column: int):
    """Exact hc_decode_wide._lane_column: extract one column as [rows, 1] f32."""
    lanes = lax.broadcasted_iota(jnp.int32, values.shape, 1)
    return jnp.sum(jnp.where(lanes == column, values, 0.0), axis=1, keepdims=True)


def fused_oproj_ar_hc_local(
    x_attn: jax.Array,
    w_o: jax.Array,
    w_o_scale: jax.Array | None,
    hyper_input: jax.Array,
    prev_injection: jax.Array,
    hc_norm_w: jax.Array,
    hc_down_w: jax.Array,
    hc_up_w: jax.Array,
    hc_inject_w: jax.Array | None = None,
    *,
    axis: str,
    branches: int,
    hidden: int,
    eps: float,
    w_transposed: bool = False,
    pairs=DEFAULT_PAIRS,
    wire: str = "bf16",
    collective_id: int = COLLECTIVE_ID,
    interpret=False,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    """Per-rank Pallas kernel body (call inside ``shard_map`` over TP8 ``axis``).

    Returns ``(mixed [M, H] bf16, next_injection [M, branches] f32 or None,
    combined [M, branches * H] bf16)``.
    """
    pairs = check_pairs(pairs)
    rows, k_in = x_attn.shape
    lowrank, width = hc_down_w.shape
    inject = hc_inject_w is not None
    is_fp8 = w_o.dtype == jnp.float8_e4m3fn

    if is_fp8 and (w_transposed or w_o_scale is None):
        raise ValueError("FP8 OProj requires K-major [k_in, hidden] weight and f32 scale")
    if not supports(rows, k_in, hidden, branches, lowrank, w_o.dtype, wire=wire):
        raise ValueError(
            f"Unsupported fused_oproj_ar_hc shape: rows={rows}, k_in={k_in}, "
            f"hidden={hidden}, branches={branches}, lowrank={lowrank}, "
            f"w_dtype={w_o.dtype}, wire={wire}"
        )
    if width != branches * hidden:
        raise ValueError(f"HC width {width} != branches * hidden ({branches * hidden})")
    expected_w_shape = (hidden, k_in) if w_transposed else (k_in, hidden)
    if tuple(w_o.shape) != expected_w_shape:
        raise ValueError(
            f"fused_oproj_ar_hc w_o shape {tuple(w_o.shape)} != expected {expected_w_shape} "
            f"(x_attn={tuple(x_attn.shape)}, hidden={hidden}, w_transposed={w_transposed})"
        )
    if is_fp8 and tuple(w_o_scale.shape) != (hidden,):
        raise ValueError(
            f"fused_oproj_ar_hc w_o_scale shape {tuple(w_o_scale.shape)} != ({hidden},)"
        )
    if tuple(hyper_input.shape) != (rows, width):
        raise ValueError(
            f"fused_oproj_ar_hc hyper_input shape {tuple(hyper_input.shape)} != ({rows}, {width})"
        )
    if tuple(prev_injection.shape) != (rows, branches):
        raise ValueError(
            f"fused_oproj_ar_hc prev_injection shape {tuple(prev_injection.shape)} != ({rows}, {branches})"
        )
    if tuple(hc_norm_w.shape) != (width,):
        raise ValueError(
            f"fused_oproj_ar_hc hc_norm_w shape {tuple(hc_norm_w.shape)} != ({width},)"
        )
    if tuple(hc_up_w.shape) != (width, lowrank):
        raise ValueError(
            f"fused_oproj_ar_hc hc_up_w shape {tuple(hc_up_w.shape)} != ({width}, {lowrank})"
        )
    if inject and tuple(hc_inject_w.shape) != (branches, width):
        raise ValueError(
            f"fused_oproj_ar_hc hc_inject_w shape {tuple(hc_inject_w.shape)} != ({branches}, {width})"
        )

    table = shard_table(hidden)
    n_tile = _oproj_n_tile(hidden)
    half = hidden // 2
    wmax = max(w for row in table for _, w in row)
    hc_rows = min(rows, HC_ROW_TILE)
    blocks = hc_row_blocks(rows, hc_rows)
    f32, bf16 = jnp.float32, jnp.bfloat16
    wdt = bf16 if wire == "bf16" else f32
    nt = (((1,), (1,)), ((), ()))
    nn = (((1,), (0,)), ((), ()))

    def loc(k, c):
        s, w = table[k][c]
        return s - k * half, w

    def role(c, k, refs):
        # Unpack HBM inputs, HBM outputs, VMEM scratch, and DMA semaphores
        pos = 0
        x_hbm = refs[pos]; pos += 1
        wo_hbm = refs[pos]; pos += 1
        wsc_hbm = refs[pos] if is_fp8 else None
        if is_fp8:
            pos += 1
        res_hbm = refs[pos]; pos += 1
        pinj_hbm = refs[pos]; pos += 1
        wnorm_hbm = refs[pos]; pos += 1
        wdn_hbm = refs[pos]; pos += 1
        wup_hbm = refs[pos]; pos += 1
        winj_hbm = refs[pos] if inject else None
        if inject:
            pos += 1

        mixed_hbm = refs[pos]; pos += 1
        injo_hbm = refs[pos] if inject else None
        if inject:
            pos += 1
        comb_hbm = refs[pos]; pos += 1

        # Scratch VMEM
        x_in_vm = refs[pos]; pos += 1
        wo_vm = refs[pos]; pos += 1
        partial_vm = refs[pos]; pos += 1
        if is_fp8:
            x_q_vm = refs[pos]; pos += 1
            x_sc_vm = refs[pos]; pos += 1
            w_sc_vm = refs[pos]; pos += 1
        r1 = refs[pos]; pos += 1
        ps = refs[pos]; pos += 1
        r2 = refs[pos]; pos += 1
        fin = refs[pos]; pos += 1
        blk_vm = refs[pos]; pos += 1
        res_vm = refs[pos]; pos += 1
        xn_vm = refs[pos]; pos += 1
        mixed_vm = refs[pos]; pos += 1
        pinj_vm = refs[pos]; pos += 1
        w_vm = refs[pos]; pos += 1
        dn_vm = refs[pos]; pos += 1
        up_vm = refs[pos]; pos += 1
        injo_vm = refs[pos] if inject else None
        if inject:
            pos += 1
        injw_vm = refs[pos] if inject else None
        if inject:
            pos += 1

        # Semaphores
        ld_sem = refs[pos]; pos += 1
        st_sem = refs[pos]; pos += 1
        s1s = refs[pos]; pos += 1
        s1r = refs[pos]; pos += 1
        s2s = refs[pos]; pos += 1
        s2r = refs[pos]; pos += 1
        s3s = refs[pos]; pos += 1
        agr = refs[pos]; pos += 1
        fws = refs[pos]; pos += 1
        fwr = refs[pos]; pos += 1

        me = pairs[c][k]
        o = pairs[c][1 - k]
        others = [(c + j) % N_CHIPS for j in range(1, N_CHIPS)]
        peers = [o] + [pairs[cc][k] for cc in others]

        def dev(i):
            return {axis: i}

        # Signal barrier immediately on entry so barrier latency overlaps Stage 1 OProj.
        barrier = pltpu.get_barrier_semaphore()
        for p in peers:
            pl.semaphore_signal(barrier, 1, device_id=dev(p), device_id_type=_MESH)

        # Launch async HBM->VMEM loads for Stage 1 inputs + HC weights/residuals!
        # Semaphore slots:
        #   0: x_attn, 1: w_o col-tile, 2: w_o_scale (if fp8)
        #   3: w_norm, 4: w_down, 5: w_up, 6: w_inject, 7: prev_inj, 8: res_vm block
        x_in_cp = pltpu.make_async_copy(x_hbm, x_in_vm, ld_sem.at[0])
        x_in_cp.start()
        if is_fp8:
            wsc_cp = pltpu.make_async_copy(wsc_hbm, w_sc_vm, ld_sem.at[2])
            wsc_cp.start()
        wn_cp = pltpu.make_async_copy(wnorm_hbm, w_vm, ld_sem.at[3])
        wn_cp.start()
        dn_cp = pltpu.make_async_copy(wdn_hbm, dn_vm, ld_sem.at[4])
        dn_cp.start()
        up_cp = pltpu.make_async_copy(wup_hbm, up_vm, ld_sem.at[5])
        up_cp.start()
        if inject:
            injw_cp = pltpu.make_async_copy(winj_hbm, injw_vm, ld_sem.at[6])
            injw_cp.start()
        pinj_cp = pltpu.make_async_copy(pinj_hbm, pinj_vm, ld_sem.at[7])
        pinj_cp.start()
        r0_0, rb_0 = blocks[0]
        res0_cp = pltpu.make_async_copy(
            res_hbm.at[pl.ds(r0_0, rb_0), :], res_vm.at[pl.ds(0, rb_0), :], ld_sem.at[8]
        )
        res0_cp.start()

        # ==============================================================
        # Stage 1: OProj (column-tiled in N_TILE <= 512, full-K f32 dot)
        # ==============================================================
        x_in_cp.wait()
        if is_fp8:
            wsc_cp.wait()
            qmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
            x_f32 = x_in_vm[...].astype(f32)
            x_sc = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True) / qmax
            x_q_vm[...] = (x_f32 * jnp.where(x_sc == 0, 0.0, 1.0 / x_sc)).astype(
                jnp.float8_e4m3fn
            )
            x_sc_vm[...] = jnp.broadcast_to(x_sc, (rows, LANES))
            w_sc_full = w_sc_vm[...].astype(f32)

        n_cols_chunks = hidden // n_tile
        for nc in range(n_cols_chunks):
            n0 = nc * n_tile
            if w_transposed:
                wo_cp = pltpu.make_async_copy(
                    wo_hbm.at[pl.ds(n0, n_tile), :], wo_vm, ld_sem.at[1]
                )
            else:
                wo_cp = pltpu.make_async_copy(
                    wo_hbm.at[:, pl.ds(n0, n_tile)], wo_vm, ld_sem.at[1]
                )
            wo_cp.start()
            wo_cp.wait()
            wo_val = wo_vm[...]
            for r0, rb in blocks:
                rs = pl.ds(r0, rb)
                if is_fp8:
                    acc = lax.dot_general(
                        x_q_vm[rs, :],
                        wo_val,
                        dimension_numbers=nn,
                        preferred_element_type=f32,
                    )
                    xsc_b = jnp.concatenate([x_sc_vm[rs, :]] * (n_tile // LANES), axis=1)
                    acc = acc * xsc_b * w_sc_full[None, n0 : n0 + n_tile]
                else:
                    acc = lax.dot_general(
                        x_in_vm[rs, :],
                        wo_val,
                        dimension_numbers=nt if w_transposed else nn,
                        preferred_element_type=f32,
                    )
                partial_vm[rs, pl.ds(n0, n_tile)] = acc.astype(bf16)

        # ==============================================================
        # Stage 2: TP8 Hierarchical All-Reduce (partial_vm -> blk_vm)
        # ==============================================================
        pl.semaphore_wait(barrier, len(peers))

        def _rcopy(src, dst, ssem, rsem, peer):
            return pltpu.make_async_remote_copy(
                src, dst, ssem, rsem, device_id=dev(peer), device_id_type=_MESH
            )

        # 2.1 Die-to-die half exchange
        sends = []
        for cc in others + [c]:
            s, w = table[1 - k][cc]
            l, _ = loc(1 - k, cc)
            d = _rcopy(
                partial_vm.at[:, pl.ds(s, w)],
                r1.at[:, pl.ds(l, w)],
                s1s.at[0],
                s1r.at[cc],
                o,
            )
            d.start()
            sends.append(d)

        def pair_sum(cc):
            s, w = table[k][cc]
            l, _ = loc(k, cc)
            _rcopy(
                partial_vm.at[:, pl.ds(s, w)],
                r1.at[:, pl.ds(l, w)],
                s1s.at[0],
                s1r.at[cc],
                o,
            ).wait_recv()
            ps[:, pl.ds(l, w)] = (
                partial_vm[:, pl.ds(s, w)].astype(f32) + r1[:, pl.ds(l, w)].astype(f32)
            ).astype(wdt)

        # 2.2 4-chip reduce-scatter over half k
        for cc in others:
            pair_sum(cc)
            l, w = loc(k, cc)
            d = _rcopy(
                ps.at[:, pl.ds(l, w)],
                r2.at[c, :, pl.ds(0, w)],
                s2s.at[0],
                s2r.at[c],
                pairs[cc][k],
            )
            d.start()
            sends.append(d)
        pair_sum(c)

        lm, wm = loc(k, c)
        sm, _ = table[k][c]
        for cc in others:
            _rcopy(
                ps.at[:, pl.ds(lm, wm)],
                r2.at[cc, :, pl.ds(0, wm)],
                s2s.at[0],
                s2r.at[cc],
                pairs[cc][k],
            ).wait_recv()
        acc = None
        for cc in range(N_CHIPS):
            t = ps[:, pl.ds(lm, wm)] if cc == c else r2[cc, :, pl.ds(0, wm)]
            acc = t.astype(f32) if acc is None else acc + t.astype(f32)
        fin[:, pl.ds(0, wm)] = acc.astype(bf16)

        # 2.3 All-gather finished shards directly into VMEM blk_vm (fwd mode)
        blk_vm[:, pl.ds(sm, wm)] = fin[:, pl.ds(0, wm)]
        for p, rsem_slot in [(pairs[cc][k], agr.at[c]) for cc in others] + [(o, fwr.at[0])]:
            d = _rcopy(
                fin.at[:, pl.ds(0, wm)],
                blk_vm.at[:, pl.ds(sm, wm)],
                s3s.at[0],
                rsem_slot,
                p,
            )
            d.start()
            sends.append(d)
        for cc in others:
            s, w = table[k][cc]
            _rcopy(
                fin.at[:, pl.ds(0, w)],
                blk_vm.at[:, pl.ds(s, w)],
                s3s.at[0],
                agr.at[cc],
                pairs[cc][k],
            ).wait_recv()
            d = _rcopy(
                blk_vm.at[:, pl.ds(s, w)],
                blk_vm.at[:, pl.ds(s, w)],
                fws.at[0],
                fwr.at[0],
                o,
            )
            d.start()
            sends.append(d)
        for s, w in [table[1 - k][cc] for cc in range(N_CHIPS)]:
            _rcopy(
                blk_vm.at[:, pl.ds(s, w)],
                blk_vm.at[:, pl.ds(s, w)],
                fws.at[0],
                fwr.at[0],
                o,
            ).wait_recv()
        for d in sends:
            d.wait_send()

        # ==============================================================
        # Stage 3: HC Combine-Mix (strictly fold=False, exact mode 1)
        # ==============================================================
        wn_cp.wait()
        dn_cp.wait()
        up_cp.wait()
        if inject:
            injw_cp.wait()
        pinj_cp.wait()
        weight_f32 = w_vm[...].astype(f32)

        def served_rows(local_off, global_off, piece_rows):
            block = blk_vm[pl.ds(global_off, piece_rows), :].astype(f32)
            prev_inj = pinj_vm[pl.ds(global_off, piece_rows), :]
            inj_terms = [None] * branches
            for b in range(branches):
                start = b * hidden
                h = (
                    res_vm[pl.ds(local_off, piece_rows), pl.ds(start, hidden)].astype(f32)
                    + block * _lane_column(prev_inj, b)
                ).astype(bf16)
                res_vm[pl.ds(local_off, piece_rows), pl.ds(start, hidden)] = h
                values = h.astype(f32)
                variance = jnp.sum(values * values, axis=-1, keepdims=True) / hidden
                normalized = values * lax.rsqrt(variance + eps)
                norm = (normalized * (1.0 + weight_f32[None, start : start + hidden])).astype(
                    bf16
                )
                xn_vm[pl.ds(local_off, piece_rows), pl.ds(start, hidden)] = norm
                if inject:
                    norm32 = norm.astype(f32)
                    for j in range(branches):
                        row = injw_vm[pl.ds(j, 1), pl.ds(start, hidden)]
                        term = norm32 * row.astype(f32)
                        inj_terms[j] = term if inj_terms[j] is None else inj_terms[j] + term
            if inject:
                shape = (piece_rows, branches)
                lanes = lax.broadcasted_iota(jnp.int32, shape, 1)
                logits = jnp.zeros(shape, f32)
                for j in range(branches):
                    column = jnp.sum(inj_terms[j], axis=1, keepdims=True)
                    logits = jnp.where(lanes == j, column, logits)
                logits = logits.astype(bf16).astype(f32)
                injo_vm[pl.ds(local_off, piece_rows), :] = 2.0 * jax.nn.sigmoid(
                    logits / branches
                )

        for bi, (r0, rb) in enumerate(blocks):
            if bi == 0:
                res0_cp.wait()
            else:
                res_cp = pltpu.make_async_copy(
                    res_hbm.at[pl.ds(r0, rb), :], res_vm.at[pl.ds(0, rb), :], ld_sem.at[8]
                )
                res_cp.start()
                res_cp.wait()

            # Combine prologue + per-branch GemmaRMSNorm + VPU inject (fold=False)
            n_pieces = rb // SERVED_PIECE
            for p_idx in range(n_pieces):
                po = p_idx * SERVED_PIECE
                served_rows(po, r0 + po, SERVED_PIECE)

            comb_st = pltpu.make_async_copy(
                res_vm.at[pl.ds(0, rb), :], comb_hbm.at[pl.ds(r0, rb), :], st_sem.at[0]
            )
            comb_st.start()
            if inject:
                injo_st = pltpu.make_async_copy(
                    injo_vm.at[pl.ds(0, rb), :], injo_hbm.at[pl.ds(r0, rb), :], st_sem.at[1]
                )
                injo_st.start()

            # Down projection + SiLU
            down_acc = lax.dot_general(
                xn_vm[pl.ds(0, rb), :],
                dn_vm[...],
                dimension_numbers=nt,
                preferred_element_type=f32,
            )
            gate = (down_acc.astype(bf16) / branches).astype(bf16)
            gate = jax.nn.silu(gate.astype(f32)).astype(bf16)

            # Up projection + sigmoid + branch mean (keep gate in VREGs like hc_decode.py)
            mixed = None
            for b in range(branches):
                start = b * hidden
                logits = (
                    lax.dot_general(
                        gate,
                        up_vm[pl.ds(start, hidden), :],
                        dimension_numbers=nt,
                        preferred_element_type=f32,
                    )
                    .astype(bf16)
                    .astype(f32)
                )
                weighted = jax.nn.sigmoid(logits) * xn_vm[
                    pl.ds(0, rb), pl.ds(start, hidden)
                ].astype(f32)
                mixed = weighted if mixed is None else mixed + weighted
            mixed_vm[pl.ds(0, rb), :] = (mixed / branches).astype(bf16)

            mix_st = pltpu.make_async_copy(
                mixed_vm.at[pl.ds(0, rb), :], mixed_hbm.at[pl.ds(r0, rb), :], st_sem.at[2]
            )
            mix_st.start()
            comb_st.wait()
            if inject:
                injo_st.wait()
            mix_st.wait()

    def kernel(*refs):
        me = lax.axis_index(axis)
        for c in range(N_CHIPS):
            for k in range(N_CORES):

                @pl.when(me == pairs[c][k])
                def _(c=c, k=k):
                    role(c, k, refs)

    space = pl.ANY if interpret else pltpu.MemorySpace.HBM
    in_args = [x_attn, w_o] + ([w_o_scale] if is_fp8 else []) + [
        hyper_input,
        prev_injection,
        hc_norm_w,
        hc_down_w,
        hc_up_w,
    ] + ([hc_inject_w] if inject else [])
    out_shape = [jax.ShapeDtypeStruct((rows, hidden), bf16)]
    if inject:
        out_shape.append(jax.ShapeDtypeStruct((rows, branches), f32))
    out_shape.append(jax.ShapeDtypeStruct((rows, width), bf16))

    wo_vm_shape = (n_tile, k_in) if w_transposed else (k_in, n_tile)
    scratch = [
        pltpu.VMEM((rows, k_in), bf16),  # x_in_vm
        pltpu.VMEM(wo_vm_shape, w_o.dtype),  # wo_vm
        pltpu.VMEM((rows, hidden), bf16),  # partial_vm
    ]
    if is_fp8:
        scratch += [
            pltpu.VMEM((rows, k_in), jnp.float8_e4m3fn),  # x_q_vm
            pltpu.VMEM((rows, LANES), f32),  # x_sc_vm
            pltpu.VMEM((hidden,), f32),  # w_sc_vm
        ]
    scratch += [
        pltpu.VMEM((rows, half), bf16),  # r1
        pltpu.VMEM((rows, half), wdt),  # ps
        pltpu.VMEM((N_CHIPS, rows, wmax), wdt),  # r2
        pltpu.VMEM((rows, wmax), bf16),  # fin
        pltpu.VMEM((rows, hidden), bf16),  # blk_vm
        pltpu.VMEM((hc_rows, width), bf16),  # res_vm
        pltpu.VMEM((hc_rows, width), bf16),  # xn_vm
        pltpu.VMEM((hc_rows, hidden), bf16),  # mixed_vm
        pltpu.VMEM((rows, branches), f32),  # pinj_vm
        pltpu.VMEM((width,), bf16),  # w_vm
        pltpu.VMEM((lowrank, width), bf16),  # dn_vm
        pltpu.VMEM((width, lowrank), bf16),  # up_vm
    ]
    if inject:
        scratch += [
            pltpu.VMEM((hc_rows, branches), f32),  # injo_vm
            pltpu.VMEM((branches, width), bf16),  # injw_vm
        ]
    scratch += [
        pltpu.SemaphoreType.DMA((9,)),  # ld_sem
        pltpu.SemaphoreType.DMA((3,)),  # st_sem
        pltpu.SemaphoreType.DMA((1,)),  # s1s
        pltpu.SemaphoreType.DMA((N_CHIPS,)),  # s1r
        pltpu.SemaphoreType.DMA((1,)),  # s2s
        pltpu.SemaphoreType.DMA((N_CHIPS,)),  # s2r
        pltpu.SemaphoreType.DMA((1,)),  # s3s
        pltpu.SemaphoreType.DMA((N_CHIPS,)),  # agr
        pltpu.SemaphoreType.DMA((1,)),  # fws
        pltpu.SemaphoreType.DMA((1,)),  # fwr
    ]

    extra = {"interpret": interpret} if isinstance(interpret, pltpu.InterpretParams) else {}
    if interpret and not extra:
        extra = {"interpret": True}
    tag = "fp8" if is_fp8 else ("bf16t" if w_transposed else "bf16")
    outs = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=[pl.BlockSpec(memory_space=space)] * len(in_args),
        out_specs=[pl.BlockSpec(memory_space=space)] * len(out_shape),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id, vmem_limit_bytes=VMEM_LIMIT
        ),
        name=f"fused_oproj_ar_hc_{tag}_{wire}_m{rows}_k{k_in}",
        **extra,
    )(*in_args)
    mixed = outs[0]
    next_inj = outs[1] if inject else None
    combined = outs[-1]
    return mixed, next_inj, combined


def fallback_oproj_ar_hc_local(
    x_attn: jax.Array,
    w_o: jax.Array,
    w_o_scale: jax.Array | None,
    hyper_input: jax.Array,
    prev_injection: jax.Array,
    hc_norm_w: jax.Array,
    hc_down_w: jax.Array,
    hc_up_w: jax.Array,
    hc_inject_w: jax.Array | None = None,
    *,
    axis: str,
    branches: int,
    hidden: int,
    eps: float,
    w_transposed: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    """Pure JAX fallback inside the same shard_map program for buckets outside
    the Pallas kernel range (e.g. M > 384 prefill or M % 16 != 0)."""
    f32, bf16 = jnp.float32, jnp.bfloat16
    rows_fb, k_in_fb = x_attn.shape
    expected_w_fb = (hidden, k_in_fb) if w_transposed else (k_in_fb, hidden)
    if tuple(w_o.shape) != expected_w_fb:
        raise ValueError(
            f"fallback_oproj_ar_hc w_o shape {tuple(w_o.shape)} != expected {expected_w_fb} "
            f"(x_attn={tuple(x_attn.shape)}, hidden={hidden}, w_transposed={w_transposed})"
        )
    if w_o.dtype == jnp.float8_e4m3fn:
        from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

        partial = xla_quantized_matmul(x_attn, w_o, w_o_scale)
    else:
        dn = (((1,), (1,)), ((), ())) if w_transposed else (((1,), (0,)), ((), ()))
        partial = lax.dot_general(
            x_attn, w_o, dimension_numbers=dn, preferred_element_type=f32
        ).astype(bf16)
    block = lax.psum(partial, axis).astype(bf16)

    # Exact HC combine + per-branch GemmaRMSNorm + mix + injection gate (fold=False)
    res_f32 = hyper_input.astype(f32)
    blk_f32 = block.astype(f32)
    w_f32 = hc_norm_w.astype(f32)
    comb_parts = []
    norm_parts = []
    for b in range(branches):
        start = b * hidden
        h = (res_f32[:, start : start + hidden] + blk_f32 * prev_injection[:, b : b + 1]).astype(
            bf16
        )
        comb_parts.append(h)
        hf = h.astype(f32)
        var = jnp.sum(hf * hf, axis=-1, keepdims=True) / hidden
        n = (hf * lax.rsqrt(var + eps) * (1.0 + w_f32[None, start : start + hidden])).astype(
            bf16
        )
        norm_parts.append(n)
    combined = jnp.concatenate(comb_parts, axis=-1)
    xn = jnp.concatenate(norm_parts, axis=-1)

    nt = (((1,), (1,)), ((), ()))
    down_acc = lax.dot_general(xn, hc_down_w, dimension_numbers=nt, preferred_element_type=f32)
    gate = (down_acc.astype(bf16) / branches).astype(bf16)
    gate = jax.nn.silu(gate.astype(f32)).astype(bf16)

    mixed = None
    for b in range(branches):
        start = b * hidden
        logits = (
            lax.dot_general(
                gate,
                hc_up_w[start : start + hidden, :],
                dimension_numbers=nt,
                preferred_element_type=f32,
            )
            .astype(bf16)
            .astype(f32)
        )
        w = jax.nn.sigmoid(logits) * xn[:, start : start + hidden].astype(f32)
        mixed = w if mixed is None else mixed + w
    mixed = (mixed / branches).astype(bf16)

    next_inj = None
    if hc_inject_w is not None:
        inj_logits = (
            lax.dot_general(
                xn, hc_inject_w, dimension_numbers=nt, preferred_element_type=f32
            )
            .astype(bf16)
            .astype(f32)
        )
        next_inj = 2.0 * jax.nn.sigmoid(inj_logits / branches)
    return mixed, next_inj, combined


def local_body(
    x_attn: jax.Array,
    w_o: jax.Array,
    w_o_scale: jax.Array | None,
    hyper_input: jax.Array,
    prev_injection: jax.Array,
    hc_norm_w: jax.Array,
    hc_down_w: jax.Array,
    hc_up_w: jax.Array,
    hc_inject_w: jax.Array | None = None,
    *,
    axis: str,
    branches: int,
    hidden: int,
    eps: float,
    w_transposed: bool = False,
    pairs=DEFAULT_PAIRS,
    wire: str = "bf16",
    max_rows: int = MAX_ROWS,
    collective_id: int = COLLECTIVE_ID,
    interpret=False,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    """Static-row dispatch inside shard_map: Pallas fused kernel for decode
    buckets (M <= max_rows and M % 16 == 0), pure JAX fallback otherwise."""
    rows, k_in = x_attn.shape
    lowrank = hc_down_w.shape[0]
    if supports(
        rows, k_in, hidden, branches, lowrank, w_o.dtype, max_rows=max_rows, wire=wire
    ):
        return fused_oproj_ar_hc_local(
            x_attn,
            w_o,
            w_o_scale,
            hyper_input,
            prev_injection,
            hc_norm_w,
            hc_down_w,
            hc_up_w,
            hc_inject_w,
            axis=axis,
            branches=branches,
            hidden=hidden,
            eps=eps,
            w_transposed=w_transposed,
            pairs=pairs,
            wire=wire,
            collective_id=collective_id,
            interpret=interpret,
        )
    return fallback_oproj_ar_hc_local(
        x_attn,
        w_o,
        w_o_scale,
        hyper_input,
        prev_injection,
        hc_norm_w,
        hc_down_w,
        hc_up_w,
        hc_inject_w,
        axis=axis,
        branches=branches,
        hidden=hidden,
        eps=eps,
        w_transposed=w_transposed,
    )


def global_fn(
    mesh,
    *,
    axis: str,
    branches: int,
    hidden: int,
    eps: float,
    is_fp8: bool,
    w_transposed: bool,
    pairs=DEFAULT_PAIRS,
    wire: str = "bf16",
    max_rows: int = MAX_ROWS,
    collective_id: int = COLLECTIVE_ID,
    interpret=False,
):
    """Build the global sharded JAX function for torch_tpu ``jax_op``."""
    from jax.sharding import PartitionSpec

    spec = PartitionSpec(axis)
    rep = PartitionSpec()
    body = functools.partial(
        local_body,
        axis=axis,
        branches=branches,
        hidden=hidden,
        eps=eps,
        w_transposed=w_transposed,
        pairs=pairs,
        wire=wire,
        max_rows=max_rows,
        collective_id=collective_id,
        interpret=interpret,
    )

    if is_fp8:
        in_specs = (spec, spec, spec, spec, spec, rep, rep, rep, rep)
        out_specs = (spec, spec, spec)

        def fn(
            x_attn: jax.Array,
            w_o: jax.Array,
            w_o_scale: jax.Array,
            hyper_input: jax.Array,
            prev_injection: jax.Array,
            hc_norm_w: jax.Array,
            hc_down_w: jax.Array,
            hc_up_w: jax.Array,
            hc_inject_w: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return jax.shard_map(
                body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
            )(
                x_attn,
                w_o,
                w_o_scale,
                hyper_input,
                prev_injection,
                hc_norm_w,
                hc_down_w,
                hc_up_w,
                hc_inject_w,
            )

        return fn, in_specs, out_specs

    in_specs = (spec, spec, spec, spec, rep, rep, rep, rep)
    out_specs = (spec, spec, spec)

    def _bf16_body(x_attn, w_o, hyper_input, prev_injection, nw, dw, uw, iw):
        return body(x_attn, w_o, None, hyper_input, prev_injection, nw, dw, uw, iw)

    def fn(
        x_attn: jax.Array,
        w_o: jax.Array,
        hyper_input: jax.Array,
        prev_injection: jax.Array,
        hc_norm_w: jax.Array,
        hc_down_w: jax.Array,
        hc_up_w: jax.Array,
        hc_inject_w: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return jax.shard_map(
            _bf16_body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )(
            x_attn,
            w_o,
            hyper_input,
            prev_injection,
            hc_norm_w,
            hc_down_w,
            hc_up_w,
            hc_inject_w,
        )

    return fn, in_specs, out_specs


def reference_numpy(
    x_attn_all: np.ndarray,
    w_o_all: np.ndarray,
    hyper_input: np.ndarray,
    prev_injection: np.ndarray,
    hc_norm_w: np.ndarray,
    hc_down_w: np.ndarray,
    hc_up_w: np.ndarray,
    hc_inject_w: np.ndarray | None,
    *,
    branches: int,
    hidden: int,
    eps: float,
    w_o_scale_all: np.ndarray | None = None,
    w_transposed: bool = False,
    pairs=DEFAULT_PAIRS,
    wire: str = "bf16",
    bf16_round=None,
    fp8_quant=None,
    exact_dot: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Exact pure-NumPy 8-rank reference matching Stage 1 (OProj) + Stage 2
    (H8 hierarchical AR) + Stage 3 (HC combine-mix, fold=False)."""
    if bf16_round is None:
        def bf16_round(arr):
            x = np.asarray(arr, dtype=np.float32)
            u = x.view(np.uint32)
            lsb = (u >> 16) & np.uint32(1)
            return ((u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)).view(np.float32)

    pairs = check_pairs(pairs)
    rows = x_attn_all.shape[1]
    partials = np.empty((N_MEMBERS, rows, hidden), dtype=np.float32)
    def _mm(a, b):
        if exact_dot:
            return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        return (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float32)

    for r in range(N_MEMBERS):
        xr = bf16_round(x_attn_all[r])
        if w_o_scale_all is not None:
            assert fp8_quant is not None
            x_sc = np.max(np.abs(xr), axis=1, keepdims=True) / np.float32(448.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = np.where(x_sc == 0, np.float32(0.0), np.float32(1.0) / x_sc)
            xq = fp8_quant(xr * inv)
            wq = fp8_quant(w_o_all[r])
            acc = _mm(xq, wq)
            acc = acc * x_sc * w_o_scale_all[r][None, :].astype(np.float32)
            partials[r] = bf16_round(acc)
        else:
            wr = bf16_round(w_o_all[r])
            acc = _mm(xr, wr.T) if w_transposed else _mm(xr, wr)
            partials[r] = bf16_round(acc)

    # H8 hierarchical all-reduce in exact chip order
    pair_sums = [partials[a] + partials[b] for a, b in pairs]
    if wire == "bf16":
        pair_sums = [bf16_round(t) for t in pair_sums]
    ar = pair_sums[0].copy()
    for t in pair_sums[1:]:
        ar = ar + t
    block = bf16_round(ar)

    # HC combine-mix (fold=False strictly)
    res_f32 = bf16_round(hyper_input)
    pinj_f32 = np.asarray(prev_injection, dtype=np.float32)
    w_f32 = bf16_round(hc_norm_w)
    dn_f32 = bf16_round(hc_down_w)
    up_f32 = bf16_round(hc_up_w)
    combined = np.empty_like(res_f32)
    xn = np.empty_like(res_f32)

    for b in range(branches):
        start = b * hidden
        h = bf16_round(res_f32[:, start : start + hidden] + block * pinj_f32[:, b : b + 1])
        combined[:, start : start + hidden] = h
        var = np.sum(h * h, axis=-1, keepdims=True) / np.float32(hidden)
        rsqrt = np.float32(1.0) / np.sqrt(var + np.float32(eps))
        xn[:, start : start + hidden] = bf16_round(
            h * rsqrt * (np.float32(1.0) + w_f32[None, start : start + hidden])
        )

    next_inj = None
    if hc_inject_w is not None:
        injw_f32 = bf16_round(hc_inject_w)
        logits = np.empty((rows, branches), dtype=np.float32)
        for j in range(branches):
            acc_j = np.zeros((rows, hidden), dtype=np.float32)
            for b in range(branches):
                start = b * hidden
                acc_j = acc_j + xn[:, start : start + hidden] * injw_f32[j : j + 1, start : start + hidden]
            logits[:, j] = bf16_round(np.sum(acc_j, axis=1))
        next_inj = np.float32(2.0) / (np.float32(1.0) + np.exp(-logits / np.float32(branches)))

    down_acc = _mm(xn, dn_f32.T)
    gate = bf16_round(bf16_round(down_acc) / np.float32(branches))
    gate = bf16_round(gate / (np.float32(1.0) + np.exp(-gate)))

    mixed = np.zeros((rows, hidden), dtype=np.float32)
    for b in range(branches):
        start = b * hidden
        u = bf16_round(_mm(gate, up_f32[start : start + hidden, :].T))
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-u))
        mixed = mixed + sig * xn[:, start : start + hidden]
    mixed = bf16_round(mixed / np.float32(branches))
    return mixed, next_inj, combined
