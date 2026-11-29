"""Fused hyper-connection combine + mix (Pallas): one pass over the [Tl, 4*2560] residual.

Phase 1 streams x (combine + norm into VMEM xn); the d / inj matmul of each mr-row tile runs on
the MXU under the next tile's phase-1 VPU work; phase 2 builds gate and block_in by lane chunks
over all Tl rows, so each wu tile is pushed into the MXU once.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.baseline_kernels.moe.host import HIDDEN_LANE_BLOCK
from q38jax.baseline_kernels.moe.kernel import FP8_PER_WORD
from q38jax.baseline_kernels.moe.layer import quant_dense_tile
from q38jax.config import BF16, F32

_VMEM_LIMIT = 60 * 1024 * 1024
_NT = (((1,), (1,)), ((), ()))  # a @ b.T: wd / wi arrive transposed (see combine_mix)
_QROWS = 128  # rows per quantize staging tile (two in VMEM)


def _kernel(*refs, combine: bool, emit_x: bool, inject: bool, quant: bool, nidx: int,
            rows: int, lc: int, mr: int):
    it = iter(refs)
    idx_sm = next(it)
    idx = tuple(idx_sm[k] for k in range(nidx))
    x_hbm = next(it)
    out_hbm, injp_ref = (next(it), next(it)) if combine else (None, None)
    norm_ref, wdt_hbm, wu_hbm = next(it), next(it), next(it)
    wit_hbm = next(it) if inject else None
    xo_hbm = next(it) if emit_x else None
    bin_ref = next(it)
    inj_ref = next(it) if inject else None
    q_ref, a_ref = (next(it), next(it)) if quant else (None, None)
    t = x_hbm.shape[0]
    nt = t // mr
    # One ref per tile: tile T - 1's matmul reads another ref than tile T's phase 1 writes, so the
    # scheduler can interleave them.
    xn_tiles = [next(it) for _ in range(nt)]
    xbuf, obuf, nrm, wdi, wu, di_ref, in_sem, out_sem, w_sem = (next(it) for _ in range(9))
    qst, ast, q_sem = it if quant else (None, None, None)

    n = t // rows
    rank = wu.shape[0]
    m = mr // rows  # phase-1 steps per tile
    kc = C.HS // m
    nx, no = xbuf.shape[0], obuf.shape[0]
    # xo leaves from its x slot, so refilling a slot first waits for the xo DMA of two steps ago.
    ahead = nx - 2 if emit_x else nx - 1
    # wi rides along as extra rows of wd: N = 320 + 4 still fits the two MXU column tiles that
    # 320 needs, where a separate N = 4 matmul costs a full tile pass over xn.
    wcopies = [pltpu.make_async_copy(wdt_hbm.at[idx], wdi.at[pl.ds(0, rank)], w_sem.at[0]),
               pltpu.make_async_copy(wu_hbm.at[idx], wu, w_sem.at[1])]
    if inject:
        wcopies.append(pltpu.make_async_copy(wit_hbm.at[idx], wdi.at[pl.ds(rank, C.S)],
                                             w_sem.at[2]))
    for cp in wcopies:  # overlaps phase 1
        cp.start()

    def in_copies(i):
        cps = [pltpu.make_async_copy(x_hbm.at[pl.ds(i * rows, rows)], xbuf.at[i % nx],
                                     in_sem.at[0, i % nx])]
        if combine:
            cps.append(pltpu.make_async_copy(out_hbm.at[pl.ds(i * rows, rows)], obuf.at[i % no],
                                             in_sem.at[1, i % no]))
        return cps

    def xo_copy(i):
        return pltpu.make_async_copy(xbuf.at[i % nx], xo_hbm.at[pl.ds(i * rows, rows)],
                                     out_sem.at[i % nx])

    for i in range(min(ahead, n)):
        for cp in in_copies(i):
            cp.start()
    nrm[...] = jnp.broadcast_to(1.0 + norm_ref[...].astype(F32), nrm.shape)

    def phase1(tile: int, j, carry):
        i = tile * m + j
        slot = i % nx
        for cp in in_copies(i):
            cp.wait()
        if emit_x:
            @pl.when(i >= 2)
            def _():
                xo_copy(i - 2).wait()

        @pl.when(i + ahead < n)
        def _():
            for cp in in_copies(i + ahead):
                cp.start()

        if tile:  # K chunk j of the previous tile's d / inj matmul
            k0 = pl.multiple_of(j * kc, kc)
            part = jax.lax.dot_general(xn_tiles[tile - 1][:, pl.ds(k0, kc)],
                                       wdi[:, pl.ds(k0, kc)], _NT, preferred_element_type=F32)
            prev = pl.ds((tile - 1) * mr, mr)
            di_ref[prev, :] = part + jnp.where(j == 0, 0.0, di_ref[prev, :])

        r0 = pl.multiple_of(j * rows, rows)
        if combine:
            alpha = 1.0 + jnp.tanh(injp_ref[pl.ds(i * rows, rows), :].astype(F32) / (2 * C.S))
            o = obuf[i % no].astype(F32)
        for s in range(C.S):
            sl = pl.ds(s * C.H, C.H)
            xs = xbuf[slot, :, sl].astype(F32)
            if combine:
                xb = (xs + o * alpha[:, s:s + 1]).astype(BF16)
                if emit_x:
                    xbuf[slot, :, sl] = xb
                xs = xb.astype(F32)
            r = jax.lax.rsqrt(jnp.mean(xs * xs, -1, keepdims=True) + C.EPS)
            xn = ((xs * r).reshape(rows // 8, 8, C.H) * nrm[:, sl]).reshape(rows, C.H)
            xn_tiles[tile][pl.ds(r0, rows), sl] = xn.astype(BF16)
        if emit_x:
            xo_copy(i).start()
        return carry

    for tile in range(nt):
        if tile == 1:
            for cp in wcopies[:1] + wcopies[2:]:
                cp.wait()
        jax.lax.fori_loop(0, m, functools.partial(phase1, tile), 0)
    for cp in (wcopies if nt == 1 else wcopies[1:2]):
        cp.wait()

    di = jax.lax.dot_general(xn_tiles[-1][...], wdi[...], _NT, preferred_element_type=F32)
    if nt > 1:
        di_ref[pl.ds(t - mr, mr), :] = di
        di = di_ref[...]
    d = di[:, :rank].astype(BF16).astype(F32)
    if inject:
        inj_ref[...] = di[:, rank:rank + C.S].astype(BF16)
    # u / 2 is exact in bf16, so z = bf16(u/2 @ wu) = bf16(u @ wu) / 2 and sigmoid = (1 + tanh z) / 2.
    uh = (0.5 * jax.nn.silu(d / C.S)).astype(BF16)

    def phase2(c, carry):
        c0 = pl.multiple_of(c * lc, lc)
        acc = None
        for s in range(C.S):
            sl = pl.ds(s * C.H + c0, lc)
            z = jnp.dot(uh, wu[:, sl], preferred_element_type=F32).astype(BF16).astype(F32)
            xn = jnp.concatenate([xt[:, sl] for xt in xn_tiles], 0)
            term = (1.0 + jnp.tanh(z)) * xn.astype(F32)
            acc = term if acc is None else acc + term
        bin_ref[:, pl.ds(c0, lc)] = (acc * (0.5 / C.S)).astype(BF16)
        return carry

    jax.lax.fori_loop(0, C.H // lc, phase2, 0)
    if quant:  # the MoE wire rows of block_in (moe layer.quant_dense_rows), via VMEM staging
        words, qr = C.H // (FP8_PER_WORD * HIDDEN_LANE_BLOCK), _QROWS

        def q_copies(i):
            slot = i % 2
            return [pltpu.make_async_copy(qst.at[slot], q_ref.at[pl.ds(i * qr * words, qr * words)],
                                          q_sem.at[0, slot]),
                    pltpu.make_async_copy(ast.at[slot], a_ref.at[pl.ds(i * qr, qr)], q_sem.at[1, slot])]

        nq = t // qr
        for i in range(nq):
            if i >= 2:
                for cp in q_copies(i - 2):
                    cp.wait()
            quant_dense_tile(bin_ref[pl.ds(i * qr, qr), :], qst.at[i % 2], ast.at[i % 2], words)
            for cp in q_copies(i):
                cp.start()
        for i in range(max(nq - 2, 0), nq):
            for cp in q_copies(i):
                cp.wait()
    if emit_x:
        for i in range(max(n - 2, 0), n):
            xo_copy(i).wait()


def combine_mix(x: jax.Array, out: jax.Array | None, inj_prev: jax.Array | None, p: dict,
                idx: tuple[int | jax.Array, ...] = (), emit_x: bool = True, tm: int = 128,
                lc: int = 1280, mr: int = 256, interpret: bool = False
                ) -> tuple[jax.Array | None, jax.Array, jax.Array | None]:
    """x [Tl, HS]; out [Tl, H] / inj_prev [Tl, S] or None (no combine); p: norm, wd, wu, wi?
    stacked over leading dims that idx selects in-kernel (scalar prefetch: idx may be traced).
    tm / lc: phase-1 row chunk / phase-2 lane chunk; mr: d-matmul row tile, run one tile behind phase 1.

    Returns (x_new or x, or None without emit_x; block_in [Tl, H]; inj [Tl, S] or None).
    """
    xo, bi, inj, _ = _combine_mix(x, out, inj_prev, p, _idx(idx), emit_x, False, tm, lc, mr,
                                  interpret)
    return xo, bi, inj


def combine_mix_wire(x: jax.Array, out: jax.Array | None, inj_prev: jax.Array | None, p: dict,
                     idx: tuple[int | jax.Array, ...] = (), emit_x: bool = True, tm: int = 128,
                     lc: int = 1280, mr: int = 256, interpret: bool = False
                     ) -> tuple[jax.Array | None, jax.Array, jax.Array | None, tuple[jax.Array, jax.Array]]:
    """combine_mix plus moe layer.quant_dense_rows(block_in) from the same kernel."""
    xo, bi, inj, wire = _combine_mix(x, out, inj_prev, p, _idx(idx), emit_x, True, tm, lc, mr,
                                     interpret)
    if wire is None:
        raise ValueError("combine_mix_wire: kernel returned no wire rows")
    return xo, bi, inj, wire


def _idx(idx: tuple[int | jax.Array, ...]) -> jax.Array:
    """idx as int32 [len(idx)] ([1] dummy when empty: scalar prefetch needs an operand)."""
    return jnp.stack([jnp.asarray(i, jnp.int32) for i in idx] or [jnp.int32(0)])


@functools.partial(jax.jit, static_argnums=(5, 6, 7, 8, 9, 10))
def _combine_mix(x: jax.Array, out: jax.Array | None, inj_prev: jax.Array | None, p: dict,
                 idx: jax.Array, emit_x: bool, quant: bool, tm: int, lc: int, mr: int,
                 interpret: bool) -> tuple[jax.Array | None, jax.Array, jax.Array | None,
                                           tuple[jax.Array, jax.Array] | None]:
    t = x.shape[0]
    combine, inject = out is not None, "wi" in p
    emit = combine and emit_x
    if lc <= 0 or C.H % lc or lc % 128:
        raise ValueError(f"combine_mix: lc {lc} must be a positive multiple of 128 dividing {C.H}")
    if tm <= 0 or tm % 16:
        raise ValueError(f"combine_mix: tm {tm} must be a positive multiple of 16")
    rows, mr = min(tm, t), min(mr, t)
    if t % rows or t % mr or mr % rows or x.dtype != BF16:
        raise ValueError(f"combine_mix: rows {t} not a multiple of tm {rows} / mr {mr}, mr not of "
                         f"tm, or x {x.dtype} not bf16")
    if mr < t and (C.HS // 128) % (mr // rows):
        raise ValueError(f"combine_mix: {mr // rows} phase-1 steps per tile must split {C.HS} "
                         "into 128-lane chunks")
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    full = lambda shape: pl.BlockSpec(shape, lambda i, s: (0,) * len(shape),
                                      pipeline_mode=pl.Buffered(1))
    norm = p["norm"]  # [..., HS], or [..., 1, HS] as fast.py hoists it out of the layer loop
    if norm.shape[-2:] != (1, C.HS):
        norm = norm.reshape(norm.shape[:-1] + (1, C.HS))
    nidx = norm.ndim - 2
    if idx.shape != (max(nidx, 1),):
        raise ValueError(f"combine_mix: idx {idx.shape} for {nidx} stacked dims")
    # TPU stores [.., 10240, 320] / [.., 10240, 4] with 10240 minor: the transposes are bitcasts,
    # while row-major operands cost a full relayout of the stacked weights every call.
    wdt = jnp.swapaxes(p["wd"], -1, -2)
    ins = [x] + ([out, inj_prev] if combine else []) + [norm, wdt, p["wu"]]
    in_specs = ([hbm] + ([hbm, full(inj_prev.shape)] if combine else [])
                + [pl.BlockSpec((None,) * nidx + (1, C.HS),
                                lambda i, s: tuple(s[k] for k in range(nidx)) + (0, 0)), hbm, hbm])
    if inject:
        ins.append(jnp.swapaxes(p["wi"], -1, -2))
        in_specs.append(hbm)
    shapes = (([(t, C.HS)] if emit else []) + [(t, C.H)] + ([(t, C.S)] if inject else []))
    words = C.H // (FP8_PER_WORD * HIDDEN_LANE_BLOCK)
    qshapes = [(t * words, HIDDEN_LANE_BLOCK), (t, 1)] if quant else []
    if quant and t % _QROWS:
        raise ValueError(f"combine_mix: {t} rows do not split into {_QROWS}-row quantize tiles")
    out_specs = ([hbm] if emit else []) + [full(s) for s in shapes[int(emit):]] + [hbm] * len(qshapes)
    rank = p["wu"].shape[-2]
    # Phase 1 keeps the whole chunk's xn resident: Tl > ~1024 rows overflows VMEM.
    nw = rank + 16 if inject else rank
    nx = 4  # x slots: prefetch two steps ahead while xo drains from its slot
    no = nx - 1 if emit else nx
    vmem = 4 * 8 * C.HS + 2 * (t * C.HS + nx * rows * C.HS + no * rows * C.H * combine
                + (2 * rank + 16) * C.HS + t * C.H + t * 128 * (inject + combine)
                + 2 * t * nw * (mr < t)) + quant * 2 * _QROWS * (C.H + 4 * 128)
    if vmem > _VMEM_LIMIT:
        raise ValueError(f"combine_mix: {t} rows need ~{vmem >> 20} MiB VMEM, over "
                         f"{_VMEM_LIMIT >> 20} MiB (tile the rows before raising Tl)")
    dummy = (1, 8, 128)  # unused buffers
    scratch = [pltpu.VMEM((mr, C.HS), BF16) for _ in range(t // mr)] + [
               pltpu.VMEM((nx, rows, C.HS), BF16),
               pltpu.VMEM((no, rows, C.H) if combine else dummy, BF16),
               pltpu.VMEM((8, C.HS), F32),
               pltpu.VMEM((nw, C.HS), BF16),
               pltpu.VMEM((rank, C.HS), BF16),
               pltpu.VMEM((t, nw) if mr < t else dummy[1:], F32),
               pltpu.SemaphoreType.DMA((2, nx)), pltpu.SemaphoreType.DMA((nx,)),
               pltpu.SemaphoreType.DMA((3,))]
    if quant:
        scratch += [pltpu.VMEM((2, _QROWS * words, HIDDEN_LANE_BLOCK), jnp.uint32),
                    pltpu.VMEM((2, _QROWS, 1), jnp.int32), pltpu.SemaphoreType.DMA((2, 2))]
    res = list(pl.pallas_call(
        functools.partial(_kernel, combine=combine, emit_x=emit, inject=inject, quant=quant,
                          nidx=nidx, rows=rows, lc=lc, mr=mr),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(1,), in_specs=in_specs, out_specs=out_specs,
            scratch_shapes=scratch),
        out_shape=[jax.ShapeDtypeStruct(s, BF16) for s in shapes]
        + [jax.ShapeDtypeStruct(s, d) for s, d in zip(qshapes, (jnp.uint32, jnp.int32))],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        name="combine_mix",
        interpret=interpret,
    )(idx, *ins))
    xo = res.pop(0) if emit else (x if emit_x else None)
    bi = res.pop(0)
    inj = res.pop(0) if inject else None
    return xo, bi, inj, ((res[0], res[1]) if quant else None)
