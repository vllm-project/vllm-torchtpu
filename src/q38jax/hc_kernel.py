"""Fused hyper-connection combine + mix (Pallas): one pass over the [Tl, 4*2560] residual.

One call covers all Tl rows so each weight tile is pushed into the MXU once (per 128-row tile the
pushes bound the kernel): phase 1 streams x (combine + norm into VMEM xn), one d / inj matmul,
phase 2 builds gate and block_in by lane chunks.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.config import BF16, F32

_VMEM_LIMIT = 60 * 1024 * 1024
_NT = (((1,), (1,)), ((), ()))  # a @ b.T: wd / wi arrive transposed (see combine_mix)


def _kernel(*refs, combine: bool, emit_x: bool, inject: bool, idx: tuple[int, ...], rows: int,
            lc: int):
    it = iter(refs)
    x_hbm = next(it)
    out_hbm, injp_ref = (next(it), next(it)) if combine else (None, None)
    norm_ref, wdt_hbm, wu_hbm = next(it), next(it), next(it)
    wit_hbm = next(it) if inject else None
    xo_hbm = next(it) if emit_x else None
    bin_ref = next(it)
    inj_ref = next(it) if inject else None
    xn_ref, xbuf, obuf, xobuf, wdi, wu, in_sem, out_sem, w_sem = it

    t = xn_ref.shape[0]
    n = t // rows
    rank = wu.shape[0]
    # wi rides along as extra rows of wd: N = 320 + 4 still fits the two MXU column tiles that
    # 320 needs, where a separate N = 4 matmul costs a full tile pass over xn.
    wcopies = [pltpu.make_async_copy(wdt_hbm.at[idx], wdi.at[pl.ds(0, rank)], w_sem.at[0]),
               pltpu.make_async_copy(wu_hbm.at[idx], wu, w_sem.at[1])]
    if inject:
        wcopies.append(pltpu.make_async_copy(wit_hbm.at[idx], wdi.at[pl.ds(rank, C.S)],
                                             w_sem.at[2]))
    for cp in wcopies:  # overlaps phase 1
        cp.start()

    def in_copies(i, slot):
        cps = [pltpu.make_async_copy(x_hbm.at[pl.ds(i * rows, rows)], xbuf.at[slot],
                                     in_sem.at[0, slot])]
        if combine:
            cps.append(pltpu.make_async_copy(out_hbm.at[pl.ds(i * rows, rows)], obuf.at[slot],
                                             in_sem.at[1, slot]))
        return cps

    def xo_copy(i, slot):
        return pltpu.make_async_copy(xobuf.at[slot], xo_hbm.at[pl.ds(i * rows, rows)],
                                     out_sem.at[slot])

    for cp in in_copies(0, 0):
        cp.start()

    def phase1(i, carry):
        slot = i % 2
        for cp in in_copies(i, slot):
            cp.wait()

        @pl.when(i + 1 < n)
        def _():
            for cp in in_copies(i + 1, 1 - slot):
                cp.start()

        if emit_x:
            @pl.when(i >= 2)
            def _():
                xo_copy(i - 2, slot).wait()

        r0 = pl.multiple_of(i * rows, rows)
        if combine:
            alpha = 1.0 + jnp.tanh(injp_ref[pl.ds(r0, rows), :].astype(F32) / (2 * C.S))
            o = obuf[slot].astype(F32)
        for s in range(C.S):
            sl = pl.ds(s * C.H, C.H)
            xs = xbuf[slot, :, sl].astype(F32)
            if combine:
                xb = (xs + o * alpha[:, s:s + 1]).astype(BF16)
                if emit_x:
                    xobuf[slot, :, sl] = xb
                xs = xb.astype(F32)
            r = jax.lax.rsqrt(jnp.mean(xs * xs, -1, keepdims=True) + C.EPS)
            xn = xs * r * (1.0 + norm_ref[:, sl].astype(F32))
            xn_ref[pl.ds(r0, rows), sl] = xn.astype(BF16)
        if emit_x:
            xo_copy(i, slot).start()
        return carry

    jax.lax.fori_loop(0, n, phase1, 0)
    for cp in wcopies:
        cp.wait()

    di = jax.lax.dot_general(xn_ref[...], wdi[...], _NT, preferred_element_type=F32)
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
            term = (1.0 + jnp.tanh(z)) * xn_ref[:, sl].astype(F32)
            acc = term if acc is None else acc + term
        bin_ref[:, pl.ds(c0, lc)] = (acc * (0.5 / C.S)).astype(BF16)
        return carry

    jax.lax.fori_loop(0, C.H // lc, phase2, 0)
    if emit_x:
        for i in range(max(n - 2, 0), n):
            xo_copy(i, i % 2).wait()


@functools.partial(jax.jit, static_argnames=("idx", "emit_x", "tm", "lc", "interpret"))
def combine_mix(x: jax.Array, out: jax.Array | None, inj_prev: jax.Array | None, p: dict,
                idx: tuple[int, ...] = (), emit_x: bool = True, tm: int = 128, lc: int = 1280,
                interpret: bool = False) -> tuple[jax.Array | None, jax.Array, jax.Array | None]:
    """x [Tl, HS]; out [Tl, H] / inj_prev [Tl, S] or None (no combine); p: norm, wd, wu, wi?
    stacked over leading dims that idx selects (no per-layer weight copy). tm / lc: phase-1 row
    chunk / phase-2 lane chunk.

    Returns (x_new or x, or None without emit_x; block_in [Tl, H]; inj [Tl, S] or None).
    """
    t = x.shape[0]
    combine, inject = out is not None, "wi" in p
    emit = combine and emit_x
    if lc <= 0 or C.H % lc or lc % 128:
        raise ValueError(f"combine_mix: lc {lc} must be a positive multiple of 128 dividing {C.H}")
    if tm <= 0 or tm % 16:
        raise ValueError(f"combine_mix: tm {tm} must be a positive multiple of 16")
    rows = min(tm, t)
    if t % rows or x.dtype != BF16:
        raise ValueError(f"combine_mix: rows {t} not a multiple of {rows}, or x {x.dtype} not bf16")
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape),
                                      pipeline_mode=pl.Buffered(1))
    norm = p["norm"].reshape(p["norm"].shape[:-1] + (1, C.HS))
    # TPU stores [.., 10240, 320] / [.., 10240, 4] with 10240 minor: the transposes are bitcasts,
    # while row-major operands cost a full relayout of the stacked weights every call.
    wdt = jnp.swapaxes(p["wd"], -1, -2)
    ins = [x] + ([out, inj_prev] if combine else []) + [norm, wdt, p["wu"]]
    in_specs = ([hbm] + ([hbm, full(inj_prev.shape)] if combine else [])
                + [pl.BlockSpec((None,) * len(idx) + (1, C.HS), lambda i: idx + (0, 0)), hbm, hbm])
    if inject:
        ins.append(jnp.swapaxes(p["wi"], -1, -2))
        in_specs.append(hbm)
    shapes = (([(t, C.HS)] if emit else []) + [(t, C.H)] + ([(t, C.S)] if inject else []))
    out_specs = ([hbm] if emit else []) + [full(s) for s in shapes[int(emit):]]
    rank = p["wu"].shape[-2]
    # Phase 1 keeps the whole chunk's xn resident: Tl > ~1024 rows overflows VMEM.
    vmem = 2 * (t * C.HS + 2 * rows * C.HS * (1 + emit) + 2 * rows * C.H * combine
                + (2 * rank + 16) * C.HS + t * C.H + t * 128 * (inject + combine))
    if vmem > _VMEM_LIMIT:
        raise ValueError(f"combine_mix: {t} rows need ~{vmem >> 20} MiB VMEM, over "
                         f"{_VMEM_LIMIT >> 20} MiB (tile the rows before raising Tl)")
    dummy = (1, 8, 128)  # unused buffers
    scratch = [pltpu.VMEM((t, C.HS), BF16), pltpu.VMEM((2, rows, C.HS), BF16),
               pltpu.VMEM((2, rows, C.H) if combine else dummy, BF16),
               pltpu.VMEM((2, rows, C.HS) if emit else dummy, BF16),
               pltpu.VMEM((rank + 16 if inject else rank, C.HS), BF16),
               pltpu.VMEM((rank, C.HS), BF16),
               pltpu.SemaphoreType.DMA((2, 2)), pltpu.SemaphoreType.DMA((2,)),
               pltpu.SemaphoreType.DMA((3,))]
    res = list(pl.pallas_call(
        functools.partial(_kernel, combine=combine, emit_x=emit, inject=inject, idx=idx,
                          rows=rows, lc=lc),
        grid=(1,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=[jax.ShapeDtypeStruct(s, BF16) for s in shapes],
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        interpret=interpret,
    )(*ins))
    xo = res.pop(0) if emit else (x if emit_x else None)
    bi = res.pop(0)
    return xo, bi, (res.pop(0) if inject else None)
