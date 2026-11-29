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
"""Fused hyper-connection combine + mix (Pallas): one pass over the [Tl, 4*2560]
residual.

Phase 1 streams x (combine + norm into VMEM xn) in tm-row steps. Each mr-row tile's d /
inj matmul runs as soon as phase 1 has stored the tile; phase 2 (gate and block_in by
lane chunks) of all rows but the last tile runs in the last steps of phase 1, under the
DMA stream, and its block_in rows leave by DMA while the rest is computed.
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


def _groups(nt: int) -> tuple[int, ...]:
    """Phase-2 row groups in tiles: all but the last tile early, the last tile at the
    end."""
    return (nt - 1, 1) if nt > 1 else (1,)


def _kernel(
    *refs,
    combine: bool,
    emit_x: bool,
    inject: bool,
    quant: bool,
    nidx: int,
    rows: int,
    lc: int,
    mr: int,
):
    it = iter(refs)
    idx_sm = next(it)
    idx = tuple(idx_sm[k] for k in range(nidx))
    x_hbm = next(it)
    out_hbm, injp_hbm = (next(it), next(it)) if combine else (None, None)
    norm_hbm, wdt_hbm, wu_hbm = next(it), next(it), next(it)
    wit_hbm = next(it) if inject else None
    xo_hbm = next(it) if emit_x else None
    bin_hbm = next(it)
    inj_hbm = next(it) if inject else None
    q_ref, a_ref = (next(it), next(it)) if quant else (None, None)
    t = x_hbm.shape[0]
    nt = t // mr
    groups = _groups(nt)
    ng = len(groups)
    g0 = [sum(groups[:g]) for g in range(ng + 1)]  # first tile of each group
    # One ref per tile / group: a stage reads other refs than the phase-1 step it
    # overlaps writes.
    xn_tiles = [next(it) for _ in range(nt)]
    bst = [next(it) for _ in range(ng)]
    xbuf, obuf, nrm, wdi, wu, uh_ref, di_ref, in_sem, out_sem, w_sem, b_sem = (
        next(it) for _ in range(11)
    )
    norm_v, injp_v, inj_ref, s_sem = (next(it) for _ in range(4))
    qst, ast, q_sem = it if quant else (None, None, None)

    n = t // rows
    rank = wu.shape[0]
    m = mr // rows  # phase-1 steps per tile
    nc = C.H // lc
    nx, no = xbuf.shape[0], obuf.shape[0]
    # xo leaves from its x slot, so refilling a slot first waits for the xo DMA of two
    # steps ago.
    ahead = nx - 2 if emit_x else nx - 1
    # wi rides along as extra rows of wd: N = 320 + 4 still fits the two MXU column
    # tiles that 320 needs, where a separate N = 4 matmul costs a full tile pass over
    # xn.
    # wd / wi arrive in tile 0's K chunks: its first chunk starts before the rest has
    # landed.
    nwk = m if nt > 1 else 1
    wd_parts = []
    for k in range(nwk):
        ks = pl.ds(k * (C.HS // nwk), C.HS // nwk)
        part = [
            pltpu.make_async_copy(
                wdt_hbm.at[idx].at[:, ks], wdi.at[pl.ds(0, rank), ks], w_sem.at[0, k]
            )
        ]
        if inject:
            assert wit_hbm is not None
            part.append(
                pltpu.make_async_copy(
                    wit_hbm.at[idx].at[:, ks],
                    wdi.at[pl.ds(rank, C.S), ks],
                    w_sem.at[1, k],
                )
            )
        wd_parts.append(part)
    wu_copy = pltpu.make_async_copy(wu_hbm.at[idx], wu, w_sem.at[2, 0])

    def in_copies(i):
        cps = [
            pltpu.make_async_copy(
                x_hbm.at[pl.ds(i * rows, rows)], xbuf.at[i % nx], in_sem.at[0, i % nx]
            )
        ]
        if combine:
            assert out_hbm is not None
            cps.append(
                pltpu.make_async_copy(
                    out_hbm.at[pl.ds(i * rows, rows)],
                    obuf.at[i % no],
                    in_sem.at[1, i % no],
                )
            )
        return cps

    def xo_copy(i):
        assert xo_hbm is not None
        return pltpu.make_async_copy(
            xbuf.at[i % nx], xo_hbm.at[pl.ds(i * rows, rows)], out_sem.at[i % nx]
        )

    def bin_copy(g, c):
        dst = bin_hbm.at[pl.ds(g0[g] * mr, groups[g] * mr), pl.ds(c * lc, lc)]
        return pltpu.make_async_copy(bst[g].at[:, pl.ds(c * lc, lc)], dst, b_sem.at[0])

    inj_copies = []

    def inj_copy(r: pl.Slice):
        assert inj_ref is not None and inj_hbm is not None
        inj_copies.append(
            pltpu.make_async_copy(inj_ref.at[r], inj_hbm.at[r], s_sem.at[2])
        )
        inj_copies[-1].start()

    words, qr = C.H // (FP8_PER_WORD * HIDDEN_LANE_BLOCK), _QROWS

    def q_copies(i):
        assert qst is not None and ast is not None
        assert q_ref is not None and a_ref is not None and q_sem is not None
        slot = i % 2
        return [
            pltpu.make_async_copy(
                qst.at[slot],
                q_ref.at[pl.ds(i * qr * words, qr * words)],
                q_sem.at[0, slot],
            ),
            pltpu.make_async_copy(
                ast.at[slot], a_ref.at[pl.ds(i * qr, qr)], q_sem.at[1, slot]
            ),
        ]

    # Small operands by hand: as BlockSpecs the pipeline prologue waits for them before
    # the body can start the x stream.
    norm_copy = pltpu.make_async_copy(norm_hbm.at[idx], norm_v, s_sem.at[0])
    norm_copy.start()
    if combine:
        injp_copy = pltpu.make_async_copy(injp_hbm, injp_v, s_sem.at[1])
        injp_copy.start()
    for i in range(min(ahead, n)):
        for cp in in_copies(i):
            cp.start()
    # Phase 2 first needs wu after step g0[1] m - 1: start it two steps before,
    # not alongside the first x steps and wd.
    wu_step = max(g0[1] * m - 3, 0)
    for cp in sum(wd_parts, []) + (
        [wu_copy] if wu_step == 0 else []
    ):  # overlaps phase 1
        cp.start()
    norm_copy.wait()
    nrm[...] = jnp.broadcast_to(1.0 + norm_v[...].astype(F32), nrm.shape)

    def phase1(i: int):
        tile, j = divmod(i, m)
        for cp in in_copies(i):
            cp.wait()
        if emit_x and i >= 2:
            xo_copy(i - 2).wait()
        if i + ahead < n:
            for cp in in_copies(i + ahead):
                cp.start()
        if i == wu_step > 0:
            wu_copy.start()
        if combine and i == 0:
            injp_copy.wait()
        alpha: jax.Array | None = None
        o: jax.Array | None = None
        if combine:
            alpha = 1.0 + jnp.tanh(
                injp_v[pl.ds(i * rows, rows), :].astype(F32) / (2 * C.S)
            )
            o = obuf[i % no].astype(F32)
        for s in range(C.S):
            sl = pl.ds(s * C.H, C.H)
            xs = xbuf[i % nx, :, sl].astype(F32)
            if combine:
                assert alpha is not None and o is not None
                xb = (xs + o * alpha[:, s : s + 1]).astype(BF16)
                if emit_x:
                    xbuf[i % nx, :, sl] = xb
                xs = xb.astype(F32)
            r = jax.lax.rsqrt(jnp.mean(xs * xs, -1, keepdims=True) + C.EPS)
            xn = ((xs * r).reshape(rows // 8, 8, C.H) * nrm[:, sl]).reshape(rows, C.H)
            xn_tiles[tile][pl.ds(j * rows, rows), sl] = xn.astype(BF16)
        if emit_x:
            xo_copy(i).start()

    def d_matmul(tile: int):
        """d / inj of one tile; uh feeds phase 2."""
        xn = xn_tiles[tile]
        # m K chunks summed in f32 below the last tile, one full-K matmul for it: the
        # numerics of the earlier schedule, which ran tile T's chunks under tile T + 1's
        # steps. The running sum goes through VMEM as before: summed as values, the add
        # folds into the matmul accumulation and rounds differently.
        kch = m if tile < nt - 1 else 1
        kc = C.HS // kch
        di: jax.Array | None = None
        for k in range(kch):
            if tile == 0:
                for cp in sum(wd_parts[k * nwk // kch : (k + 1) * nwk // kch], []):
                    cp.wait()
            ks = pl.ds(k * kc, kc)
            part = jax.lax.dot_general(
                xn[:, ks], wdi[:, ks], _NT, preferred_element_type=F32
            )
            if kch == 1:
                di = part
            elif k < kch - 1:
                di_ref[...] = part + (di_ref[...] if k else 0.0)
            else:
                di = part + di_ref[...]
        assert di is not None
        r = pl.ds(tile * mr, mr)
        d = di[:, :rank].astype(BF16).astype(F32)
        if inject:
            inj_ref[r, :] = di[:, rank : rank + C.S].astype(BF16)
            inj_copy(r)
        # u / 2 is exact in bf16, so z = bf16(u/2 @ wu) = bf16(u @ wu) / 2 and
        # sigmoid = (1 + tanh z) / 2.
        uh_ref[r, :] = (0.5 * jax.nn.silu(d / C.S)).astype(BF16)

    def phase2(g: int, c: int):
        """Lane chunk c of block_in for row group g, then its writeback (and wire
        rows)."""
        if g == 0 and c == 0:
            wu_copy.wait()
        uh = uh_ref[pl.ds(g0[g] * mr, groups[g] * mr), :]
        xts = xn_tiles[g0[g] : g0[g + 1]]
        acc = None
        for s in range(C.S):
            sl = pl.ds(s * C.H + c * lc, lc)
            z = (
                jnp.dot(uh, wu[:, sl], preferred_element_type=F32)
                .astype(BF16)
                .astype(F32)
            )
            xn = (
                jnp.concatenate([xt[:, sl] for xt in xts], 0)
                if len(xts) > 1
                else xts[0][:, sl]
            )
            term = (1.0 + jnp.tanh(z)) * xn.astype(F32)
            acc = term if acc is None else acc + term
        assert acc is not None
        bst[g][:, pl.ds(c * lc, lc)] = (acc * (0.5 / C.S)).astype(BF16)
        bin_copy(g, c).start()
        if quant and c == nc - 1:  # the MoE wire rows (moe layer.quant_dense_rows)
            assert qst is not None and ast is not None
            for k in range(groups[g] * mr // qr):
                i = g0[g] * mr // qr + k
                if i >= 2:
                    for cp in q_copies(i - 2):
                        cp.wait()
                quant_dense_tile(
                    bst[g][pl.ds(k * qr, qr), :], qst.at[i % 2], ast.at[i % 2], words
                )
                for cp in q_copies(i):
                    cp.start()

    # Static schedule after each phase-1 step: a tile's d matmul right after its last
    # step, a group's phase-2 lane chunks spread over the steps that follow its d.
    jobs: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for tile in range(nt):
        jobs[tile * m + m - 1].append((tile, -1))
    for g in range(ng):
        ready = g0[g + 1] * m - 1
        for c in range(nc):
            jobs[min(ready + c * groups[g] * m // nc, n - 1)].append((g, c))
    for i in range(n):
        phase1(i)
        for a, c in jobs[i]:
            if c < 0:
                d_matmul(a)
            else:
                phase2(a, c)
    for cp in inj_copies:
        cp.wait()
    for g in range(ng):
        for c in range(nc):
            bin_copy(g, c).wait()
    if quant:
        nq = t // qr
        for i in range(max(nq - 2, 0), nq):
            for cp in q_copies(i):
                cp.wait()
    if emit_x:
        for i in range(max(n - 2, 0), n):
            xo_copy(i).wait()


def combine_mix(
    x: jax.Array,
    out: jax.Array | None,
    inj_prev: jax.Array | None,
    p: dict,
    idx: tuple[int | jax.Array, ...] = (),
    emit_x: bool = True,
    tm: int = 128,
    lc: int = 1280,
    mr: int = 256,
    interpret: bool = False,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None]:
    """x [Tl, HS]; out [Tl, H] / inj_prev [Tl, S] or None (no combine); p: norm, wd, wu,
    wi?
    stacked over leading dims that idx selects in-kernel (scalar prefetch: idx may be
    traced).
    tm / lc: phase-1 row chunk / phase-2 lane chunk; mr: d-matmul row tile.

    Returns (x_new or x, or None without emit_x; block_in [Tl, H]; inj [Tl, S] or None).
    """
    xo, bi, inj, _ = _combine_mix(
        x, out, inj_prev, p, _idx(idx), emit_x, False, tm, lc, mr, interpret
    )
    return xo, bi, inj


def combine_mix_wire(
    x: jax.Array,
    out: jax.Array | None,
    inj_prev: jax.Array | None,
    p: dict,
    idx: tuple[int | jax.Array, ...] = (),
    emit_x: bool = True,
    tm: int = 128,
    lc: int = 1280,
    mr: int = 256,
    interpret: bool = False,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None, tuple[jax.Array, jax.Array]]:
    """combine_mix plus moe layer.quant_dense_rows(block_in) from the same kernel."""
    xo, bi, inj, wire = _combine_mix(
        x, out, inj_prev, p, _idx(idx), emit_x, True, tm, lc, mr, interpret
    )
    if wire is None:
        raise ValueError("combine_mix_wire: kernel returned no wire rows")
    return xo, bi, inj, wire


def _idx(idx: tuple[int | jax.Array, ...]) -> jax.Array:
    """idx as int32 [len(idx)] ([1] dummy when empty: scalar prefetch needs an
    operand)."""
    return jnp.stack([jnp.asarray(i, jnp.int32) for i in idx] or [jnp.int32(0)])


@functools.partial(jax.jit, static_argnums=(5, 6, 7, 8, 9, 10))
def _combine_mix(
    x: jax.Array,
    out: jax.Array | None,
    inj_prev: jax.Array | None,
    p: dict,
    idx: jax.Array,
    emit_x: bool,
    quant: bool,
    tm: int,
    lc: int,
    mr: int,
    interpret: bool,
) -> tuple[
    jax.Array | None, jax.Array, jax.Array | None, tuple[jax.Array, jax.Array] | None
]:
    t = x.shape[0]
    combine, inject = out is not None, "wi" in p
    emit = combine and emit_x
    if lc <= 0 or C.H % lc or lc % 128:
        raise ValueError(
            f"combine_mix: lc {lc} must be a positive multiple of 128 dividing {C.H}"
        )
    if tm <= 0 or tm % 16:
        raise ValueError(f"combine_mix: tm {tm} must be a positive multiple of 16")
    rows, mr = min(tm, t), min(mr, t)
    if t % rows or t % mr or mr % rows or x.dtype != BF16:
        raise ValueError(
            f"combine_mix: rows {t} not a multiple of tm {rows} / mr {mr}, mr not of "
            f"tm, or x {x.dtype} not bf16"
        )
    if mr < t and (C.HS // 128) % (mr // rows):
        raise ValueError(
            f"combine_mix: {mr // rows} phase-1 steps per tile must split {C.HS} "
            "into 128-lane chunks"
        )
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    norm = p[
        "norm"
    ]  # [..., HS], or [..., 1, HS] as fast.py hoists it out of the layer loop
    if norm.shape[-2:] != (1, C.HS):
        norm = norm.reshape(norm.shape[:-1] + (1, C.HS))
    nidx = norm.ndim - 2
    if idx.shape != (max(nidx, 1),):
        raise ValueError(f"combine_mix: idx {idx.shape} for {nidx} stacked dims")
    # TPU stores [.., 10240, 320] / [.., 10240, 4] with 10240 minor: the transposes are
    # bitcasts, while row-major operands cost a full relayout of the stacked weights
    # every call.
    wdt = jnp.swapaxes(p["wd"], -1, -2)
    ins = [x] + ([out, inj_prev] if combine else []) + [norm, wdt, p["wu"]]
    if inject:
        ins.append(jnp.swapaxes(p["wi"], -1, -2))
    shapes = ([(t, C.HS)] if emit else []) + [(t, C.H)] + ([(t, C.S)] if inject else [])
    words = C.H // (FP8_PER_WORD * HIDDEN_LANE_BLOCK)
    qshapes = [(t * words, HIDDEN_LANE_BLOCK), (t, 1)] if quant else []
    if quant and mr % _QROWS:
        raise ValueError(
            f"combine_mix: mr {mr} rows do not split into {_QROWS}-row quantize tiles"
        )
    in_specs, out_specs = [hbm] * len(ins), [hbm] * (len(shapes) + len(qshapes))
    rank = p["wu"].shape[-2]
    nw = rank + 16 if inject else rank
    nx = 4  # x slots: prefetch two steps ahead while xo drains from its slot
    no = nx - 1 if emit else nx
    vmem = (
        4 * 8 * C.HS
        + 2
        * (
            t * (C.HS + C.H)
            + nx * rows * C.HS
            + no * rows * C.H * combine
            + (2 * rank + 16) * C.HS
            + t * rank
            + t * 128 * (inject + combine)
            + 2 * mr * nw
        )
        + quant * 2 * _QROWS * (C.H + 4 * 128)
    )
    if vmem > _VMEM_LIMIT:
        raise ValueError(
            f"combine_mix: tm {rows} / mr {mr} need ~{vmem >> 20} MiB VMEM, over "
            f"{_VMEM_LIMIT >> 20} MiB"
        )
    dummy = (1, 8, 128)  # unused buffers
    scratch = (
        [pltpu.VMEM((mr, C.HS), BF16) for _ in range(t // mr)]
        + [pltpu.VMEM((g * mr, C.H), BF16) for g in _groups(t // mr)]
        + [
            pltpu.VMEM((nx, rows, C.HS), BF16),
            pltpu.VMEM((no, rows, C.H) if combine else dummy, BF16),
            pltpu.VMEM((8, C.HS), F32),
            pltpu.VMEM((nw, C.HS), BF16),
            pltpu.VMEM((rank, C.HS), BF16),
            pltpu.VMEM((t, rank), BF16),
            pltpu.VMEM((mr, nw), F32),
            pltpu.SemaphoreType.DMA((2, nx)),
            pltpu.SemaphoreType.DMA((nx,)),
            pltpu.SemaphoreType.DMA((3, mr // rows)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.VMEM((1, C.HS), norm.dtype),
            pltpu.VMEM((t, C.S) if combine else dummy, BF16),
            pltpu.VMEM((t, C.S) if inject else dummy, BF16),
            pltpu.SemaphoreType.DMA((3,)),
        ]
    )
    if quant:
        scratch += [
            pltpu.VMEM((2, _QROWS * words, HIDDEN_LANE_BLOCK), jnp.uint32),
            pltpu.VMEM((2, _QROWS, 1), jnp.int32),
            pltpu.SemaphoreType.DMA((2, 2)),
        ]
    res = list(
        pl.pallas_call(
            functools.partial(
                _kernel,
                combine=combine,
                emit_x=emit,
                inject=inject,
                quant=quant,
                nidx=nidx,
                rows=rows,
                lc=lc,
                mr=mr,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=in_specs,
                out_specs=out_specs,
                scratch_shapes=scratch,
            ),
            out_shape=[jax.ShapeDtypeStruct(s, BF16) for s in shapes]
            + [
                jax.ShapeDtypeStruct(s, d)
                for s, d in zip(qshapes, (jnp.uint32, jnp.int32))
            ],
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
            name="combine_mix",
            interpret=interpret,
        )(idx, *ins)
    )
    xo = res.pop(0) if emit else (x if emit_x else None)
    bi = res.pop(0)
    inj = res.pop(0) if inject else None
    return xo, bi, inj, ((res[0], res[1]) if quant else None)
