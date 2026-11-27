# SPDX-License-Identifier: Apache-2.0
"""q38 HCRS CP2: row-shard all-reduce variants and the fused HC-1 case-B kernel (RS_rows -> HC on own rows -> AG_rows).

NEW and UNWIRED: microbench and CPU checks only; nothing in the served path calls it. ``tp8_row_rs_ag.py`` (CP1.1) is not
modified; this module re-implements its ``"full"`` schedule with three switches, so that the CP1.1 form stays the default:

``xfer`` -- how the stage-2 pair sums cross chips (T56r, descriptive: the row form's excess sits in the stage-2 wait):
  ``"vmem"``  CP1.1: VMEM ``ps`` [4, rp16, H] -> the owner's VMEM ``r2`` (one [n, H] row block per copy).
  ``"hbm"``   HBM-staged: each pair sum is stored into this member's OWN rows of that block of the input (aliased to the
              output; those rows were loaded and waited before the pair sum exists), then sent HBM -> the owner's VMEM ``r2``
              (the stage-1 transfer class, which shows no row-form excess).
  ``"tall"``  lane-tile-major staging: ``ps`` / ``r2`` are [4, 20, rp16, 128] (tile (row group g, lane tile j) at a permuted
              place; the same bytes), so each stage-2 copy is a [20, n, 128] slab instead of a [n, 2560] one.
``ag_src`` -- where the all-gather sends this member's finished rows from:
  ``"vmem"``  CP1.1: from ``fin`` (VMEM), with the local store into the output running alongside.
  ``"hbm"``   store ``fin`` into this member's rows of the output first, wait, then send HBM -> HBM (the in-place AG class).
``hc`` -- None (the all-reduce alone) or the fused case-B body: between the reduce-scatter and the all-gather, this member's
  finished rows (rows [0, n16) of ``fin``, n16 = its row count rounded up to 16, pad rows zero) run ``hc_floor._mix_step``
  unchanged, with this member's residual ``h`` [rh, hc*H] and injection [rh, hc] rows (row-sharded, aliased in place) and
  one site's K-major weights (w [1, W], hdn [W, D], hup [lr, W]) streamed HBM -> VMEM from kernel entry (under the
  reduce-scatter, the U8 placement) and waited just before the HC body. The all-gather then sends ``mixed``.

Every element of the all-reduce is ``bf16(((p0 + p1) + p2) + p3)``, ``p_c = bf16(x[c, core 0] + x[c, core 1])``, in every
variant (each variant moves the same values; only buffers and copy shapes change), so all variants are meant to be bitwise
``tp8_hier_all_reduce`` (inferred; the CPU interpreter check and the device health rows measure it). The fused kernel's HC
rows are meant to be bitwise ``hc_floor`` on the same rows (same ``_mix_step``; inferred, measured by the same checks).

Rows table: ``make_rows_table(rows, order="mesh")`` is CP1.1's table (unchanged). ``order="bal"`` (default off; main
2026-11-23: NOT adopted, descriptive arm only) gives the extra 8-row units to members 0, 2, 4, 6, 1, 3, 5, 7 in turn, so
that each chip (mesh members 2i, 2i + 1 in both pair maps in use) owns as equal a row count as the units allow (288: 72
per chip instead of 80 / 64); blocks stay contiguous in mesh-index order with 8-aligned starts.

Aliasing: ``xfer="hbm"`` aliases the input to the output (the staging writes into the input). Safe because every row of
the input is read (loads waited; stage-1 sends waited by their receiver before it can form the pair sum the owner needs)
before any all-gather data for that row can exist. The fused kernel aliases ``h`` and the injection in place.

Barrier: one round with the members this member writes to (its other core and the three other chips' core k), as H8 and
CP1.1 (``"full"`` only, so the zero-row caveat of CP1.1's halves does not arise; every member owns rows here anyway).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp8_hier_all_reduce as h8
from vllm_torchtpu.kernels.collectives import tp8_row_rs_ag as rr
from vllm_torchtpu.kernels.qwen4_exp import hc_floor

_MESH = pl.DeviceIdType.MESH
_LANES = 128
N_CHIPS, N_CORES, N_MEMBERS = h8.N_CHIPS, h8.N_CORES, h8.N_MEMBERS
DEFAULT_PAIRS = h8.DEFAULT_PAIRS
XFERS = ("vmem", "hbm", "tall")
AG_SRCS = ("vmem", "hbm")
ORDERS = ("mesh", "bal")
COLLECTIVE_ID = rr.COLLECTIVE_ID  # 8 (main's ruling for HC-1)
VMEM_LIMIT = 56 << 20
_BAL_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
_SCHEDULE_TRACE: list | None = None


def make_rows_table(rows: int, unit: int = rr.ROW_UNIT, order: str = "mesh") -> tuple[tuple[int, int], ...]:
    """``table[r] = (start, len)`` in mesh-index order. ``"mesh"``: CP1.1's table (rr.make_rows_table, unchanged).
    ``"bal"``: the same unit count per member, extra units to members 0, 2, 4, 6, 1, 3, 5, 7 in that order."""
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}: {order!r}")
    if order == "mesh":
        return rr.make_rows_table(rows, unit)
    if unit <= 0 or rows <= 0 or rows % unit:
        raise ValueError(f"rows {rows} is not a whole number of {unit}-row units")
    base, extra = divmod(rows // unit, N_MEMBERS)
    lens = [base * unit] * N_MEMBERS
    for r in _BAL_ORDER[:extra]:
        lens[r] += unit
    table, start = [], 0
    for n in lens:
        table.append((start, n))
        start += n
    return rr.check_rows_table(table, rows)


def round16(n: int) -> int:
    return -(-int(n) // 16) * 16


def h_rows(table) -> int:
    """Rows of each member's residual / injection buffer: the largest block rounded up to 16 (the HC tile)."""
    return round16(rr.r_pad(table))


def kernel_name(hc: bool, xfer: str, ag_src: str, neg: bool = False) -> str:
    return f"hcrs_{'hcf' if hc else 'full'}_{xfer}_{ag_src}_bf16{'_neg' if neg else ''}"


def hcrs_row_local(
    x: jax.Array,
    *,
    axis: str,
    pairs=DEFAULT_PAIRS,
    rows_table,
    xfer: str = "vmem",
    ag_src: str = "vmem",
    hc=None,
    eps: float = 1e-6,
    neg: bool = False,
    collective_id: int = COLLECTIVE_ID,
    interpret=False,
    name: str | None = None,
):
    """All-reduce of this member's ``x`` [R, H] bf16 (row form, ``xfer`` / ``ag_src`` variants), or with ``hc`` the fused
    case-B site. Call inside shard_map over ``axis`` (size 8).

    ``hc``: None, or ``(h, inj, w, hdn, hup)`` = this member's residual rows [rh, hc*H] bf16 and injection rows [rh, hc]
    f32 (rh = ``h_rows(rows_table)``; rows [0, len) are this member's rows, rows beyond its n16 are left unchanged), and
    one site's K-major weights (``hc_floor.kmajor_weights``). Returns ``out`` [R, H] (the sum, or ``mixed`` with ``hc``),
    or ``(out, h, inj)`` with ``hc``. ``neg`` (fused only): the HC body's live negative control. ``name``: override the
    kernel name (identity checks only)."""
    pairs = h8.check_pairs(pairs)
    if xfer not in XFERS:
        raise ValueError(f"xfer must be one of {XFERS}: {xfer!r}")
    if ag_src not in AG_SRCS:
        raise ValueError(f"ag_src must be one of {AG_SRCS}: {ag_src!r}")
    if neg and hc is None:
        raise ValueError("neg needs hc")
    rows = sum(int(n) for _, n in rows_table)
    table = rr.check_rows_table(rows_table, rows)
    if min(n for _, n in table) == 0:
        raise ValueError("hcrs_row: every member must own rows")
    rp = rr.r_pad(table)
    in_rows, hidden = x.shape
    if in_rows != rows or not rr.supports(rows, hidden, x.dtype, table):
        raise ValueError(f"unsupported input {x.shape} {x.dtype}, {rows} rows")
    rp16 = round16(rp)
    tiles = hidden // _LANES
    f32, bf16 = jnp.float32, jnp.bfloat16
    fused = hc is not None
    if fused:
        h_in, inj_in, w_in, hdn_in, hup_in = hc
        branches = inj_in.shape[1]
        rh = h_rows(table)
        lowrank = hup_in.shape[0]
        width = branches * hidden
        ok = (h_in.shape == (rh, width) and h_in.dtype == bf16 and inj_in.shape == (rh, branches) and inj_in.dtype == f32
              and w_in.shape == (1, width) and hdn_in.shape == (width, hc_floor.down_cols(lowrank, branches))
              and hup_in.shape == (lowrank, width) and all(a.dtype == bf16 for a in (w_in, hdn_in, hup_in)))
        if not ok:
            raise ValueError("hcrs_row: bad hc operand shapes / dtypes")
        hkw = dict(branches=branches, hidden=hidden, lowrank=lowrank, eps=eps, neg=neg)
    alias_x = xfer == "hbm"
    tall = xfer == "tall"

    names = ["x_hbm"]
    if fused:
        names += ["h_hbm", "inj_hbm", "w_hbm", "hdn_hbm", "hup_hbm"]
    names += ["o_hbm"]
    if fused:
        names += ["h_out", "inj_out"]
    names += ["xv", "r1", "ps", "r2", "fin", "ld", "s1s", "s1r", "s2s", "s2r", "s3s", "agr", "fws", "fwr", "st"]
    if alias_x:
        names += ["hst"]  # HBM staging stores (xfer="hbm" only, so the CP1.1 form keeps CP1.1's scratch list)
    if fused:
        names += ["w_vm", "hdn_vm", "hup_vm", "h_vm", "inj_vm", "norm_vm", "wsem", "hsem"]

    def blk(c, k):
        return table[pairs[c][k]]

    def role(c, k, refs):
        r = dict(zip(names, refs))
        x_hbm, o_hbm, xv, r1, ps, r2, fin = (r[n] for n in ("x_hbm", "o_hbm", "xv", "r1", "ps", "r2", "fin"))
        me = pairs[c][k]
        o = pairs[c][1 - k]
        others = [(c + j) % N_CHIPS for j in range(1, N_CHIPS)]
        trace = _SCHEDULE_TRACE

        def dev(i):
            return {axis: i}

        class _Remote:
            """A remote copy with named semaphores (name, slot); starts and waits recorded in _SCHEDULE_TRACE."""

            def __init__(self, src, dst, send, recv, peer):
                self.d = pltpu.make_async_remote_copy(
                    src, dst, r[send[0]].at[send[1]], r[recv[0]].at[recv[1]],
                    device_id=dev(peer), device_id_type=_MESH,
                )
                self.send, self.recv, self.peer = send, recv, peer
                self.nbytes = math.prod(dst.shape) * jnp.dtype(dst.dtype).itemsize

            def _log(self, *event):
                if trace is not None:
                    trace.append((me,) + event)

            def start(self):
                self._log("start", self.peer, self.send, self.recv, self.nbytes)
                self.d.start()
                return self

            def wait_recv(self):
                self._log("wait_recv", self.recv, self.nbytes)
                self.d.wait_recv()

            def wait_send(self):
                self._log("wait_send", self.send, self.nbytes)
                self.d.wait_send()

        def ps_blk(cc, n):  # my chip's pair sum of block (cc, k): the stage-2 source in VMEM
            return ps.at[cc, :, pl.ds(0, n), :] if tall else ps.at[cc, pl.ds(0, n)]

        def r2_blk(src_chip, n):  # the pair sum of my block from chip src_chip, in my VMEM
            return r2.at[src_chip, :, pl.ds(0, n), :] if tall else r2.at[src_chip, pl.ds(0, n)]

        sm, nm = blk(c, k)  # my rows
        n16 = round16(nm)
        wcopies, hloads = [], []
        if fused:
            # One site's weights and my residual / injection rows, streamed from kernel entry (U8 placement).
            for i, (src, dst) in enumerate(((r["w_hbm"], r["w_vm"]), (r["hdn_hbm"], r["hdn_vm"]), (r["hup_hbm"], r["hup_vm"]))):
                cp = pltpu.make_async_copy(src, dst, r["wsem"].at[i])
                cp.start()
                wcopies.append(cp)
            for i, (src, dst) in enumerate(((r["h_hbm"], r["h_vm"]), (r["inj_hbm"], r["inj_vm"]))):
                cp = pltpu.make_async_copy(src.at[pl.ds(0, n16)], dst.at[pl.ds(0, n16)], r["hsem"].at[i])
                cp.start()
                hloads.append(cp)
            if nm < n16:
                fin[...] = jnp.zeros(fin.shape, bf16)  # pad rows of my HC block are zero
        # My partial of the half-k blocks, one load per block (block B(cc, k) at row 0 of xv[cc]).
        loads = {}
        for cc in others + [c]:
            s, n = blk(cc, k)
            cp = pltpu.make_async_copy(x_hbm.at[pl.ds(s, n)], xv.at[cc, pl.ds(0, n)], r["ld"].at[cc])
            cp.start()
            loads[cc] = cp

        peers = [o] + [pairs[cc][k] for cc in others]
        barrier = pltpu.get_barrier_semaphore()
        for p in peers:
            if trace is not None:
                trace.append((me, "signal", p))
            pl.semaphore_signal(barrier, 1, device_id=dev(p), device_id_type=_MESH)
        if trace is not None:
            trace.append((me, "barrier_wait", len(peers)))
        pl.semaphore_wait(barrier, len(peers))

        sends = []
        # 1. My partial of the half 1-k blocks goes to my other core, one block per copy.
        for cc in others + [c]:
            s, n = blk(cc, 1 - k)
            sends.append(_Remote(x_hbm.at[pl.ds(s, n)], r1.at[cc, pl.ds(0, n)], ("s1s", 0), ("s1r", cc), o).start())

        def pair_sum(cc):
            s, n = blk(cc, k)
            loads[cc].wait()
            _Remote(x_hbm.at[pl.ds(s, n)], r1.at[cc, pl.ds(0, n)], ("s1s", 0), ("s1r", cc), o).wait_recv()
            if tall:
                for j in range(tiles):
                    lj = pl.ds(j * _LANES, _LANES)
                    ps[cc, j, pl.ds(0, n), :] = (xv[cc, pl.ds(0, n), lj].astype(f32)
                                                 + r1[cc, pl.ds(0, n), lj].astype(f32)).astype(bf16)
            else:
                ps[cc, pl.ds(0, n)] = (xv[cc, pl.ds(0, n)].astype(f32) + r1[cc, pl.ds(0, n)].astype(f32)).astype(bf16)

        # 2. The pair sum of each other chip's core-k block goes to that member.
        if xfer == "hbm":
            staged = []  # (cc, store copy): one behind, so the next pair sum overlaps the previous store
            for cc in others:
                s, n = blk(cc, k)
                pair_sum(cc)
                st = pltpu.make_async_copy(ps.at[cc, pl.ds(0, n)], x_hbm.at[pl.ds(s, n)], r["hst"].at[cc])
                st.start()
                staged.append((cc, st))
                if len(staged) == 2:
                    pc, pst = staged.pop(0)
                    ps_, pn = blk(pc, k)
                    pst.wait()
                    sends.append(_Remote(x_hbm.at[pl.ds(ps_, pn)], r2.at[c, pl.ds(0, pn)], ("s2s", 0), ("s2r", c),
                                         pairs[pc][k]).start())
            for pc, pst in staged:
                ps_, pn = blk(pc, k)
                pst.wait()
                sends.append(_Remote(x_hbm.at[pl.ds(ps_, pn)], r2.at[c, pl.ds(0, pn)], ("s2s", 0), ("s2r", c),
                                     pairs[pc][k]).start())
        else:
            for cc in others:
                s, n = blk(cc, k)
                pair_sum(cc)
                sends.append(_Remote(ps_blk(cc, n), r2_blk(c, n), ("s2s", 0), ("s2r", c), pairs[cc][k]).start())
        pair_sum(c)
        # My block: the four chips' pair sums in chip order, f32, one rounding.
        for cc in others:
            _Remote(ps_blk(c, nm), r2_blk(cc, nm), ("s2s", 0), ("s2r", cc), pairs[cc][k]).wait_recv()
        if tall:
            for j in range(tiles):
                lj = pl.ds(j * _LANES, _LANES)
                acc = None
                for cc in range(N_CHIPS):  # chip order 0..3
                    t = ps[c, j, pl.ds(0, nm), :] if cc == c else r2[cc, j, pl.ds(0, nm), :]
                    acc = t.astype(f32) if acc is None else acc + t.astype(f32)
                fin[pl.ds(0, nm), lj] = acc.astype(bf16)
        else:
            acc = None
            for cc in range(N_CHIPS):  # chip order 0..3: the declared summation order
                t = ps[c, pl.ds(0, nm)] if cc == c else r2[cc, pl.ds(0, nm)]
                acc = t.astype(f32) if acc is None else acc + t.astype(f32)
            fin[pl.ds(0, nm)] = acc.astype(bf16)

        hstores = []
        if fused:
            # HC on my rows [0, n16) (pad rows zero), in place: fin -> mixed, h_vm -> h, inj_vm -> injection.
            for cp in wcopies + hloads:
                cp.wait()
            hc_floor._mix_step(r["h_vm"].at[pl.ds(0, n16)], fin.at[pl.ds(0, n16)], r["inj_vm"].at[pl.ds(0, n16)],
                               r["w_vm"], r["hdn_vm"], r["hup_vm"], r["norm_vm"].at[pl.ds(0, n16)], **hkw)
            for i, (src, dst) in enumerate(((r["h_vm"], r["h_out"]), (r["inj_vm"], r["inj_out"]))):
                cp = pltpu.make_async_copy(src.at[pl.ds(0, n16)], dst.at[pl.ds(0, n16)], r["hsem"].at[2 + i])
                cp.start()
                hstores.append(cp)

        # 3. All-gather (fwd): my rows to the three other chips' core k and to my other core.
        dst_own = o_hbm.at[pl.ds(sm, nm)]
        store = pltpu.make_async_copy(fin.at[pl.ds(0, nm)], dst_own, r["st"].at[0])
        store.start()
        if ag_src == "hbm":
            store.wait()
            own = dst_own
        else:
            own = fin.at[pl.ds(0, nm)]
        for p, rsem in [(pairs[cc][k], ("agr", c)) for cc in others] + [(o, ("fwr", 0))]:
            sends.append(_Remote(own, dst_own, ("s3s", 0), rsem, p).start())
        # Each other chip's core-k block is forwarded to my other core as it lands.
        for cc in others:
            s, n = blk(cc, k)
            _Remote(o_hbm.at[pl.ds(s, n)], o_hbm.at[pl.ds(s, n)], ("s3s", 0), ("agr", cc), pairs[cc][k]).wait_recv()
            sends.append(_Remote(o_hbm.at[pl.ds(s, n)], o_hbm.at[pl.ds(s, n)], ("fws", 0), ("fwr", 0), o).start())
        # The half 1-k blocks, all from my other core (its own block and its three forwards).
        for cc in range(N_CHIPS):
            s, n = blk(cc, 1 - k)
            _Remote(o_hbm.at[pl.ds(s, n)], o_hbm.at[pl.ds(s, n)], ("fws", 0), ("fwr", 0), o).wait_recv()
        for d in sends:
            d.wait_send()
        if ag_src != "hbm":
            store.wait()
        for cp in hstores:
            cp.wait()

    def kernel(*refs):
        me = lax.axis_index(axis)
        for c in range(N_CHIPS):
            for k in range(N_CORES):

                @pl.when(me == pairs[c][k])
                def _(c=c, k=k):
                    role(c, k, refs)

    space = pl.ANY if interpret else pltpu.MemorySpace.HBM
    if isinstance(interpret, pltpu.InterpretParams):
        extra = {"interpret": interpret}
    else:
        extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    aliases = {}
    if alias_x:
        aliases[0] = 0
    if fused:
        aliases[1] = 1  # h -> h_out
        aliases[2] = 2  # inj -> inj_out
    if aliases:
        extra["input_output_aliases"] = aliases
    stage = (N_CHIPS, tiles, rp16, _LANES) if tall else (N_CHIPS, rp16, hidden)
    scratch = [
        pltpu.VMEM((N_CHIPS, rp16, hidden), bf16),  # xv: my partial of the half-k blocks, by owner chip
        pltpu.VMEM((N_CHIPS, rp16, hidden), bf16),  # r1: the other core's partial of them
        pltpu.VMEM(stage, bf16),  # ps: my chip's pair sums of them
        pltpu.VMEM(stage, bf16),  # r2: the pair sums of my block, by sending chip
        pltpu.VMEM((rp16, hidden), bf16),  # fin: my finished block (mixed, with hc)
        pltpu.SemaphoreType.DMA((N_CHIPS,)),  # ld
        pltpu.SemaphoreType.DMA((1,)),  # s1s
        pltpu.SemaphoreType.DMA((N_CHIPS,)),  # s1r
        pltpu.SemaphoreType.DMA((1,)),  # s2s
        pltpu.SemaphoreType.DMA((N_CHIPS,)),  # s2r
        pltpu.SemaphoreType.DMA((1,)),  # s3s
        pltpu.SemaphoreType.DMA((N_CHIPS,)),  # agr
        pltpu.SemaphoreType.DMA((1,)),  # fws
        pltpu.SemaphoreType.DMA((1,)),  # fwr
        pltpu.SemaphoreType.DMA((1,)),  # st
    ]
    if alias_x:
        scratch.append(pltpu.SemaphoreType.DMA((N_CHIPS,)))  # hst: HBM staging stores
    out_shape = [jax.ShapeDtypeStruct((rows, hidden), x.dtype)]
    operands = [x]
    in_specs = [pl.BlockSpec(memory_space=space)]
    if fused:
        scratch += [
            pltpu.VMEM(w_in.shape, bf16), pltpu.VMEM(hdn_in.shape, bf16), pltpu.VMEM(hup_in.shape, bf16),
            pltpu.VMEM((rh, width), bf16),  # h_vm
            pltpu.VMEM((rh, branches), f32),  # inj_vm
            pltpu.VMEM((rh, width), bf16),  # norm_vm
            pltpu.SemaphoreType.DMA((3,)),  # wsem
            pltpu.SemaphoreType.DMA((4,)),  # hsem: h / inj loads, h / inj stores
        ]
        out_shape += [jax.ShapeDtypeStruct(h_in.shape, bf16), jax.ShapeDtypeStruct(inj_in.shape, f32)]
        operands += [h_in, inj_in, w_in, hdn_in, hup_in]
        in_specs += [pl.BlockSpec(memory_space=space)] * 5
    params = dict(collective_id=collective_id)
    if fused:
        params["vmem_limit_bytes"] = VMEM_LIMIT
    res = pl.pallas_call(
        kernel,
        out_shape=out_shape if fused else out_shape[0],
        in_specs=in_specs,
        out_specs=[pl.BlockSpec(memory_space=space)] * len(out_shape) if fused else pl.BlockSpec(memory_space=space),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(**params),
        name=name or kernel_name(fused, xfer, ag_src, neg),
        **extra,
    )(*operands)
    return tuple(res) if fused else res


def hcrs_row(x, *, mesh, axis, hc=None, **kw):
    """Global view: ``x`` [8, R, H] stacked along ``axis``; with ``hc`` = (h [8, rh, W], inj [8, rh, hc], w, hdn, hup) the
    residual / injection are stacked per member and the weights replicated. Returns [8, R, H] (or the triple)."""
    spec = jax.sharding.PartitionSpec(axis)
    rep = jax.sharding.PartitionSpec()
    if hc is None:
        def body(a):
            return hcrs_row_local(a[0], axis=axis, **kw)[None]

        return jax.shard_map(body, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False)(x)

    h, inj, w, hdn, hup = hc

    def body_hc(a, hh, ii, ww, dd, uu):
        o, ho, io = hcrs_row_local(a[0], axis=axis, hc=(hh[0], ii[0], ww, dd, uu), **kw)
        return o[None], ho[None], io[None]

    return jax.shard_map(body_hc, mesh=mesh, in_specs=(spec, spec, spec, rep, rep, rep), out_specs=(spec, spec, spec),
                         check_vma=False)(x, h, inj, w, hdn, hup)
