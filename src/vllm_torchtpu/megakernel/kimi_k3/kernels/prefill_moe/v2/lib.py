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
"""V2 prefill MoE of one core: the GU kernel (one call running the three row-class loops, dynamic visit counts, row gather from the latent, mid -> HBM) and the merged down + ring
kernel (ring.py). Everything here is parameterized by the window's token count (512..8192, a multiple of 512). Module globals of the loops are configured at TRACE time,
so each class's setter is applied right before its kernel is traced."""
import functools
import numpy as np
import jax
from . import loops as cl
from .loops import T, BF16, F32

NE = 224
RCS = (128, 192, 256)


def caps_for(n):
    """Per-class visit capacities (visit tables) for a route list of ``n`` routes: the most visits a class can hold, so no visit ever overflows. A visit is one expert's run of at most
    256 routes; a class takes the visits of 1..128 / 129..192 / 193..256 rows. A core has NE experts and each makes at most one visit shorter than 256 rows (its remainder), so the
    128- and 192-row classes hold at most NE visits; 193-row-or-longer visits are at least 193 routes each. Multiples of 4 (visit counts are padded to 4)."""
    up4 = lambda x: max(4, -(-x // 4) * 4)
    return {128: up4(min(NE, n)), 192: up4(min(NE, n // 129)), 256: up4(n // 193)}


def mid_rows(n):
    """Rows of the packed mid buffer ``[rows, 1536]`` for ``n`` routes: every visit takes its class's whole row count (padding included), so at most n routes + (NE - 1... ) 127 rows of padding
    per expert (a remainder visit pads at most 127 rows) + 256 rows where the padding visits (and the not-yet-existing visit before the first) park their junk."""
    return -(-(n + NE * 127 + 256) // 64) * 64
BOUND_CLASSES = (128,)      # row classes whose route combine runs only for the visit's real routes (one pl.when per slot's route group): most visits of the small windows have far fewer real rows than the 128-row class, and the combine's cost is per row; the larger classes are mostly full, and the extra branch regions cost them more than the skipped rows
GUF = {128: (9, "--gather --gd 3 --giss 4 --gwend2 --rawpark"), 192: (7, "--gather --gd 3 --giss 2 --gwend2 --rawpark --pin 3 --pinstep 3"), 256: (7, "--gather --gd 3 --giss 2 --gwend2 --rawpark")}
DNGAP = {128: 7, 192: 5, 256: 3}
REPACK_FROM = 4                           # slot from which a GU visit repacks the next visit's gathered rows, spread evenly over the rest of the visit (loops.REPACK_FROM)
REPACK_BLOCKS = 2                         # 128-word blocks of one 16-row group per repack unit
GU_DEPTH = 2                              # visits whose weights the GU loop prefetches ahead; its prologue issues the first GU_DEPTH unconditionally, so it runs at least that many visits
GU_REGISTER_DEPENDENCY_ROOM = 5           # LLO scheduler room for register dependencies (Mosaic flag)
GU_WEIGHT_COPIES = 4                      # DMAs (row chunks) of each visit's GU weight copy, issued together: one 5.5 MB copy keeps one transfer in flight
BASE = f"--fine --tie --defer --stream --prepush --depth {GU_DEPTH} --chunks {GU_WEIGHT_COPIES} --no-bounds --late 4 --stride 1 --dncols 0 --midout"
BLOCKS = [(0, 4), (1024, 4), (2048, 4), (3072, 2)]      # (first column, panels of 256) of the four down column blocks
UB = {4: 2, 2: 4}
JUNK = 256                                # junk token rows past the window (padding rows land there; never read back)
PAGE_RING_COLLECTIVE = 47                 # the barrier semaphore of a GU kernel that runs a prefix page ring


def set_cl(argstr, rows):
    """apply the loops' command-line style flags (module globals of loops.py)"""
    extra = argstr.split(); flags = set(extra)
    if "--rows" in extra: cl.R = int(extra[extra.index("--rows") + 1])
    if "--visits" in extra: visits = int(extra[extra.index("--visits") + 1])
    cl.FINE = "--fine" in flags; cl.TIE = "--tie" in flags; cl.DEFER = "--defer" in flags; cl.LATE = int(extra[extra.index("--late") + 1]) if "--late" in extra else 0; cl.NOACT = "--no-act" in flags; cl.STRIDE = int(extra[extra.index("--stride") + 1]) if "--stride" in extra else 1
    cl.STREAM = "--stream" in flags; cl.DMAONLY = "--dma-only" in flags; cl.GATHER = "--gather" in flags; cl.GSPREAD = int(extra[extra.index("--gspread") + 1]) if "--gspread" in extra else 4; cl.RP0 = int(extra[extra.index("--rp0") + 1]) if "--rp0" in extra else 30; cl.GCH = int(extra[extra.index("--gchunks") + 1]) if "--gchunks" in extra else cl.R // 16; cl.GISS = int(extra[extra.index("--giss") + 1]) if "--giss" in extra else 0; cl.GCONST = "--gconst" in flags; cl.GCONTIG = "--gcontig" in flags; cl.GREGION = int(extra[extra.index("--gregion") + 1]) if "--gregion" in extra else 0; cl.NOBOUNDS = "--no-bounds" in flags; cl.GSUB = int(extra[extra.index("--gsub") + 1]) if "--gsub" in extra else 16; cl.DUMMY = int(extra[extra.index("--dummy") + 1]) if "--dummy" in extra else 0; cl.DUMMYMODE = extra[extra.index("--dummymode") + 1] if "--dummymode" in extra else "alu"; cl.DUMMYSLOT = int(extra[extra.index("--dummyslot") + 1]) if "--dummyslot" in extra else -1; cl.GLIVE = "--glive" in flags; cl.GWHEAD = "--gwhead" in flags; cl.GWEND = "--gwend" in flags; cl.GWEND2 = "--gwend2" in flags; cl.CMB = extra[extra.index("--cmb") + 1] if "--cmb" in extra else ""; cl.ZPAD = int(extra[extra.index("--zpad") + 1]) if "--zpad" in extra else 0; cl.ZONE = "--zone" in flags; cl.ROWSPLIT = "--rowsplit" in flags; cl.CMBPIN = "--cmbpin" in flags; cl.DNCOLS = int(extra[extra.index("--dncols") + 1]) if "--dncols" in extra else 14; cl.MIDOUT = "--midout" in flags; cl.CMBSTART = int(extra[extra.index("--cmbstart") + 1]) if "--cmbstart" in extra else 20; cl.CMBGRP = int(extra[extra.index("--cmbgrp") + 1]) if "--cmbgrp" in extra else 3; cl.NTC = int(extra[extra.index("--ntc") + 1]) if "--ntc" in extra else 1024; cl.GLIVEWAIT = "--glivewait" in flags; cl.GLIVEROWS = int(extra[extra.index("--gliverows") + 1]) if "--gliverows" in extra else 0; cl.GW = int(extra[extra.index("--gw") + 1]) if "--gw" in extra else -1; cl.GD = int(extra[extra.index("--gd") + 1]) if "--gd" in extra else 1; cl.GROW0 = "--grow0" in flags; cl.GBANK0 = "--gbank0" in flags; cl.GNOWAIT = "--gnowait" in flags; cl.GLANES = int(extra[extra.index("--glanes") + 1]) if "--glanes" in extra else 0; cl.GNODMA = "--gnodma" in flags; cl.GHBMDST = "--ghbmdst" in flags; cl.GVMEMSRC = "--gvmemsrc" in flags; cl.NTOK = 1024 if "--gvmemsrc" in flags else cl.NTOK; cl.GOUT = "--gout" in flags; cl.GHBMDST = cl.GHBMDST or cl.GOUT; cl.GFLAT = int(extra[extra.index("--gflat") + 1]) if "--gflat" in extra else 0; cl.GPERM = extra[extra.index("--gperm") + 1] if "--gperm" in extra else "seq"; cl.GZERO = "--gzero" in flags; cl.GRAND = "--grand" in flags; cl.GSTATIC = "--gstatic" in flags; cl.OUTPATH = "--outpath" in flags; cl.OUT0 = int(extra[extra.index("--out0") + 1]) if "--out0" in extra else 24; cl.OUTSTRIDE = int(extra[extra.index("--outstride") + 1]) if "--outstride" in extra else 2; cl.NOOUTDMA = "--nooutdma" in flags; cl.OUTTRUNC = "--outtrunc" in flags; cl.OUTDENSE = "--outdense" in flags; cl.OUTLATE = "--outlate" in flags; cl.NOREPACK = "--no-repack" in flags; cl.GFIRST = "--gather-last" not in flags; cl.DEPTH = int(extra[extra.index("--depth") + 1]) if "--depth" in extra else 1; cl.CH = int(extra[extra.index("--chunks") + 1]) if "--chunks" in extra else 1
    cl.RAWPARK = "--rawpark" in flags
    cl.PREPUSH = "--prepush" in flags
    cl.PIN = int(extra[extra.index("--pin") + 1]) if "--pin" in extra else 0
    cl.PINSTEP = int(extra[extra.index("--pinstep") + 1]) if "--pinstep" in extra else 1
    cl.R = rows


_SETTERS = {}


def _setter(R_c, cap):
    gap, gf = GUF[R_c]

    def f():
        set_cl(f"{BASE} {gf} --rows {R_c} --gap {gap}", R_c)
        cl.REPACK_FROM = REPACK_FROM; cl.REPACK_BLOCKS = REPACK_BLOCKS
        cl.NE = NE; cl.NIDX = cap; cl.NMID = cap; cl.DYNV = True; cl.DYNEXP = True; cl.VEXP = np.zeros(1, np.int32); cl.FLAT = True; cl.MIDPACK = True
    return f


@functools.cache
def gu_fused(n, pages=None):
    """ONE pallas_call running the three GU class loops (each behind its own visit count). The R-independent weight ring is shared; the row-dependent buffers are allocated once at the largest
    class's size and each class takes views. ``call(lat, gw, gs, dw, ds, ids, *tables)`` with tables = per class (vstart, vlen, vexp, vmid, nv[1]) for a route list of ``n`` routes -> the packed
    mid ``[mid_rows(n), 1536]`` bf16: every visit's rows at its ``vmid`` offset.
    ``pages``: ``(groups, ranks)`` of a prefix page ring (``prefix_page_ring``) to run under the class loops, polled once a visit: the loops issue no collective, so the ring's hops
    fill the links while the visits run. ``call`` then also takes ``pages_in=(ring tables, counts, page ids, pool)`` and returns ``(mid, *each group's gathered pages)``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import prefix_page_ring
    caps = caps_for(n)
    parts = {}
    for R_c in RCS:
        _SETTERS[R_c] = _setter(R_c, caps[R_c]); _SETTERS[R_c](); cl.PARTS = True
        try: parts[R_c] = cl.make(caps[R_c], GUF[R_c][0])
        finally: cl.PARTS = False
    Rm = max(p["R"] for p in parts.values())
    hbm = pl.BlockSpec(memory_space=pl.ANY); smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    ncls = len(RCS)

    ring_scratch = () if pages is None else prefix_page_ring.scratch_shapes(*pages)

    def kernel(lat, gw, gs, dw, ds, ids, *rest):
        tabs = [rest[5 * i:5 * i + 5] for i in range(ncls)]; rest = rest[5 * ncls:]
        if pages is not None: ring_in, rest = rest[:4], rest[4:]      # ring tables, counts, page ids, pool
        mid_hbm, rest = rest[0], rest[1:]
        if pages is not None: gathered, rest = rest[:pages[0]], rest[pages[0]:]      # each arena group's
        o_all, rest = rest[0], rest[1:]      # o_all: the loops' down-result buffer, which no GU chain writes
        if pages is not None: ring = prefix_page_ring.PageRing(*ring_in, gathered, rest[len(rest) - len(ring_scratch):]); rest = rest[:len(rest) - len(ring_scratch)]
        gwr, gsr, dwr, dsr, sem, mid_all, raw_all = rest[:7]; xrs = rest[7:7 + ncls]; xc_all = rest[7 + ncls]; rest = rest[8 + ncls:]      # xrs: each class's row banks
        gsems, msems = rest[:ncls], rest[ncls:2 * ncls]
        gse = list(rest[2 * ncls:])      # the expanded GU scales (cl.expands_gu_scales)
        if pages is not None: ring.start(); cl.HOOK[0] = ring.poll

        def start_next(ci):      # the first weights of the next class after ci that has visits: they land under ci's last pops and mid copies and the next class's row prologue
            for cj in range(ci + 1, ncls):
                nxt = tabs[cj][4][0] > 0
                for ck in range(ci + 1, cj): nxt = nxt & (tabs[ck][4][0] == 0)
                pl.when(nxt)(lambda cj=cj: parts[RCS[cj]]["first"]((gw, gs, dw, ds, gwr, gsr, dwr, dsr, sem), tabs[cj][2]))
        start_next(-1)
        rows = [parts[R_c]["rows"](lat, ids, *tabs[ci][:2], xrs[ci], gsems[ci]) for ci, R_c in enumerate(RCS)]      # each class's first row gathers (chunks, wait)
        try:
            for ci, R_c in enumerate(RCS):
                _SETTERS[R_c]()      # the class's loop settings are read while its body is traced
                cl.FIRST_ISSUED = True; cl.AFTER_LOOP[0] = lambda ci=ci: start_next(ci)
                ran_before = tabs[ci - 1][4][0] > 0 if ci else None      # the class before ran: its last visit issued this class's first rows
                cl.ROWS_ISSUED[0] = ran_before; cl.NEXT_ROWS[0] = rows[ci + 1][0] if ci + 1 < ncls else None
                p = parts[R_c]; vst, vln, vex, vmid, nv = tabs[ci]
                p["kern"](lat, gw, gs, dw, ds, ids, vst, vln, vex, vmid, nv, o_all.at[pl.ds(0, R_c)], mid_hbm, mid_all.at[:, pl.ds(0, R_c)], raw_all.at[:, pl.ds(0, R_c)],
                          gwr, gsr, dwr, dsr, sem, *gse, xrs[ci], gsems[ci], xc_all.at[:, pl.ds(0, R_c)], msems[ci])
                if ci: pl.when(ran_before & (nv[0] == 0))(rows[ci][1])      # rows issued for a class without visits: awaited here, as its prologue does not run
        finally: cl.HOOK[0] = None; cl.FIRST_ISSUED = False; cl.AFTER_LOOP[0] = None; cl.ROWS_ISSUED[0] = None; cl.NEXT_ROWS[0] = None
        if pages is not None: ring.finish()

    def call(lat, gw, gs, dw, ds, ids, *tables, pages_in=None):
        assert (pages is None) == (pages_in is None), "a GU kernel built with a page ring takes its operands, and only then"
        _SETTERS[RCS[-1]]()
        k_ = cl
        scratch = [pltpu.VMEM((Rm, k_.NDN), F32), pltpu.VMEM((k_.DEPTH + 1, k_.KGU // 8, k_.NGU), cl.U32), pltpu.VMEM((k_.DEPTH + 1, cl.gu_scale_rows(), k_.NGU), cl.sdt()), pltpu.VMEM((k_.DEPTH + 1, k_.KDN // 8, k_.NDN), cl.U32),
                   pltpu.VMEM((k_.DEPTH + 1, k_.KDN // 32, k_.NDN), cl.sdt()), pltpu.SemaphoreType.DMA((k_.DEPTH + 1, 4)),
                   pltpu.VMEM((cl.mid_banks(), Rm, k_.KDN), BF16), pltpu.VMEM((4, Rm, T), F32)]
        scratch += [pltpu.VMEM((parts[R_c]["GD"] + 1, R_c, k_.KGU // 2), cl.U32) for R_c in RCS]      # row banks of their own: a class's first rows land during the class before
        scratch += [pltpu.VMEM((2, Rm, k_.KGU), BF16)]
        scratch += [pltpu.SemaphoreType.DMA((parts[R_c]["GD"] + 1,)) for R_c in RCS] + [pltpu.SemaphoreType.DMA((cl.mid_banks(),)) for _ in RCS]
        scratch += [pltpu.VMEM(cl.gu_scale_shape(), cl.U32)] if cl.expands_gu_scales() else []
        out_shape = jax.ShapeDtypeStruct((mid_rows(n), k_.KDN), BF16)
        in_specs = [hbm] * 5 + [smem] + [smem] * (5 * ncls)
        params = dict(vmem_limit_bytes=int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.98), disable_bounds_checks=True,
                      flags={"XLA_TPU_ROOM_FOR_POTENTIAL_REGISTER_DEPENDENCY": GU_REGISTER_DEPENDENCY_ROOM})
        if pages is not None:
            ring_tables, counts, page_ids, pool = pages_in
            groups, ranks = pages
            out_shape = (out_shape, *[jax.ShapeDtypeStruct(prefix_page_ring.out_shape(pool, ranks, page_ids.shape[1]), pool.dtype)] * groups)
            in_specs += [smem] * 3 + [hbm]
            scratch += list(ring_scratch)
            params.update(collective_id=PAGE_RING_COLLECTIVE)
            tables = (*tables, ring_tables, counts, page_ids, pool)
        return pl.pallas_call(kernel, out_shape=out_shape, in_specs=in_specs, out_specs=hbm if pages is None else (hbm, ) * (1 + pages[0]), scratch_shapes=scratch,
                              compiler_params=pltpu.CompilerParams(**params), name="v2_gu")(lat, gw, gs, dw, ds, ids, *tables)
    return call
