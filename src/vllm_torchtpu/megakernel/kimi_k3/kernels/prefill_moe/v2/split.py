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
"""Down-pass loops of the v2 prefill MoE (column blocks, in-VMEM combine)."""
import jax, jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from . import loops as cl
from .loops import wtile_from, expand_scales, T, R, KGU, NGU, KDN, KT_GU, KT_DN, BF16, F32, U32, sdt
k = cl.k
NE, NIDX = 4, 64
VM = [None]      # packed mid: per-visit row offsets (entry v + 1 is visit v's; entry 0 is the junk region), SMEM; None: slot-indexed mid_hbm [visits, R, KDN]
DYNEXP = False; CHAIN = False; VX = [None]      # DYNEXP: expert of visit v = vexp[v] (extra SMEM input after probs); CHAIN: sums input aliased to the output (accumulate across kernels; no zeroing)
HOOK = [None]      # called once at the start of every down-loop iteration (the in-kernel ring's poll)
FIRST_ISSUED = False      # the caller starts the first visits' copies (parts["first"]) before the kernel; the kernel's prologue does not
AFTER_LOOP = [None]      # called once right after the visit loop, before the last pops and combine (the in-kernel ring starts the next class's first copies there)
TAIL = [None]      # (iterations, head, tail) for a plain loop (not DEFER / SHIFT): its first `iterations` iterations j call head(j) after HOOK and tail(j) after their slots, ahead of the next iteration's first-tile push (PREPUSH): the tail's MXU work, in the slots' basic block with both push buffers latched, overlaps their trailing VALU work
PSCALE = False      # with PCOL: conv stores each route row in f32, already multiplied by its probability (stg [U, R * 2*npb, 128] f32), and the combine only adds it
PCOL = [None]      # PROD + FlatRoutes: VMEM [2, U, R, 128] f32; each iteration stores its visits' probabilities there as lane-replicated rows (FlatRoutes.prob_columns, by iteration parity) and the combine multiplies by those vectors, without a scalar load per route
DN_NOWDMA = False; DN_NOMIDDMA = False; TOKMODE = 'rand'
GAP, STRIDE, LATE = 7, 1, 0
NOBOUNDS = True
GROUP = True
CMODE = 'full'
STGBF = False
PROD = False
NBANK = 2
WINSHIFT = 0
GRP = 1000
ROWBOUND = False      # the combine skips route groups past the visit's real length (tokens table length)
TAIL_GROUP = 8      # routes per load group in the last iteration's combine (after the loop)
DEFER = False      # (PROD + FlatRoutes, every window past its visit's iteration, visit counts multiples of 2U) iteration j combines visit j-2, spread over all its slots, from stg rows [U (j & 1), U (j & 1) + U) and PCOL[j & 1] (stg [2U, R, 2*npb, 128]), while its window start converts visit j-1 into the other U rows: the serial load-add-store chain through sums then starts with the iteration instead of after the window's conversion
SHIFT = False      # (PSCALE + FlatRoutes) each window's conversion stays where it is, into the half of a doubled stg (stg [2U, R * 2*npb, 128]) given by its visit's iteration parity, and every combine runs one iteration after the slot the window schedule gives it, so the same adds reach sums in the same order but no combine waits for the conversion in front of it; two iterations a loop step, so each knows its parity
RC = 128
PREPUSH = True      # an iteration's last slot, which pushes no tile of its own, pushes the next iteration's first tiles (after waiting for their weights): the next iteration's matmuls then start without a tile dequant and push of their own (the last iteration pushes a stale tile, dropped)
vm = pl.BlockSpec(memory_space=pltpu.VMEM); hbm = pl.BlockSpec(memory_space=pl.ANY); smem = pl.BlockSpec(memory_space=pltpu.SMEM)

def expands_dn_scales():
    """the down loops expand each visit's u8 block scales once per column panel, as dense [4, rows/4, cols] words, instead of in every tile: the tile code's
    expansion runs on scale words replicated over 8 sublanes, so it repeats each word's shift/mask/multiply 8 times, and the 128-row class loop is VALU-bound"""
    return sdt() == jnp.uint8

def dn_scale_rows():
    """rows of a down scale ring slot: K/32, or with expanded scales padded to whole (32, 128) u8 tiles (as loops.gu_scale_rows)"""
    return -(-KDN // 32 // 32) * 32 if expands_dn_scales() else KDN // 32

def dn_scale_shape(U, cols):
    """the expanded down scale scratch: expand_scales' [4, rows/4, cols] words of each of an iteration's U visits"""
    return (U, 4, dn_scale_rows() // 4, cols)

def params(): return pltpu.CompilerParams(vmem_limit_bytes=int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.98), **({"disable_bounds_checks": True} if NOBOUNDS else {}))

# ---------------------------------------------------------------- GU pass
GU_NOACT = False; GU_NOWDMA = False; GU_NOMIDDMA = False; GU_CYC = False; CYC_DELAY = 64
def make_gu(visits, depth=2, tie=True):
    NA, NS, n = 3, depth + 1, 84
    def sched(m):
        out = []
        for ci, p in enumerate(range(m, 12, 2)):
            for kk in range(KT_GU): out.append((kk, p, ci, kk == KT_GU - 1))
        return out
    sch = [sched(0), sched(1)]; nch = 6
    def due(s, ci, g): return s + (GAP - 2 if STRIDE > 1 else GAP) + STRIDE * g + (LATE if ci == nch - 1 else 0)
    carried = [(m, ci, g, due(s, ci, g) - n, idx) for m in range(2) for s, (kk, idx, ci, last) in enumerate(sch[m]) if last for g in range(R // 16) if due(s, ci, g) >= n]

    def kern(x_ref, gw_ref, gs_ref, mid_hbm, mid, gwr, gsr, sem, osem, *accs):
        A = [[[accs[(m * NA + j) * (R // 16) + g] for g in range(R // 16)] for j in range(NA)] for m in range(2)]
        for m in range(2):
            for j in range(NA):
                for g in range(R // 16): pltpu.matmul_pop(A[m][j][g])
        mid[...] = jnp.zeros(mid.shape, BF16)
        def gc(e, slot): return [pltpu.make_async_copy(gw_ref.at[e], gwr.at[slot], sem.at[slot, 0]), pltpu.make_async_copy(gs_ref.at[e], gsr.at[slot], sem.at[slot, 1])]
        if GU_NOWDMA:
            for j in range(NS):
                for c in gc(0, j): c.start()
            for j in range(NS):
                for c in gc(0, j): c.wait()
        else:
            for j in range(depth):
                for c in gc(j % NE, j): c.start()
        def out_copy(bank, v): return pltpu.make_async_copy(mid.at[bank], mid_hbm.at[v], osem.at[bank])
        def visit(i, carry):
            cur, prev = lax.rem(i, 2), lax.rem(i + 1, 2)
            gslot = lax.rem(i, NS)
            if not GU_NOWDMA and not GU_CYC:
                for c in gc(lax.rem(i, NE), gslot): c.wait()
            def issue():
                for c in gc(lax.rem(i + depth, NE), lax.rem(i + depth, NS)): c.start()
            if GU_CYC: issue()      # unconditional (the last iterations prefetch visits beyond the end; waited in the epilogue)
            elif not GU_NOWDMA: pl.when(i + depth < visits)(issue)
            pending = [[], []]; ties = [[], []]
            for (m_, ci_, g_, rel_, idx_) in carried: pending[m_].append((rel_, ((A[m_][ci_ % NA][g_], g_), idx_, True)))
            def pop(m, entry):
                (acc, g), idx, tag = entry
                res = pltpu.matmul_pop(acc); r0 = g * 16
                act = (res[:, :128] + res[:, 128:]).astype(BF16) if GU_NOACT else k.apply_act_fn(res, "situ:4:25").astype(BF16)
                mid[prev if tag else cur, r0:r0 + 16, idx * 128:(idx + 1) * 128] = act
                if tie: ties[m].append(act * jnp.bfloat16(0))
            if not GU_CYC:
                for m in range(2):
                    kk, col, ci, last = sch[m][0]
                    pltpu.matmul_push_rhs(wtile_from(gwr.at[gslot], gsr.at[gslot], kk, col), 0, m)
            else:      # cyclic schedule: tile 0 of every visit is pushed during the previous iteration's last slot; visit 0's is pushed here
                def first_push():
                    for c in gc(0, 0): c.wait()
                    for m in range(2):
                        kk, col, ci, last = sch[m][0]
                        pltpu.matmul_push_rhs(wtile_from(gwr.at[0], gsr.at[0], kk, col), 0, m)
                pl.when(i == 0)(first_push)
            nslot = lax.rem(i + 1, NS)
            for s in range(n):
                if GU_CYC and s == n - 3:
                    for c in gc(lax.rem(i + 1, NE), nslot): c.wait()
                if s == 16 and not GU_NOMIDDMA: pl.when(i >= 2)(lambda: out_copy(cur, 0).wait())      # visit i-2's mid DMA (bank cur) must be done before this iteration's pops write the bank
                if s == 28 and not GU_NOMIDDMA: pl.when(i >= 1)(lambda: out_copy(prev, i - 1).start())
                for m in range(2):
                    if s + 1 < n:
                        kk, col, ci, last = sch[m][s + 1]
                        pltpu.matmul_push_rhs(wtile_from(gwr.at[gslot], gsr.at[gslot], kk, col), (s + 1) % 2, m)
                    elif GU_CYC:
                        kk, col, ci, last = sch[m][0]
                        pltpu.matmul_push_rhs(wtile_from(gwr.at[nslot], gsr.at[nslot], kk, col), 0, m)
                    kk, col, ci, last = sch[m][s]
                    for g in range(R // 16):
                        rows = x_ref[g * 16:(g + 1) * 16, kk * T:(kk + 1) * T]
                        if tie and g == 0 and ties[m]:
                            z = ties[m].pop(0); rows = rows + jnp.concatenate((z, z), axis=1)
                        pltpu.matmul_acc_lhs(A[m][ci % NA][g], rows, (s % 2) if g == 0 else None)
                    if last:
                        for g in range(R // 16):
                            if due(s, ci, g) >= n: continue
                            pending[m].append((due(s, ci, g), ((A[m][ci % NA][g], g), col, False)))
                for m in range(2):
                    for d_, entry in [p for p in pending[m] if p[0] <= s]:
                        pending[m].remove((d_, entry)); pop(m, entry)
            for m in range(2):
                for _, entry in pending[m]: pop(m, entry)
            return carry
        lax.fori_loop(0, visits, visit, 0)
        if GU_CYC:
            for j_ in range(visits + 1, visits + depth):
                for c in gc(j_ % NE, j_ % NS): c.wait()
        lb = (visits - 1) % 2
        for (m_, ci_, g_, rel_, idx_) in sorted(carried, key=lambda c: c[3]):
            res = pltpu.matmul_pop(A[m_][ci_ % NA][g_]); r0 = g_ * 16
            mid[lb, r0:r0 + 16, idx_ * 128:(idx_ + 1) * 128] = k.apply_act_fn(res, "situ:4:25").astype(BF16)
        _sink = mid[lb, 0:8, 0:128]
        dly = lax.fori_loop(0, 64, lambda _, c: c + 1, jnp.int32(0))
        mid[lb, 0:8, 0:128] = _sink + (dly * 0).astype(BF16)
        if not GU_NOMIDDMA:
            out_copy(lb, visits - 1 + jnp.minimum(dly, 0)).start()
            for b in range(2):
                if visits >= 2 or b == lb: out_copy(b, 0).wait()

    def run(x, gw, gs):
        return pl.pallas_call(kern_wrap, out_shape=jax.ShapeDtypeStruct((visits, R, KDN), BF16), in_specs=[vm, hbm, hbm], out_specs=hbm,
                              scratch_shapes=[pltpu.VMEM((2, R, KDN), BF16), pltpu.VMEM((NS, KGU // 8, NGU), U32), pltpu.VMEM((NS, KGU // 32, NGU), U32), pltpu.SemaphoreType.DMA((NS, 2)), pltpu.SemaphoreType.DMA((2,))],
                              compiler_params=params())(x, gw, gs)
    def kern_wrap(x_ref, gw_ref, gs_ref, mid_hbm, mid, gwr, gsr, sem, osem):
        pl.run_scoped(lambda *accs: kern(x_ref, gw_ref, gs_ref, mid_hbm, mid, gwr, gsr, sem, osem, *accs), *[pltpu.ACC(m)((16, T), F32) for m in range(2) for _ in range(NA * (R // 16))])
    return jax.jit(run)

# ---------------------------------------------------------------- down pass (column block) + combine
def make_dn(visits, npb=4, U=2, depth=2, nocomb=False, trunc=False, ntok=8192, col0=0, nostore=False, parts=False):
    NPM = npb // 2; n = U * NPM * 6; NA = U * NPM; NS = U * (depth + 1); cols = npb * T
    assert visits % U == 0 and npb % 2 == 0
    n_it = visits // U
    def sched(m):
        out = []
        for u in range(U):
            for ci in range(NPM):
                for kk in range(KT_DN): out.append((kk, m + 2 * ci, u * NPM + ci, u, kk == KT_DN - 1))
        return out
    sch = [sched(0), sched(1)]
    def due(s, g): return s + GAP + g
    carried = [(m, cu, g, due(s, g) - n, idx, u) for m in range(2) for s, (kk, idx, cu, u, last) in enumerate(sch[m]) if last for g in range(R // 16) if due(s, g) >= n]
    # per visit slot u: all pop due times (abs, relative to the iteration of the visit) -> combine window
    wins = []
    for u in range(U):
        dues = [due(s, g) for m in range(2) for s, (kk, idx, cu, uu, last) in enumerate(sch[m]) if last and uu == u for g in range(R // 16)]
        firsts = [due(s, 0) - 5 + 5 for m in range(2) for s, (kk, idx, cu, uu, last) in enumerate(sch[m]) if last and uu == u]      # first pop of each chain
        start = max(dues) + 1; end = min(n + min(firsts) - 1, 2 * n - 1)      # inclusive abs slots; the next iteration's first pop of this bank writes at n + min(firsts); the window must stay within two iterations (visit index logic handles one wrap)
        wins.append((start, end))
    L = [e - s + 1 for s, e in wins]; CRS = [-(-RC // l) for l in L]
    per = -(-U * RC // n)      # DEFER: the routes each slot combines, the U visits' in visit order
    plan = [[(u, [g - u * RC for g in range(s * per, min((s + 1) * per, U * RC)) if g // RC == u]) for u in range(U)] for s in range(n)]

    rows = R      # captured: visit_copies also runs while another class is traced (from its AFTER_LOOP), under that class's globals
    def visit_copies(v, slot, mid_hbm, dw_hbm, ds_hbm, midr, dwr, dsr, sem, vexp, vmid):      # visit v's mid rows and down weights/scales into ring slot `slot`
        e = vexp[v] if vexp is not None else lax.rem(v, NE)
        cps = [pltpu.make_async_copy(mid_hbm.at[v] if vmid is None else mid_hbm.at[pl.ds(pl.multiple_of(vmid[v + 1], 64), rows)], midr.at[slot], sem.at[slot, 0]),
               pltpu.make_async_copy(dw_hbm.at[e, :, pl.ds(col0, cols)], dwr.at[slot], sem.at[slot, 1]),
               pltpu.make_async_copy(ds_hbm.at[e, :, pl.ds(col0, cols)], dsr.at[slot, pl.ds(0, ds_hbm.shape[1])], sem.at[slot, 2])]
        return ([] if DN_NOMIDDMA else cps[:1]) + ([] if DN_NOWDMA else cps[1:])
    def first(vis, *refs):      # the copies a FIRST_ISSUED kernel's prologue leaves to its caller: visits 0 .. U*depth-1 (those below vis); refs as visit_copies' after the slot
        for v in range(U * depth):
            def go(v=v):
                for c in visit_copies(v, v, *refs): c.start()
            pl.when(v < vis)(go)

    def kern(tokr, probr, mid_hbm, dw_hbm, ds_hbm, sums, midr, dwr, dsr, stg, sem, rbuf, *accs, vis=None, init=True, dse=None):      # dse: dn_scale_shape scratch (expands_dn_scales)
        vis = visits if vis is None else vis      # (traced) number of visits of this class; a multiple of U
        A = [[[accs[(m * NA + j) * (R // 16) + g] for g in range(R // 16)] for j in range(NA)] for m in range(2)]
        for m in range(2):
            for j in range(NA):
                for g in range(R // 16): pltpu.matmul_pop(A[m][j][g])
        if not CHAIN and init: sums[...] = jnp.zeros(sums.shape, F32)
        stg[...] = jnp.zeros(stg.shape, stg.dtype)
        def vc(v, slot): return visit_copies(v, slot, mid_hbm, dw_hbm, ds_hbm, midr, dwr, dsr, sem, VX[0] if DYNEXP else None, VM[0])
        for v in range(0 if FIRST_ISSUED else U * depth):
            if isinstance(vis, int):
                for c in vc(v, v): c.start()
            else:
                def go0(v=v):
                    for c in vc(v, v): c.start()
                pl.when(v < vis)(go0)
        def weight_wait(v):      # visit v's weight and scale copies (PREPUSH)
            for c in vc(v, lax.rem(v, NS))[1:]: c.wait()
        def first_push(slot, m):      # (PREPUSH) MXU m's first tile of the visit in ring slot `slot`, into the push buffer of the slot after an iteration's last (n is even)
            kk, idx = sch[m][0][:2]
            pltpu.matmul_push_rhs(wtile_from(dwr.at[slot], dsr.at[slot], kk, idx), 0, m)
        def prepush(j, m):      # (PREPUSH) MXU m's first tile of iteration j + 1, at the end of iteration j
            if m == 0: pl.when(j + 1 < lax.div(vis, U))(lambda: weight_wait(U * (j + 1)))
            first_push(lax.rem(U * (j + 1), NS), m)
        def conv(u, par, off=0):      # production-style whole-value conversion of a visit's [128, npb*256] f32 result: astype(bf16).reshape(rows, 2*npb, 128)
            if PSCALE:      # the same bf16 rounding and f32 product as the combine's, done here on whole 8-row vectors
                for c in range(R // 8):
                    p = PCOL[0][par, u, c * 8:(c + 1) * 8, :]
                    for h in range(2 * npb):
                        v = rbuf[u, c * 8:(c + 1) * 8, h * 128:(h + 1) * 128]
                        stg[off + u, pl.ds(c * 8 * 2 * npb + h, 8, stride=2 * npb), :] = v.astype(BF16).astype(F32) * p
                return
            for c in range(R // 16):
                v = rbuf[u, c * 16:(c + 1) * 16, :]
                stg[off + u, c * 16:(c + 1) * 16] = v.astype(BF16).reshape(16, 2 * npb, 128)
        def put_probs(par, u, visit):
            for kk, chunk in enumerate(tokr.prob_columns(visit, R)):
                rows = min(128, R - 128 * kk)
                PCOL[0][par, u, 128 * kk:128 * kk + rows, :] = chunk[:rows]
        def prob_vector(par, u, r):      # route r's probability in every element of its [1, 2*npb, 128] row
            return jnp.broadcast_to(PCOL[0][par, u, pl.ds(r, 1), :].reshape(1, 1, 128), (1, 2 * npb, 128))
        def store(res, r0, idx, u):
            if PROD:
                rbuf[u, r0:r0 + 16, idx * T:(idx + 1) * T] = res
                return
            if STGBF:      # production style: hardware f32->bf16 convert, reshape so each 128-column half of the panel is a sublane of the route row
                stg[u, r0:r0 + 16, idx * 2:(idx + 1) * 2, :] = res.astype(BF16).reshape(16, 2, 128)
                return
            for h in range(2):
                a = lax.bitcast_convert_type(res[h * 8:(h + 1) * 8, :128], jnp.uint32); b = lax.bitcast_convert_type(res[h * 8:(h + 1) * 8, 128:], jnp.uint32)
                if trunc: ra, rb = a, b
                else:
                    ra = a + jnp.uint32(0x7FFF) + ((a >> jnp.uint32(16)) & jnp.uint32(1)); rb = b + jnp.uint32(0x7FFF) + ((b >> jnp.uint32(16)) & jnp.uint32(1))
                stg[u, r0 + h * 8:r0 + h * 8 + 8, idx, :] = (ra >> jnp.uint32(16)) | (rb & jnp.uint32(0xFFFF0000))
        def route(u, r, row, par):
            if isinstance(tokr, cl.FlatRoutes): (tok,), (pr,) = tokr.get(row, [r], probs=PCOL[0] is None)
            else: tok = tokr[row, r]; pr = probr[row, r]
            if PCOL[0] is not None and not PSCALE: pr = prob_vector(par, u, r)
            if PSCALE: val = stg[u, pl.ds(pl.multiple_of(r * 2 * npb, 2 * npb), 2 * npb)].reshape(1, 2 * npb, 128)
            elif STGBF or PROD: val = stg[u, pl.ds(r, 1)].astype(F32) * pr
            else:
                w = stg[u, pl.ds(r, 1)]
                lo = lax.bitcast_convert_type(w << jnp.uint32(16), jnp.float32); hi = lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32)
                val = jnp.concatenate((lo, hi), axis=1) * pr
            tg = sums.at[pl.ds(tok, 1)]
            tg[...] = tg[...] + val
        def route_group(u, rs, row, par, off=0):      # tokens of one visit are distinct: all loads of the group precede its stores (no serial load-add-store chain through memory)
            if isinstance(tokr, cl.FlatRoutes): toks, prs = tokr.get(row, rs, probs=PCOL[0] is None)
            else: toks = [(tokr[row, r] if CMODE != 'fixed' else r * 8) for r in rs]; prs = [(probr[row, r] if CMODE != 'fixed' else 1.5) for r in rs]
            if PCOL[0] is not None and not PSCALE: prs = [prob_vector(par, u, r) for r in rs]
            tgs = [sums.at[pl.ds(t, 1)] for t in toks]
            olds = [(tg[...] if CMODE != 'noload' else None) for tg in tgs]
            for tg, old, r, pr in zip(tgs, olds, rs, prs):
                if CMODE == 'nostg': val = jnp.full((1, 2 * npb, 128), 1.0, F32) * pr
                elif PSCALE: val = stg[off + u, pl.ds(r * 2 * npb, 2 * npb)].reshape(1, 2 * npb, 128)
                elif STGBF or PROD: val = stg[off + u, pl.ds(r, 1)].astype(F32) * pr
                else:
                    w = stg[u, pl.ds(r, 1)]
                    lo = lax.bitcast_convert_type(w << jnp.uint32(16), jnp.float32); hi = lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32)
                    val = jnp.concatenate((lo, hi), axis=1) * pr
                tg[...] = val if old is None else old + val
        def combine(u, rs, row, par, off=0):      # routes rs of the visit in table row `row`, GRP at a time (with ROWBOUND none past the visit's real length)
            ln_ = tokr.length[row] if (ROWBOUND and isinstance(tokr, cl.FlatRoutes)) else None
            for q in range(0, len(rs), GRP):
                if ln_ is None: route_group(u, rs[q:q + GRP], row, par, off)
                else: pl.when(rs[q] < ln_)(lambda g_=rs[q:q + GRP]: route_group(u, g_, row, par, off))
        def tail_visit(u, vl, first_back, par, off=0):      # visit vl's routes from first_back: its tokens are distinct, so grouped loads before stores, and no group past its real length (padding rows and visits only feed junk token rows)
            row = vl % NIDX; ln_ = tokr.length[row]; grp = TAIL_GROUP
            full = (RC - first_back) // grp; rest = first_back + full * grp
            def tail(i, c):
                r0 = first_back + i * grp
                route_group(u, [r0 + q for q in range(grp)], row, par, off); return c
            lax.fori_loop(0, jnp.clip((ln_ - first_back + grp - 1) // grp, 0, full), tail, 0)
            if rest < RC: pl.when(rest < ln_)(lambda: route_group(u, list(range(rest, RC)), row, par, off))
        def scheduled(jc, s, half=None):      # the combines the window schedule places at slot s of iteration jc; half(back): the stg half of their visit (SHIFT), else the conversions too, into one stg
            for u in range(U):
                a0, a1 = wins[u]
                for a in range(a0, a1 + 1):
                    if a % n != s: continue
                    back = a >= n; t = a - a0
                    vl = U * (jc - (1 if back else 0)) + u; par = (jc - (1 if back else 0)) & 1
                    row = jnp.where(vl >= 0, lax.rem(vl, NIDX), NIDX)
                    if PROD and t == 0 and half is None: conv(u, par)
                    rs = list(range(t * CRS[u], min(RC, (t + 1) * CRS[u])))
                    off = 0 if half is None else half(back) * U
                    if GROUP: combine(u, rs, row, par, off)
                    else:
                        for r in rs: route(u, r, row, par)
        def visit_iter(j, carry, p=None, extra=None):      # p: j's parity (DEFER, SHIFT: static); extra: TAIL's (head, tail)
            if HOOK[0] is not None: HOOK[0]()
            if extra is not None: extra[0](j)
            slots = [lax.rem(U * j + u, NS) for u in range(U)]
            for u in range(U):
                for c in vc(U * j + u, slots[u])[:1 if PREPUSH and u == 0 else None]: c.wait()      # visit 0's weights: awaited before the prepush
            starts = {u * NPM * KT_DN: u for u in range(U)}      # slot of each visit's first tiles
            def expand(u):      # visit u's scales, in its first slot (beside its first tiles' matmuls, which take the tile code's expansion), before the push of its second tiles
                for col in range(npb): expand_scales(dsr.at[slots[u]], dse.at[u], col)
            def issue():
                for u in range(U):
                    v = U * (j + depth) + u
                    def go(v=v):
                        for c in vc(v, lax.rem(v, NS)): c.start()
                    pl.when(v < vis)(go)
            issue()
            if DEFER:
                for u in range(U): put_probs(1 - p, u, jnp.maximum(U * (j - 1) + u, 0))      # read by the visit's combine in the next iteration
            elif PCOL[0] is not None:
                for u in range(U): put_probs(j & 1, u, U * j + u)      # read by the visit's combine, which ends in the next iteration
            pending = [[], []]
            for (m_, cu_, g_, rel_, idx_, u_) in carried: pending[m_].append((rel_, ((A[m_][cu_ % NA][g_], g_), idx_, u_)))
            def pop(m, entry):
                (acc, g), idx, u = entry
                res = pltpu.matmul_pop(acc)
                if nostore: stg[u, g * 16:g * 16 + 8, idx, :] = lax.bitcast_convert_type(res[:8, :128], jnp.uint32)
                else: store(res, g * 16, idx, u)
            def wt(m, s):
                kk, idx, cu, u, last = sch[m][s]
                return wtile_from(dwr.at[slots[u]], dsr.at[slots[u]] if dse is None or s in starts else dse.at[u], kk, idx)
            if not PREPUSH:
                for m in range(2): pltpu.matmul_push_rhs(wt(m, 0), 0, m)
            for s in range(n):
                if dse is not None and s in starts: expand(starts[s])
                for m in range(2):
                    if s + 1 < n: pltpu.matmul_push_rhs(wt(m, s + 1), (s + 1) % 2, m)
                    elif PREPUSH and extra is None: prepush(j, m)
                    kk, idx, cu, u, last = sch[m][s]
                    for g in range(R // 16):
                        pltpu.matmul_acc_lhs(A[m][cu % NA][g], midr[slots[u], g * 16:(g + 1) * 16, kk * T:(kk + 1) * T], (s % 2) if g == 0 else None)
                    if last:
                        for g in range(R // 16):
                            if due(s, g) >= n: continue
                            pending[m].append((due(s, g), ((A[m][cu % NA][g], g), idx, u)))
                for m in range(2):
                    for d_, entry in [p for p in pending[m] if p[0] <= s]:
                        pending[m].remove((d_, entry)); pop(m, entry)
                if not nocomb and DEFER:
                    for u in range(U):
                        if wins[u][0] == n + s: conv(u, 1 - p, (1 - p) * U)
                    for u, rs in plan[s]:
                        if rs:
                            vl = U * (j - 2) + u
                            combine(u, rs, jnp.where(vl >= 0, lax.rem(vl, NIDX), NIDX), p, p * U)
                elif not nocomb and SHIFT:
                    for u in range(U):
                        a0 = wins[u][0]
                        if a0 % n == s: conv(u, (p - (a0 >= n)) & 1, ((p - (a0 >= n)) & 1) * U)
                    scheduled(j - 1, s, lambda back: (p - 1 - back) & 1)
                elif not nocomb: scheduled(j, s)
            for m in range(2):
                for _, entry in pending[m]: pop(m, entry)
            if extra is not None:
                extra[1](j)
                if PREPUSH:
                    for m in range(2): prepush(j, m)
            return carry
        if PREPUSH:      # the first iteration's first tiles
            assert not DN_NOWDMA and n % 2 == 0
            weight_wait(0)
            for m in range(2): first_push(0, m)
        assert TAIL[0] is None or not (DEFER or SHIFT), "TAIL: plain loops only"
        if DEFER:      # two iterations a step, so each knows its parity
            assert PROD and not PSCALE and GROUP and isinstance(tokr, cl.FlatRoutes) and not isinstance(vis, int) and all(n <= a0 < 2 * n for a0, _ in wins)
            assert 4 % (2 * U) == 0, U      # the visit counts are multiples of 4
            lax.fori_loop(0, lax.div(vis, 2 * U), lambda k, c: visit_iter(2 * k + 1, visit_iter(2 * k, c, 0), 1), 0)
        elif SHIFT:
            assert PROD and PSCALE and GROUP and isinstance(tokr, cl.FlatRoutes) and not isinstance(vis, int) and all(a1 < n + a0 for a0, a1 in wins)      # a half is converted again only after its visit's last combine
            its = lax.div(vis, U)
            lax.fori_loop(0, its // 2, lambda k, c: visit_iter(2 * k + 1, visit_iter(2 * k, c, 0), 1), 0)
            @pl.when(its % 2 == 1)
            def odd_last(): visit_iter(its - 1, 0, 0)
        elif TAIL[0] is not None:
            its = lax.div(vis, U); tailed = jnp.minimum(TAIL[0][0], its)
            lax.fori_loop(0, tailed, lambda j, c: visit_iter(j, c, extra=TAIL[0][1:]), 0)
            lax.fori_loop(tailed, its, visit_iter, 0)
        else:
            lax.fori_loop(0, n_it if isinstance(vis, int) else lax.div(vis, U), visit_iter, 0)
        if PREPUSH:      # the last iteration pushed a stale first tile: latch it into an accumulator no carried pop uses and drop it
            for m in range(2):
                cu, g = next((cu, g) for cu in range(NA) for g in range(R // 16) if not any(c[0] == m and c[1] % NA == cu and c[2] == g for c in carried))
                pltpu.matmul_acc_lhs(A[m][cu][g], jnp.zeros((16, T), BF16), 0)
                pltpu.matmul_pop(A[m][cu][g])
        if AFTER_LOOP[0] is not None: AFTER_LOOP[0]()
        # epilogue: carried pops of the last iteration, then the combine parts that lie past the iteration end
        for (m_, cu_, g_, rel_, idx_, u_) in sorted(carried, key=lambda c: c[3]):
            res = pltpu.matmul_pop(A[m_][cu_ % NA][g_])
            if nostore: stg[u_, g_ * 16:g_ * 16 + 8, idx_, :] = lax.bitcast_convert_type(res[:8, :128], jnp.uint32)
            else: store(res, g_ * 16, idx_, u_)
        if not nocomb and DEFER:      # the last two iterations' visits: the next to last's are in stg[:U] / PCOL[0], the last's go to stg[U:] / PCOL[1]
            last = lax.div(vis, U) - 1
            for u in range(U): tail_visit(u, U * (last - 1) + u, 0, 0, 0)
            for u in range(U):
                conv(u, 1, U); put_probs(1, u, U * last + u)
            for u in range(U): tail_visit(u, U * last + u, 0, 1, U)
        elif not nocomb:
            last = lax.div(vis, U) - 1
            if SHIFT:      # the last iteration's scheduled combines, one iteration late as in the loop
                for s in range(n): scheduled(last, s, lambda back: (last - back) & 1)
            for u in range(U):
                a0, a1 = wins[u]
                first_back = min(RC, max(0, (n - a0)) * CRS[u]) if a1 >= n else RC      # routes processed at abs slots < n in the last iteration
                if a0 >= n: first_back = 0
                vl = vis - U + u; par = last & 1; off = par * U if SHIFT else 0
                if PROD and a0 >= n: conv(u, par, off)
                if isinstance(tokr, cl.FlatRoutes):
                    tail_visit(u, vl, first_back, par, off)
                    continue
                def late(r, c, u=u, vl=vl, par=par): route(u, r, vl % NIDX, par); return c
                lax.fori_loop(first_back, RC, late, 0)

    if parts: return dict(kern=kern, first=first, NA=NA, NS=NS, U=U, cols=cols, npb=npb, R=R, RC=RC, nocomb=nocomb)
    def kern_wrap(*refs):
        refs = list(refs); tokr, probr = refs[:2]; refs = refs[2:]
        if DYNEXP: VX[0], *refs = refs
        mid_hbm, dw_hbm, ds_hbm, *refs = refs
        if CHAIN: _s0, *refs = refs
        sums, midr, dwr, dsr, stg, sem, rbuf = refs
        if CHAIN: pltpu.sync_copy(_s0, sums)      # previous class's sums (HBM) -> the VMEM accumulator
        pl.run_scoped(lambda *accs: kern(tokr, probr, mid_hbm, dw_hbm, ds_hbm, sums, midr, dwr, dsr, stg, sem, rbuf, *accs), *[pltpu.ACC(m)((16, T), F32) for m in range(2) for _ in range(NA * (R // 16))])
    def run(tok, pr, *rest):
        # rest: [vexp] mid, dw, ds [sums0]
        n_in = 2 + int(DYNEXP) + 3 + int(CHAIN)
        return pl.pallas_call(kern_wrap, out_shape=jax.ShapeDtypeStruct((ntok, 2 * npb, 128), F32), in_specs=[smem, smem] + ([smem] if DYNEXP else []) + [hbm, hbm, hbm] + ([hbm] if CHAIN else []), out_specs=vm,
                              scratch_shapes=[pltpu.VMEM((NS, R, KDN), BF16), pltpu.VMEM((NS, KDN // 8, cols), U32), pltpu.VMEM((NS, KDN // 32, cols), sdt()), (pltpu.VMEM((U, R, 2 * npb, 128), BF16) if (STGBF or PROD) else pltpu.VMEM((U, R, npb, 128), U32)), pltpu.SemaphoreType.DMA((NS, 3)), pltpu.VMEM((U, R, npb * T, ) if False else (U, R, npb * T), F32)],
                              compiler_params=params())(tok, pr, *rest)
    return jax.jit(run)

# ---------------------------------------------------------------- inputs / references
