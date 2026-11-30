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
from .loops import wtile_from, T, R, KGU, NGU, KDN, KT_GU, KT_DN, BF16, F32, U32, sdt
k = cl.k
NE, NIDX = 4, 64
VM = [None]      # packed mid: per-visit row offsets (entry v + 1 is visit v's; entry 0 is the junk region), SMEM; None: slot-indexed mid_hbm [visits, R, KDN]
DYNEXP = False; CHAIN = False; VX = [None]      # DYNEXP: expert of visit v = vexp[v] (extra SMEM input after probs); CHAIN: sums input aliased to the output (accumulate across kernels; no zeroing)
HOOK = [None]      # called once at the start of every down-loop iteration (the in-kernel ring's poll)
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
RC = 128
vm = pl.BlockSpec(memory_space=pltpu.VMEM); hbm = pl.BlockSpec(memory_space=pl.ANY); smem = pl.BlockSpec(memory_space=pltpu.SMEM)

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

    def kern(tokr, probr, mid_hbm, dw_hbm, ds_hbm, sums, midr, dwr, dsr, stg, sem, rbuf, *accs, vis=None, init=True):
        vis = visits if vis is None else vis      # (traced) number of visits of this class; a multiple of U
        A = [[[accs[(m * NA + j) * (R // 16) + g] for g in range(R // 16)] for j in range(NA)] for m in range(2)]
        for m in range(2):
            for j in range(NA):
                for g in range(R // 16): pltpu.matmul_pop(A[m][j][g])
        if not CHAIN and init: sums[...] = jnp.zeros(sums.shape, F32)
        stg[...] = jnp.zeros(stg.shape, stg.dtype)
        def vc(v, slot):
            e = VX[0][v] if DYNEXP else lax.rem(v, NE)
            cps = [pltpu.make_async_copy(mid_hbm.at[v] if VM[0] is None else mid_hbm.at[pl.ds(pl.multiple_of(VM[0][v + 1], 64), R)], midr.at[slot], sem.at[slot, 0]),
                   pltpu.make_async_copy(dw_hbm.at[e, :, pl.ds(col0, cols)], dwr.at[slot], sem.at[slot, 1]),
                   pltpu.make_async_copy(ds_hbm.at[e, :, pl.ds(col0, cols)], dsr.at[slot], sem.at[slot, 2])]
            return ([] if DN_NOMIDDMA else cps[:1]) + ([] if DN_NOWDMA else cps[1:])
        for v in range(U * depth):
            if isinstance(vis, int):
                for c in vc(v, v): c.start()
            else:
                def go0(v=v):
                    for c in vc(v, v): c.start()
                pl.when(v < vis)(go0)
        def conv(u):      # production-style whole-value conversion of a visit's [128, npb*256] f32 result: astype(bf16).reshape(rows, 2*npb, 128)
            for c in range(R // 16):
                v = rbuf[u, c * 16:(c + 1) * 16, :]
                stg[u, c * 16:(c + 1) * 16] = v.astype(BF16).reshape(16, 2 * npb, 128)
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
        def route(u, r, row):
            if isinstance(tokr, cl.FlatRoutes): (tok,), (pr,) = tokr.get(row, [r])
            else: tok = tokr[row, r]; pr = probr[row, r]
            if STGBF or PROD: val = stg[u, pl.ds(r, 1)].astype(F32) * pr
            else:
                w = stg[u, pl.ds(r, 1)]
                lo = lax.bitcast_convert_type(w << jnp.uint32(16), jnp.float32); hi = lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32)
                val = jnp.concatenate((lo, hi), axis=1) * pr
            tg = sums.at[pl.ds(tok, 1)]
            tg[...] = tg[...] + val
        def route_group(u, rs, row):      # tokens of one visit are distinct: all loads of the group precede its stores (no serial load-add-store chain through memory)
            if isinstance(tokr, cl.FlatRoutes): toks, prs = tokr.get(row, rs)
            else: toks = [(tokr[row, r] if CMODE != 'fixed' else r * 8) for r in rs]; prs = [(probr[row, r] if CMODE != 'fixed' else 1.5) for r in rs]
            tgs = [sums.at[pl.ds(t, 1)] for t in toks]
            olds = [(tg[...] if CMODE != 'noload' else None) for tg in tgs]
            for tg, old, r, pr in zip(tgs, olds, rs, prs):
                if CMODE == 'nostg': val = jnp.full((1, 2 * npb, 128), 1.0, F32) * pr
                elif STGBF or PROD: val = stg[u, pl.ds(r, 1)].astype(F32) * pr
                else:
                    w = stg[u, pl.ds(r, 1)]
                    lo = lax.bitcast_convert_type(w << jnp.uint32(16), jnp.float32); hi = lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32)
                    val = jnp.concatenate((lo, hi), axis=1) * pr
                tg[...] = val if old is None else old + val
        def visit_iter(j, carry):
            if HOOK[0] is not None: HOOK[0]()
            slots = [lax.rem(U * j + u, NS) for u in range(U)]
            for u in range(U):
                for c in vc(U * j + u, slots[u]): c.wait()
            def issue():
                for u in range(U):
                    v = U * (j + depth) + u
                    def go(v=v):
                        for c in vc(v, lax.rem(v, NS)): c.start()
                    pl.when(v < vis)(go)
            issue()
            pending = [[], []]
            for (m_, cu_, g_, rel_, idx_, u_) in carried: pending[m_].append((rel_, ((A[m_][cu_ % NA][g_], g_), idx_, u_)))
            def pop(m, entry):
                (acc, g), idx, u = entry
                res = pltpu.matmul_pop(acc)
                if nostore: stg[u, g * 16:g * 16 + 8, idx, :] = lax.bitcast_convert_type(res[:8, :128], jnp.uint32)
                else: store(res, g * 16, idx, u)
            def wt(m, s):
                kk, idx, cu, u, last = sch[m][s]
                return wtile_from(dwr.at[slots[u]], dsr.at[slots[u]], kk, idx)
            for m in range(2): pltpu.matmul_push_rhs(wt(m, 0), 0, m)
            for s in range(n):
                for m in range(2):
                    if s + 1 < n: pltpu.matmul_push_rhs(wt(m, s + 1), (s + 1) % 2, m)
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
                if not nocomb:
                    for u in range(U):
                        a0, a1 = wins[u]
                        for a in range(a0, a1 + 1):
                            if a % n != s: continue
                            back = a >= n; t = a - a0
                            vl = U * (j - (1 if back else 0)) + u
                            row = jnp.where(vl >= 0, lax.rem(vl, NIDX), NIDX)
                            if PROD and t == 0: conv(u)
                            rs = list(range(t * CRS[u], min(RC, (t + 1) * CRS[u])))
                            if GROUP:
                                ln_ = tokr.length[row] if (ROWBOUND and isinstance(tokr, cl.FlatRoutes)) else None
                                for q in range(0, len(rs), GRP):
                                    if ln_ is None: route_group(u, rs[q:q + GRP], row)
                                    else: pl.when(rs[q] < ln_)(lambda u=u, g_=rs[q:q + GRP], row=row: route_group(u, g_, row))
                            else:
                                for r in rs: route(u, r, row)
            for m in range(2):
                for _, entry in pending[m]: pop(m, entry)
            return carry
        lax.fori_loop(0, n_it if isinstance(vis, int) else lax.div(vis, U), visit_iter, 0)
        # epilogue: carried pops of the last iteration, then the combine parts that lie past the iteration end
        for (m_, cu_, g_, rel_, idx_, u_) in sorted(carried, key=lambda c: c[3]):
            res = pltpu.matmul_pop(A[m_][cu_ % NA][g_])
            if nostore: stg[u_, g_ * 16:g_ * 16 + 8, idx_, :] = lax.bitcast_convert_type(res[:8, :128], jnp.uint32)
            else: store(res, g_ * 16, idx_, u_)
        if not nocomb:
            for u in range(U):
                a0, a1 = wins[u]
                first_back = max(0, (n - a0)) * CRS[u] if a1 >= n else RC      # routes processed at abs slots < n in the last iteration
                if a0 >= n: first_back = 0
                vl = vis - U + u
                if PROD and a0 >= n: conv(u)
                def late(r, c, u=u, vl=vl): route(u, r, vl % NIDX); return c
                ub_ = jnp.maximum(first_back, jnp.minimum(RC, tokr.length[vl % NIDX])) if (ROWBOUND and isinstance(tokr, cl.FlatRoutes)) else RC
                lax.fori_loop(first_back, ub_, late, 0)

    if parts: return dict(kern=kern, NA=NA, NS=NS, U=U, cols=cols, npb=npb, R=R, RC=RC, nocomb=nocomb)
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
