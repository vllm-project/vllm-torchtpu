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
"""Explicit-MXU expert loops of the v2 prefill MoE (GU pass with row gather). Configured through module globals at trace time (see lib.set_cl)."""
import contextlib
import jax, jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k
BF16, F32, U32 = jnp.bfloat16, jnp.float32, jnp.uint32
MIDPACK = False  # the GU kernel writes each visit's mid at the row offset given by a per-visit SMEM table (packed [rows, KDN] buffer) instead of a slot of a per-class buffer
PARTS = False   # make() returns the kernel body and its settings instead of a jitted pallas_call (lib.gu_fused composes the three classes)
HOOK = [None]   # called once in every visit iteration, after its weight DMAs are issued (lib.gu_fused's prefix page ring poll)
FIRST_ISSUED = False   # the caller starts the first DEPTH visits' weight copies (make()'s ``first``) before the kernel runs; its prologue does not
AFTER_LOOP = [None]   # called once right after the visit loop, when no weight slot is read again (lib.gu_fused starts the next class's first weights there)
ROWS_ISSUED = [None]   # traced bool: when true, the caller has started the first GD visits' row gathers (make()'s ``rows``) and the prologue only awaits them
NEXT_ROWS = [None]   # the next class's row-gather chunks (make()'s ``rows``): the last visit runs outside the loop and issues them over its slots instead of row gathers of its own
def sdt():
    """dtype of the scale buffers: pre-expanded u32 words (``prefill_moe_v2_preexpand_scales``, the default) or the checkpoint's u8 exponents, expanded in the tile code"""
    return U32 if k._config().prefill_moe_v2_preexpand_scales else jnp.uint8
R, T = 128, 256
KGU, NGU, KDN, NDN = 3584, 3072, 1536, 3584
NPAN_GU, NPAN_DN = NGU // T, NDN // T            # 12, 14
KT_GU, KT_DN = KGU // T, KDN // T                # 14, 6
NACC = 3

def sc(name):
    return jax.named_scope(name) if SCOPES else contextlib.nullcontext()

def scale_word(words, j):
    """u32 words holding 4 u8 block exponents -> the scale word of byte j: 2^(e-127) in both bf16 halves"""
    return ((words >> jnp.uint32(8 * j)) & jnp.uint32(255)) * jnp.uint32(0x00800080)

def expand_scales(s_ref, e_ref, col):
    """u8 block exponents of column panel col (s_ref [rows, N], rows >= K/32) -> e_ref[j, i, panel] = the scale word of K block 4i+j ([4, rows/4, N] u32): what wtile_from's u8 branch builds per tile"""
    words = s_ref.bitcast(U32)[:, pl.ds(col * T, T)]                                # [rows/4, 256]: word i = blocks 4i..4i+3 of each column
    for j in range(4):
        e_ref[j, :, pl.ds(col * T, T)] = scale_word(words, j)

def wtile_from(w_ref, s_ref, kk, col):
    """256x256 bf16 weights of K-tile kk, column panel col: FP4 -> bf16, times the block scale (pre-expanded u32 word = exponent * 0x00800080, read with a stride-0 load; with a [4, K/128, N] u32
    scale ref the words of expand_scales, read the same way; or, with u8 scale refs, the raw exponent bytes: one u32 word holds 4 K blocks of a column)."""
    piece = w_ref[kk * 32:(kk + 1) * 32, col * T:(col + 1) * T]                       # [32,256] u32 = 256x256 FP4
    w = pltpu.bitcast(piece, jnp.float4_e2m1fn).astype(BF16)                      # (256, 256)
    blocks = []
    if s_ref.dtype == jnp.uint8:
        words = s_ref.bitcast(U32)                                                  # [K/128, N] u32: word i = blocks 4i..4i+3 of each column
    for b in range(8):
        index = kk * 8 + b
        if len(s_ref.shape) == 3:
            r = pltpu.bitcast(s_ref.at[index % 4, :, pl.ds(col * T, T)][pl.ds(index // 4, 8, 0), :], BF16)     # (16,256): the block's scale in every row
        elif s_ref.dtype == jnp.uint8:
            word = words.at[:, pl.ds(col * T, T)][pl.ds(index // 4, 8, 0), :]        # (8,256): the word replicated over 8 sublanes
            r = pltpu.bitcast(scale_word(word, index % 4), BF16)                     # (16,256): 2^(e-127) in every row
        else:
            r = pltpu.bitcast(s_ref.at[:, pl.ds(col * T, T)][pl.ds(index, 8, 0), :], BF16)    # (16,256): the block's scale in every row
        blocks.append(w[b * 32:(b + 1) * 32, :] * jnp.concatenate((r, r), axis=0))
    return jnp.concatenate(blocks, axis=0)

EXPAND_LAG, EXPAND_SPREAD = 2, 6   # the next visit's scales of a GU panel are expanded EXPAND_LAG slots after the panel's last tile is pushed (odd panels EXPAND_SPREAD slots later)

def expands_gu_scales():
    """the streamed GU loop expands each visit's u8 block scales once, during the previous visit, into a [4, rows/4, NGU] u32 scratch after the DMA semaphores, instead of in every tile
    (needs DEPTH >= 2: visit i+1's scales are awaited at iteration i's head, so they must have been issued before it)"""
    return STREAM and DEPTH >= 2 and sdt() == jnp.uint8

def gu_scale_rows():
    """rows of a GU scale ring slot: K/32, or with expanded scales padded to whole (32, 128) u8 tiles, so expand_scales' dense loads of the u32 view need no relayout
    (the DMA fills the first K/32 rows; the padding expands to words past K/128 that no tile reads)"""
    return -(-KGU // 32 // 32) * 32 if expands_gu_scales() else KGU // 32

def gu_scale_shape():
    """the expanded GU scale scratch: expand_scales' [4, rows/4, N] words"""
    return (4, gu_scale_rows() // 4, NGU)

LATE = 0   # (with DEFER) extra pop lag, in slots, of the last GU chain: its SiTU then runs in the next iteration's first slots, where pushes continue
DEFER = False   # carry the pops (and SiTU pieces) that fall past the last slot into the next iteration's first slots (cyclic schedule)

STRIDE = 1   # slots between the eight pops of a GU chain (2: one SiTU piece every other slot, over 16 slots)

def pop_due(gap, s, ci, kind, g):
    if kind == 'g' and STRIDE > 1: return s + (gap - 2) + STRIDE * g + (LATE if (DEFER and ci == LASTG_CI) else 0)
    return s + chain_gap(gap, ci, kind) + g

def chain_gap(gap, ci, kind):
    return gap + LATE if (DEFER and kind == 'g' and ci == LASTG_CI) else gap

def acc_id(ci):
    """Accumulator of chain ci. With DEFER the 13th chain (the last down chain) gets its own accumulator so the next iteration's first chains cannot collide with its deferred pops."""
    return (3 + ci - (NCH - NSPEC)) if (DEFER and ci >= NCH - NSPEC) else ci % 3

def schedule(m):
    """Per-MXU tile list: 6 GU chains (panels m, m+2, ...; 14 tiles) interleaved with 7 down chains (N panels m, m+2, ...; 6 tiles).
    Default: D G D G ... D. DEFER: G D G D ... G D D (a GU chain first, so the next iteration reads the last SiTU outputs late)."""
    gu = [("g", p, [(kk, p) for kk in range(KT_GU)]) for p in range(m, NPAN_GU, 2)]
    dn = [("d", n, [(kk, n) for kk in range(KT_DN)]) for n in range(m, DNCOLS, 2)]
    chains = []
    if DEFER:
        for i in range(len(gu)):
            chains.append(gu[i])
            if i < len(dn): chains.append(dn[i])
        for j in range(len(gu), len(dn)): chains.append(dn[j])
    else:
        for i in range(len(dn)):
            chains.append(dn[i])
            if i < len(gu): chains.append(gu[i])
    tiles = []
    for ci, (kind, idx, ts) in enumerate(chains):
        for ti, (kk, col) in enumerate(ts):
            tiles.append((kind, kk, col, ci, ti == len(ts) - 1, idx))
    return tiles

def schedule_rs():
    """Row-split schedule: BOTH MXUs run the same 252-tile sequence (12 GU chains of 14 tiles interleaved with 14 down chains of 6; G0 D0 ... G11 D11 D12 D13) on different halves of the rows;
    each tile is dequantized once and pushed to both MXUs."""
    gu = [("g", p, [(kk, p) for kk in range(KT_GU)]) for p in range(NPAN_GU)]
    dn = [("d", n, [(kk, n) for kk in range(KT_DN)]) for n in range(NPAN_DN)]
    chains = []
    for i in range(len(gu)):
        chains.append(gu[i]); chains.append(dn[i])
    for j in range(len(gu), len(dn)): chains.append(dn[j])
    tiles = []
    for ci, (kind, idx, ts) in enumerate(chains):
        for ti, (kk, col) in enumerate(ts):
            tiles.append((kind, kk, col, ci, ti == len(ts) - 1, idx))
    return tiles

STREAM = False   # weights live in HBM ([NE,...] experts, expert i%NE at iteration i) and are DMA'd into 2-slot VMEM rings (GU: expert i+1 during iteration i; down: expert i during iteration i)
DMAONLY = False  # (with STREAM) no compute: only the per-iteration DMAs, to measure the HBM time per expert
NE = 4
DEPTH = 1   # prefetch distance in iterations (ring has DEPTH+1 slots; GU(i) in slot i%NS, down(i) in slot i%NS)
GATHER = False   # x rows come from an HBM token buffer [NTOK,3584] by a 128-entry index table (SMEM, row i%NIDX for visit i): per-row DMAs into a 2-bank VMEM buffer, visit i+1's during iteration i
GCONST = False   # timing only: constant token indices (no SMEM loads)
GCONTIG = False
OUTTRUNC = False; OUTDENSE = False; OUTLATE = False; OUTPATH = False; OUT0 = 24; OUTSTRIDE = 2; NOOUTDMA = False; GSTATIC = False; GZERO = False; GRAND = False; GPERM = 'seq'; GFLAT = False; GOUT = False; SCOPES = False; SEGS = (16, 60); GVMEMSRC = False; GHBMDST = False; GNODMA = False; GLANES = 0; GNOWAIT = False; GROW0 = False; GBANK0 = False   # timing only: constant index-table row / fixed destination bank
GD = 1   # row-gather distance in iterations (GD+1 raw banks); 2: rows of visit i+2 issued in iteration i, awaited/repacked in iteration i+1
GSPLIT = False   # row gather with two DMA semaphores per bank (rows [0,R/2) and [R/2,R)); 256-row gathers on one semaphore return garbage (works up to 224 rows)
DYNV = False   # number of visits read from an SMEM scalar input (after the expert table): one compiled kernel for any visit count <= NMID (GU-only + MIDOUT + GATHER paths)
DYNEXP = False   # expert of visit v is vexp_ref[v] (SMEM table, input after the gather table) instead of v % NE: real routing lists
NOBOUNDS = False   # CompilerParams(disable_bounds_checks=True)
GREGION = 0   # 1: the row-DMA burst in its own pl.when region; 2: in a dynamic pl.loop over chunks
GISS = 0   # >0: chunk c of the row gather is issued at slot c*GISS (spread) instead of in one burst at the iteration start
GCH = 8   # 16-row chunks gathered per visit (timing experiments: fewer than 8 leaves the rest stale)
GFIRST = True   # issue the row gather before the weight DMAs of the iteration
NOREPACK = False  # timing only: skip the per-iteration repack

def raw_row(r):
    """buffer row of gathered row r: each 16-row chunk holds rows 2j and 2j+1 at rows j and 8 + j, so repack pairs them with two whole-tile word loads"""
    return (r // 16) * 16 + (r % 16) // 2 + 8 * (r % 2)

def unpair(v0, v1):
    """u32 words (lo = half 0, hi = half 1 of a K column) of rows 2j (v0) and 2j+1 (v1), (8, 128) each -> the (16, 128) bf16 tiles of half 0 and half 1"""
    lo = (v0 & jnp.uint32(0xFFFF)) | (v1 << jnp.uint32(16))
    hi = (v0 >> jnp.uint32(16)) | (v1 & jnp.uint32(0xFFFF0000))
    return pltpu.bitcast(lo, BF16), pltpu.bitcast(hi, BF16)

RP0 = 30        # slot at which the gathered rows are awaited and the repack (8 pieces of 16 rows, one every GSPREAD slots) starts
GSPREAD = 4      # 0: all 128 row DMAs at the start of the iteration; N>0: one 16-row chunk every N slots (from slot 4)
NTOK, NIDX = 8192, 64
FLAT = False      # the row-gather index table is a FLAT route list [N/128, 128] plus per-visit (start, length) tables instead of a [visits, R] table: entry (v, r) = flat[start[v] + r] while r < length[v], else r (distinct rows)


def resolve_token_rows(ids, start, length, base, rows, junk, table):
    """store rows ``0 .. rows - 1`` of the route run at ``start`` (``length`` real routes) as combine tokens at words ``base ..`` (a multiple of 64) of ``table``, a VMEM
    ``[*, 128]`` int32 word image with a spare row past its last: row r's token is ``ids[start + r]`` (``ids``: the flat list as VMEM ``[N/128, 128]``), or ``junk + r`` past the
    length. Each destination row is the run's span of two ``ids`` rows lane-shifted as in ``FlatRoutes.prob_columns``, stored under a lane mask; rows past the list read a
    clamped row (they are past the length)."""
    lane = lax.broadcasted_iota(jnp.int32, (1, 128), 1); last = ids.shape[0] - 1
    lead = base & 127      # words of the first destination row before the run
    src = start - lead; first, shift = src >> 7, src & 127; turn = (128 - shift) & 127
    count = -(-(rows + 64) // 128)      # destination rows of a run that starts at word 0 or 64 of its first
    shifted = [pltpu.roll(ids[pl.ds(jnp.clip(first + j, 0, last), 1), :], turn, 1) for j in range(count + 1)]
    for d in range(count):
        row = lane + 128 * d - lead
        tok = jnp.where(row < length, jnp.where(lane < 128 - shift, shifted[d], shifted[d + 1]), junk + row)
        pltpu.store(table.at[pl.ds((base >> 7) + d, 1), :], tok, mask=(row >= 0) & (row < rows))


class FlatRoutes:
    """Combine-side view of the flat route lists: ``get(visit, rows)`` -> (tokens, probabilities) of those rows of the visit. The visit's start/length are loaded ONCE per call and the
    index arithmetic is shared by the two arrays. A row past the visit's length gets a junk token ``junk + row`` (a row past the window, never read back), so its probability is left as loaded.
    ``tokens``/``mid``: an SMEM table of resolved tokens in packed-mid order (visit v's row r at ``mid[v + 1] + r``, built by ``resolve_tokens``): the tokens are read from it,
    without the length compare and junk select.
    ``prob_rows``: the probabilities again, as a VMEM ``[N/128, 128]`` f32 copy, for ``prob_columns``; ``get(..., probs=False)`` (reading the tokens table) then skips their scalar loads.
    The down + ring kernel (ring.py) always reads the tokens table with ``probs=False``, so it passes no ``ids``/``probs``; the scalar list path is for a view without a table."""

    def __init__(self, ids, probs, start, length, junk, tokens=None, mid=None, prob_rows=None):
        self.ids, self.probs, self.start, self.length, self.junk = ids, probs, start, length, junk
        self.tokens, self.mid = tokens, mid
        self.prob_rows = prob_rows

    def resolve_tokens(self, ids_rows, visit, rows, table):
        """the visit's first ``rows`` tokens into ``table``, the VMEM ``[*, 128]`` image of ``tokens`` (``resolve_token_rows``)"""
        resolve_token_rows(ids_rows, self.start[visit], self.length[visit], self.mid[visit + 1], rows, self.junk, table)

    def prob_columns(self, visit, rows):
        """the probabilities of the visit's first ``rows`` rows as lane-replicated columns: (128, 128) f32 chunks, row i of chunk k holds row 128 k + i's in every lane.
        Lane-shifts the visit's span of ``prob_rows`` to start at lane 0, then transposes it; rows past the list read a clamped row (padding rows: junk tokens)."""
        st = self.start[visit]; first, shift = st >> 7, st & 127; last = self.prob_rows.shape[0] - 1
        lane = lax.broadcasted_iota(jnp.int32, (1, 128), 1); turn = (128 - shift) & 127      # roll by `turn`: lane j takes lane j + shift
        chunks = []
        for kk in range(-(-rows // 128)):
            lo, hi = (self.prob_rows[pl.ds(jnp.minimum(first + kk + h, last), 1), :] for h in range(2))
            line = jnp.where(lane < 128 - shift, pltpu.roll(lo, turn, 1), pltpu.roll(hi, turn, 1))
            chunks.append(jnp.broadcast_to(line, (128, 128)).T)
        return chunks

    def get(self, visit, rows, probs=True):
        assert probs or self.tokens is not None, "only a tokens-table read skips the probabilities"
        if self.tokens is not None:
            base = self.mid[visit + 1]
            if not probs: return [self.tokens[base + r] for r in rows], [None] * len(rows)
            st = self.start[visit]
            return [self.tokens[base + r] for r in rows], [self.probs[st + r] if len(self.probs.shape) == 1 else self.probs[(st + r) >> 7, (st + r) & 127] for r in rows]
        toks, prs = [], []
        st, ln = self.start[visit], self.length[visit]      # loaded once for all the rows
        for r in rows:
            i = st + r; valid = r < ln
            if len(self.ids.shape) == 1: a_, b_ = self.ids[i], self.probs[i]      # 1-D flat lists: plain scalar-addressed loads
            else: a_, b_ = self.ids[i >> 7, i & 127], self.probs[i >> 7, i & 127]
            toks.append(jnp.where(valid, a_, self.junk + r)); prs.append(b_)
        return toks, prs


class FlatRows:
    """``ref[v, r]`` view of a flat route list in SMEM (production's ``ids`` / ``probs`` layout ``[N / 128, 128]``) through per-visit ``start`` / ``length`` tables (SMEM, 1-D).
    ``pad(r)``: the value of a row past the visit's length (gather: the row's own index; combine tokens: a junk row past the window; probabilities: 0)."""

    def __init__(self, flat, start, length, pad):
        self.flat, self.start, self.length, self.pad = flat, start, length, pad

    def __getitem__(self, key):
        visit, row = key
        index = self.start[visit] + row
        val = self.flat[index] if len(self.flat.shape) == 1 else self.flat[index >> 7, index & 127]
        return jnp.where(row < self.length[visit], val, self.pad(row))
VEXP = None   # (DYNEXP) int array [visits + DEPTH + 2]: expert of each visit
GSUB = 16   # rows per scalar-load group inside a 16-row gather chunk
DNCOLS = 14; MIDOUT = False; NMID = 64; CMBPIN = False; ROWSPLIT = False; LASTG_CI = 10; NCH = 13; NSPEC = 1; ZONE = False; ZPAD = 0; CMB = ''; CMBSTART = 20; CMBGRP = 3; NTC = 1024; GWEND2 = False; GWEND = False; GWHEAD = False; GLIVE = False; GLIVEROWS = 0; GLIVEWAIT = False; GW = -1; DUMMYSLOT = -1; DUMMY = 0; DUMMYMODE = 'alu'   # controlled extra work per slot: 'alu' = DUMMY FMA-style ops on 8 vregs (no ld/st except one load/store of the 8 vregs), 'ldst' = DUMMY vreg copies (vld+vst, no ALU)
CH = 1   # DMA chunks per big weight array
NOACT = False   # timing only: replace SiTU by an add of the gate and up lanes

TIE = False   # (with FINE) the next slot's first matmul LHS depends on the SiTU piece popped in this slot (act * 0 added to its rows): gives every piece a deadline
FINE = False   # eight 16-row accumulators per chain, popped one per slot (SiTU / accumulate per 16 rows right after its pop)
RAWPARK = False   # (with FINE) store each popped GU group in the raw buffer and run its SiTU from there: a hoisted pop then holds no vregs until its SiTU (instead of PIN)
PIN = 0   # (with FINE) >0: a zero-row matmul is accumulated into each 16-row accumulator PIN slots before its pop is due, so the pop cannot be scheduled earlier (otherwise a chain's
          # pops are all hoisted to right after its last tile, which spills the popped results and bunches their SiTU into one slot); adds +0 to the sums: same bits for finite weights
PREPUSH = False   # (with STREAM) push a visit's first tiles in the previous visit's last slot, which pushes nothing, after waiting for its weights there: the visit's matmuls start
                  # without a 64-bundle push of their own (the last visit pushes a stale tile, latched and dropped after the loop)
PINSTEP = 1   # (with PIN) pin only every PINSTEP-th 16-row group of a chain (each pin is a full matmul on the MXU)
REPACK_FROM = 0   # >0 (with GATHER, rows awaited before the iteration): the next visit's LHS repack runs in units of REPACK_BLOCKS 128-word blocks of one 16-row group,
                  # spread evenly over slots REPACK_FROM .. n_slots - 2, instead of whole 16-row groups every GSPREAD slots after RP0 (a whole group's xc stores stall the slot they land in)
REPACK_BLOCKS = 2
REGIONS = 0   # >0: every REGIONS slots form their own control-flow region (pl.when on the dynamic iteration index): the compiler cannot move work across it
SPREAD = 0   # >0: spread the SiTU of each GU panel over this many slots in 8-row pieces (raw result parked in VMEM)

def mid_banks():
    """banks of the mid buffer: with MIDOUT three, so a visit's mid DMA starts in the next iteration's last slot and runs during the iteration after it (a DMA start
    in the middle of the slots makes the scheduler hoist and spill hundreds of later tile loads ahead of it)"""
    return 3 if MIDOUT else 2

def make(visits, gap):
    global LASTG_CI, NCH, NSPEC
    RM = R // 2 if ROWSPLIT else R      # rows held by one MXU
    RB = (lambda m: m * RM) if ROWSPLIT else (lambda m: 0)
    if ROWSPLIT: LASTG_CI, NCH, NSPEC = 22, 26, 2
    else:
        ndn = len(range(0, DNCOLS, 2)); LASTG_CI, NCH, NSPEC = 5 + min(5, ndn), 6 + ndn, 1
    sched = [schedule_rs(), schedule_rs()] if ROWSPLIT else [schedule(0), schedule(1)]
    has_dn = any(t[0] == "d" for m in range(2) for t in sched[m])      # the loop has down chains (streams the down weights)
    o_unread = PARTS and not has_dn      # o_ref is lib.gu_fused's scratch and no chain accumulates into it: its zeroing is skipped
    xslots = {}      # slot -> GU panels whose next-visit scales are expanded there: after the slot that pushes the panel's last tile (slot s pushes tile s + 1), so they overwrite no word still read
    for col in range(NPAN_GU):
        last = max(s_ for m in range(2) for s_, t in enumerate(sched[m]) if t[0] == "g" and t[2] == col) - 1
        xslots.setdefault(min(len(sched[0]) - 1, last + 1 + EXPAND_LAG + (col % 2) * EXPAND_SPREAD), []).append(col)
    NA = NACC + (NSPEC if DEFER else 0)
    repack_units = {}      # REPACK_FROM: slot -> (16-row group, first 128-word block) units of the next visit's repack
    if REPACK_FROM:
        assert GATHER and not GFLAT and (GWHEAD or (GWEND and GD >= 2) or (GWEND2 and GD >= 3)) and (KGU // 256) % REPACK_BLOCKS == 0, "the spread repack needs the next visit's rows awaited before the iteration"
        nb = (KGU // 256) // REPACK_BLOCKS; nu = (R // 16) * nb
        for u in range(nu): repack_units.setdefault(REPACK_FROM + u * (len(sched[0]) - 1 - REPACK_FROM) // nu, []).append((u // nb, (u % nb) * REPACK_BLOCKS))
    n_slots = len(sched[0]); assert n_slots == len(sched[1]) and (n_slots == 252 if ROWSPLIT else True), n_slots
    NMB = mid_banks(); assert not (MIDOUT and DMAONLY), "the mid DMAs run in the last slot, which DMAONLY skips"
    assert not PREPUSH or (STREAM and not DMAONLY and not ROWSPLIT and not has_dn and n_slots % 2 == 0), "a visit's first tiles go to staging register 0 in its previous visit's last slot"

    carried = []     # DEFER: (m, chain, group, kind, idx, relative due slot) of the pops that fall past the last slot: they run at the next iteration's first slots
    if DEFER:
        for m in range(2):
            for s_, (kind_, kk_, col_, ci_, last_, idx_) in enumerate(sched[m]):
                if last_:
                    for g_ in range(RM // 16):
                        if pop_due(gap, s_, ci_, kind_, g_) >= n_slots: carried.append((m, ci_, g_, kind_, idx_, pop_due(gap, s_, ci_, kind_, g_) - n_slots))

    nch_ = CH
    def stream_copies(refs, kind, e, slot, scales=None):
        """DMAs of expert e into ring slot: the big weight arrays in CH row chunks, the scales in one (u8 exponents: their 112 / 48 rows split into no whole (32, 128) tiles)
        (issued first: with expanded GU scales they are awaited a visit earlier than the weights). A loop without down chains streams no down weights.
        ``refs``: (gw, gs, dw, ds) in HBM, their rings (gwr, gsr, dwr, dsr) and the ring's DMA semaphores. ``scales``: only the scale (True) or only the weight (False) copies."""
        gw_ref, gs_ref, dw_ref, ds_ref, gwr, gsr, dwr, dsr, sem = refs
        out = []
        for src, dst, si, nch in ((gs_ref, gsr, 1, 1), (gw_ref, gwr, 0, nch_), (ds_ref, dsr, 3, 1), (dw_ref, dwr, 2, nch_)):
            if (kind == "g") != (si < 2) or (si >= 2 and not has_dn): continue
            if scales is not None and scales != (si % 2 == 1): continue
            n = src.shape[1]; step = n // nch; assert n % nch == 0, (n, nch)
            for c in range(nch):
                out.append(pltpu.make_async_copy(src.at[e, pl.ds(c * step, step)], dst.at[slot, pl.ds(c * step, step)], sem.at[slot, si]))
        return out

    first_depth = DEPTH
    def first(refs, vexp_ref):
        """the first DEPTH visits' weight and scale copies, for a caller that starts them before the kernel runs (FIRST_ISSUED); ``refs`` as stream_copies'.
        It may run while another class is traced: it reads only this class's settings, captured here."""
        assert STREAM and DYNEXP
        for j in range(first_depth):
            for c in stream_copies(refs, "g", vexp_ref[j], j): c.start()
        for j in range(first_depth - 1):
            for c in stream_copies(refs, "d", vexp_ref[j], j): c.start()

    rows_r, rows_gd = R, GD
    def rows(x_ref, ids_ref, vstart_ref, vlen_ref, xr, gsem):
        """the first GD visits' row gathers (visit j's into bank j) as 16-row chunks, visit by visit, and a function awaiting them all, for a caller that issues them
        before the kernel runs (ROWS_ISSUED, NEXT_ROWS). They may run while another class is traced: they read only this class's settings, captured here."""
        assert GATHER and FLAT and not (GSTATIC or GLIVE or GFLAT or GCONTIG or GSPLIT or GBANK0 or GNODMA or GLANES or GOUT or GHBMDST)
        idx = FlatRows(ids_ref, vstart_ref, vlen_ref, lambda r: r); xw = x_ref.bitcast(U32)
        def chunk(j, c):
            for r in range(c * 16, (c + 1) * 16):
                pltpu.make_async_copy(xw.at[pl.ds(idx[j, r], 1), 0], xr.at[j, pl.ds(raw_row(r), 1)], gsem.at[j]).start()
        def wait():
            for j in range(rows_gd):
                v = xr.at[j, pl.ds(0, rows_r)]; pltpu.make_async_copy(v, v, gsem.at[j]).wait()
        return [lambda j=j, c=c: chunk(j, c) for j in range(rows_gd) for c in range(rows_r // 16)], wait

    def kern(x_ref, gw_ref, gs_ref, dw_ref, ds_ref, *rest):
        if GATHER and FLAT:
            ids_ref, vstart_ref, vlen_ref, *rest = rest
            idx_ref = FlatRows(ids_ref, vstart_ref, vlen_ref, lambda r: r)
        elif GATHER: idx_ref, *rest = rest
        if DYNEXP: vexp_ref, *rest = rest
        if MIDPACK: vmid_ref, *rest = rest      # row offset of each visit's mid in the packed [rows, KDN] buffer; entry j is visit j-1's (entry 0: where the not-yet-existing visit -1 parks its junk)
        if DYNV: nvis_ref, *rest = rest
        if GFLAT: xf_ref, *rest = rest
        if OUTPATH: oidx_ref, *rest = rest
        if CMB: ctok, cprob, *rest = rest
        if CMB == 'hbm': sums0, *rest = rest      # zero-initialised accumulator (aliased to the HBM output)
        o_ref, *rest = rest
        if CMB: sums_ref, *rest = rest
        if MIDOUT: mid_hbm, *rest = rest
        if OUTPATH: oh, *rest = rest
        if GHBMDST: o2, *rest = rest
        mid_ref, raw_ref, *ring = rest
        vis = nvis_ref[0] if DYNV else visits
        def MOD(x, m): return x % m if isinstance(x, int) else lax.rem(x, m)
        if STREAM: gwr, gsr, dwr, dsr, sem, *ring = ring
        gse = ring.pop(0) if expands_gu_scales() else None
        if GATHER: xr, gsem, xc, *ring = ring
        xw = x_ref.bitcast(U32) if GATHER else None      # token rows as u32 words [NTOK, 1, KGU/2]: word c = (half 0, half 1) of column c
        if GFLAT: xv, *ring = ring
        if OUTPATH: stg, osem, *ring = ring
        if OUTPATH and OUTDENSE: stgd, *ring = ring
        if CMB: rbuf, stgb, *ring = ring
        if CMB == 'hbm': scache, rsem, wsem, *ring = ring
        if MIDOUT: msem, *ring = ring
        if DUMMY: dum, *ring = ring
        if DUMMY and DUMMYMODE == 'scalar': sdum, *ring = ring
        if DUMMY and DUMMYMODE in ('dwait', 'dstart', 'dnone'): dsem, *ring = ring
        wsel = [None]       # (gu slot, down slot) of the running iteration
        MIDDST = (lambda off: mid_hbm.at[pl.ds(pl.multiple_of(off, 64), R)]) if MIDPACK else (lambda slot: mid_hbm.at[slot])      # HBM destination of a visit's mid rows: R rows at a row offset (packed) or a slot of [NMID, R, KDN]

        def wtile(kind, kk, col):
            if STREAM:
                g, d = wsel[0]
                return wtile_from(gwr.at[g], gsr.at[g] if gse is None else gse, kk, col) if kind == "g" else wtile_from(dwr.at[d], dsr.at[d], kk, col)
            return wtile_from(gw_ref, gs_ref, kk, col) if kind == "g" else wtile_from(dw_ref, ds_ref, kk, col)

        def out_store(res, r0, idx, bank):
            """Down result res [16,256] f32 (rows r0.., panel idx) -> bf16 (RNE) pairs (lo = cols 0..127, hi = cols 128..255 of the panel) as u32 words, one sublane per panel, route as the leading dim of the staging buffer."""
            for h in range(2):
                a = lax.bitcast_convert_type(res[h * 8:(h + 1) * 8, :128], jnp.uint32)
                b = lax.bitcast_convert_type(res[h * 8:(h + 1) * 8, 128:], jnp.uint32)
                if OUTTRUNC: ra, rb = a, b      # timing only: truncate instead of round-to-nearest-even
                else:
                    ra = a + jnp.uint32(0x7FFF) + ((a >> jnp.uint32(16)) & jnp.uint32(1))
                    rb = b + jnp.uint32(0x7FFF) + ((b >> jnp.uint32(16)) & jnp.uint32(1))
                word = (ra >> jnp.uint32(16)) | (rb & jnp.uint32(0xFFFF0000))
                if OUTDENSE: stgd[bank, (r0 // 8 + h) * 14 + idx] = word      # timing only: dense (8,128) tile store instead of the sublane-strided one
                else: stg[bank, r0 + h * 8:r0 + h * 8 + 8, idx, :] = word

        def out_copy(bank, orow, rr):
            return pltpu.make_async_copy(stg.at[bank, pl.ds(rr, 1)], oh.at[pl.ds(oidx_ref[orow, rr], 1)], osem.at[bank])

        def EXV(v):      # expert index of visit v (v may be traced or a Python int)
            if DYNEXP: return vexp_ref[v]
            return v % NE if isinstance(v, int) else lax.rem(v + NE, NE)
        def copies(kind, e, slot, scales=None):
            return stream_copies((gw_ref, gs_ref, dw_ref, ds_ref, gwr, gsr, dwr, dsr, sem), kind, e, slot, scales)

        def gu_wait(v, slot):      # visit v's GU weights (with expanded scales its scales were waited a visit earlier)
            for c in copies("g", EXV(v), slot, scales=False if gse is not None else None): c.wait()

        def push_first(v, slot):      # PREPUSH: visit v's first tile of each MXU (weights in ring slot `slot`) into staging register 0
            for m in range(2):
                kind, kk, col, ci, last, idx = sched[m][0]; assert kind == "g"
                pltpu.matmul_push_rhs(wtile_from(gwr.at[slot], gsr.at[slot] if gse is None else gse, kk, col), 0, m)

        def body(*accs):
            NG = (RM // 16) if FINE else 1
            ZG = max(0, (ZPAD - R) // 16) if (ZPAD and FINE) else 0
            ZACC = accs[-2:] if ZG else None
            A = [[[accs[(m * NA + j) * NG + g] for g in range(NG)] for j in range(NA)] for m in range(2)]
            if STREAM and not FIRST_ISSUED:      # the first visits' weights, first: they land under the zeroing and the row-gather prologue
                for j in range(DEPTH):
                    for c in copies("g", EXV(j), j): c.start()
                for j in range(DEPTH - 1):
                    for c in copies("d", EXV(j), j): c.start()
            if ZG:
                for m in range(2): pltpu.matmul_pop(ZACC[m])
            for m in range(2):
                for j in range(NA):
                    for g in range(NG): pltpu.matmul_pop(A[m][j][g])
            if not o_unread or ZG or DUMMY or OUTPATH: o_ref[...] = jnp.zeros(o_ref.shape, F32)      # the timing-only fillers and out path read it too
            mid_ref[...] = jnp.zeros(mid_ref.shape, BF16)
            if CMB:
                rbuf[...] = jnp.zeros(rbuf.shape, F32); stgb[...] = jnp.zeros(stgb.shape, BF16)
                if CMB == 'hbm': scache[...] = jnp.zeros(scache.shape, F32)
                else: sums_ref[...] = jnp.zeros(sums_ref.shape, F32)
            NS = DEPTH + 1
            def drow_abs(i):      # LHS row i -> buffer row
                if GFLAT == 3: return raw_row(i)
                if GFLAT == 2 and GPERM != 'seq':      # timing only: destination row orders
                    return {'il8': raw_row(i), 'rev': R - 1 - i, 'swap': i ^ 1, 'il2': i // 2 + (R // 2) * (i % 2),
                            'stride32': (i % 4) * 32 + i // 4, 'il16': (i // 32) * 32 + (i % 32) // 2 + 16 * (i % 2), 'pair8': (i // 8) * 8 + (7 - i % 8)}[GPERM]
                return i
            def rc3(tok, bank, r, sem):
                return pltpu.make_async_copy(xf_ref.at[pl.ds(tok, 1)], xv.at[bank, pl.ds(r, 1)], gsem.at[sem])
            def flatchunk(row, bank, c):      # timing only: 16 contiguous rows of 8 KB as full (8,128) u32 tiles
                t0 = pl.multiple_of(idx_ref[row, c * 16] // 16 * 16, 16)
                return pltpu.make_async_copy(xf_ref.at[pl.ds(t0, 16)], xv.at[bank, pl.ds(c * 16, 16)], gsem.at[bank])
            def gather_chunk(i, c):
                if GNODMA or (GSTATIC and not GLIVE): return
                row = 0 if GROW0 else lax.rem(i + GD, NIDX); bank = GD + 1 if GLIVE else (0 if GBANK0 else lax.rem(i + GD, GD + 1))
                if GFLAT == 1:
                    flatchunk(row, bank, c).start()
                    return
                if GFLAT in (2, 3):      # per-row DMAs of (8,256) u32 full-tile rows (3: the real layout, rows placed so the repack pairs rows (2j, 2j+1) as buffer rows (j, 8+j))
                    toks = [idx_ref[row, c * 16 + r] for r in range(16)]
                    for r in range(16): rc3(toks[r], bank, drow_abs(c * 16 + r), bank).start()
                    return
                if GCONTIG:      # timing only: one DMA per 16-row chunk (contiguous source rows, natural row order)
                    t0 = pl.multiple_of(idx_ref[row, c * 16] // 16 * 16, 16)
                    pltpu.make_async_copy(xw.at[pl.ds(t0, 16), 0], xr.at[bank, pl.ds(c * 16, 16)], gsem.at[bank]).start()
                    return
                if GLIVE and GLIVEROWS and c * 16 >= GLIVEROWS: return
                for q in range(0, 16, GSUB):      # sub-groups of GSUB rows: scalar token loads of one sub-group, then its DMA starts
                  toks = {r: ((c * 16 + r) * 7 if GCONST else idx_ref[row, c * 16 + r]) for r in range(q, q + GSUB)}
                  for r in range(q, q + GSUB):
                    if GLIVE and GLIVEROWS and c * 16 + r >= GLIVEROWS: continue
                    if GLANES:      # timing only: copy only the first GLANES lanes of each row (fewer bytes, same descriptors)
                        pltpu.make_async_copy(xw.at[pl.ds(toks[r], 1), 0, pl.ds(0, GLANES)], xr.at[bank, pl.ds(raw_row(c * 16 + r), 1), pl.ds(0, GLANES)], gsem.at[bank]).start()
                    elif GOUT:      # timing only: VMEM -> HBM (outbound) instead of HBM -> VMEM
                        pltpu.make_async_copy(xr.at[bank, pl.ds(c * 16 + r, 1)], dstv(bank, c * 16 + r, 1), gsem.at[bank]).start()
                    else:
                        pltpu.make_async_copy(xw.at[pl.ds(toks[r], 1), 0], dstv(bank, raw_row(c * 16 + r), 1), gsem.at[bank + (GD + 1) * int(GSPLIT and (c * 2 >= GCH))]).start()
            def dstv(bank, r0, n):      # destination rows: the VMEM raw buffer, or (timing only) an HBM output
                return (o2 if GHBMDST else xr).at[bank, pl.ds(r0, n)]
            def rowcopy(tok, bank, r, sem):
                if GNODMA: return type('N', (), {'start': staticmethod(lambda: None)})
                if GLANES: return pltpu.make_async_copy(xw.at[pl.ds(tok, 1), 0, pl.ds(0, GLANES)], dstv(bank, raw_row(r), 1).at[:, pl.ds(0, GLANES)], gsem.at[sem])
                if GOUT: return pltpu.make_async_copy(xr.at[bank, pl.ds(r, 1)], dstv(bank, r, 1), gsem.at[sem])
                return pltpu.make_async_copy(xw.at[pl.ds(tok, 1), 0], dstv(bank, raw_row(r), 1), gsem.at[sem + (GD + 1) * int(GSPLIT and (r * 2 >= GCH * 16))])
            def repack3(bank, rg, cbank=None):      # [16 rows as 2x8 sublane-strided vregs] u32 words (lo = K-tile w, hi = K-tile w+14 of one token) -> compact bf16 LHS rows
                cb = bank if cbank is None else cbank
                for w in range(14):
                    sb, t = w // 2, w % 2
                    v0 = xv[bank, rg * 16:rg * 16 + 8, sb, t * 128:(t + 1) * 128]
                    v1 = xv[bank, rg * 16 + 8:rg * 16 + 16, sb, t * 128:(t + 1) * 128]
                    xc[cb, rg * 16:(rg + 1) * 16, w * 128:(w + 1) * 128], xc[cb, rg * 16:(rg + 1) * 16, (w + 14) * 128:(w + 15) * 128] = unpair(v0, v1)
            def repack(bank, rg, cbank=None, blocks=range(KGU // 256)):  # noqa: B008
                if GFLAT == 3: return repack3(bank, rg, cbank)
                cb = bank if cbank is None else cbank      # gathered word rows (raw_row order) -> compact [16, 3584] bf16 rows of the LHS buffer: whole (8, 128) word tiles, 2 VALU ops per output vreg
                for w in blocks:
                    v0, v1 = (xr[bank, rg * 16 + h * 8:rg * 16 + h * 8 + 8, w * 128:(w + 1) * 128] for h in range(2))
                    xc[cb, rg * 16:(rg + 1) * 16, w * 128:(w + 1) * 128], xc[cb, rg * 16:(rg + 1) * 16, (w + 14) * 128:(w + 15) * 128] = unpair(v0, v1)
            def gather_wait(bank):
                if GNODMA or (GSTATIC and not PRO[0]): return
                if GBANK0: bank = 0
                if GSPLIT:
                    h = GCH * 8
                    for hh in range(2):
                        v = dstv(bank, hh * h, h); pltpu.make_async_copy(v, v, gsem.at[bank + (GD + 1) * hh]).wait()
                    return
                v = xv.at[bank, pl.ds(0, GCH * 16)] if GFLAT else dstv(bank, 0, GCH * 16)
                if GLANES: v = v.at[:, pl.ds(0, GLANES)]
                pltpu.make_async_copy(v, v, gsem.at[bank]).wait()
            PRO = [False]
            if GATHER and GLIVE and GLIVEWAIT:      # one round of spare-bank DMAs before the loop (timing only: rows in natural order, never repacked)
                for r in range(GLIVEROWS or GCH * 16): pltpu.make_async_copy(xw.at[pl.ds(idx_ref[0, r], 1), 0], xr.at[GD + 1, pl.ds(r, 1)], gsem.at[GD + 1]).start()
            if GATHER and GSTATIC:      # timing/analysis only: fill every raw bank once, no row DMAs in the loop (the repack still runs from them)
                PRO[0] = True
                for j in range(GD + 1):
                    for r in range(GCH * 16):
                        rowcopy(idx_ref[j, r], j, r, j).start()
                for j in range(GD + 1): gather_wait(j)
                PRO[0] = False
                for rg in range(R // 16): repack(0, rg)
            elif GATHER:      # visit 0's rows (bank 0)
                # a loop of 0 or 1 trips, not a pl.when: the LLO would predicate the issue code instead of branching around it, and the skipped issue would still take its bundles
                own_rows = (lambda f: f()) if ROWS_ISSUED[0] is None else (lambda f: pl.loop(0, jnp.where(ROWS_ISSUED[0], 0, 1))(lambda _: f()))
                @own_rows
                def _():
                    for r in range(GCH * 16 if not (GCONTIG or GFLAT == 1) else 0):
                        (rc3(idx_ref[0, r], 0, drow_abs(r), 0) if GFLAT in (2, 3) else rowcopy(idx_ref[0, r], 0, r, 0)).start()
                    for c in range(GCH if GFLAT == 1 else 0):
                        flatchunk(0, 0, c).start()
                    for c in range(GCH if GCONTIG else 0):
                        pltpu.make_async_copy(xw.at[pl.ds(pl.multiple_of(idx_ref[0, c * 16] // 16 * 16, 16), 16), 0], xr.at[0, pl.ds(c * 16, 16)], gsem.at[0]).start()
                gather_wait(0)
                for rg in range(R // 16): repack(0, rg)
                @own_rows
                def _():
                    for j in range(1, GD):      # visit 1.. rows (waited and repacked inside iteration j-1)
                        for r in range(GCH * 16 if GFLAT != 1 else 0):
                            (rc3(idx_ref[j, r], 0 if GBANK0 else j, drow_abs(r), 0 if GBANK0 else j) if GFLAT in (2, 3) else rowcopy(idx_ref[j, r], 0 if GBANK0 else j, r, 0 if GBANK0 else j)).start()
                        for c in range(GCH if GFLAT == 1 else 0):
                            flatchunk(j, j, c).start()
            if GATHER and GWEND2 and not GSTATIC: gather_wait(1)      # visit 1's rows (needed by iteration 0's repack); visits 2..GD-1 are waited at the end of iterations 0..GD-3
            if GATHER and GWEND and not GSTATIC:
                for j in range(1, GD): gather_wait(j)      # GWEND: rows of visits 1..GD-1 waited here (the loop only waits for the batch it issues itself)
            if STREAM:      # down slot NS-1 (the 'previous expert' of iteration 0) must be harmless: zero weights and scales
                if has_dn: dwr[NS - 1] = jnp.zeros(dwr.shape[1:], U32); dsr[NS - 1] = jnp.zeros(dsr.shape[1:], dsr.dtype)
                if gse is not None:      # visit 0's scales; every later visit's are expanded during the visit before it
                    for c in copies("g", EXV(0), 0, scales=True): c.wait()
                    for col in range(NPAN_GU): expand_scales(gsr.at[0], gse, col)
                if PREPUSH:
                    gu_wait(0, 0); push_first(0, 0)

            if OUTPATH and not NOOUTDMA and OUTLATE:      # iteration 0 waits for 'the previous iteration's' DMAs of bank 1: issue dummy ones (garbage rows to table row NIDX-1)
                for c_ in range(R // 16):
                    for r_ in range(16): out_copy(1, NIDX - 1, c_ * 16 + r_).start()
            def cmb_conv(bank, c):      # production-style conversion of 16 rows: f32 [16,3584] -> bf16 [16,28,128] route rows
                v = rbuf[bank, c * 16:(c + 1) * 16, :]
                stgb[c * 16:(c + 1) * 16] = v.astype(BF16).reshape(16, NDN // 128, 128)
            def cmb_group(rs, row):      # routes rs: loads of all destination rows first, then the multiply-adds and stores (tokens of a visit are distinct)
                toks = [ctok[row, r] for r in rs]; prs = [cprob[row, r] for r in rs]
                tgs = [sums_ref.at[pl.ds(t, 1)] for t in toks]
                olds = [tg[...] for tg in tgs]
                for tg, old, r, pr in zip(tgs, olds, rs, prs):
                    tg[...] = old + stgb[pl.ds(r, 1)].astype(F32) * pr
            def cmb_group_h(rs, bank, row):      # HBM-accumulator mode: add into the VMEM cache rows (static route index), no dynamic token address
                prs = [cprob[row, r] for r in rs]
                olds = [scache[bank, pl.ds(r, 1)] for r in rs]
                for r, old, pr in zip(rs, olds, prs):
                    scache[bank, pl.ds(r, 1)] = old + stgb[pl.ds(r, 1)].astype(F32) * pr
            def cmb_group_pinned(rs, row, anchor):      # like cmb_group, but the destination loads depend on `anchor` (rows of the previous slot's first matmul) and the result is returned as a zero-valued bf16 tile to be folded into the NEXT matmul's LHS
                toks = [ctok[row, r] for r in rs]; prs = [cprob[row, r] for r in rs]
                tgs = [sums_ref.at[pl.ds(t, 1)] for t in toks]
                a0 = (anchor[0:1, 0:1].astype(F32).reshape(1, 1, 1) * jnp.float32(0.0)) if anchor is not None else jnp.float32(0.0)
                olds = [tg[...] + a0 for tg in tgs]
                zs = []
                for tg, old, r, pr in zip(tgs, olds, rs, prs):
                    new = old + stgb[pl.ds(r, 1)].astype(F32) * pr
                    tg[...] = new
                    zs.append(new[0, 0:16, :])
                z = zs[0]
                for q in zs[1:]: z = z + q
                return (z * jnp.float32(0.0)).astype(BF16)
            peel = NEXT_ROWS[0] is not None
            assert not peel or (GATHER and GISS and GWEND2 and GD >= 3 and REPACK_FROM and DYNV and not DMAONLY)
            next_at = {}      # the last visit's slot -> the next class's row chunks issued there, spread evenly over its slots
            for c_, f_ in enumerate(NEXT_ROWS[0] or ()): next_at.setdefault(c_ * n_slots // len(NEXT_ROWS[0]), []).append(f_)
            def visit(i, carry, final=False):      # final: the last visit, run outside the loop (peel): its row gathers and repack would be of the visits past the end
                cur, prev = lax.rem(i, 2), lax.rem(i + 1, 2)
                mcur, mprev = lax.rem(i, NMB), lax.rem(i + NMB - 1, NMB)      # mid banks of visits i and i-1
                pin = {'a': None, 'z': None}
                crow_rd = jnp.where(i >= 1, lax.rem(i - 1, NIDX), NIDX)      # (hbm mode) table row of the visit whose rows are read now (combined next iteration)
                crow = jnp.where(i >= 2, lax.rem(i - 2, NIDX), NIDX)      # combine of visit i-2 (its down results are complete in rbuf[cur]); row NIDX = zero probabilities
                if GATHER and GFIRST and not (GISS and not DMAONLY):      # visit i+1's rows (bank prev), before the weight DMAs
                    if GREGION == 1:
                        def burst():
                            for c in range(GCH): gather_chunk(i, c)
                        pl.when(i >= 0)(burst)
                    elif GREGION == 2:      # dynamic loop over 16-row chunks, as the real kernel does
                        @pl.loop(0, GCH)
                        def _(c): gather_chunk(i, c)
                    else:
                        for c in range(GCH): gather_chunk(i, c)
                if STREAM:
                    gslot, dslot = lax.rem(i, NS), lax.rem(i + NS - 1, NS)
                    wsel[0] = (gslot, dslot)
                    def land():
                        for c in copies("d", EXV(i - 1), dslot): c.wait()
                    def next_scales():      # visit i+1's scales (issued an iteration ago), expanded in this iteration's slots (the last iteration expands a stale slot, unread)
                        for c in copies("g", EXV(i + 1), lax.rem(i + 1, NS), scales=True): c.wait()
                    with sc("w_wait"):
                        if not PREPUSH: gu_wait(i, gslot)
                        if gse is not None: pl.when(i + 1 < vis)(next_scales)
                        if has_dn: pl.when(i >= 1)(land)
                        if GWHEAD and GATHER and not GNOWAIT and not GLIVE: gather_wait(lax.rem(i + 1, GD + 1) if GD > 1 else prev)      # the row wait next to the weight waits, before the first push
                    def issue():     # GU(i+DEPTH) and down(i+DEPTH-1) (consumed in iteration i+DEPTH)
                        for c in copies("g", EXV(i + DEPTH), lax.rem(i + DEPTH, NS)): c.start()
                        if DEPTH >= 1:
                            for c in copies("d", EXV(i + DEPTH - 1), lax.rem(i + DEPTH - 1, NS)): c.start()
                    with sc("w_issue"):
                        pl.when(i + DEPTH < vis)(issue)
                if HOOK[0] is not None: HOOK[0]()
                if GATHER and not GFIRST and not (GISS and not DMAONLY):
                    for c in range(GCH): gather_chunk(i, c)
                pending = [[], []]
                if DEFER and not DMAONLY:
                    assert not MIDOUT or all(c[5] < n_slots - 1 for c in carried), "the previous visit's mid is DMA'd in the last slot"
                    for (m_, ci_, g_, kind_, idx_, rel_) in carried:
                        pending[m_].append((rel_, ((A[m_][acc_id(ci_)][g_], g_), kind_, idx_, "prev")))

                def lhs(m, s):
                    kind, kk, col, ci, last, idx = sched[m][s]
                    if kind == "g": return xc[cur, :, kk * T:(kk + 1) * T] if GATHER else x_ref[:, kk * T:(kk + 1) * T]
                    return mid_ref[mprev, :, kk * T:(kk + 1) * T]

                pieces = []
                ties = [[], []]

                def piece(buf, r0, idx):
                    act = k.apply_act_fn(raw_ref[buf, r0:r0 + 8, :], "situ:4:25").astype(BF16)
                    mid_ref[mcur, r0:r0 + 8, idx * 128:(idx + 1) * 128] = act

                def pop(m, entry, s=None):
                    acc, kind, idx, *tag = entry
                    if FINE:
                        acc, g = acc
                        res = pltpu.matmul_pop(acc)
                        r0 = RB(m) + g * 16
                        if kind == "g":
                            if RAWPARK and not tag:
                                buf = m * 2 + (idx // 2) % 2
                                raw_ref[buf, r0:r0 + 16, :] = res
                                res = raw_ref[buf, r0:r0 + 16, :]
                            act = (res[:, :128] + res[:, 128:]).astype(BF16) if NOACT else k.apply_act_fn(res, "situ:4:25").astype(BF16)
                            mid_ref[mprev if tag else mcur, r0:r0 + 16, idx * 128:(idx + 1) * 128] = act
                            if TIE: ties[m].append(act * jnp.bfloat16(0))
                        elif OUTPATH:
                            out_store(res, r0, idx, cur if tag else prev)
                        elif CMB:
                            rbuf[cur if tag else prev, r0:r0 + 16, idx * T:(idx + 1) * T] = res
                        else:
                            o_ref[r0:r0 + 16, idx * T:(idx + 1) * T] += res
                        return
                    res = pltpu.matmul_pop(acc)
                    if kind == "g" and SPREAD and s is not None:
                        buf = m * 2 + (idx // 2) % 2
                        raw_ref[buf] = res
                        per = -(-(R // 8) // SPREAD)
                        for g in range(R // 8):
                            pieces.append((s + 1 + g // per, buf, g * 8, idx))
                        return
                    if kind == "g":      # panel idx: gate | up lanes -> SiTU -> mid chunk idx
                        act = (res[:, :128] + res[:, 128:]).astype(BF16) if NOACT else k.apply_act_fn(res, "situ:4:25").astype(BF16)
                        mid_ref[mcur, :, idx * 128:(idx + 1) * 128] = act
                    else:
                        o_ref[:, idx * T:(idx + 1) * T] += res

                if ROWSPLIT:
                    kind, kk, col, ci, last, idx = sched[0][0]; wt0 = wtile(kind, kk, col)
                for m in range(0 if PREPUSH else 2):
                    kind, kk, col, ci, last, idx = sched[m][0]
                    pltpu.matmul_push_rhs(wt0 if ROWSPLIT else wtile(kind, kk, col), 0, m)
                def slot_ops(s):
                    for col in (xslots.get(s, ()) if gse is not None else ()): expand_scales(gsr.at[lax.rem(i + 1, NS)], gse, col)
                    if MIDOUT and s == n_slots - 1:      # wait for visit i-2's mid DMA (started an iteration ago), then DMA the previous visit's finished mid to HBM
                        older = lax.rem(i + NMB - 2, NMB)
                        pltpu.make_async_copy(mid_ref.at[older], MIDDST(0), msem.at[older]).wait()
                        pltpu.make_async_copy(mid_ref.at[mprev], MIDDST(vmid_ref[i] if MIDPACK else lax.rem(i + NMID - 1, NMID)), msem.at[mprev]).start()
                    if CMB in ('full', 'hbm'):
                        nch = R // 16
                        if CMBSTART <= s < CMBSTART + nch: cmb_conv(cur, s - CMBSTART)
                        t_ = s - (CMBSTART + nch + 1)
                        if CMB == 'hbm':
                            if s % 2 == 0 and s // 2 < nch:      # read-in of the next visit's token rows (accumulator rows, HBM -> scache[prev])
                                c_ = s // 2
                                for r_ in range(16):
                                    pltpu.make_async_copy(sums_ref.at[pl.ds(ctok[crow_rd, c_ * 16 + r_], 1)], scache.at[prev, pl.ds(c_ * 16 + r_, 1)], rsem.at[prev]).start()
                            if s == CMBSTART + nch:      # this visit's rows were read in the previous iteration
                                pltpu.make_async_copy(scache.at[cur], scache.at[cur], rsem.at[cur]).wait()
                        if t_ >= 0 and t_ * CMBGRP < R:
                            rs_ = list(range(t_ * CMBGRP, min(R, (t_ + 1) * CMBGRP)))
                            if CMBPIN: pin['z'] = cmb_group_pinned(rs_, crow, pin['a'])
                            elif CMB == 'hbm': cmb_group_h(rs_, cur, crow)
                            else: cmb_group(rs_, crow)
                            if CMB == 'hbm':      # write back every 16-row chunk as soon as all its routes are combined
                                done_, prevd_ = min(R, (t_ + 1) * CMBGRP), min(R, t_ * CMBGRP)
                                for c_ in range(nch):
                                    if prevd_ < (c_ + 1) * 16 <= done_:
                                        for r_ in range(16):
                                            pltpu.make_async_copy(scache.at[cur, pl.ds(c_ * 16 + r_, 1)], sums_ref.at[pl.ds(ctok[crow, c_ * 16 + r_], 1)], wsem.at[cur]).start()
                        if CMB == 'hbm' and s == n_slots - 1:      # the writes of this iteration's visit must be done before the bank is read into again
                            pltpu.make_async_copy(scache.at[cur], scache.at[cur], wsem.at[cur]).wait()
                    if DUMMY and DUMMYMODE == 'dstart' and s == (2 if DUMMYSLOT < 0 else DUMMYSLOT): pltpu.make_async_copy(dum.at[0], dum.at[1], dsem.at[0]).start()      # DMA start every iteration, waited only after the loop
                    if DUMMY and DUMMYMODE == 'dwait':      # a bare DMA wait mid-loop: tiny VMEM->VMEM copy started at slot 2, waited at slot DUMMYSLOT
                        cp = pltpu.make_async_copy(dum.at[0], dum.at[1], dsem.at[0])
                        if s == 2: cp.start()
                        if s == DUMMYSLOT: cp.wait()
                    if DUMMY and DUMMYMODE not in ('dwait', 'dstart', 'dnone') and not DMAONLY and (DUMMYSLOT < 0 or s == DUMMYSLOT):
                        if DUMMYMODE == 'scalar':      # DUMMY scalar ALU ops on SMEM words (independent chains of 4), results kept alive in SMEM
                            vals = [sdum[j] for j in range(4)]
                            for q in range(max(1, DUMMY // 8)):
                                vals = [v * 3 + (q + 1) for v in vals]
                            for j in range(4): sdum[4 + j] = vals[j]
                        elif DUMMYMODE == 'alu':
                            vs = [dum[s, j] for j in range(8)]
                            for _ in range(max(1, DUMMY // 16)):
                                vs = [v * jnp.float32(1.0001) + jnp.float32(0.5) for v in vs]
                            for j in range(8): dum[s, 8 + j] = vs[j]
                        else:
                            for j in range(DUMMY): dum[s, 8 + (j % 8)] = dum[s, j % 8]
                    if OUTPATH and not DMAONLY and not NOOUTDMA:      # rows of down(i-2) (bank cur, complete since slot ~16) -> their HBM slots
                        c_, rem_ = divmod(s - OUT0, OUTSTRIDE)
                        if s >= OUT0 and rem_ == 0 and c_ < R // 16:
                            orow = lax.rem(i + NIDX - 2, NIDX)
                            for r_ in range(16): out_copy(cur, orow, c_ * 16 + r_).start()
                        if OUTLATE:
                            if s == OUT0 - 4: pltpu.make_async_copy(stg.at[prev], stg.at[prev], osem.at[prev]).wait()      # the previous iteration's row DMAs (issued a full iteration ago)
                        elif s == OUT0 + OUTSTRIDE * (R // 16) + 6:
                            pltpu.make_async_copy(stg.at[cur], stg.at[cur], osem.at[cur]).wait()
                    if GATHER and GISS and not DMAONLY and s % GISS == 0 and s // GISS < GCH and not final: gather_chunk(i, s // GISS)
                    for f_ in (next_at.get(s, ()) if final else ()): f_()
                    if GATHER and GWEND2 and not DMAONLY and s == n_slots - 1 and not GLIVE:      # end wait for the batch issued in the PREVIOUS iteration (rows of visit i+GD-1; first used by iteration i+GD-2's repack, so GD>=3)
                        gather_wait(lax.rem(i + GD - 1, GD + 1))
                    if GATHER and GWEND and not DMAONLY and s == n_slots - 1 and not GLIVE:      # proper end-of-iteration wait: the batch issued in THIS iteration (rows of visit i+GD), consumed by iteration i+GD-1's repack
                        gather_wait(lax.rem(i + GD, GD + 1))
                    if GATHER and not DMAONLY:
                        if s == (RP0 if GW < 0 else GW) and not GNOWAIT and not GLIVE and not GWHEAD and not GWEND and not GWEND2: gather_wait(lax.rem(i + 1, GD + 1) if GD > 1 else prev)
                        if GLIVE and GLIVEWAIT and s == (RP0 if GW < 0 else GW):      # decoupled data, but the same in-loop semaphore wait (previous iteration's DMAs into the spare bank)
                            vv = xr.at[GD + 1, pl.ds(0, (GLIVEROWS or GCH * 16))]
                            pltpu.make_async_copy(vv, vv, gsem.at[GD + 1]).wait()
                        k_ = (s - RP0 - 1) // GSPREAD
                        if REPACK_FROM and not NOREPACK:
                            for rg_, w_ in (() if final else repack_units.get(s, ())): repack(lax.rem(i + 1, GD + 1) if GD > 1 else prev, rg_, prev, range(w_, w_ + REPACK_BLOCKS))
                        elif not REPACK_FROM and s > RP0 and (s - RP0 - 1) % GSPREAD == 0 and k_ < R // 16 and not NOREPACK: repack(lax.rem(i + 1, GD + 1) if GD > 1 else prev, k_, prev)
                    if ROWSPLIT and s + 1 < n_slots:
                        kind, kk, col, ci, last, idx = sched[0][s + 1]; wtn = wtile(kind, kk, col)
                    if PREPUSH and s + 1 == n_slots:
                        nslot = lax.rem(i + 1, NS)
                        pl.when(i + 1 < vis)(lambda: gu_wait(i + 1, nslot))
                        push_first(i + 1, nslot)
                    for m in range(2):
                        if s + 1 < n_slots:
                            kind, kk, col, ci, last, idx = sched[m][s + 1]
                            pltpu.matmul_push_rhs(wtn if ROWSPLIT else wtile(kind, kk, col), (s + 1) % 2, m)
                        kind, kk, col, ci, last, idx = sched[m][s]
                        if FINE:
                            src = x_ref if kind == "g" else None
                            for g in range(RM // 16):
                                rb = RB(m)
                                rows = (xc[cur, rb + g * 16:rb + (g + 1) * 16, kk * T:(kk + 1) * T] if GATHER else x_ref[rb + g * 16:rb + (g + 1) * 16, kk * T:(kk + 1) * T]) if kind == "g" else mid_ref[mprev, rb + g * 16:rb + (g + 1) * 16, kk * T:(kk + 1) * T]
                                if TIE and g == 0 and ties[m]:
                                    z = ties[m].pop(0)
                                    rows = rows + jnp.concatenate((z, z), axis=1)
                                if CMBPIN and g == 0 and m == 0:
                                    if pin['z'] is not None:
                                        rows = rows + jnp.concatenate((pin['z'], pin['z']), axis=1); pin['z'] = None
                                    pin['a'] = rows[0:16, 0:128]
                                pltpu.matmul_acc_lhs(A[m][acc_id(ci)][g], rows, (s % 2) if g == 0 else None)
                            if ZONE:
                                if ZG: pltpu.matmul_acc_lhs(ZACC[m], jnp.zeros((ZPAD - R, T), BF16), None)      # ONE zero-LHS matmul of (ZPAD-R) rows per tile
                            else:
                                for _ in range(ZG): pltpu.matmul_acc_lhs(ZACC[m], jnp.zeros((16, T), BF16), None)      # zero-LHS rows up to ZPAD total rows, into a dead accumulator (removes the di/dt throttle of short matmul bursts)
                            if last:
                                for g in range(RM // 16):
                                    if DEFER and pop_due(gap, s, ci, kind, g) >= n_slots: continue      # carried into the next iteration
                                    pending[m].append((pop_due(gap, s, ci, kind, g), ((A[m][acc_id(ci)][g], g), kind, idx)))
                        else:
                            pltpu.matmul_acc_lhs(A[m][acc_id(ci)][0], lhs(m, s), s % 2)
                            if last: pending[m].append((s + gap, (A[m][acc_id(ci)][0], kind, idx)))
                    for m in range(2):
                        for due, entry in pending[m]:
                            if PIN and FINE and not entry[3:] and due - PIN == s and entry[0][1] % PINSTEP == 0: pltpu.matmul_acc_lhs(entry[0][0], jnp.zeros((16, T), BF16))
                    for m in range(2):
                        for due, entry in [p for p in pending[m] if p[0] <= s]:
                            pending[m].remove((due, entry)); pop(m, entry, s)
                    for p in [p for p in pieces if p[0] <= s]:
                        pieces.remove(p); piece(*p[1:])

                if SCOPES and not REGIONS and not DMAONLY:
                    bounds_ = [0] + list(SEGS) + [n_slots]
                    for lo_, hi_ in zip(bounds_, bounds_[1:]):
                        nm_ = f"slots_{lo_:03d}"

                        with sc(nm_):
                            for s in range(lo_, hi_): slot_ops(s)
                else:
                  for s0 in range(0, 0 if DMAONLY else n_slots, max(REGIONS, 1)):
                    def group(s0=s0):
                        for s in range(s0, min(s0 + max(REGIONS, 1), n_slots)): slot_ops(s)
                    if REGIONS: pl.when(i >= 0)(group)
                    else: group()
                if GATHER and DMAONLY: gather_wait(lax.rem(i + GD, GD + 1))
                with sc("tail"):
                    for m in range(2):
                        for _, entry in pending[m]: pop(m, entry)
                    for p in pieces: piece(*p[1:])
                return carry
            if CMB == 'hbm':      # iteration 0 waits for a batch issued 'in iteration -1': the zero-weight row (all token 0) into bank 0
                for r_ in range(R): pltpu.make_async_copy(sums_ref.at[pl.ds(ctok[NIDX, r_], 1)], scache.at[0, pl.ds(r_, 1)], rsem.at[0]).start()
            if MIDOUT:      # iteration 0 waits for 'visit -2's' mid DMA: bank NMB-2 (zeros) to visit -1's junk rows, which iteration 0 then writes again
                pltpu.make_async_copy(mid_ref.at[NMB - 2], MIDDST(vmid_ref[0] if MIDPACK else NMID - 1), msem.at[NMB - 2]).start()
            if peel:
                lax.fori_loop(0, vis - 1, visit, 0)
                visit(vis - 1, 0, final=True)
            else: lax.fori_loop(0, vis, visit, 0)
            if PREPUSH:      # the last visit pushed a stale first tile: latch it into a free accumulator (no carried pop uses group 0 of accumulator 0) and drop it
                assert not any(acc_id(c[1]) == 0 and c[2] == 0 for c in carried)
                for m in range(2):
                    pltpu.matmul_acc_lhs(A[m][0][0], jnp.zeros((16, T), BF16), 0)
                    pltpu.matmul_pop(A[m][0][0])
            if DUMMY and DUMMYMODE == 'dstart': lax.fori_loop(0, visits, lambda _, c: (pltpu.make_async_copy(dum.at[0], dum.at[1], dsem.at[0]).wait(), c)[1], 0)
            if ZG: o_ref[0:8, 0:128] += (pltpu.matmul_pop(ZACC[0])[0:8, 0:128] + pltpu.matmul_pop(ZACC[1])[0:8, 0:128]) * jnp.float32(1e-30)
            if DUMMY: o_ref[0:8, 0:128] += jnp.sum(jnp.sum(dum[:, 8:16], axis=0), axis=0) * jnp.float32(1e-30)      # keeps the dummy stores alive
            if DUMMY and DUMMYMODE == 'scalar': o_ref[0:8, 0:128] += (sdum[4] + sdum[5] + sdum[6] + sdum[7]).astype(F32) * jnp.float32(1e-30)
            if GATHER and GLIVE and GLIVEWAIT:      # in-loop waits consumed `visits` completions; prologue issued 1 extra round -> `visits` issued in loop + 1 prologue: one left
                vv = xr.at[GD + 1, pl.ds(0, (GLIVEROWS or GCH * 16))]; pltpu.make_async_copy(vv, vv, gsem.at[GD + 1]).wait()
            elif GATHER and GLIVE:      # decoupled live DMAs (spare bank GD+1): one wait per visit after the loop
                def live_wait(_, c):
                    v = xr.at[GD + 1, pl.ds(0, (GLIVEROWS or GCH * 16))]
                    pltpu.make_async_copy(v, v, gsem.at[GD + 1]).wait(); return c
                lax.fori_loop(0, visits, live_wait, 0)
            if GATHER and GNOWAIT: lax.fori_loop(0, visits + GD - 1, lambda _, c: (gather_wait(0), c)[1], 0)      # timing only (with GBANK0): every wait after the loop
            elif GATHER and GWEND2:      # the only unwaited batch: visit V+GD-1 (issued in the last iteration, unless it was peeled)
                if not peel: gather_wait(MOD(vis + GD - 1, GD + 1))
            elif GATHER and GD > 1 and not GWEND:      # the last iterations' unused prefetches (visits V+1 .. V+GD-1)
                for j_ in range(visits + 1, visits + GD): gather_wait(j_ % (GD + 1))
            if AFTER_LOOP[0] is not None: AFTER_LOOP[0]()
            if DEFER and not DMAONLY:        # the last iteration's deferred pops (its SiTU pieces are not read again; its down results accumulate)
                last_buf = MOD(vis + NMB - 1, NMB)
                for (m_, ci_, g_, kind_, idx_, rel_) in sorted(carried, key=lambda c: c[5]):
                    res = pltpu.matmul_pop(A[m_][acc_id(ci_)][g_])
                    r0 = RB(m_) + g_ * 16
                    if kind_ == "g":
                        mid_ref[last_buf, r0:r0 + 16, idx_ * 128:(idx_ + 1) * 128] = k.apply_act_fn(res, "situ:4:25").astype(BF16)
                    elif OUTPATH:
                        out_store(res, r0, idx_, visits % 2)
                    elif CMB:
                        rbuf[visits % 2, r0:r0 + 16, idx_ * T:(idx_ + 1) * T] = res
                    else:
                        o_ref[r0:r0 + 16, idx_ * T:(idx_ + 1) * T] += res
            if MIDOUT:      # visit V-2's mid DMA (started in the last iteration), then the last visit's mid (bank (V-1)%NMB) after the flush pops
                _ob = MOD(vis + NMB - 2, NMB)
                pltpu.make_async_copy(mid_ref.at[_ob], MIDDST(0), msem.at[_ob]).wait()
                _lb = MOD(vis + NMB - 1, NMB)
                pltpu.make_async_copy(mid_ref.at[_lb], MIDDST(vmid_ref[vis] if MIDPACK else MOD(vis + NMID - 1, NMID)), msem.at[_lb]).start()
                pltpu.make_async_copy(mid_ref.at[_lb], MIDDST(0), msem.at[_lb]).wait()
            if CMB == 'hbm':      # the last combine: visit V-2 (bank visits%2): wait its rows (read in the last iteration), combine, write back
                eb = visits % 2
                pltpu.make_async_copy(scache.at[eb], scache.at[eb], rsem.at[eb]).wait()
                for c_ in range(R // 16): cmb_conv(eb, c_)
                for q_ in range(0, R, CMBGRP): cmb_group_h(list(range(q_, min(R, q_ + CMBGRP))), eb, (visits - 2) % NIDX)
                for r_ in range(R): pltpu.make_async_copy(scache.at[eb, pl.ds(r_, 1)], sums_ref.at[pl.ds(ctok[(visits - 2) % NIDX, r_], 1)], wsem.at[eb]).start()
                pltpu.make_async_copy(scache.at[eb], scache.at[eb], wsem.at[eb]).wait()
            if CMB == 'full':      # the last combine: visit V-2 (bank visits%2, table row (V-2)%NIDX), after the flush pops
                for c_ in range(R // 16): cmb_conv(visits % 2, c_)
                for q_ in range(0, R, CMBGRP): cmb_group(list(range(q_, min(R, q_ + CMBGRP))), (visits - 2) % NIDX)
            elif CMB == 'store':      # keep the stores alive (store-only control): a tiny read-back of rbuf into sums_ref
                sums_ref[0:1, 0:1, :] = jnp.sum(rbuf[0, 0:8, 0:128], axis=0, keepdims=True).reshape(1, 1, 128) + jnp.sum(rbuf[1, 0:8, 0:128], axis=0, keepdims=True).reshape(1, 1, 128)
            if OUTPATH and not NOOUTDMA and OUTLATE:      # the last iteration's in-loop row DMAs
                pltpu.make_async_copy(stg.at[(visits - 1) % 2], stg.at[(visits - 1) % 2], osem.at[(visits - 1) % 2]).wait()
            if OUTPATH and not NOOUTDMA:      # the last visit's down rows (bank visits%2, table row visits-2): after the flush pops
                _sink = stg[visits % 2, 0:8, 0, :]      # read-back + a scalar delay that the DMA slot index depends on: let the flush pops' vector stores commit before the DMAs read them
                dly = lax.fori_loop(0, 64, lambda _, c: c + 1, jnp.int32(0))
                o_ref[0:8, 0:128] += lax.bitcast_convert_type(_sink, jnp.float32) * 0.0
                for c_ in range(R // 16):
                    for r_ in range(16): out_copy(visits % 2, (visits - 2) % NIDX + jnp.minimum(dly, 0), c_ * 16 + r_).start()
                pltpu.make_async_copy(stg.at[visits % 2], stg.at[visits % 2], osem.at[visits % 2]).wait()

        (pl.when(vis > 0) if DYNV else (lambda f: f()))(lambda: pl.run_scoped(body, *([pltpu.ACC(m)((16 if FINE else R, T), F32) for m in range(2) for _ in range(NA * ((RM // 16) if FINE else 1))] + ([pltpu.ACC(m)(((ZPAD - R) if ZONE else 16, T), F32) for m in range(2)] if (ZPAD and FINE and ZPAD > R) else []))))

    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    gring = [pltpu.VMEM((GD + 1 + (1 if GLIVE else 0), R, KGU // 2), U32), pltpu.SemaphoreType.DMA(((GD + 1 + (1 if GLIVE else 0)) * (2 if GSPLIT else 1),)), pltpu.VMEM((2, R, KGU), BF16)] if GATHER else []
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    ring = [pltpu.VMEM((DEPTH + 1, KGU // 8, NGU), U32), pltpu.VMEM((DEPTH + 1, gu_scale_rows(), NGU), sdt()), pltpu.VMEM((DEPTH + 1, KDN // 8, NDN), U32), pltpu.VMEM((DEPTH + 1, KDN // 32, NDN), sdt()), pltpu.SemaphoreType.DMA((DEPTH + 1, 4))] if STREAM else []
    ring = ring + ([pltpu.VMEM(gu_scale_shape(), U32)] if expands_gu_scales() else [])
    gring = gring + ([pltpu.VMEM((GD + 1, R, 8, 256) if GFLAT in (2, 3) else (GD + 1, R, 2048), U32)] if GFLAT else [])
    gring = gring + ([pltpu.VMEM((2, R, 16, 128), U32), pltpu.SemaphoreType.DMA((2,))] if OUTPATH else []) + ([pltpu.VMEM((2, (R // 8) * 14, 8, 128), U32)] if (OUTPATH and OUTDENSE) else [])
    ring = ring + gring + ([pltpu.VMEM((2, R, NDN), F32), pltpu.VMEM((R, NDN // 128, 128), BF16)] if CMB else []) + ([pltpu.VMEM((2, R, NDN // 128, 128), F32), pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,))] if CMB == 'hbm' else []) + ([pltpu.SemaphoreType.DMA((NMB,))] if MIDOUT else []) + ([pltpu.VMEM((n_slots, 16, 8, 128), F32)] if DUMMY else []) + ([pltpu.SMEM((8,), jnp.int32)] if (DUMMY and DUMMYMODE == 'scalar') else []) + ([pltpu.SemaphoreType.DMA((1,))] if (DUMMY and DUMMYMODE in ('dwait', 'dstart', 'dnone')) else [])
    if PARTS: return dict(kern=kern, first=first, rows=rows, R=R, GD=GD, NIDX=NIDX, NMID=NMID)      # the kernel body for a fused call (lib.gu_fused); the caller builds the scratch and specs
    call = pl.pallas_call(kern, out_shape=(jax.ShapeDtypeStruct((R, NDN), F32), jax.ShapeDtypeStruct((GD + 1, R, KGU // 2), U32)) if GHBMDST else ((jax.ShapeDtypeStruct((R, NDN), F32), jax.ShapeDtypeStruct((NIDX * R, 16, 128), U32)) if OUTPATH else (jax.ShapeDtypeStruct((R, NDN), F32) if not MIDOUT else (jax.ShapeDtypeStruct((R, NDN), F32), jax.ShapeDtypeStruct((NMID, R, KDN), BF16)))) if not CMB else (jax.ShapeDtypeStruct((8, 128), F32), jax.ShapeDtypeStruct(((NIDX * R) if CMB == 'hbm' else NTC, NDN // 128, 128), F32)), in_specs=[hbm if (GATHER and not GVMEMSRC) else vm] + [hbm if STREAM else vm] * 4 + ([smem, smem, smem] if (GATHER and FLAT) else ([smem] if GATHER else [])) + ([smem] if DYNEXP else []) + ([smem] if DYNV else []) + ([hbm] if GFLAT else []) + ([smem] if OUTPATH else []) + ([smem, smem] if CMB else []) + ([hbm] if CMB == 'hbm' else []), out_specs=((vm, hbm) if CMB == 'hbm' else (vm, vm)) if CMB else ((vm, hbm) if (GHBMDST or OUTPATH or MIDOUT) else vm),
                          input_output_aliases=({5 + int(GATHER) + int(bool(GFLAT)) + int(OUTPATH) + 2: 1} if CMB == 'hbm' else {}),
                          scratch_shapes=[pltpu.VMEM((NMB, R, KDN), BF16), pltpu.VMEM((4, R, T), F32)] + ring,
                          compiler_params=pltpu.CompilerParams(vmem_limit_bytes=int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.98), **({'disable_bounds_checks': True} if NOBOUNDS else {})))
    return jax.jit((lambda *a: call(*a)[1]) if (OUTPATH or CMB or MIDOUT) else ((lambda *a: call(*a)[0]) if GHBMDST else call))
