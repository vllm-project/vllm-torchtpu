# SPDX-License-Identifier: Apache-2.0
"""MKB WS5: the routed experts of one EP layer (layers 31-59) at decode, in-kernel, bitwise to the served path.

Served (TPU_MOE_ROUTE_PREP + TPU_GMM_V2_DECODE_STREAM + TPU_MOE_DECODE_STREAM_ROW_MASK, rx2 + MOVES; code map
levers/megakernel/ws5/served_ep_moe_map.md), from the routed ids / weights [T, K]:

  moe_replica_moves (logical -> physical copy; XLA hit / load counts)  ->  moe_route_prep (perm / comb one-hots,
  local group sizes)  ->  x = perm^T @ h (exact one-hot gather)  ->  gmm_decode_stream (+ row mask)
  ->  where(mask, out, 0)  ->  routed = bf16(comb @ out)

Here every Pallas step runs its served body (stage-style, scratch under pl.run_scoped) and the XLA steps are the
same integer / exact one-hot math; the vector -> scalar hand-offs (hit / load counts, group sizes) go VMEM -> SMEM
by DMA. The only op whose bits are not by construction is the combine contraction (one MXU pass over K = T * K
rows, bf16 products of a one-hot weight; checked on TPU).

routed(...) is called inside a parent kernel; routed_call(...) wraps it in its own pallas_call (tests, microbench).
"""

import contextlib
import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import moe_replica_assign as rxa
from vllm_torchtpu.kernels.megablox import gmm_decode_stream as gds
from vllm_torchtpu.kernels.megablox import moe_route_prep as mrp

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
# gmm_decode_stream's row DMAs (lhs reads, out slabs) can reach up to a bucket past the [M, ...] array (in HBM, the
# served call reads / writes past its buffer); in VMEM that would touch the neighbouring scratch, so the lhs / out
# buffers carry this many extra rows (lhs zeroed).
# MKB_EP_COMBINE=seq: the combine as a fixed-order f32 sum (localization of the T16 context diff).
COMBINE = os.environ.get("MKB_EP_COMBINE", "dot")
# MKB_KA_SCOPES=1 (profiling only): the routed region's steps in nested named scopes mk_s26{a..e}_* inside Kernel A's
# mk_s26_routed (Mosaic trace regions with libtpu --xla_enable_custom_call_region_trace=true); a no-op otherwise.
_SCOPES = os.environ.get("MKB_KA_SCOPES", "") == "1"


def _scope(name):
    return jax.named_scope(name) if _SCOPES else contextlib.nullcontext()
PAD_ROWS = 0  # 128 did not change the T16 seed-0 one-token diff (WS5 ledger); kept as a knob
_LANE = 128
# knob c: output-column passes of the stream's down projections (each pass's all-reduce hides under the next)
COL_PASSES = 2


@dataclasses.dataclass(frozen=True)
class EpGeom:
    t: int            # tokens (rows of h)
    topk: int
    h: int            # hidden
    f: int            # expert intermediate
    num_experts: int  # logical experts (router width)
    ep: int           # EP ranks
    local: int        # native experts per rank
    groups: int       # physical slots per rank (local + redundant)
    num_moves: int    # (logical, physical) pairs in the moves table (0: no redundant experts, groups == local)
    chunk: int = 1536
    slots: int = 3
    # c32 served deltas (served_ep_moe_map_c32.md): expert scales as bf16 pairs (MOE_REQUANTIZE_SCALE_DTYPE=bfloat16,
    # [G, K/128, 1, N/2] i32 words), TPU_MOE_REPLICA_MOVES_REFINE rounds, TPU_MOE_SKIP_PADDED_TOKENS (weight-0
    # routes -> id -1 before the replica moves: no load, no slot).
    scale_pairs: bool = False
    refine: int = 0
    skip_padded: bool = False
    # MKB_EP_SCOPE knobs (scope_knobs): VMEM layout of the routed region, same bits for every set
    scope: frozenset = frozenset()
    max_bucket: int | None = None  # the stream's largest entry bucket (gmm_decode_stream.plan); None: from T
    col_passes: int = 1  # knob c: the stream's down projections in this many output-column passes (COL_PASSES)
    in_place: bool = False  # knob r: the stream's gate_up reads the gathered rows in place (spare rows, no row DMAs)

    @property
    def rows(self):
        return self.t * self.topk


def stream_parts(g: EpGeom, interpret=False):
    """gmm_decode_stream's body + scratch at the served call geometry (gmm_v2_mlp: lhs [rows, H] bf16, padded to
    16 rows; max_group_size = T; out bf16; row mask)."""
    m = pl.cdiv(g.rows, 16) * 16
    sd = jax.ShapeDtypeStruct
    fp4 = jnp.float4_e2m1fn
    return gds.gmm_decode_stream_mlp(
        sd((m, g.h), BF16), sd((g.groups, g.h, 2 * g.f), fp4), sd((g.groups, g.f, g.h), fp4),
        sd((g.groups,), I32), scale_shape(g, g.h, 2 * g.f), scale_shape(g, g.f, g.h),
        sd((1,), I32), fuse_act="swigluoai", out_dtype=BF16, chunk_rows=g.chunk, slots=g.slots,
        max_group_size=g.t, max_bucket=g.max_bucket, row_mask=True, parts=True, interpret=interpret,
        acc_share="a" in g.scope, col_passes=g.col_passes, x_in_place=g.in_place and g.col_passes == 1)


def scale_shape(g: EpGeom, k, n):
    """An expert scale operand [G, K/128, 1, N]: f32, or bf16 pairs packed in i32 words (scale_pairs.pack)."""
    if g.scale_pairs:
        return jax.ShapeDtypeStruct((g.groups, k // 128, 1, n // 2), I32)
    return jax.ShapeDtypeStruct((g.groups, k // 128, 1, n), F32)


def x_rows(g: EpGeom):
    """Rows of the gathered-rows buffer (the stream's lhs): with col passes the stream reads a bucket of rows from
    each entry's slab start in place, so a bucket more."""
    m = pl.cdiv(g.rows, 16) * 16
    extra = gds.plan(m, g.t, g.max_bucket)[0][-1] if g.col_passes > 1 or g.in_place else 0
    return m + PAD_ROWS + extra


def scratch_shapes(g: EpGeom, sparts):
    """Parent scratch routed() takes (in order), besides the stream body's own (sparts['scratch'])."""
    m = pl.cdiv(g.rows, 16) * 16
    mp = pl.cdiv(g.rows, _LANE) * _LANE
    return [
        pltpu.VMEM((1, g.num_experts), I32),   # hit (vector)
        pltpu.SMEM((1, g.num_experts), I32),   # hit (scalar)
        pltpu.VMEM((1, _LANE), I32),           # load (vector, lanes < ep)
        pltpu.SMEM((1, _LANE), I32),           # load (scalar)
        pltpu.SMEM((g.ep,), I32),              # moves body's load scratch
        pltpu.VMEM((g.rows, 1), I32),          # physical ids
        pltpu.VMEM((g.t, g.rows), BF16),       # perm
        pltpu.VMEM((g.t, g.rows), BF16),       # comb
        pltpu.VMEM((1, g.groups), I32),        # group sizes (vector)
        pltpu.SMEM((1, g.groups), I32),        # group sizes (scalar)
        pltpu.SMEM((1,), I32),                 # group offset (0)
        pltpu.VMEM((mp, 1), I32),              # route prep key scratch
        pltpu.VMEM((mp, 1), F32),              # route prep weight scratch
        pltpu.VMEM((x_rows(g), g.h), BF16),  # gathered rows (stream lhs) + zero rows its row DMAs may read past m
        # stream out (+ rows its slab DMAs may write past m); scope x: the gathered rows' buffer (a stand-in here)
        pltpu.VMEM((16, 128) if "x" in g.scope else (m + PAD_ROWS, g.h), BF16),
        pltpu.VMEM((m, 1), I32),               # row mask
        pltpu.SemaphoreType.DMA((3,)),
    ] + ([pltpu.SMEM((g.num_moves,), I32), pltpu.SMEM((g.ep,), I32), pltpu.SMEM((g.ep,), I32)]  # moves refine
         if g.refine and g.num_moves else [])


SCOPE_KNOBS = frozenset({"x", "a", "g", "r", "k", "p"})
SCOPE_ALL = "x+a+g+r+k+p"
# scope g: gather / combine column block (lanes); every block is the full contraction, so the same bits as one dot
GC_COLS = int(os.environ.get("MKB_EP_GC_COLS", "512"))


def scope_knobs(spec=None, t=None):
    """MKB_EP_SCOPE: the routed region's (and Kernel A's, k) VMEM layout per bucket, same bits for every set (default
    none = the original layout). "<T>=<knobs>;*=<knobs>" or one knob set for all T; knobs "+"-joined:
      x   the stream's out rows land in the gathered-rows buffer (no second [rows, H] bf16 buffer): entry j's out
          rows [a_j, a_j+1) are written after entry j's lhs rows were read and before any later entry reads past
          a_j+1; the combine masks rows past the prefix (stream row mask) as the served where(row_mask) does
          (knob d's zero_out / unmasked combine are not used: they would clear / read the gathered rows).
      a   one f32 accumulator in the stream for gate_up and down (gmm_decode_stream acc_share).
      g   the one-hot gather and the combine in MKB_EP_GC_COLS column blocks (Mosaic holds one block's f32
          product, not [rows, H] f32 / [T, H] f32 values).
      r   no [T, H] routed-out buffer under knob d (the combine adds into the shared part directly).
      p   the stream's buffers (weight ring, lhs / out slots, accumulators) in a scope of the stream step only (W0
          recipe 1: peak = max(phase), not route prep / replica moves temporaries + the whole stream scratch).
      k   Kernel A: the router weight's VMEM in a scope of the AR1 + norm + router phase (freed before the routed
          experts), not the call-lifetime scratch.
      c<N> the stream's weight chunk rows (a DMA granule: same bits; N % 128, divides H and F).
          exos mb j-b0dccc0b (12-18): c768 costs ~+20 us/layer at T64/96/128 vs the default chunk; use it only
          where VMEM forces it (x+a+g+r+p+k with the default chunk and 3 slots fits T128 on TPU).
    "1" / "all" = x+a+g+r+k+p."""
    raw = os.environ.get("MKB_EP_SCOPE", "") if spec is None else spec
    if not isinstance(raw, str):
        raw = "+".join(sorted(raw))
    if "=" in raw:
        table = dict(e.split("=", 1) for e in raw.replace(" ", "").split(";") if e)
        bad_t = [k for k in table if k != "*" and not k.isdigit()]
        assert not bad_t, f"MKB_EP_SCOPE={raw!r}"
        raw = table.get(str(t), table.get("*", "")) if t is not None else table.get("*", "")
    raw = raw.strip()
    if raw in ("1", "all"):
        raw = SCOPE_ALL
    knobs = frozenset(k.strip() for k in raw.replace("+", ",").split(",") if k.strip())
    bad = {k for k in knobs if k not in SCOPE_KNOBS and not (k[0] == "c" and k[1:].isdigit() and int(k[1:]) % 128 == 0)}
    assert not bad, f"MKB_EP_SCOPE={raw!r}: unknown {sorted(bad)}"
    return knobs


def scope_chunk(knobs, chunk):
    """The stream chunk rows under scope knobs (c<N>), else chunk."""
    cs = [int(k[1:]) for k in knobs if k[0] == "c"]
    assert len(cs) <= 1, knobs
    return cs[0] if cs else chunk


def overlap_knobs(spec=None, t=None):
    """MKB_EP_OVERLAP: comma / "+"-joined knobs of the routed region's schedule (same bits for every set; default
    none = the original order). Knobs:
      a   the stream's first slots - 1 weight-chunk DMAs start right after route prep (group sizes), before the
          one-hot gather (and before the shared expert unless b / b2 moves it): the gather (+ shared) run under
          them.
      b   the shared expert runs inside the stream, in step 0 after its DMA issue (all slots chunks in flight).
      b2  as b, split: gate_up + act in step 0, down in step 1.
      d   no row-mask pass before the combine: the stream out buffer is zeroed in the stream prologue (under the
          weight DMAs, needs a; else ahead of the stream) so rows past the prefix are 0 as the mask would make them;
          the combine adds into the shared part directly (bf16(shared + bf16(comb @ out)), no routed buffer pass).
      e   the stream's first `slots` weight-chunk DMAs (one per ring slot) start right after the hit counts, ahead
          of the replica moves / route prep / entry scan, when the routes alone fix the stream's first entry
          (first_native); with h the shared expert runs under them too.
      h   the shared expert (the parent's pre) and d's zeroing run right after the hit counts, ahead of the replica
          moves and the route prep, which use neither: their vector / MXU work and the moves' scalar chain share one
          basic block, so the scheduler can put them in the same bundles instead of one after the other.
      c   (needs d) the stream's down projections in COL_PASSES passes over column blocks of the output, after every
          entry's gate_up (gmm_decode_stream col_passes; routed(first_block=) is the first pass's block): each
          pass's columns are combined into add_to as soon as they are final, and the parent's per-pass hook
          (routed(on_pass=)) sends them on under the passes that follow (Kernel A: the part of the second
          all-reduce's first stage that needs only them).
      r   the stream's gate_up reads the gathered rows in place (gmm_decode_stream x_in_place: no per-entry row
          DMAs; the buffer has a bucket of spare rows).
      s   speculative copies of local slot 0's first chunks at Kernel A's entry (under its barrier / AR1 / norm /
          router), into a weight ring the parent opens around Kernel A (ep_layer._parent, ws_period).
    Per bucket: "<T>=<knobs>;<T>=<knobs>;*=<knobs>" (knobs "+"-joined; "*" = the other buckets; t = this call's T),
    e.g. "8=a+d;*=a+b2+d".
    """
    raw = os.environ.get("MKB_EP_OVERLAP", "") if spec is None else spec
    if not isinstance(raw, str):  # already a knob set
        raw = ",".join(sorted(raw))
    if "=" in raw:
        table = dict(e.split("=", 1) for e in raw.replace(" ", "").split(";") if e)
        bad_t = [k for k in table if k != "*" and not k.isdigit()]
        assert not bad_t, f"MKB_EP_OVERLAP={raw!r}"
        raw = table.get(str(t), table.get("*", "")) if t is not None else table.get("*", "")
    knobs = frozenset(k.strip() for k in raw.replace("+", ",").split(",") if k.strip())
    bad = knobs - {"a", "b", "b2", "c", "d", "e", "h", "r", "s"}
    shared_at = knobs & {"b", "b2", "h"}  # where the shared expert runs (else a's prologue / Kernel A)
    assert not bad and len(shared_at) <= 1 and ("c" not in knobs or "d" in knobs), f"MKB_EP_OVERLAP={raw!r}"
    return knobs


def spec_chunks(g: EpGeom):
    """How many first-entry chunks the speculative prefetch (knob s) issues: 2, within the ring's slots - 1."""
    return max(0, min(2, g.slots - 1, g.h // g.chunk))


def spec_start(g: EpGeom, w1, s1, w_ref, s_ref, wsem):
    """Start the speculative copies of the first spec_chunks(g) gate_up chunks of local slot 0 (entry 0 of the stream
    whenever slot 0 has a route: P = 1 - exp(-4T/E) per native slot, 0.86 at T64, 0.98 at T128) into ring slots
    0.. (gmm_decode_stream.first_chunk_copies). Returns the count (the stream's spec=)."""
    k = spec_chunks(g)
    for i in range(k):
        for cp in gds.first_chunk_copies(w1, s1, w_ref, s_ref, wsem, i, g.chunk, 0):
            cp.start()
    return k


# ring entries of the stream's scratch (gmm_decode_stream_mlp parts: x, acc, out, cs, w, s, ent, cnt, wsem, xsem, osem)
RING_AT = (4, 5, 8)


def first_native(hit_s, mv_s, start_s, g: EpGeom):
    """(known, group): known when this rank's stream's first entry is fixed before the replica moves run: the lowest
    native group whose logical expert is hit has no copy in the moves table (only copied experts move, and then
    whole: moe_replica_assign._moves_kernel), so it keeps its routes, every lower native group has none, and the
    redundant groups come after the natives. hit_s SMEM [1, E] (hit counts), mv_s SMEM [2 * num_moves], start_s
    SMEM [1] (rank * groups)."""
    e0 = start_s[0] // g.groups * g.local
    grp = jnp.int32(g.local)
    for j in reversed(range(g.local)):
        grp = jnp.where(hit_s[0, e0 + j] > 0, j, grp)
    copied = jnp.bool_(False)
    for i in range(g.num_moves):
        copied = jnp.logical_or(copied, mv_s[2 * i] == e0 + grp)
    return jnp.logical_and(grp < g.local, jnp.logical_not(copied)), grp


def first_copies(g: EpGeom, w1, s1, ring, grp):
    """The stream's DMAs of group grp's first `slots` gate_up chunks, one per ring slot (its prologue and step 0
    start them; gmm_decode_stream issued=); ring = gmm_decode_stream.ring_refs of the stream's scratch."""
    if g.slots * g.chunk > g.h:
        raise ValueError(f"MKB_EP_OVERLAP knob e starts one gate_up chunk per ring slot: {g.slots} slots of "
                         f"{g.chunk} rows exceed the {g.h} gate_up rows")
    w_ref, s_ref, wsem = ring
    kbc = g.chunk // (w1.shape[1] // s1.shape[1])
    return [cp for i in range(g.slots)
            for cp in gds.weight_chunk_copies(w1, s1, w_ref, s_ref, wsem, grp, i, i, g.chunk, kbc)]


def routed(ids_v, w_v, h_v, mv_s, start_s, w1, s1, w2, s2, out_v, scr, sscr, *, g: EpGeom, skern,
           ovl=frozenset(), pre=None, under=(), add_to=None, sshapes=None, spec=0,
           on_pass=None, first_block=None):
    """ids_v VMEM [rows, 1] i32 logical ids (token-major, -1 = none); w_v VMEM [rows, 1] f32 (bf16 values);
    h_v VMEM [T, H] bf16; mv_s SMEM [2 * num_moves] i32; start_s SMEM [1] i32 (rank * groups); w1 / s1 / w2 / s2
    this layer's expert weights (HBM refs, e.g. stack.at[l]); out_v VMEM [T, H] bf16 <- routed rows.
    scr = scratch_shapes(...) refs, sscr = the stream body's scratch refs (None: allocated in a scope of the stream
    step from sshapes = sparts["scratch"], scope p).
    ovl: overlap_knobs(); pre: a parent callable run under the stream's first weight DMAs (knob a; with h right after
    the hit counts; else ahead of the stream); under: parent callables for the stream's steps (gmm_decode_stream._stream); add_to (knob d): a
    VMEM [T, H] bf16 ref that gets bf16(add_to + routed) instead of out_v <- routed. Knob c: on_pass(p) is a parent
    callable run once add_to's column pass p (of COL_PASSES) holds its final sum, for p < COL_PASSES - 1;
    first_block (a traced int, default 0) the column block the first pass covers."""
    (hit_v, hit_s, load_v, load_s, ld_s, phys_v, perm_v, comb_v, sz_v, sz_s, go_s, key_sc, wsc, x_v, o_v, mask_v,
     sem), refine_scr = scr[:17], tuple(scr[17:])
    if "s" in ovl and not spec and sscr is not None:
        # knob s: slot 0's first chunks go out now, so moves / route prep / the entry scan run under them
        spec = spec_start(g, w1, s1, *(sscr[i] for i in RING_AT))
    if g.skip_padded:  # served moe_redundant: torch.where(topk_weights != 0, topk_ids, -1)
        ids_v[...] = jnp.where(w_v[...] != 0, ids_v[...], -1)
    alias = "x" in g.scope
    zero_d = "d" in ovl
    issued = None
    if g.num_moves == 0:  # no redundant experts (RE=0): the logical ids are the physical slots (served: no moves)
        phys_v[...] = ids_v[...]
        if "h" in ovl:
            if pre is not None:
                pre()
                pre = None
            if zero_d:
                if not alias:
                    o_v[...] = jnp.zeros(o_v.shape, o_v.dtype)
                zero_d = False
    else:
        with _scope("mk_s26a_moves"):
            issued, pre, zero_d = _moves(
                ids_v, phys_v, hit_v, hit_s, load_v, load_s, ld_s, mv_s, sem, refine_scr, g,
                ovl=ovl, start_s=start_s, w1=w1, s1=s1, sscr=sscr, o_v=o_v, pre=pre, zero_d=zero_d, alias=alias,
            )
    _after_moves(start_s, phys_v, w_v, h_v, w1, s1, w2, s2, out_v, perm_v, comb_v, sz_v, sz_s, go_s, key_sc, wsc,
                 x_v, o_v, mask_v, sem, sscr, g=g, skern=skern, ovl=ovl, pre=pre, under=under, add_to=add_to,
                 sshapes=sshapes, spec=spec, issued=issued, zero_d=zero_d, on_pass=on_pass, first_block=first_block)


def _moves(ids_v, phys_v, hit_v, hit_s, load_v, load_s, ld_s, mv_s, sem, refine_scr, g, *,
           ovl, start_s, w1, s1, sscr, o_v, pre, zero_d, alias):
    e, rows = g.num_experts, g.rows
    # 1. hit / load counts (served: one XLA fusion), to SMEM.
    ids = ids_v[...]
    lane_e = lax.broadcasted_iota(I32, (rows, e), 1)
    hit = jnp.max(jnp.where(ids == lane_e, 1, 0), axis=0, keepdims=True)  # [1, e]
    hit_v[...] = hit
    lane_l = lax.broadcasted_iota(I32, (1, _LANE), 1)
    load = jnp.zeros((1, _LANE), I32)
    for r in range(g.ep):
        load = jnp.where(lane_l == r, jnp.sum(hit[:, r * g.local:(r + 1) * g.local]), load)
    load_v[...] = load
    c0 = pltpu.make_async_copy(hit_v, hit_s, sem.at[0])
    c1 = pltpu.make_async_copy(load_v, load_s, sem.at[1])
    c0.start(); c1.start(); c0.wait(); c1.wait()
    issued = None
    if "e" in ovl and sscr is not None:  # the first entry's first chunks, as the stream's prologue and step 0 would start them
        issued, grp = first_native(hit_s, mv_s, start_s, g)

        @pl.when(issued)
        def _():
            for cp in first_copies(g, w1, s1, gds.ring_refs(sscr), grp):
                cp.start()
    if "h" in ovl:  # the shared expert and d's zeroing ahead of the moves / route prep (no dependence on them)
        if pre is not None:
            pre()
            pre = None
        if zero_d:
            if not alias:
                o_v[...] = jnp.zeros(o_v.shape, o_v.dtype)
            zero_d = False
    # 2. replica moves (served body).
    rxa._moves_kernel(hit_s.at[0], load_s.at[0], mv_s, ids_v, phys_v, ld_s, *refine_scr, num_experts=e, ep=g.ep,
                      local=g.local, slots=g.groups, k=g.num_moves, refine=g.refine)
    return issued, pre, zero_d


def _after_moves(start_s, phys_v, w_v, h_v, w1, s1, w2, s2, out_v, perm_v, comb_v, sz_v, sz_s, go_s, key_sc, wsc,
                 x_v, o_v, mask_v, sem, sscr, *, g, skern, ovl, pre, under, add_to, sshapes, spec=0,
                 issued=None, zero_d=False, on_pass=None, first_block=None):
    rows = g.rows
    # 3. route prep (served body).
    with _scope("mk_s26b_prep"):
        mrp._kernel(start_s, phys_v, w_v, perm_v, comb_v, sz_v, key_sc, wsc, topk=g.topk, groups=g.groups)
    c2 = pltpu.make_async_copy(sz_v, sz_s, sem.at[2])
    c2.start()
    go_s[0] = 0
    m = x_v.shape[0]
    if m > rows:
        x_v[pl.ds(rows, m - rows), :] = jnp.zeros((m - rows, g.h), BF16)

    alias = "x" in g.scope  # scope x: the stream's out rows land in the gathered-rows buffer
    cn = GC_COLS if "g" in g.scope else g.h  # scope g: gather / combine column blocks
    assert g.h % cn == 0 and cn % _LANE == 0, (g.h, cn)
    if alias:
        o_v = x_v

    def gather():
        # 4. one-hot gather (served: einsum("tm,th->mh", perm, zero_non_finite(h)); one nonzero product per row).
        with _scope("mk_s26c_gather"):
            for c0 in range(0, g.h, cn):
                hv = h_v[:, c0:c0 + cn]
                hv = jnp.where(jnp.isfinite(hv.astype(F32)), hv, jnp.zeros_like(hv))  # Mosaic: isfinite on f32
                x = lax.dot_general(perm_v[...], hv, (((0,), (0,)), ((), ())), preferred_element_type=F32).astype(BF16)
                x_v[pl.ds(0, rows), c0:c0 + cn] = x

    def zero_out():  # knob d: rows past the stream's prefix read as 0 (what the row mask gives)
        if not alias:  # scope x: o_v holds the gathered rows; the combine masks instead
            o_v[...] = jnp.zeros(o_v.shape, o_v.dtype)
    def prologue():  # knob a: under the stream's first weight DMAs
        if pre is not None:
            pre()
        gather()
        if zero_d:
            zero_out()

    probe_ns = os.environ.get("MKB_EP_PROBE") == "no_stream"
    assert not (probe_ns and issued is not None), "MKB_EP_PROBE=no_stream: no knob e"
    cols = "c" in ovl and not probe_ns
    assert not cols or COMBINE != "seq", "knob c: dot combine only"
    assert ("c" in ovl) == (g.col_passes > 1), ("knob c needs a stream built for it (EpGeom.col_passes)", ovl, g)
    assert ("r" in ovl) == g.in_place, ("knob r needs spare gathered rows (EpGeom.in_place)", ovl, g)
    npc = g.h // COL_PASSES

    assert not cols or COL_PASSES == 2, COL_PASSES
    first = jnp.int32(0) if first_block is None else first_block

    def block_of(p):  # the column block pass p covers
        return first if p == 0 else 1 - first

    def combine_pass(p):  # the combine (+ add_to) on pass p's columns: each column is its own contraction
        c_ = pl.ds(pl.multiple_of(block_of(p) * npc, npc), npc)
        r = jnp.dot(comb_v[...], o_v[pl.ds(0, rows), c_], preferred_element_type=F32).astype(BF16)
        if add_to is None:
            out_v[:, c_] = r
        else:
            add_to[:, c_] = (add_to[:, c_].astype(F32) + r.astype(F32)).astype(BF16)

    def pass_hook(p):
        combine_pass(p)
        if on_pass is not None:
            on_pass(p)
    if "a" in ovl and not probe_ns:
        c2.wait()
        # With no local route the stream skips its prologue: o_v stays unwritten (masked / zeroed below).
        if zero_d:
            ns = jnp.sum(sz_v[...])
            pl.when(ns == 0)(zero_out)
        if pre is not None:
            pl.when(jnp.sum(sz_v[...]) == 0)(pre)
        stream_pre = prologue
    else:
        if pre is not None:
            pre()
        gather()
        if zero_d:
            zero_out()
        c2.wait()
        stream_pre = None
    # 5. expert MLP (served body): gs, go, lhs, w1, s1, w2, s2, out, mask, *scratch.
    if probe_ns:  # localization only: out = the gathered rows
        assert not spec, "MKB_EP_PROBE=no_stream: no speculative prefetch (knobs e / s)"
        o_v[...] = x_v[...]
        mask_v[...] = jnp.ones(mask_v.shape, I32)
        for fn in under:
            fn()
    else:
        hooks = {}
        if stream_pre is not None:
            hooks["pre"] = stream_pre
        if under:
            hooks["under"] = tuple(under)
        if spec:
            hooks["spec"] = spec
        if issued is not None:
            hooks["issued"] = issued
        if cols:
            hooks.update(col_passes=COL_PASSES, on_pass=pass_hook, pass_block=block_of)
        elif "r" in ovl:
            hooks["x_in_place"] = True
        def stream(*ss):
            skern(sz_s.at[0], go_s, x_v, w1, s1, w2, s2, o_v, mask_v, *ss, **hooks)
        with _scope("mk_s26d_stream"):
            if sscr is None:  # scope p: the stream's buffers in their own scope (not next to route prep's temporaries)
                pl.run_scoped(stream, *sshapes)
            else:
                stream(*sscr)
    if cols:
        with _scope("mk_s26e_combine"):
            combine_pass(COL_PASSES - 1)
        return
    with _scope("mk_s26e_combine"):
        # 6. row mask + combine (served: where(row_mask != 0, out, 0); bf16(comb @ out)).
        masked = "d" not in ovl or probe_ns or alias
        if add_to is not None or cn < g.h:
            assert COMBINE != "seq", "add_to / scope g: dot combine only"
            for c0 in range(0, g.h, cn):
                o = o_v[pl.ds(0, rows), c0:c0 + cn]
                if masked:
                    o = jnp.where(mask_v[pl.ds(0, rows), :] != 0, o, jnp.zeros_like(o))
                r = jnp.dot(comb_v[...], o, preferred_element_type=F32).astype(BF16)
                if add_to is not None:
                    add_to[:, c0:c0 + cn] = (add_to[:, c0:c0 + cn].astype(F32) + r.astype(F32)).astype(BF16)
                else:
                    out_v[:, c0:c0 + cn] = r
            return
        o = o_v[pl.ds(0, rows), :]
        if masked:
            o = jnp.where(mask_v[pl.ds(0, rows), :] != 0, o, jnp.zeros_like(o))
        if COMBINE == "seq":
            # Fixed-order combine: acc += comb[:, m] * out[m] for m ascending, f32 (bf16 x bf16 products are exact),
            # so the sum order does not depend on how the MXU dot is lowered in a given parent kernel.
            comb = comb_v[...].astype(F32)
            lane_m = lax.broadcasted_iota(I32, comb.shape, 1)

            def body(b, acc):  # 16-row aligned slabs, rows in ascending order inside each slab
                r0 = pl.multiple_of(b * 16, 16)
                blk = o_v[pl.ds(r0, 16), :].astype(F32)
                blk = jnp.where(mask_v[pl.ds(r0, 16), :] != 0, blk, 0.0)  # rows past the prefix may hold NaN
                for r in range(16):
                    cm = jnp.sum(jnp.where(lane_m == r0 + r, comb, 0.0), axis=1, keepdims=True)  # [T, 1], exact
                    acc = acc + cm * blk[r:r + 1, :]
                return acc
            acc = lax.fori_loop(0, rows // 16, body, jnp.zeros((g.t, g.h), F32))
            out_v[...] = acc.astype(BF16)
        else:
            out_v[...] = jnp.dot(comb_v[...], o, preferred_element_type=F32).astype(BF16)


def routed_call(ids, weights, h, moves, experts_start, w1, s1, w2, s2, *, g: EpGeom, interpret=False,
                debug=False, ovl=frozenset()):
    """routed() as its own pallas_call: ids [T, K] i32 logical, weights [T, K] bf16, h [T, H] bf16, moves
    [2 * num_moves] i32, experts_start i32 scalar, per-layer expert weights. Returns routed [T, H] bf16."""
    if "c" in overlap_knobs(ovl):
        g = dataclasses.replace(g, col_passes=COL_PASSES)
    if "r" in overlap_knobs(ovl):
        g = dataclasses.replace(g, in_place=True)
    sp = stream_parts(g, interpret)
    own = scratch_shapes(g, sp)
    n_own = len(own)

    def parent(mv_s, start_s, ids_v, w_v, h_v, w1r, s1r, w2r, s2r, out_v, *scr):
        if debug:  # localization: also the gathered rows, the stream out, its row mask, perm / comb
            dx, do, dm, dp, dc, *scr = scr
        routed(ids_v, w_v, h_v, mv_s, start_s, w1r, s1r, w2r, s2r, out_v, scr[:n_own], scr[n_own:], g=g,
               skern=sp["kern"], ovl=overlap_knobs(ovl))
        if debug:
            own_refs = scr[:n_own]
            dx[...] = own_refs[13][...]
            do[...] = own_refs[14][...]
            dm[...] = own_refs[15][...]
            dp[...] = own_refs[6][...]
            dc[...] = own_refs[7][...]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    anys = pl.BlockSpec(memory_space=pl.ANY)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        parent, **extra,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2, grid=(1,), in_specs=[vmem, vmem, vmem, anys, anys, anys, anys],
            out_specs=(vmem,) * (6 if debug else 1) if debug else vmem, scratch_shapes=own + list(sp["scratch"])),
        out_shape=(jax.ShapeDtypeStruct((g.t, g.h), BF16),
                   *([jax.ShapeDtypeStruct((pl.cdiv(g.rows, 16) * 16, g.h), BF16)] * 2
                     + [jax.ShapeDtypeStruct((pl.cdiv(g.rows, 16) * 16, 1), I32),
                        jax.ShapeDtypeStruct((g.t, g.rows), BF16), jax.ShapeDtypeStruct((g.t, g.rows), BF16)])
                   ) if debug else jax.ShapeDtypeStruct((g.t, g.h), BF16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=min(sp["vmem_bytes"] + (24 << 20), 60 << 20),
                                             disable_bounds_checks=True),
        name=f"mkb_ep_routed-t{g.t}",
    )(moves.astype(I32), jnp.reshape(experts_start, (1,)).astype(I32),
      ids.reshape(-1, 1).astype(I32), weights.reshape(-1, 1).astype(F32), h, w1, s1, w2, s2)


def served_reference(ids, weights, h, moves, experts_start, w1, s1, w2, s2, *, g: EpGeom, interpret=False,
                     debug=False):
    """The served composition (the Pallas calls + XLA glue as fused_moe_gmm runs them at decode)."""
    if g.skip_padded:
        ids = jnp.where(weights != 0, ids, -1)
    phys = rxa.replica_moves(ids, moves, num_experts=g.num_experts, ep=g.ep, local=g.local, slots=g.groups,
                             interpret=interpret, refine=g.refine)
    perm, comb, sizes = mrp.route_prep(phys, weights, experts_start, num_groups=g.groups, interpret=interpret)
    hz = jnp.where(jnp.isfinite(h), h, jnp.zeros_like(h))
    x = jnp.einsum("tm,th->mh", perm, hz)
    m = pl.cdiv(g.rows, 16) * 16
    xp = jnp.pad(x, ((0, m - g.rows), (0, 0)))
    out, mask = gds.gmm_decode_stream_mlp(
        xp, w1, w2, sizes, s1, s2, jnp.zeros((1,), I32), fuse_act="swigluoai", out_dtype=BF16,
        chunk_rows=g.chunk, slots=g.slots, max_group_size=g.t, max_bucket=g.max_bucket, row_mask=True,
        interpret=interpret)
    out, mask = out[:g.rows], mask[:g.rows]
    outm = jnp.where(mask != 0, out, 0)
    r = (comb @ outm).astype(BF16)
    return (r, xp, out, mask, perm, comb) if debug else r
