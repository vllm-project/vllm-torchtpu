# SPDX-License-Identifier: Apache-2.0
"""MKB c32 whole-step program, period form (M1): n_periods x nl c32 decode layers in ONE parent pallas_call per rank.

Per layer (lay = base + p * nl + j; j static, so the layer's scale row rows0[j] is static):
  c32 split attention stages 1-12 (c32_layer.c32_split_layer's bodies, caches read at row lay of the layer-major
  stacks) -> in-kernel o_proj (o_w / o_s rows lay, DMA'd one layer ahead) -> Kernel A + EP routed experts
  (ep_layer: AR1 -> add + norm -> router -> shared -> routed -> AR2) with qkvn (the next layer's add + norm + qkv
  inside AR2) -> carry (qkv [T, Nq] and residual [T, H] stay in VMEM across layers).
attn="c4" (the hybrid): the attention stages are layer.layers_call's c4 decode form instead (rope -> fp4 write -> indexer
over the T rows -> fused stage from the block scores -> o_proj; C4Plan tables), the rest as above.
The step tables (prologue plan, rope matrices, fold / candidate tables, hadamard) are copied once per call.
Loop: lax.fori_loop over periods, nl static layer bodies per period (one copy of the code per j).

Operands are layer-major stacks ([L, ...] per kind, row = lay): attention qk_tab / o_w / o_s, the KV / index /
scale caches (scale stack one row per sc_share layers), the MoE block's small operands / router / shared expert /
EP expert stacks / replica moves, and per layer the NEXT layer's qkvn weights (nxt rows: caller-arranged).

Numerics: per layer the same stage bodies as c32_split_layer (attention, bitwise to served) and ep_layer.ep_moe
with qkv_next (Kernel A's forms): the reference is the chain of those per-layer calls (ws_mb.ws_seq).
"""

import dataclasses
import functools
import os
from math import prod

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, c32_layer, ep_layer, indexer_loop, oproj_stage
from vllm_torchtpu.kernels.experimental.mkb import rotate_stage, stage
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr
from vllm_torchtpu.kernels.experimental.mkb.layer import barrier
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
from vllm_torchtpu.models.minimax_m3.kernels.msa_write import _hadamard

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
_bytes = c32_layer._bytes
# MKB_WS_KA_BARRIER_SKIP=1: Kernel A's entry barrier round only in the program's first layer. Its remote-written scratch
# (AR landing buffers, RH / hier blocks, AR DMA sems) is persistent, so the only hazard is a peer still in its previous
# use (AR2 of layer l-1), and layer l's attention rounds cover every rank first: the gather round the 4-rank lane group,
# the fused round the DCP partner (who passed its own group's gather round). The first layer keeps the round (a peer may
# still be in the previous call).
KA_BARRIER_SKIP = os.environ.get("MKB_WS_KA_BARRIER_SKIP", "0") == "1"
# MKB_WS_KA_SPLITBAR ("1" / "+" list of T, default off; attn="c4" only): Kernel A's per-layer barrier round split in
# two. Every rank signals the round at its layer entry (right after its Kernel A of layer l-1 returned: its last read
# of Kernel A's remote-written scratch and its last send into a peer's are behind it) and waits the round at Kernel A
# entry; Kernel A runs with BARRIER_SKIP and its remote-written scratch is call-lifetime (as KA_BARRIER_SKIP). A peer
# writes into this rank's AR scratch only in its Kernel A(l), after its wait, i.e. after this rank's signal(l): this
# rank has left Kernel A(l-1), the only earlier use. Counts alternate: a peer signals l+1 only after its Kernel A(l),
# which needs this rank's AR1(l) data, sent after this rank's wait(l). The wait then mostly finds the n signals there
# (the attention stages hide the rank skew): the c4 form has no 8-rank attention round, so KA_BARRIER_SKIP's argument
# does not hold, this one does.
# vmem limit cap: physical 63.94 MiB (one program: no XLA prefetch needs room next to it)
# MKB_WS_BORROW_OW_MIN_T (TP MoE): from this T the v5 stream's x_all lives in the o_w buffer (bf16 view), dead from the
# o_proj until the next layer's o_w lands; the o_w(l+1) prefetch then starts after Kernel A(l) instead of after o_proj(l)
# (still hidden: waited at o_proj(l+1), after the whole attention). T96: the scoped region is ~6 MiB over without it.
BORROW_OW_MIN_T = int(os.environ.get("MKB_WS_BORROW_OW_MIN_T", "128"))
BORROW_OW_MIN_T_EP = int(os.environ.get("MKB_WS_BORROW_OW_MIN_T_EP", "96"))  # EP tail: T96 needs it (AOT 12-16)  # T96 fits with qkvn_late (62, 12-16)
# MKB_WS_SCORES_SCOPED (default on): the gathered indexer scores (f32 [lanes T, width], 1.5 MiB at T96) and the
# candidates stage live in the indexer's scoped region instead of persistent VMEM (same bits; frees VMEM next to the
# Kernel A scope, the largest).
SCORES_SCOPED = os.environ.get("MKB_WS_SCORES_SCOPED", "1") == "1"
# MKB_WS_SHARE_XA (default on): the o_proj output (Kernel A's xa, read by AR1 at its entry) is written into the buffer
# that receives this layer's new residual at Kernel A's end (the residual ping-pong's free half): one [T, H] bf16 less.
SHARE_XA = os.environ.get("MKB_WS_SHARE_XA", "1") == "1"
VMEM_CAP = int(float(os.environ.get("MKB_WS_VMEM_CAP_MIB", "63.9")) * (1 << 20))
# MKB_WS_STREAM_MAX_BUCKET: the EP tail's routed stream's largest entry bucket (0: from T, i.e. T + 15 rounded to 16).
# Each bucket is its own compiled matmul body in every layer copy of the period; at T64 an 80- or 64-row bucket takes
# the program past what stays resident, and its routed stage then waits on instruction overlay loads every layer
# (deviceless AOT of the T64 program: 226k bundles with a 64-row cap, 204k with 32). The cap applies to every WS
# bucket (T32: 16/32 instead of 16/32/48; T48, T64, T96: 16/32 instead of 16/32/64). A group past the cap is split into
# more entries (same values; its expert streamed once per entry); the T64 step of the served c32 route trace
# (tools/c32_served_routing.json) hits 73+ distinct experts in every layer (~3 rows each), so a split is rare.
STREAM_MAX_BUCKET = int(os.environ.get("MKB_WS_STREAM_MAX_BUCKET", "32")) or None
# MKB_WS_OPROJ_AR1 ("1" / "+" list of T, default off; read at trace time): the o_proj is computed inside Kernel A's
# first all-reduce, one column chunk (H / n columns) at a time, and each chunk's reduce-scatter copy starts as soon
# as the chunk is written (mega_moe.Ar1Fill): the copies go out under the remaining chunks' dots instead of after
# the whole o_proj. The split terms / row scales are computed where the o_proj was (end of the attention) into two
# small persistent buffers; each chunk is the same K contraction and epilogue per column as oproj_split, so the
# same bits. The next layer's o_w / o_s / qk_tab prefetch then starts once the last chunk is written (it overwrites
# the o_w buffer the chunks read). MKB_WS_OPROJ_AR1_UNROLL=1: the chunk loop unrolled (default a loop).
OPROJ_AR1_ENV = "MKB_WS_OPROJ_AR1"
OPROJ_AR1_UNROLL = os.environ.get("MKB_WS_OPROJ_AR1_UNROLL", "0") == "1"


def oproj_ar1_on(t) -> bool:
    return _onebar_on(os.environ.get(OPROJ_AR1_ENV, "0"), t)


def ka_remote_scratch(parts, routed=True):
    """Indices of Kernel A's scratch written by peers (or signalled by them), wdma + qkvn layout (mega_moe._build):
    0 AR2 AG landing (qkvn out), 3 recv1, 5 y1 (AR1 AG landing), 6 recv2, 11..len-9 the hier / RH blocks, len-5 / len-4
    the AR1 / AR2 DMA sems. routed=False (the KA segment, ws_ka: Kernel A's own TP-dense experts): the expert
    stream's 7 local buffers (11..17: weight-column slots, accumulator, weight / scale rings, hit list) sit ahead of
    the hier / RH blocks, so those start at 18."""
    n = len(parts.scratch)
    lo = 11 if routed else 18
    if not routed:  # the stream's buffers are where _build puts them (slots x rows x f2 ring at 13, hit count at 17)
        ring, cnt = parts.scratch[13], parts.scratch[17]
        assert len(ring.shape) == 3 and tuple(cnt.shape) == (1,), (ring.shape, cnt.shape)
    idx = [0, 3, 5, 6] + list(range(lo, n - 8)) + [n - 5, n - 4]
    sems = [parts.scratch[i] for i in (n - 5, n - 4)]
    assert all(not hasattr(s, "dtype") or "sem" in str(getattr(s, "dtype", "")) for s in sems), sems
    return idx

# EP operand names, in WsMoe stack order
EP_NAMES = ("nw", "bias", "s1", "s2", "gate", "w1s", "w2s", "w13", "s13", "w2", "s2e", "moves")
# TP-only MoE (ws_tp_tail.TpMoe): the expert stacks are ws_moe_tp's [L, E, ...] (the stream indexes the layer itself)
TP_NAMES = ("nw", "bias", "s1", "s2", "gate", "w1s", "w2s", "tw1", "ts1", "tw2", "ts2")
NXT_NAMES = ("nw2", "wq", "sq")
# WS_KA_PRE=1: Kernel A's small VMEM operands (nw, bias, s1, s2, nw2, sq; stage.run would copy them in serially at
# Kernel A entry, ~2.2 us/layer exposed) are DMA'd into persistent scratch at layer entry, under the attention stages,
# and only waited right before Kernel A. Same bytes, same bits. (Kernel A operand index, stack source.)
KA_PRE = ((2, "nw"), (3, "bias"), (5, "s1"), (6, "s2"), (12, "nw2"), (14, "sq"))


@dataclasses.dataclass(frozen=True)
class WsHook:
    """Extra work threaded through one ws program (see ws_period_call's hook)."""
    operands: tuple = ()   # ANY inputs (HBM; keep them out of VMEM: scoped VMEM is full at T64)
    alias: tuple = ()      # indices into operands aliased in -> out (returned after the program's outputs)
    scratch: tuple = ()    # extra scratch shapes (e.g. pltpu.SemaphoreType.DMA((n,)) send / recv)
    at_layer: object = lambda lay, j, h: None
    at_end: object = lambda h: None


@dataclasses.dataclass
class WsHookRefs:
    ins: list              # refs of WsHook.operands, in order
    outs: list             # refs of the aliased outputs (same buffers as ins[alias[k]])
    scratch: list          # refs of WsHook.scratch
    me: object             # SMEM [1] i32: this rank


@dataclasses.dataclass(frozen=True)
class Period:
    nl: int                # static layer bodies per period (even: the residual carry ping-pongs)
    n: int                 # periods (fori_loop trip count)
    rows0: tuple           # per j: the layer's static scale row
    base: int = 0          # first layer's index (lay); stack rows = lay + offs[name] (default 0)
    sc_share: int = 4      # layers per scale-stack row (scale row = KV row // sc_share)
    offs: tuple = ()       # ((operand name, off, stride, hi), ...): stack row = min(off + stride * lay, hi) (hi None:
                           # no clamp). Served stacks differ: KV rows by layer id, MoE stacks by MoE layer, the norm
                           # stack interleaves input / post-attention norms (stride 2), the last layer's qkvn reads its
                           # own row (hi). Names: kv, qkt, o_w, o_s, EP/TP_NAMES, NXT_NAMES. Default: row = lay.

    def row(self, name, lay):
        for nm, off, stride, hi in self.offs:
            if nm == name:
                r = off + stride * lay
                return r if hi is None else jnp.minimum(r, hi)
        return lay

    @property
    def layers(self):
        return self.nl * self.n


def _onebar_on(spec, t):
    spec = spec.strip()
    if spec in ("", "0"):
        return False
    if spec == "1":
        return True
    return int(t) in {int(x) for x in spec.split("+") if x}


def idx_flat_chunks(spec, t, group) -> int:
    """MKB_WS_IDX_FLAT ("" / "0": off; "1": every T; or a "+" list of T or T:K): chunks per loop step of the flat
    indexer walk (indexer_loop.block_scores_flat_body) at bucket `t`, 0 when off. K defaults to the plan's group
    width / 32 (`group` pages per work item): the page ring keeps the per-item loop's VMEM."""
    spec = spec.strip()
    if spec in ("", "0"):
        return 0
    if spec == "1":
        return group // indexer_loop.FLAT_CHUNK
    for item in filter(None, spec.split("+")):
        bucket, _, k = item.partition(":")
        if int(bucket) == int(t):
            if k and int(k) < 2:
                raise ValueError(f"MKB_WS_IDX_FLAT={spec!r}: K (chunks per loop step) must be >= 2, got {item!r}")
            return int(k) if k else group // indexer_loop.FLAT_CHUNK
    return 0


def valid_mask_on() -> bool:
    """TPU_MKB_WS_VALID_MASK=1: Kernel A's row mask is the step's real rows (msa.token_positions' valid: row <
    cu_q_lens[-1]), so padding rows get zero router weights (and, with the EP tail's skip_padded, no expert slot);
    default 0: every row is live (jnp.ones). Real rows' bits are the same either way (rows are independent; the
    replicas a real row's expert maps to hold the same weights). Pays off for TPU_MINIMAX_M3_MK_WS_PAD steps
    (T24 on the T32 program: 8 padding rows of 32)."""
    return os.environ.get("TPU_MKB_WS_VALID_MASK", "0") == "1"


def valid_mask(t: int, cu) -> jax.Array:
    """Kernel A's [T, 1] f32 row mask (valid_mask_on)."""
    if not valid_mask_on():
        return jnp.ones((t, 1), F32)
    return (jnp.arange(t, dtype=I32)[:, None] < cu[-1]).astype(F32)


ATTN_FORMS = ("c32split", "c4")


@dataclasses.dataclass(frozen=True)
class C4Plan:
    """The step tables of ws_period_call(attn="c4"): the c4 decode attention's (prologue.prologue StepPlan + the write
    run tables of layer_adapter.write_plan), as mkb.chain_adapter feeds layer.layers_call."""
    num_tokens: int
    runs: tuple            # (num_runs[1], run_page, run_lo, run_hi, run_tok0) i32
    max_runs: int
    work: jax.Array        # indexer work list / tile info / pages per seq / work count (SMEM)
    tile_info: jax.Array
    seq_pages: jax.Array
    nwork: jax.Array
    col: jax.Array         # i32[T]: each query row's row of the indexer output
    sp: jax.Array          # fused stage scalars (pk: rank, zeros, rp windows)
    words: jax.Array       # i32[T, 3] (local page, limit, base)
    attn_pos: jax.Array    # i32[1, 128] padded positions (the in-call pick's)
    table: jax.Array       # flat page table (the indexer's; layers_call feeds the fused stage the same one)
    dcp_rank: jax.Array    # i32[1]
    max_tiles: int
    block_q: int
    q_pad: int
    pages_per_step: int
    from_scores: tuple     # sorted items of the fused stage's from_scores statics


def c4_plan(seq_lens, block_tables, cu, dist, dcp_rank, kv, idx, *, t, dcp, topk, decode_rows, from_scores):
    """C4Plan of a decode step of t rows (kv / idx: one layer's cache, shapes only), under the env at trace time
    (DCP_FUSED_DECODE_OPT must carry pk, prologue.prologue). The same tables mkb.chain_adapter.mkb_chain_fn builds."""
    from vllm_torchtpu.kernels.experimental.mkb import layer_adapter, prologue
    meta = prologue.StepMeta(seq_lens=seq_lens, block_tables=block_tables, query_start_loc=cu,
                             request_distribution=dist, positions=jnp.zeros((t,), I32), dcp_rank=dcp_rank,
                             cos_sin_cache=jnp.zeros((t, 64), BF16))
    sp = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=dcp, topk=topk,
                                                                decode_rows=decode_rows))
    if sp.attn_table.shape != sp.table.shape:  # as mkb_chain_fn: one table for the indexer and the fused stage
        raise NotImplementedError("ws c4: one table for the indexer and the fused stage")
    wpl = layer_adapter.write_plan(sp, kv.shape[0], seq_lens.shape[0])
    return C4Plan(num_tokens=t, runs=tuple(wpl["tables"]), max_runs=int(wpl["max_runs"]), work=sp.work,
                  tile_info=sp.tile_info, seq_pages=sp.seq_pages, nwork=sp.nwork, col=sp.col, sp=sp.sp,
                  words=sp.words, attn_pos=sp.attn_pos, table=sp.table, dcp_rank=dcp_rank,
                  max_tiles=int(sp.max_tiles), block_q=int(sp.block_q), q_pad=int(sp.q_pad),
                  pages_per_step=int(sp.pages_per_step), from_scores=tuple(sorted(dict(from_scores).items())))


def ws_period_call(plan, meta, qkv0, res0, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me, ep_ops, nxt_ops,
                   *, period, geom, ep, ar_tab=None, ovl=None, interpret=False, alias_caches=None, ka_barrier_skip=None,
                   ka_pre=None, aux_rows=(), hook=None, ka=None, ka_ops=None, attn="c32split"):
    """period.layers c32 decode layers per rank in one call. plan / meta / cos_sin / s_table / me as
    c32_split_layer; qkv0 [T, Nq] bf16 the first layer's qkv, res0 [T, H] bf16 its residual; qk_tab [L, 11, D] f32,
    kv / idx [L, ...], sc [L / sc_share, ...] the layer-major caches; o_w [L, Hl D, H] e4m3, o_s [L, 1, H] f32;
    ep_ops: EP_NAMES stacks (nw [L, 1, H] f32, bias [L, 1, E] f32, s1 [L, 1, 2 Is] f32, s2 [L, 1, H] f32,
    gate [L, E, H], w1s [L, H, 2 Is], w2s [L, Is, H], w13 / s13 / w2 / s2e [L, G, ...], moves [L, 2 M] i32);
    nxt_ops: NXT_NAMES stacks, row l = the qkvn weights of the layer after l (nw2 [L, 1, H] f32, wq [L, H, Nq],
    sq [L, 1, Nq] f32); ep: ep_layer.EpMoe built with nq = Nq (qkvn); ar_tab: its AR layout table (hier / RH).
    aux_rows: stack rows after which the layer's residual stream (the served aux hidden state with qkvn: residual) is
    also written out, in order: then a last output aux [len(aux_rows), T, H] bf16.
    hook: an optional WsHook (D2-MK: prefill collectives issued from inside the decode program). Its operands are
    extra ANY inputs (the ones in hook.alias are aliased in -> out and returned last), its scratch is appended to
    the call's, hook.at_layer(lay, j, h) runs at every layer entry (lay traced, j static: guard with pl.when) and
    hook.at_end(h) after the last layer; h = WsHookRefs. Remote DMAs must start after the program entry round (any
    layer entry is) and complete before at_end returns (a recv semaphore is call-scope scratch).
    ka: an optional ws_ka.KaSeg (default None: one MoE kind, the program is unchanged). Layers lay in [ka.lo, ka.hi)
    then run Kernel A's own TP-dense routed experts on ka_ops = {"tw": [L_ka, E, rows, f2] fp4, "ts": [L_ka, E,
    srows, f2] f32} at Period.row("tw" / "ts", lay); every other layer runs ep. The small / router / shared stacks
    (ep_ops nw .. w2s) and the qkvn stacks are shared: their rows cover both kinds. The MoE block is a runtime branch
    on lay (both bodies compiled once per static j, the attention stages once).
    attn: the attention form of every layer. "c32split" (default): the c32 split attention (plan a
    c32_prologue.C32Plan). "c4": the c4 decode attention of layer.layers_call (plan a C4Plan; under the c4 fused /
    indexer env): rope -> fp4 write -> indexer q rows -> indexer over the T rows + score-row gather -> fused stage
    from the scores ("cs" form, the pick in-call) -> o_proj; no gather / fold / candidates / all-to-all. The MoE block,
    stacks and carry are the same. c4 keeps Kernel A's per-layer barrier round (no KA barrier skip: its argument
    leans on the c32 lane-group gather round) unless split (ka_barrier_skip="split" / MKB_WS_KA_SPLITBAR: signal at
    layer entry, wait at Kernel A entry), and has no ONEBAR / WS_IDX_EARLY form.
    Returns (qkv [T, Nq] of the layer after the last, residual [T, H], kv, idx, sc[, aux][, *hook outputs])."""
    assert attn in ATTN_FORMS, attn
    c4 = attn == "c4"
    assert ka_barrier_skip != "split" or c4, "ka_barrier_skip='split': the c4 attention form only"
    g, P = geom, period
    t, d, hl, lanes = g.t, g.d, g.nq_heads, g.lanes
    nrows = lanes * t
    assert P.nl % 2 == 0 and len(P.rows0) == P.nl, P
    assert plan.num_tokens == t and (c4 or plan.num_heads == lanes), (plan.num_tokens, t, lanes)
    assert c4 == isinstance(plan, C4Plan), (attn, type(plan))
    alias = interpret if alias_caches is None else alias_caches
    sl, bt, cu = meta
    kv_st, idx_st, sc_st = kv, idx, sc
    # the scale row is kv_row // sc_share and the kernel runs without bounds checks: the stack must cover every KV row
    assert sc.shape[0] * P.sc_share >= kv.shape[0], (sc.shape, kv.shape, P.sc_share)
    kv1, idx1, sc1 = kv[0], idx[0], sc[0]
    page = msa.page_size(kv1)
    topk = g.topk
    nq = qkv0.shape[1]
    assert ep.hier is None or ar_tab is not None, "hier / RH AR needs ar_tab"

    # ---- stage parts: one set per static scale row ----
    axis = attn_stage.dcp_partner("x")
    tw = c32_layer.write_rows(t)  # T8 / T24: a 16-row-padded write (the prologue's padded run tables)
    # TPU_MKB_WS_ATT_TABLE_SMEM ("1" / "+" list of T, default off): the fused attention reads page ids from the whole
    # page table in SMEM, copied once per call (waited before the first layer's attention), instead of streaming
    # table-row windows into a ring per page group in every layer (OPT rows). Same pages: same bits. It holds the
    # table's bytes of SMEM for the whole call (s32[max_num_seqs * pages_per_seq]: 512 KiB at 32 x 4096); a table
    # that does not fit beside the program's other SMEM fails the compile.
    tsmem = _onebar_on(os.environ.get("TPU_MKB_WS_ATT_TABLE_SMEM", "0"), t) and not c4
    # TPU_MKB_WS_ATT_ISSUE8 (same form, default off): the attention's page-group issue loop starts 8 page copies per
    # iteration, not 4 (msa_dcp_fused issue_unroll). Same copies: same bits.
    issue8 = _onebar_on(os.environ.get("TPU_MKB_WS_ATT_ISSUE8", "0"), t)
    # TPU_MKB_WS_ATT_PAIR_MATCH (same form, default off): two tiles run as one pair body only when both use the same
    # width body, else one by one at their own widths (msa_dcp_fused pair_match): a padding tile or a short tile no
    # longer runs at its partner's width. Same per-tile softmax: same bits.
    pmatch = _onebar_on(os.environ.get("TPU_MKB_WS_ATT_PAIR_MATCH", "0"), t)
    wps, fps = {}, {}
    pps = bt.shape[0] // sl.shape[0]  # pages per sequence (c4: the gathered scores' width)
    for r0 in sorted(set(P.rows0)):
        wps[r0] = c32_layer.write_parts(kv1, idx1, sc1, r0, tw, d, plan.max_runs)
        if c4:  # the "cs" form (layers_call's): block scores [T, 1, P] in, the pick in-call
            from vllm_torchtpu.kernels.experimental.mkb import layer as ly
            fps[r0], _ = ly.fused_parts_for(plan.dcp_rank, kv1, msa_fp4.with_row0(sc1, r0), sl, bt, cu, None, t=t,
                                            hq=hl, d=d, axis=axis, sm_scale=d ** -0.5, topk=topk,
                                            from_scores=plan.from_scores, cands=False, interpret=interpret,
                                            dcp=g.dcp)
            continue
        fps[r0] = msa_dcp_fused.fused_attend_and_merge(
            plan.fsp[0], jnp.zeros((hl, t, d), BF16), kv1, jnp.zeros((lanes, t, 2 * topk), F32), sl, bt, cu,
            msa_fp4.with_row0(sc1, r0), plan.hadamard, axis=axis, dcp=g.dcp, sm_scale=d ** -0.5, topk=topk,
            interpret=interpret, parts=True, lean_select=True, table_in_smem=tsmem, issue_unroll=8 if issue8 else 0,
            pair_match=pmatch)
    fp0 = fps[P.rows0[0]]
    if c4:
        assert fp0.num_sp == 1 and len(fp0.in_specs) == 7, (fp0.num_sp, len(fp0.in_specs))
        assert plan.block_q == indexer_loop.BLOCK_Q, plan.block_q  # layers_call's indexer output rows
        cp = {"vmem_bytes": 0}
        idx_flat = 0
        idx_scratch, c4_idx_opts = indexer_loop.stage_config(idx1.shape, idx1.dtype, plan.table.shape,
                                                             plan.table.dtype, plan.pages_per_step)
        idx_scr_bytes = _bytes(idx_scratch)
        idx_out = pltpu.VMEM((plan.max_tiles * plan.block_q, pps), F32)
    else:
        # scalar operands (rank, zeros, zeros) = plan.fsp, with the table second when it is in SMEM
        assert fp0.num_sp == 3 + tsmem, (fp0.num_sp, tsmem)
        # The c32 split layer's candidates body (sentinel picks; the scores read in place from VMEM on whole blocks).
        # MKB_WS_CAND_DEPTH / MKB_WS_CAND_PAIR (probe knobs; default the served depth and pair 2): the slot lists' depth
        # and the 128-row blocks picked together. Any value gives the same picks (a slot that runs out ends the row's
        # pass and the next pass resumes after its last pick); they trade list work and vector spills for passes.
        cand_depth = int(os.environ.get("MKB_WS_CAND_DEPTH", c32_layer.envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS))
        cand_pair = int(os.environ.get("MKB_WS_CAND_PAIR", "2"))
        if cand_depth < 1 or cand_pair < 1:
            raise ValueError(f"MKB_WS_CAND_DEPTH={cand_depth} / MKB_WS_CAND_PAIR={cand_pair}: both must be >= 1")
        cp = msa_dcp.decode_candidates_parts(nrows, plan.width, block_size=page, topk=topk, init_blocks=0,
                                             local_blocks=1, dcp=g.dcp * lanes, depth=cand_depth, pair=cand_pair,
                                             sentinel=True, scores_in_vmem=nrows % msa_dcp._SLOT_ROWS == 0)
        idx_flat = idx_flat_chunks(os.environ.get("MKB_WS_IDX_FLAT", ""), t, plan.pages_per_step)
        if idx_flat:
            opts = plan.v3_kwargs()
            if not indexer_loop.flat_supported(opts, idx1.shape, idx1.dtype, plan.block_q, plan.pages_per_step):
                raise NotImplementedError(f"MKB_WS_IDX_FLAT: the plan's decode tiles are not the flat walk's ({opts})")
            idx_scratch, idx_scr_bytes = indexer_loop.flat_scratch_shapes(
                idx1.shape, idx1.dtype, plan.itable.shape, plan.itable.dtype, block_q=plan.block_q, chunks=idx_flat,
                slots=plan.slots)
        else:
            idx_scratch, idx_scr_bytes = indexer_loop.scratch_shapes(
                idx1.shape, idx1.dtype, plan.itable.shape, plan.itable.dtype, block_q=plan.block_q,
                pages_per_step=plan.pages_per_step, slots=plan.slots)
        idx_out = pltpu.VMEM((plan.max_tiles * plan.block_q, plan.width), F32)
    gpart = tar.group_parts(g.n, g.dcp, True, interpret)
    apart = tar.group_parts(g.n, g.dcp, False, interpret)
    rope = functools.partial(qnr._kernel, num_heads=hl, num_kv_heads=1, head_dim=d, rotary_dim=g.rotary, eps=g.eps,
                             q_head_major=True, rotate_q=False)
    # TPU_MKB_WS_ATT_ONEBAR=1: no per-layer barrier rounds for gather, all-to-all, fused (the program entry round on the
    # barrier semaphore is the only one). For layer l > base, a peer's send into this rank's gather / all-to-all /
    # fused receive buffers happens after the peer finished layer l-1's AR2, which needs this rank's AR contribution of
    # layer l-1, which follows (program order) this rank's last read of those buffers in layer l-1. The receive buffers
    # must be call-lifetime: gat_v / a2a_out are persistent already; the fused scratch becomes persistent (bufs).
    # The env value is "1" (all T) or a "+" list of T ("32+48+64": T96 EP slots 3 + the persistent fused scratch exceed
    # VMEM by 1.7 MiB, and slots 3 is worth more there).
    # MKB_WS_C4_ONEBAR (same spec; attn="c4"): the c4 form's one per-layer attention round (the fused stage's DCP pair
    # round) dropped by the same chain: the partner's fused sends of layer l follow its AR2(l-1), which needs this
    # rank's AR contribution of layer l-1, after (program order) this rank's last read of the fused receive buffers.
    onebar = (_onebar_on(os.environ.get("MKB_WS_C4_ONEBAR" if c4 else "TPU_MKB_WS_ATT_ONEBAR", "0"), t)
              and not interpret)
    fused_bufs = stage.shapes([], [], fp0.scratch) if interpret else []
    # ONEBAR: only the fused stage's remote-written scratch is call-lifetime (q_all, cand_all, recv_o, recv_lse and the
    # send / recv DMA semaphores); the rest stays scoped (VMEM: the whole fused scratch persistent overflows T64).
    fused_keep = []
    if onebar:
        six = [i for i, x in enumerate(fp0.scratch) if x.memory_space == pltpu.SEMAPHORE and tuple(x.shape) == (6,)]
        assert len(six) == 2, six
        fused_keep = [0, 1, 9, 10] + six
        for f in fps.values():
            assert [(tuple(f.scratch[i].shape), str(f.scratch[i].dtype)) for i in fused_keep] == \
                [(tuple(fp0.scratch[i].shape), str(fp0.scratch[i].dtype)) for i in fused_keep]
    fused_pers = [fp0.scratch[i] for i in fused_keep]
    # Stress knobs (testing only, default off):
    # TPU_MKB_WS_ATT_JITTER="<max_ns>:<seed>": per-rank pseudo-random pl.delay before the gather / all-to-all /
    #   fused stages and after Kernel A (rank skew injection; numerics unchanged).
    # TPU_MKB_WS_ATT_NEGCTL=1: a deliberately late reader (negative control): gat_v is snapshotted after the fused
    #   stage and compared after Kernel A, i.e. after this rank's AR2 contribution (breaks chain A). Any difference
    #   perturbs row 0 of the residual; with barrier rounds it can never differ (the peers' next gather sends wait for
    #   this rank's next round), so the outputs equal the plain program; under ONEBAR + jitter a race must show up.
    #   (a2a_out cannot race even without rounds: a peer's next a2a send needs this rank's next gather data.)
    jit_spec = os.environ.get("TPU_MKB_WS_ATT_JITTER", "")
    jit_max, jit_seed = (int(x) for x in jit_spec.split(":")) if jit_spec else (0, 0)
    # (c4: the late reader is the fused stage's call-lifetime recv_o, ONEBAR only)
    negctl = os.environ.get("TPU_MKB_WS_ATT_NEGCTL", "0") == "1" and not interpret and (not c4 or onebar)
    # Kernel A split round (c4): ka_barrier_skip="split" or MKB_WS_KA_SPLITBAR
    splitbar = c4 and (ka_barrier_skip == "split" or (ka_barrier_skip is None
                                                       and _onebar_on(os.environ.get("MKB_WS_KA_SPLITBAR", "0"), t)))
    # TPU_MKB_WS_KA_NEGCTL=1 (split round only, testing): a deliberately late reader of Kernel A's AR1 landing scratch
    # (recv1 + the hier / RH blocks): its bit sum is taken before this rank's signal and compared at Kernel A entry
    # before the wait, i.e. after the signal that lets the peers' Kernel A(l) write it. A difference perturbs row 0 of
    # the new residual. With the plain round it can never differ (the peers' writes wait for this rank's round at Kernel
    # A entry); under the split round + jitter it must, which shows the window the split opens is real.
    ka_negctl = os.environ.get("TPU_MKB_WS_KA_NEGCTL", "0") == "1" and splitbar and not interpret
    dbg_scr = ([pltpu.SMEM((1,), I32)] if jit_max else []) + ([pltpu.SMEM((1,), I32)] if negctl else []) + (
        [pltpu.SMEM((1,), I32)] if ka_negctl else [])
    v3 = None if c4 else dict(plan.v3_kwargs(), loop_prologue=True)  # the first groups' copies in loops, as c32_layer
    oform = oproj_stage.served_oproj_form(t, hl * d, g.h)
    oscale = oproj_stage.kernel_scale(oform)
    assert oscale is not None, f"ws: T{t} has no in-kernel o_proj form ({oform})"
    from vllm_torchtpu.kernels.experimental.mkb import ws_moe_tp, ws_tp_tail
    tp = isinstance(ep, ws_tp_tail.TpMoe)
    names = TP_NAMES if tp else EP_NAMES
    parts = ep.ka_parts
    hbm_kind = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in parts.in_specs]
    ovl = epr.overlap_knobs(ovl, t)
    has_tab = ep.hier is not None
    ka_pre = os.environ.get("WS_KA_PRE", "0") == "1" if ka_pre is None else bool(ka_pre)
    # WS_IDX_EARLY=1: the indexer prologue split around steps 4 / 5 (its table-run copies under the q gather finish,
    # its first page groups under the q rows), steps 4-7 in one scope (the indexer's: same peak). Same bits.
    idx_early = os.environ.get("WS_IDX_EARLY", "1") == "1" and not c4  # default on (62 A/B: -0.6..-1.0 us/layer, bitwise)
    if c4:
        idx_prologue = None
    elif idx_flat:
        idx_prologue = functools.partial(indexer_loop.block_scores_flat_prologue, block_q=plan.block_q,
                                         group=plan.pages_per_step)
    else:
        idx_prologue = functools.partial(indexer_loop.block_scores_prologue, block_q=plan.block_q, **v3)
    stk_of = {**ep_ops, **nxt_ops}
    from vllm_torchtpu.kernels.experimental.mkb import ws_ka
    if ka is not None:
        assert not tp, "KA segment: next to the EP tail only"
        assert set(ka_ops or {}) == set(ws_ka.KA_NAMES), sorted(ka_ops or {})
        assert ka.parts.collective_id == parts.collective_id, (ka.parts.collective_id, parts.collective_id)
        assert ka.hier == ep.hier, ("KA / EP all-reduce forms differ (one ar_tab)", ka.hier, ep.hier)
        assert P.base <= ka.lo < ka.hi <= P.base + P.layers, (ka.lo, ka.hi, P.base, P.layers)
        ka_hbm = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in ka.parts.in_specs]
        assert ka_hbm[ws_ka.TW_SLOT] and ka_hbm[ws_ka.TS_SLOT], "KA segment: tw / ts read in HBM"
        # the parent hands both kinds the same refs: same VMEM / HBM split on every other operand slot
        assert [h_ for i, h_ in enumerate(ka_hbm) if i not in (ws_ka.TW_SLOT, ws_ka.TS_SLOT)] == \
            [h_ for i, h_ in enumerate(hbm_kind) if i not in (ws_ka.TW_SLOT, ws_ka.TS_SLOT)], (ka_hbm, hbm_kind)
    assert not ka_pre or not any(hbm_kind[i] for i, _ in KA_PRE), "WS_KA_PRE: an operand Kernel A takes from HBM"
    # ka_all: the KA segment covers the whole program; the EP / TP tail stacks are then never read (stand-ins allowed)
    ka_all = ka is not None and ka.lo == P.base and ka.hi == P.base + P.layers

    me_op = me.reshape(1).astype(I32)
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(d, g.rotary))
    if c4:
        smem_tabs = [*plan.runs, plan.work, plan.tile_info, plan.seq_pages, plan.nwork, plan.col, plan.sp]
        staged = [qkv0, cos_sin, partner, factors, plan.words, plan.attn_pos, res0, valid_mask(t, cu)]
        hbm_tabs = [plan.table, plan.table]  # (indexer, fused): one table, as layers_call
    else:
        smem_tabs = [plan.vrank, *plan.runs, plan.work, plan.tile_info, plan.seq_pages, plan.nwork, plan.col_rows,
                     *plan.fsp]
        staged = [qkv0, cos_sin, partner, factors, plan.fold_src, plan.cand_pos, plan.local_page, plan.local_limit,
                  plan.base, plan.hadamard, res0, valid_mask(t, cu)]
        hbm_tabs = [plan.itable, plan.atable]
    n_staged = len(staged)
    tab_ops = [jnp.asarray(ar_tab, I32)] if has_tab else []
    ep_list = [ep_ops[k] for k in names]
    nxt_list = [nxt_ops[k] for k in NXT_NAMES]
    ka_list = [ka_ops[k] for k in ws_ka.KA_NAMES] if ka is not None else []
    any_ops = [*smem_tabs, *staged, *tab_ops, *hbm_tabs,
               *c32_layer.hbm_caches((kv_st, idx_st, sc_st), alias), qk_tab.astype(F32), o_w, o_s.astype(F32),
               s_table, *ep_list, *nxt_list, *ka_list]
    n_main = len(any_ops)
    hk_ops = list(hook.operands) if hook is not None else []
    hk_alias = tuple(hook.alias) if hook is not None else ()
    any_ops += hk_ops
    cache_at = 1 + len(smem_tabs) + n_staged + len(tab_ops) + 2

    def parent(*refs):
        it = iter(refs)
        take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
        (me_s,) = take(1)
        tabs_h = take(len(smem_tabs))
        staged_h = take(n_staged)
        tab_h = take(len(tab_ops))
        itab, atab, kv_in, idx_in, sc_in, qt_h, ow_h, os_h, st_h = take(9)
        ep_h = dict(zip(names, take(len(names))))
        nx_h = dict(zip(NXT_NAMES, take(len(NXT_NAMES))))
        src_h = {**ep_h, **nx_h}
        ka_h = dict(zip(ws_ka.KA_NAMES, take(len(ka_list))))
        hk_in = take(len(hk_ops))
        qkv_out, res_out = take(2)
        kv_r0, idx_r0, sc_r0 = take(3) if alias else (kv_in, idx_in, sc_in)
        aux_out = take(1)[0] if aux_rows else None
        hk_out = take(len(hk_alias))
        # persistent scratch
        tabs_v = take(len(smem_tabs))
        staged_v = take(n_staged)
        if c4:
            (qkv_v, cs_v, pa_v, fa_v, wo_v, po_v, res_a, mask_v) = staged_v
        else:
            (qkv_v, cs_v, pa_v, fa_v, src_v, cpos_v, lp_v, ll_v, base_v, had_v, res_a, mask_v) = staged_v
        tab_v = take(len(tab_ops))
        (ssem,) = take(1)
        res_b, qt_v = take(2)
        (q_v, k_v, v_v, iq_v, ik_v, gat_v, qrows_v, scores_v, cand_v, a2a_in, a2a_out, qrot_v, attn_v, xa_v,
         ow_v, os_v, stab_v, psem, gsend, grecv, asend, arecv, bar) = take(23)
        wpad = take(3) if tw != t else None
        fbufs = take(len(fused_bufs)) if interpret else None
        (asem,) = take(1)
        if ka_pre:
            pre_v = take(len(KA_PRE))
            (pre_sem,) = take(1)
        fkeep = dict(zip(fused_keep, take(len(fused_pers))))
        ka_p = dict(zip(ka_idx, take(len(ka_idx))))  # after pre_scr (scratch order)
        ka_scr = [stage.Given(ka_p[i]) if i in ka_p else s_ for i, s_ in enumerate(parts.scratch)]
        kseg_scr = None
        if ka is not None:  # the KA segment's remote-written scratch: the EP's own buffers when the layouts match
            own = dict(zip(kseg_idx, take(len(kseg_own))))
            kseg_p = {i: (ka_p[ka_idx[k]] if kseg_share else own[i]) for k, i in enumerate(kseg_idx)}
            kseg_scr = [stage.Given(kseg_p[i]) if i in kseg_p else s_ for i, s_ in enumerate(ka.parts.scratch)]
        jit_s = take(1)[0] if jit_max else None
        snap_v = take(1)[0] if negctl else None
        ksnap_v = take(1)[0] if ka_negctl else None
        tbl_s, tbl_sem = take(2) if tsmem else (None, None)
        oterm_v, osc_v = take(2) if oar1 else (None, None)
        hk = WsHookRefs(hk_in, hk_out, take(len(hook.scratch)) if hook is not None else [], me_s) \
            if hook is not None else None

        def _bitsum(ref):  # per lane and per row slab: small temporaries (scoped VMEM is full at T64)
            tot = jnp.int32(0)
            half = ref.dtype == BF16
            step = 16 if half else 8
            for a in range(ref.shape[0]):
                for r in range(0, ref.shape[1], step):
                    x = ref[a, pl.ds(r, min(step, ref.shape[1] - r)), :]
                    x = lax.bitcast_convert_type(x, jnp.int16).astype(I32) if half else lax.bitcast_convert_type(x, I32)
                    tot = tot + jnp.sum(x)
            return tot

        def _bitsum_any(ref):  # 2-D or 3-D bf16 / f32
            if len(ref.shape) == 3:
                return _bitsum(ref)
            tot = jnp.int32(0)
            half = ref.dtype == BF16
            step = 16 if half else 8
            for r in range(0, ref.shape[0], step):
                x = ref[pl.ds(r, min(step, ref.shape[0] - r)), :]
                x = lax.bitcast_convert_type(x, jnp.int16).astype(I32) if half else lax.bitcast_convert_type(x, I32)
                tot = tot + jnp.sum(x)
            return tot

        def ka_landing(scr):  # Kernel A's AR1 landing refs among its call-lifetime scratch (split round negctl)
            refs = [scr[i].ref for i in ka_land_idx]
            return [r_ for r_ in refs if str(r_.dtype) in ("bfloat16", "float32") and len(r_.shape) in (2, 3)]

        def jitter(lay, site):
            # pl.delay(ns): a hardware wait (a scalar spin loop was folded by the compiler: no visible skew in st1)
            if not jit_max:
                return
            h = (me_s[0] * 1103515245 + lay * 12345 + site * 2654435 + jit_seed) & 0x7FFFFFFF
            h = (h * 1103515245 + 12345) & 0x7FFFFFFF
            n = jnp.where((h >> 20) & 1 == 1, (h >> 4) % jit_max, 0).astype(I32)
            pl.delay(n)
            jit_s[0] = jit_s[0] + n

        # ---- once per call: step tables (SMEM), staged operands, AR layout table ----
        tbl_copy = pltpu.make_async_copy(atab, tbl_s, tbl_sem.at[0]) if tsmem else None
        if tsmem:  # waited before the first layer's attention
            tbl_copy.start()
        cps = [pltpu.make_async_copy(h, v, ssem.at[i]) for i, (h, v) in
               enumerate(zip([*tabs_h, *staged_h, *tab_h, st_h], [*tabs_v, *staged_v, *tab_v, stab_v]))]
        for c in cps:
            c.start()

        def ow_copy(lay):
            return [pltpu.make_async_copy(ow_h.at[P.row("o_w", lay)], ow_v, psem.at[0]),
                    pltpu.make_async_copy(os_h.at[P.row("o_s", lay)], os_v, psem.at[1]),
                    pltpu.make_async_copy(qt_h.at[P.row("qkt", lay)], qt_v, psem.at[2])]

        for c in ow_copy(P.base):
            c.start()
        # Program entry round on the call's BARRIER semaphore (collective id): the only semaphore a peer may signal
        # while this rank is still in a previous program (a scratch REGULAR sem is live only inside the call; a
        # signal into it from a peer's later call can land in whatever this rank's earlier kernel keeps there: 0c,
        # ONEBAR st2 hang). After it every rank is inside this program, so the per-stage scratch rounds and the
        # Kernel A skip (all layers) are safe.
        if not interpret:
            bsem = pltpu.get_barrier_semaphore()
            for dev in range(g.n):
                pl.semaphore_signal(bsem, inc=1, device_id=(dev,), device_id_type=pl.DeviceIdType.MESH)
            pl.semaphore_wait(bsem, g.n)
        for c in cps:
            c.wait()
        if c4:
            runs_s, (work_s, tinfo_s, spages_s, nwork_s, col_s), (sp_s,) = tabs_v[:5], tabs_v[5:10], tabs_v[10:]
        else:
            vrank_s, *rest = tabs_v
            runs_s, (work_s, tinfo_s, spages_s, nwork_s, col_s), fsp = rest[:5], rest[5:10], rest[10:13]
        axis.me_ref = me_s
        hmat = _hadamard(d)
        tab_s = tab_v[0] if has_tab else None
        res_c = (res_a, res_b)

        def layer(lay, j):
            sc = msa_dcp_fused._Scopes(c32_layer._SCOPES and not interpret)
            sc.enter("mk_s00_layer_entry")
            if hk is not None:  # after the previous layer's AR2 (or the entry round): outside every AR window
                hook.at_layer(lay, j, hk)
            if splitbar:  # Kernel A's round, first half: this rank has left Kernel A(l-1)
                if ka_negctl:
                    ksnap_v[0] = sum(_bitsum_any(r_) for r_ in ka_landing(kseg_scr if ka_all else ka_scr))
                for dev in range(g.n):
                    pl.semaphore_signal(bar.at[3], inc=1, device_id=(dev,), device_id_type=pl.DeviceIdType.MESH)
            r0 = P.rows0[j]
            wp, fp = wps[r0], fps[r0]
            kr = P.row("kv", lay)
            kv_r, idx_r, sc_r = kv_r0.at[kr], idx_r0.at[kr], sc_r0.at[kr // P.sc_share]
            if ka_pre:  # this layer's Kernel A small operands, under the attention stages
                pre_cp = [pltpu.make_async_copy(src_h[k].at[P.row(k, lay)], v, pre_sem.at[i])
                          for i, ((_, k), v) in enumerate(zip(KA_PRE, pre_v))]
                for c in pre_cp:
                    c.start()
            # o_w / o_s / qk_tab of this layer (started one layer ahead)
            pf = ow_copy(lay)
            pf[2].wait()
            def next_ow():
                @pl.when(lay + 1 < P.base + P.layers)
                def _():
                    for c in ow_copy(lay + 1):
                        c.start()
            xa_r = res_c[1 - j % 2] if SHARE_XA else xa_v  # SHARE_XA: o_proj out in the residual-out buffer

            def oproj_out(attn_v):
                if not oar1:
                    xa_r[...] = oproj_stage.oproj_split(attn_v[...], ow_v[...], os_v[...], stab_v[...], scale=oscale)
                    if not borrow:
                        next_ow()
                    return
                # MKB_WS_OPROJ_AR1: only the split terms and row scales here; the dot runs in Kernel A's AR1 (ar1_fill)
                terms, s_ = oproj_stage._split_terms(attn_v[...], stab_v[...], oscale)
                oterm_v[...] = terms
                osc_v[...] = jnp.broadcast_to(s_, osc_v.shape)

            def ar1_chunk(tc):  # column chunk tc of the o_proj into xa_r (oproj_split's arithmetic per column)
                cols = pl.ds(pl.multiple_of(tc * ocw, ocw), ocw)
                y = jnp.dot(oterm_v[...], ow_v[:, cols], preferred_element_type=F32)
                xa_r[:, cols] = (oproj_stage._combine(y, osc_v[:, :1], t).astype(BF16)
                                 * os_v[:, cols].astype(BF16))
            fill = mk.Ar1Fill(ar1_chunk, None if borrow else next_ow, OPROJ_AR1_UNROLL) if oar1 else None

            # MKB_WS_ATT_SCOPED: the attention-only buffers live in a scope around steps 1-13 (dead during the MoE block)
            def attn_part(q_v, k_v, v_v, iq_v, ik_v, qrows_v, cand_v, qrot_v, attn_v):
                # 1. qk_norm_rope
                sc.enter("mk_s01_rope")
                stage.run(rope, [qkv_v, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
                # 2. index q gather
                sc.enter("mk_s02_gather_start")
                jitter(lay, 0)
                if onebar:
                    tar.BARRIER_SKIP[0] = True
                    try:
                        gsends = gpart.start(me_s, iq_v, gat_v, gsend, grecv)
                    finally:
                        tar.BARRIER_SKIP[0] = False
                else:
                    with barrier(tar, bar.at[0]):
                        gsends = gpart.start(me_s, iq_v, gat_v, gsend, grecv)
                # 3. fp4 KV / index write (write-through)
                sc.enter("mk_s03_write")
                stage.run(wp["kern"], [*c32_layer.pad_write_rows((k_v, v_v, ik_v), wpad, t), kv_r, idx_r, sc_r],
                          [kv_r, idx_r, sc_r], wp["scratch"], lead=tuple(runs_s))
                idx_ops = (work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_r, itab)

                def gather_qrows():
                    # 4.
                    sc.enter("mk_s04_gather_finish")
                    if idx_early:  # the indexer prologue's page copies (after the index write), under the q gather
                        idx_prologue("b", *idx_ops, *idx_bufs)
                    gpart.finish(me_s, gat_v, grecv, gsends)
                    # 5. indexer q rows
                    sc.enter("mk_s05_qrows")
                    rot = jnp.concatenate([rotate_stage.rotate_rows(gat_v[a], hmat) for a in range(lanes)], axis=0)
                    onehot = (src_v[...] == lax.broadcasted_iota(I32, (nrows, nrows), 1)).astype(BF16)
                    qrows_v[pl.ds(0, nrows), :] = jnp.dot(onehot, rot, preferred_element_type=F32)
                    qrows_v[pl.ds(nrows, plan.q_pad), :] = jnp.zeros((plan.q_pad, d), F32)

                # 6. + 7. indexer and the folded rows' score-row gather
                def idx_region(out_v, *scr):
                    sc_v, scr = (scr[0], scr[1:]) if SCORES_SCOPED else (scores_v, scr)
                    if idx_early:  # WS_IDX_EARLY: steps 4 / 5 inside the indexer's scope, its table runs under them
                        idx_bufs[:] = [out_v, *scr]
                        sc.enter("mk_s03b_idx_runs")
                        idx_prologue("a", *idx_ops, out_v, *scr)
                        gather_qrows()
                        sc.enter("mk_s06_indexer")
                    if idx_flat:
                        indexer_loop.block_scores_flat_body(*idx_ops, out_v, *scr, block_q=plan.block_q,
                                                            group=plan.pages_per_step, prologue=not idx_early)
                    else:
                        indexer_loop.block_scores_loop_body(*idx_ops, out_v, *scr, block_q=plan.block_q,
                                                            prologue=not idx_early, **v3)

                    def row(i, carry):
                        sc_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                        return carry
                    lax.fori_loop(0, nrows, row, 0, unroll=c32_layer.ROW_GATHER_UNROLL)
                    if SCORES_SCOPED:  # 8. candidates inside the region: the gathered scores live only here
                        sc.enter("mk_s08_candidates")
                        stage.run(cp["kern"], [cpos_v, sc_v], [cand_v], cp["scratch"], lead=(vrank_s,))
                    if idx_early:  # the scopes opened in this region close in it
                        sc.close()
                idx_bufs = []
                if idx_early:  # scopes opened outside close outside (the region opens its own)
                    sc.close()
                if not idx_early:
                    gather_qrows()
                    sc.enter("mk_s06_indexer")
                pl.run_scoped(idx_region, idx_out, *([pltpu.VMEM((nrows, plan.width), F32)] if SCORES_SCOPED else []),
                              *idx_scratch)
                if not SCORES_SCOPED:  # 8. candidates
                    sc.enter("mk_s08_candidates")
                    stage.run(cp["kern"], [cpos_v, scores_v], [cand_v], cp["scratch"], lead=(vrank_s,))
                # 9. parts all-to-all
                sc.enter("mk_s09_a2a_start")
                for a in range(lanes):
                    a2a_in[a] = cand_v[pl.ds(a * t, t), :]
                jitter(lay, 1)
                if onebar:
                    tar.BARRIER_SKIP[0] = True
                    try:
                        asends = apart.start(me_s, a2a_in, a2a_out, asend, arecv)
                    finally:
                        tar.BARRIER_SKIP[0] = False
                else:
                    with barrier(tar, bar.at[1]):
                        asends = apart.start(me_s, a2a_in, a2a_out, asend, arecv)
                # 10. q rotation under the exchange
                sc.enter("mk_s10_qrot")
                for i in range(hl):
                    qrot_v[i] = rotate_stage.rotate_rows(q_v[i], hmat)
                # 11.
                sc.enter("mk_s11_a2a_finish")
                apart.finish(me_s, a2a_out, arecv, asends)
                # 12. fused DCP attention
                sc.enter("mk_s12_fused")
                if tsmem and j == 0:
                    pl.when(lay == P.base)(tbl_copy.wait)
                jitter(lay, 2)
                msa_dcp_fused.BARRIER_SKIP[0] = onebar
                try:
                    with barrier(msa_dcp_fused, bar.at[2]):
                        fscr = [stage.Given(fkeep[i]) if i in fkeep else s_ for i, s_ in enumerate(fp.scratch)]
                        fins = [qrot_v, a2a_out, lp_v, ll_v, base_v, *([] if tsmem else [atab]), kv_r, sc_r, had_v]
                        flead = (fsp[0], tbl_s, *fsp[1:]) if tsmem else tuple(fsp)
                        stage.run(fp.kern, fins, [attn_v], fscr, lead=flead, bufs=fbufs)
                finally:
                    msa_dcp_fused.BARRIER_SKIP[0] = False
                if negctl:  # fingerprint (wrapping int32 sum of the bits) instead of a copy: VMEM at T64
                    snap_v[0] = _bitsum(gat_v)
                sc.enter("mk_s13_oproj")
                # 13. o_proj, then the next layer's o_w / o_s / qk_tab DMA (under the MoE block)
                pf[0].wait()
                pf[1].wait()
                oproj_out(attn_v)

            # attn="c4": layer.layers_call's attention stages 1-6 (cand_v: the gathered block scores [T, P] f32)
            def attn_part_c4(q_v, k_v, v_v, iq_v, ik_v, qrows_v, cand_v, qrot_v, attn_v):
                # 1. qk_norm_rope
                sc.enter("mk_s01_rope")
                stage.run(rope, [qkv_v, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
                # 2. fp4 KV / index write (write-through)
                sc.enter("mk_s03_write")
                stage.run(wp["kern"], [*c32_layer.pad_write_rows((k_v, v_v, ik_v), wpad, t), kv_r, idx_r, sc_r],
                          [kv_r, idx_r, sc_r], wp["scratch"], lead=tuple(runs_s))
                # 3. indexer q rows (zero padding rows) and the rotated q
                sc.enter("mk_s05_qrows")
                qrows_v[pl.ds(0, t), :] = rotate_stage.rotate_rows(iq_v[...], hmat).astype(F32)
                qrows_v[pl.ds(t, plan.q_pad), :] = jnp.zeros((plan.q_pad, d), F32)
                for i in range(hl):
                    qrot_v[i] = rotate_stage.rotate_rows(q_v[i], hmat)

                # 4. indexer over the T rows + score-row gather
                def idx_region(out_v, *scr):
                    indexer_loop.block_scores_loop_body(work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_r, itab,
                                                        out_v, *scr, **dict(c4_idx_opts))

                    def row(i, carry):
                        cand_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                        return carry
                    lax.fori_loop(0, t, row, 0)
                sc.enter("mk_s06_indexer")
                pl.run_scoped(idx_region, idx_out, *idx_scratch)
                # 5. fused DCP attention from the block scores (the pick in-call)
                sc.enter("mk_s12_fused")
                jitter(lay, 2)
                msa_dcp_fused.BARRIER_SKIP[0] = onebar
                try:
                    with barrier(msa_dcp_fused, bar.at[2]):
                        fscr = [stage.Given(fkeep[i]) if i in fkeep else s_ for i, s_ in enumerate(fp.scratch)]
                        stage.run(fp.kern, [qrot_v, cand_v, wo_v, po_v, atab, kv_r, sc_r], [attn_v], fscr,
                                  lead=(sp_s,), bufs=fbufs)
                finally:
                    msa_dcp_fused.BARRIER_SKIP[0] = False
                if negctl:
                    snap_v[0] = _bitsum(fkeep[9])
                # 6. o_proj, then the next layer's o_w / o_s / qk_tab DMA (under the MoE block)
                sc.enter("mk_s13_oproj")
                pf[0].wait()
                pf[1].wait()
                oproj_out(attn_v)
            att_fn = attn_part_c4 if c4 else attn_part
            if att_scoped:
                pl.run_scoped(att_fn, *att_shapes)
            else:
                att_fn(q_v, k_v, v_v, iq_v, ik_v, qrows_v, cand_v, qrot_v, attn_v)

            sc.enter("mk_s14_moe_block")
            # 14. Kernel A + EP routed + qkvn: residual res_c[j % 2] -> res_c[1 - j % 2], qkv -> qkv_v
            def ka_block(kern, scr=ka_scr, is_ka=False):  # is_ka: the KA segment (ws_ka, own TP-dense experts)
                if fill is not None:
                    kern = functools.partial(kern, ar1_fill=fill)
                vm = [xa_r, res_c[j % 2], None, None, mask_v] + [None] * 10        # parent VMEM refs
                if ka_pre:
                    for (i, _), v in zip(KA_PRE, pre_v):
                        vm[i] = v
                    for c in pre_cp:
                        c.wait()
                R = lambda k: P.row(k, lay)  # noqa: E731
                hb = [None, None, e["nw"].at[R("nw")], e["bias"].at[R("bias")], None, e["s1"].at[R("s1")],
                      e["s2"].at[R("s2")], e["gate"].at[R("gate")], e["w1s"].at[R("w1s")], e["w2s"].at[R("w2s")],
                      *((ka_h["tw"].at[R("tw")], ka_h["ts"].at[R("ts")]) if is_ka else (None, None)),
                      nx_h["nw2"].at[R("nw2")], nx_h["wq"].at[R("wq")], nx_h["sq"].at[R("sq")]]  # HBM stack rows
                ops = []
                for i, (v, h) in enumerate(zip(vm, hb)):
                    if v is not None:
                        assert not hbm_kind[i], f"Kernel A operand {i}: wants HBM, the parent holds it in VMEM"
                        ops.append(v)
                    elif h is not None:
                        ops.append(h if hbm_kind[i] else stage.ToVmem(h))
                    else:
                        ops.append(None)
                if splitbar:  # Kernel A's round, second half (its signal at layer entry)
                    jitter(lay, 4)
                    if ka_negctl:
                        kbad = (sum(_bitsum_any(r_) for r_ in ka_landing(scr)) != ksnap_v[0]).astype(I32)
                    pl.semaphore_wait(bar.at[3], g.n)
                if skip:
                    mk.BARRIER_SKIP[0] = True  # the program entry round covers the first layer and the cross-call case
                try:
                    with barrier(mk, bar.at[3]):
                        stage.run(kern, ops, [qkv_v, res_c[1 - j % 2]], scr, lead=(None, tab_s),
                                  scope="mk_s20_ka_copyin")
                finally:
                    mk.BARRIER_SKIP[0] = False
                jitter(lay, 3)
                if ka_negctl:
                    rn = res_c[1 - j % 2]
                    row = rn[pl.ds(0, 1), :]
                    rn[pl.ds(0, 1), :] = jnp.where(kbad > 0, row + jnp.asarray(1, row.dtype), row)
                if negctl:
                    cnt = (_bitsum(fkeep[9] if c4 else gat_v) != snap_v[0]).astype(I32)
                    rn = res_c[1 - j % 2]
                    row = rn[pl.ds(0, 1), :]
                    rn[pl.ds(0, 1), :] = jnp.where(cnt > 0, row + jnp.asarray(1, row.dtype), row)
                if borrow:  # the o_w buffer held v5's x_all until here
                    next_ow()
                for k, row in enumerate(aux_rows):  # the served aux hidden state after this layer (qkvn: the residual)
                    @pl.when(lay == row)
                    def _(k=k):
                        c = pltpu.make_async_copy(res_c[1 - j % 2], aux_out.at[k], asem.at[0])
                        c.start()
                        c.wait()

            e = ep_h

            def moe_tail():
                if tp:
                    rhook = ws_tp_tail.tp_hook(ep, ws_moe_tp.MoeRefs(e["tw1"], e["ts1"], e["tw2"], e["ts2"]), P.row("tw1", lay),
                                              x_buf=ow_v.bitcast(BF16).at[pl.ds(0, xr)] if borrow else None)
                    ka_block(functools.partial(parts.kern, routed=rhook))
                else:
                    er = P.row("w13", lay)

                    def ep_block(ring=None):
                        rhook = ep_layer.routed_hook(ep, e["w13"].at[er], e["s13"].at[er], e["w2"].at[er],
                                                    e["s2e"].at[er], e["moves"].at[er], ovl=ovl, ring=ring,
                                                    x_buf=ow_v.bitcast(BF16).at[pl.ds(0, xr)] if borrow else None)
                        ka_block(functools.partial(parts.kern, routed=rhook))
                    if "s" in ovl and epr.spec_chunks(ep.geom):
                        # knob s: the stream's weight ring opens once the attention stages closed; slot 0's first chunks
                        # go out under Kernel A's entry / AR1 / norm / router (ep_routed.spec_start, a prefetch)
                        def with_ring(w, s_, sem):
                            k = epr.spec_start(ep.geom, e["w13"].at[er], e["s13"].at[er], w, s_, sem)
                            ep_block((w, s_, sem, k))
                        pl.run_scoped(with_ring, *ep_layer.ring_shapes(ep))
                    else:
                        ep_block()

            if ka is None:
                moe_tail()
            elif ka_all:  # every program layer is a KA layer (the ws-c4 form): no EP / TP tail body
                ka_block(ka.parts.kern, kseg_scr, True)
            else:  # runtime branch on the traced layer: both MoE bodies per static j, the attention once
                kin = ka.has(lay)
                pl.when(kin)(lambda: ka_block(ka.parts.kern, kseg_scr, True))
                pl.when(jnp.logical_not(kin))(moe_tail)

            sc.close()

        def period_body(p, carry):
            for j in range(P.nl):
                layer(P.base + p * P.nl + j, j)
            return carry
        lax.fori_loop(0, P.n, period_body, 0)
        if hk is not None:
            hook.at_end(hk)
        out = [pltpu.make_async_copy(qkv_v, qkv_out, psem.at[0]), pltpu.make_async_copy(res_a, res_out, psem.at[1])]
        for c in out:
            c.start()
        for c in out:
            c.wait()

    # MKB_WS_ATT_SCOPED ("1" / "+" list of T, default off): q, k, v, iq, ik, the indexer q rows, the candidates, the
    # rotated q and the attention out are attention-only (written and read inside steps 1-13 of a layer, never remote
    # written): with it they live in a scope around those steps instead of persistent VMEM, so the MoE block's peak
    # does not hold them (same bits). The remote-written buffers (gathered index q, all-to-all in / out) stay.
    att_scoped = _onebar_on(os.environ.get("MKB_WS_ATT_SCOPED", "0"), t)
    # (c4: indexer q rows [T + q_pad, D]; the candidates slot holds the gathered block scores [T, P], read by the fused
    # stage)
    att_shapes = [pltpu.VMEM((hl, t, d), BF16), *[pltpu.VMEM((t, d), BF16)] * 4,
                  pltpu.VMEM(((t if c4 else nrows) + plan.q_pad, d), F32),
                  pltpu.VMEM((t, pps) if c4 else (nrows, 2 * topk), F32),
                  pltpu.VMEM((hl, t, d), BF16), pltpu.VMEM((t, hl * d), BF16)]
    att_p = [pltpu.VMEM((8, 128), x.dtype) for x in att_shapes] if att_scoped else att_shapes
    att_bytes = _bytes(att_shapes) if att_scoped else 0
    ow1 = o_w[0]
    staged_scratch = ([pltpu.SMEM(tuple(x.shape), x.dtype) for x in smem_tabs]
                      + [pltpu.VMEM(tuple(x.shape), x.dtype) for x in staged]
                      + [pltpu.SMEM(tuple(x.shape), I32) for x in tab_ops]
                      + [pltpu.SemaphoreType.DMA((len(smem_tabs) + n_staged + len(tab_ops) + 1,))])
    persist = [
        pltpu.VMEM((t, g.h), BF16),                        # residual ping-pong (b)
        pltpu.VMEM(tuple(qk_tab.shape[1:]), F32),          # qk_tab of the layer
        att_p[0],                                          # q
        *att_p[1:5],                                       # k, v, iq, ik
        pltpu.VMEM((8, 128) if c4 else (lanes, t, d), BF16),  # gathered index q (c4: unused stand-in)
        att_p[5],                                          # indexer q rows
        pltpu.VMEM((8, 128) if (SCORES_SCOPED or c4) else (nrows, plan.width), F32),  # gathered scores (scoped / c4:
                                                           # a stand-in; c4 gathers into the candidates slot)
        att_p[6],                                          # candidates (c4: gathered block scores)
        pltpu.VMEM((8, 128) if c4 else (lanes, t, 2 * topk), F32),  # all-to-all in (c4: unused stand-in)
        pltpu.VMEM((8, 128) if c4 else (lanes, t, 2 * topk), F32),  # all-to-all out (c4: unused stand-in)
        att_p[7],                                          # rotated q
        att_p[8],                                          # attention out
        pltpu.VMEM((8, 128) if SHARE_XA else (t, g.h), BF16),  # o_proj out (xa; SHARE_XA: a stand-in)
        pltpu.VMEM(tuple(ow1.shape), ow1.dtype),           # o_w (one layer)
        pltpu.VMEM(tuple(o_s.shape[1:]), F32),             # o_s
        pltpu.VMEM(tuple(s_table.shape), s_table.dtype),   # o_proj row-scale table
        pltpu.SemaphoreType.DMA((3,)),
        *gpart.scratch, *apart.scratch,
        pltpu.SemaphoreType.REGULAR((4,)),                 # barrier rounds: gather, all-to-all, fused, Kernel A
        *([pltpu.VMEM((tw, d), BF16)] * 3 if tw != t else []),  # the write's 16-row-padded k, v, ik
    ]
    # MKB_WS_OPROJ_AR1: the o_proj's split terms [2 T, K] e4m3 and row scales (lane-broadcast [T, 128] f32)
    oar1 = oproj_ar1_on(t)
    ocw = g.h // g.n
    assert not oar1 or (g.h % (128 * g.n) == 0 and parts.collective_id == mk.COLLECTIVE_ID), (g.h, g.n)
    oar1_scr = [pltpu.VMEM((2 * t, hl * d), jnp.float8_e4m3fn), pltpu.VMEM((t, 128), F32)] if oar1 else []
    skip = KA_BARRIER_SKIP if ka_barrier_skip is None else bool(ka_barrier_skip)
    # c4: no lane-group gather round per layer, the skip's argument (KA_BARRIER_SKIP) does not hold: Kernel A keeps
    # its round
    skip = (skip and not c4) or splitbar
    assert not splitbar or ka is None or ka_all, "split round: the EP tail or every layer KA (no mixed program)"
    ka_land_idx = ([3] + list(range(18 if ka is not None else 11, len((ka.parts if ka is not None else parts).scratch) - 8))
                   if ka_negctl else [])
    # borrow: the routed stage's gathered-rows buffer (v5 x_all / the EP stream lhs, ep_layer x_buf) in the o_w buffer
    borrow = t >= (BORROW_OW_MIN_T if tp else BORROW_OW_MIN_T_EP)
    if borrow:
        xr = ws_moe_tp.x_rows(ep.cfg) if tp else epr.x_rows(ep.geom)
        ow1_ = o_w[0]
        assert ow1_.dtype.itemsize == 1 and ow1_.shape[0] // 2 >= xr and ow1_.shape[1] == g.h, (ow1_.shape, xr)
    ka_idx = ka_remote_scratch(parts) if skip else []
    ka_pers = [parts.scratch[i] for i in ka_idx]
    # KA segment (barrier skip): its remote-written scratch must be call-lifetime too. Same AR protocol and shapes as
    # the EP's (both are Kernel A's AR1 / AR2 + qkvn): the KA layers then use the EP's persistent buffers (no extra
    # VMEM; the barrier-skip argument is the same at a kind switch, a peer's next use is still after this rank's
    # attention rounds). Otherwise the KA segment gets its own.
    kseg_idx = ka_remote_scratch(ka.parts, routed=False) if (ka is not None and skip) else []
    kseg_sig = lambda xs: [(tuple(x.shape), str(getattr(x, "dtype", x))) for x in xs]  # noqa: E731
    kseg_share = bool(kseg_idx) and kseg_sig([ka.parts.scratch[i] for i in kseg_idx]) == kseg_sig(ka_pers)
    kseg_own = [] if kseg_share else [ka.parts.scratch[i] for i in kseg_idx]
    pre_scr = ([pltpu.VMEM(tuple(stk_of[k].shape[1:]), stk_of[k].dtype) for _, k in KA_PRE]
               + [pltpu.SemaphoreType.DMA((len(KA_PRE),))]) if ka_pre else []
    scratch = staged_scratch + persist + list(fused_bufs) + [pltpu.SemaphoreType.DMA((1,))] + pre_scr + fused_pers + ka_pers + kseg_own + dbg_scr
    scratch += [pltpu.SMEM(tuple(plan.atable.shape), plan.atable.dtype), pltpu.SemaphoreType.DMA((1,))] if tsmem else []
    scratch += oar1_scr
    scratch += list(hook.scratch) if hook is not None else []
    persist_bytes = (_bytes(staged) + _bytes(persist) + _bytes(ka_pers) + _bytes(kseg_own) + _bytes(fused_pers)
                     + _bytes(oar1_scr)
                     + sum(_bytes([stk_of[k][0]]) for _, k in KA_PRE) * bool(ka_pre))
    idx_bytes = idx_scr_bytes + prod(idx_out.shape) * 4 + (
        (nrows * plan.width * 4 + cp["vmem_bytes"]) if (SCORES_SCOPED and not c4) else 0)
    if os.environ.get("MKB_WS_VMEM_DEBUG") == "1":
        big = sorted(((_bytes([x]), getattr(x, "shape", None), str(getattr(x, "dtype", ""))) for x in scratch),
                     key=lambda z: -z[0])[:14]
        print(f"WS_VMEM t{t} persist {persist_bytes / 2**20:.2f} MiB idx {idx_bytes / 2**20:.2f} fused "
              f"{max(f.vmem_limit for f in fps.values()) / 2**20:.2f} cand {cp['vmem_bytes'] / 2**20:.2f} "
              f"ka {(ep.vmem_scoped if tp else 0) / 2**20:.2f} ka_used {parts.vmem_used / 2**20:.2f} "
              f"kseg {(ka.parts.vmem_used / 2**20 if ka is not None else 0):.2f} kseg_share {kseg_share} "
              f"moe {ws_moe_tp.moe_bytes(ep.cfg) if tp else None}", flush=True)
        for b_, sh, dt in big:
            print(f"WS_VMEM   {b_ / 2**20:.2f} MiB {sh} {dt}", flush=True)
    ka_bytes = ep.vmem_scoped if tp else parts.vmem_used + ep.sparts["vmem_bytes"]
    if borrow:  # the gathered rows live in the o_w buffer
        ka_bytes -= ws_moe_tp.moe_bytes(ep.cfg)["y_all"] if tp else xr * g.h * 2
    if ka is not None:  # the two MoE bodies are separate scopes: the program needs the larger
        ka_bytes = max(ka_bytes, ka.parts.vmem_used)
    vmem = persist_bytes + max(att_bytes + max(idx_bytes, max(f.vmem_limit for f in fps.values()), cp["vmem_bytes"]),
                               ka_bytes) + (8 << 20)
    if os.environ.get("MKB_WS_VMEM_DEBUG") == "1":
        print(f"WS_VMEM_LIMIT t{t} need {vmem / 2**20:.2f} MiB limit {min(vmem, VMEM_CAP) / 2**20:.2f} MiB "
              f"oproj_ar1 {oar1} ar1_extra {_bytes(oar1_scr) / 2**10:.1f} KiB", flush=True)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    t_out = [jax.ShapeDtypeStruct((t, nq), BF16), jax.ShapeDtypeStruct((t, g.h), BF16)]
    if alias:
        t_out += [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (kv_st, idx_st, sc_st)]
    if aux_rows:
        t_out.append(jax.ShapeDtypeStruct((len(aux_rows), t, g.h), BF16))
    n_tout = len(t_out)
    t_out += [jax.ShapeDtypeStruct(hk_ops[i].shape, hk_ops[i].dtype) for i in hk_alias]
    aliases = {cache_at + i: 2 + i for i in range(3)} if alias else {}
    aliases.update({1 + n_main + i: n_tout + k for k, i in enumerate(hk_alias)})
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(1,), in_specs=[anyspec] * len(any_ops),
            out_specs=[anyspec] * len(t_out), scratch_shapes=scratch),
        out_shape=t_out,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(collective_id=None if interpret else parts.collective_id,
                                             vmem_limit_bytes=min(vmem, VMEM_CAP),
                                             disable_bounds_checks=True),
        # Kernel A's barrier rounds signal remote devices: the TPU-semantic interpreter (the discharge one has no
        # remote signal)
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"mkb_ws_period-t{t}-l{P.layers}",
    )
    res = call(me_op, *any_ops)
    caches = list(res[2:5]) if alias else [kv_st, idx_st, sc_st]
    return (res[0], res[1], *caches, *((res[n_tout - 1],) if aux_rows else ()), *res[n_tout:])

