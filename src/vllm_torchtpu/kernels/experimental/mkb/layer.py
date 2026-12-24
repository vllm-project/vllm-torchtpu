# SPDX-License-Identifier: Apache-2.0
"""MKB S1: one full Kernel A decode layer in one gridless call, per TP rank under the 1-D TP mesh.

  qkv_in -> qk_norm_rope -> fp4 KV/index write (write-through) -> index_q rotate -> indexer (gridless loop)
  -> score-row gather -> q rotate -> fused DCP attention -> o_proj (split e4m3) -> Kernel A (AR1, norm, router,
  shared + routed experts, AR2, next layer's add + norm + qkv)  -> (next qkv, residual)

Every stage is the served kernel body through stage.run except the two rotations and o_proj (new in-kernel
arithmetic, WS3 owns their TPU-bitwise check). Layer-invariant metadata comes from the XLA step prologue (StepPlan,
DESIGN.md "WS2 step-prologue contract"). T % 16 == 0 (the fp4 write path; T8 = WS later).

Operand groups (all HBM / ANY unless noted; SMEM = scalar prefetch):
  SMEM:  run tables (num_runs[1], run_page/lo/hi/tok0[max_runs]), indexer work/tile_info/seq_pages/nwork, col[T], fused sp[7]
  act:   qkv_in [T, nq] bf16, residual [T, H] bf16
  attn:  cos_sin [T, 64] bf16, qk_table [11, 128] f32, partner [128,128] bf16, factors [2,64,128] bf16,
         kv / index / scale caches (written in place), table i32[S*P], words i32[T,3], pos i32[1,128]
  oproj: o_w e4m3 [Hl*D, H], o_s f32 [1, H]
  ka:    norm_w, bias, sh_s1, sh_s2 (VMEM-staged), gate_w, sh_w1, sh_w2, tw, ts (HBM), nw2, wq (HBM), sq
"""

import contextlib
import dataclasses
import functools
from math import prod as np_prod

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, oproj_stage, rotate_stage, stage
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

F32, BF16, E4M3 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
_E4M3_MAX, _SPLIT_LO = 448.0, 16.0


# ---- new in-kernel arithmetic (WS3 validates TPU bits; served references in the docstrings) ----

# WS3 stages (TPU-bitwise): the rotation, and o_proj with the served XLA row scale from a lookup table (XLA:TPU's
# exp2 / log2 are inexact for some inputs; the table is built on device at load, never constant-folded).
rotate_rows = rotate_stage.rotate_rows
oproj_split = oproj_stage.oproj_split


# ---- geometry ----

@dataclasses.dataclass(frozen=True)
class LayerGeom:
    t: int                 # decode rows (T)
    h: int = 6144
    nq_heads: int = 8      # per-rank query heads
    d: int = 128
    rotary: int = 64
    nq: int = 1536         # qkv width per rank (q 1024 + k, v, iq, ik)
    eps: float = 1e-6
    q_pad: int = 512       # indexer query-row padding (StepPlan / cfg)
    max_tiles: int = 62
    pages_per_seq: int = 4096
    max_runs: int = 16
    e: int = 128           # routed experts
    oproj_mode: str = "value"  # value: whole weight loaded as a value | ref: weight ref, per-column-tile loads | stage
    oproj_ntile: int = 1
    oproj_at: str = "idx"  # when the o_proj weight DMAs start: entry | idx (after the indexer; default, mkb_overlap.md) | late
    is2: int = 768         # shared expert gate|up scale width per rank (2 * is_)
    # Indexer q rows: True = f32 of the bf16-rounded rotation (rotate_rows); False = the f32 rotation without the
    # bf16 rounding, as XLA:TPU computes the served pad(rotate_queries(index_q).astype(f32)) when its excess-precision
    # simplification drops the f32 -> bf16 -> f32 convert pair (mkb_bitwise.md).
    iq_round: bool = True
    # Kernel A weights (router gate, shared w1 / w2, next layer's qkv wq; ~18 MB at c16) prestaged by the parent:
    # "" = Kernel A DMAs them itself (wdma_at, from its entry); "entry" / "idx" = the parent starts the DMAs at layer
    # entry / after the indexer into its own VMEM and Kernel A only waits them (mega_moe.PRESTAGE). Kernel A only.
    ka_prestage: str = ""
    # Kernel A / EP segments: "" (flat), the two-level protocol ("full" | "ag") or an rh form ("rh" = "rh_bf16@2",
    # "rh_<bf16|i8|i8rs>[@parts]") of both in-kernel all-reduces (mega_moe kernel hier; the qkvn epilogue then
    # consumes the chunks in the protocol's landing order). Non-empty: the call takes the SMEM ar_tab operand
    # (tp_all_reduce_hier / tp_all_reduce_rh.layout_table) after l0.
    moe_hier: str = ""
    # Indexer stage options (indexer_loop.decode_options of the served DECODE_OPT, as sorted (name, value) items;
    # () = SERVED_V3_OPTIONS, the c16 tiles). The caller's idx_scratch must use the same pages per step / slots.
    idx_opts: tuple = ()
    # Candidates form of the fused attention (the served c4 decode chain: OPT without "cs"): () = the "cs" form (the
    # fused stage takes the block scores and picks this rank's top-k in-call, between its barrier signal and wait);
    # else cands_config(...) items: a candidates stage (msa_dcp.decode_candidates_parts, the served separate
    # candidates call's body) picks them from the gathered scores into VMEM, and the fused stage, built without
    # from_scores (fused_attend_and_merge on [T, 2 * topk] candidates), takes them as the served call does.
    cands: tuple = ()
    # o_proj row-scale mode (oproj_stage.oproj_split scale=): None = its default ("table"); a ws program passes the
    # bucket's served form (oproj_stage.kernel_scale), so the per-layer c4 reference of ws_period_call(attn="c4")
    # takes the same o_proj.
    oproj_scale: str | None = None


def cands_config(*, num_rows, num_cols, block_size, topk, init_blocks, local_blocks, dcp, depth):
    """LayerGeom.cands of the candidates form: the served `msa_dcp.candidates_dcp` decode call's statics (its
    decode_candidates_packed default pair, 2)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    if not msa_dcp.slot_candidates_supported(num_cols, topk, depth):
        raise ValueError(f"cands: the slot candidates call does not take {num_cols} columns / topk {topk} / "
                         f"depth {depth} (served picks with local_candidates there)")
    if num_rows > msa_dcp._SLOT_ROWS:
        raise ValueError(f"cands: one {msa_dcp._SLOT_ROWS}-row block at most, got {num_rows}")
    return tuple(sorted(dict(num_rows=int(num_rows), num_cols=int(num_cols), block_size=int(block_size),
                             topk=int(topk), init_blocks=int(init_blocks), local_blocks=int(local_blocks),
                             dcp=int(dcp), depth=int(depth), pair=2).items()))


def fused_parts_for(dr, kv, sc, sl, bt, cu, hadamard, *, t, hq, d, axis, sm_scale, topk, from_scores, cands,
                    interpret=False, dcp=2):
    """One layer's fused-attention FusedParts and the LayerGeom.cands of its form. cands False: the "cs" form
    (fused_attend_and_merge from_scores on [T, 1, P] block scores); True: the served c4 candidates form (the fused
    call on [T, 2 * topk] candidates, no from_scores) plus the candidates stage's statics. sc: the scale cache with
    its static row0 (msa_fp4.with_row0). The operands only carry shapes (parts=True)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa
    pps = bt.shape[0] // sl.shape[0]
    fs = dict(from_scores)
    q0 = jnp.zeros((hq, t, d), BF16)
    if not cands:
        fp = msa_dcp_fused.fused_attend_and_merge(
            dr, q0, kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu, sc, hadamard, axis=axis, dcp=dcp, sm_scale=sm_scale,
            topk=topk, from_scores=fs, parts=True, interpret=interpret)
        return fp, ()
    if msa_dcp_fused.takes_parts(t):
        raise NotImplementedError("cands: the fused call on candidate parts (OPT ip) is not an MKB form")
    fp = msa_dcp_fused.fused_attend_and_merge(
        dr, q0, kv, jnp.zeros((t, 2 * topk), F32), sl, bt, cu, sc, hadamard, axis=axis, dcp=dcp, sm_scale=sm_scale,
        topk=topk, parts=True, interpret=interpret)
    cc = cands_config(num_rows=t, num_cols=pps, block_size=msa.page_size(kv), topk=topk,
                      init_blocks=fs["init_blocks"], local_blocks=fs["local_blocks"], dcp=dcp, depth=fs["depth"])
    return fp, cc


def cands_parts(cands: tuple):
    """(kernel, scratch) of the candidates stage (LayerGeom.cands)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    kw = dict(cands)
    parts = msa_dcp.decode_candidates_parts(kw.pop("num_rows"), kw.pop("num_cols"), **kw)
    return parts["kern"], parts["scratch"]


@contextlib.contextmanager
def barrier(module, sem):
    """Trace a stage of `module` (mega_moe.kernel / msa_dcp_fused) with its barrier round on `sem`, a REGULAR
    semaphore of the parent's scratch (the same address on every rank) owned by that stage alone. The call's one
    barrier semaphore would be shared by every stage, and barrier counts are fungible: a peer already in a later
    stage could satisfy this stage's wait while this rank's scratch for the peer's sends is not yet live."""
    module.BARRIER_OVERRIDE[0] = sem
    try:
        yield
    finally:
        module.BARRIER_OVERRIDE[0] = None


def _sylvester(n, dtype):
    return msa_dcp_fused._sylvester(n, dtype)


def write_rows(t):
    """Rows of the fp4 write: the served _fp4_kernel path takes T % 16 == 0; other T (8, 24) write a 16-row-padded
    batch whose padding rows have page -1 (token_runs drops them), so the same kernel and cache bytes."""
    return -(-t // 16) * 16


def padded_write_plan(pages, slots, num_pages, max_num_seqs, page_size=128):
    """Run tables of the padded write (layer-invariant, once per step): pages / slots padded to write_rows(T) with
    page -1. Returns (max_runs, (num_runs[1], run_page, run_lo, run_hi, run_tok0), pages_p, slots_p)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_write
    t = pages.shape[0]
    tw = write_rows(t)
    pages_p = jnp.pad(pages.astype(jnp.int32), (0, tw - t), constant_values=-1)
    slots_p = jnp.pad(slots.astype(jnp.int32), (0, tw - t))
    max_runs = msa_write.max_write_runs(tw, max_num_seqs, page_size)
    num_runs, *tables = msa_write.token_runs(pages_p, slots_p, num_pages, max_runs)
    return max_runs, (jnp.reshape(num_runs, (1,)).astype(jnp.int32), *tables), pages_p, slots_p


PER_LAYER = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s", "norm_w", "bias", "s1", "s2", "w1", "w2",
             "nw2", "wq", "sq", "gate_w")
SHARED = ("qkv", "res", "cos_sin", "partner", "factors", "table", "words", "pos", "mask", "s_table")
# Read only by Kernel A / MKB: stacked over the KA layers, indexed by the call's layer scalar (SMEM) + the static
# offset of each unrolled layer, so one compiled kernel serves every layer. (The bf16 router copy gate_w is also
# read by the served XLA router at T > 32 / prefill, so it stays per-layer: an XLA dot on a stack slice copies.)
STACKED = ("tw", "ts")
# EP layers (layers_call(moe=ep_layer.EpMoe), WS5): router gate (f32) / bias / replica-moves copies stacked over the
# EP layers (row = EP-layer index; DESIGN.md "Allowed MKB-only copies"), the expert weights on the [57, ...] MoE
# stacks (row = EP-layer index + moe.moe_offset); the bias and the per-layer gate_w leave PER_LAYER.
EP_PER_LAYER = tuple(x for x in PER_LAYER if x not in ("bias", "gate_w"))
EP_STACKED = ("ep_gate", "ep_bias", "ep_w13", "ep_s13", "ep_w2", "ep_s2", "ep_rx_moves")


# Per-layer groups that may instead come as [L, ...] stacks (row = the call's l0 + i), when every consumer of the
# group indexes the stack (WS8: o_proj, then the shared expert; qkv's wq and the router stay per-layer).
STACKABLE = ("o_w", "o_s", "w1", "w2", "s1", "s2", "qk_tab", "norm_w", "nw2", "kv", "idx", "sc")
# (kv / idx / sc: the layer-major KV stacks, TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: kv / index row = decoder layer, the
# scale stack one page row per `share` layers, stack_offset (1, add, share).)
KV_NAMES = ("kv", "idx", "sc")
# (qk_tab / norm_w / nw2 from ea's norm_hoist stacks: qk f32[60, 11, 128] row = decoder layer; the 6144 norms
# f32[121, 6144] with row 2 l = input_layernorm(l), 2 l + 1 = post_attention_layernorm(l), 120 = final norm, Gemma +1
# folded: norm_w(l) = row 2 l + 1, nw2(l) = row 2 (l + 1); stack_offset (mul, add) maps them.)


# Tier A (attention-only, DESIGN.md "Tier A contract"): layers_call(moe=ATTN) ends after o_proj; the served MoE op
# consumes the o_proj partial. Per-layer operands: the attention + o_proj groups only.
ATTN = "attn"
ATTN_PER_LAYER = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s")
# DCP 4 attention-only (c48 / c56, S4; default off: only a caller passing moe=ATTN_DCP4 takes it): one layer's
# attention + o_proj by mkb.dcp4_layer.attn_layer (the KV gather over the 4-rank lane, the folded two-head indexer,
# the DCP 4 stage), output the o_proj partial [T, H] that ep_layer.ep_moe(xa, ...) / EpMoe takes. Called as
# layers_call(geom, 1, moe=ATTN_DCP4, dcp4=dict(plan=..., meta=..., operands..., row0=...)); geom: a
# dcp4_layer.Dcp4Geom.
ATTN_DCP4 = "attn_dcp4"


def operand_groups(moe=None, stack=(), unstack=()):
    """(PER_LAYER names, STACKED names) of a layers_call segment: Kernel A (moe None), EP (moe an EpMoe) or
    attention-only (moe ATTN), with the `stack` subset of STACKABLE moved from the per-layer operands to the stacked
    ones, and the `unstack` subset of STACKED / EP_STACKED moved the other way (appended to the per-layer names, in
    their stacked order): each layer of the call then reads its own [1-layer] ref, no stack needed (nl > 1 on
    per-layer weights, e.g. before the restacked layout exists)."""
    assert set(stack) <= set(STACKABLE), stack
    if moe == ATTN:
        assert set(stack) <= {"o_w", "o_s", "qk_tab", *KV_NAMES}, stack
        assert not unstack, unstack
        per, stk = ATTN_PER_LAYER, ()
    else:
        per, stk = (PER_LAYER, STACKED) if moe is None else (EP_PER_LAYER, EP_STACKED)
    assert set(unstack) <= set(stk), (unstack, stk)
    unstack = tuple(x for x in stk if x in unstack)
    return (tuple(x for x in per if x not in stack) + unstack,
            tuple(x for x in stk if x not in unstack) + tuple(stack))
# layers_call(debug=True) extra outputs: rope q [Hl,T,D], k, v, index q, index k [T,D], indexer q rows f32 [T+pad,D],
# gathered scores f32 [T,P], fused attention out [T,Hl*D], o_proj partial [T,H].
DEBUG_OUTPUTS = ("q", "k", "v", "iq", "ik", "qrows", "scores", "attn", "xa")


def layer_call(geom, *, write_parts, fused_parts, ka_parts, idx_scratch, interpret=False, me=None):
    """One KA layer (S1): layers_call with nl = 1."""
    return layers_call(geom, 1, write_parts=[write_parts], fused_parts=[fused_parts], ka_parts=ka_parts,
                       idx_scratch=idx_scratch, interpret=interpret, me=me)


def layers_call(geom, nl, *, write_parts=None, fused_parts=None, ka_parts=None, idx_scratch=None, interpret=False,
                me=None, debug=False, probe=frozenset(), moe=None, stack=(), stack_offset=None, qkvn=True, unstack=(),
                dcp4=None, alias_caches=()):
    """nl consecutive KA layers in one call (S2), statically unrolled: the per-layer weights of the XLA-consumed
    groups stay separate operands (no stack + originals), the Kernel A expert slices come stacked [nl, ...] and are
    read with .at[l]. write_parts / fused_parts: one per layer (their static scale row0 = 2 * (layer % 4)); the
    stages' bodies are the same otherwise. Operands: SMEM plan + the first layer's index l0 i32[1] into the stacks,
    then SHARED, nl x PER_LAYER, STACKED; outputs
    (qkv for the layer after the last, residual). The carry (qkv, residual) stays in VMEM between layers.
    debug (bitwise localization only): also output the last layer's stage intermediates, DEBUG_OUTPUTS.
    moe (EP segment, layers 31-59): an ep_layer.EpMoe; step 7 runs its Kernel A parts with the EP routed experts
    (ka_parts is unused) and the operand groups are operand_groups(moe).
    stack_offset: static row map per stacked group, {name: off or (mul, add[, div])}: layer i of the call reads
    row l0 + i + off (or (mul * (l0 + i) + add) // div: the norm_hoist stack's two rows per layer, the KV scale
    stack's one page row per `share` layers). The
    stacks live in different row spaces (the o_proj / shared stacks over every decoder layer, the KA / EP copies
    over their segment, the EP experts over the MoE layers); l0 is the segment's own row, the offsets map it.
    unstack: names of STACKED / EP_STACKED passed per layer instead (operand_groups): layer i reads its own ref,
    picked statically, so nl > 1 needs no stack for them.
    moe=ATTN_DCP4 (c48 / c56 DCP 4 attention-only, default off): dcp4 = dcp4_layer.attn_layer's arguments (plan,
    meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, me, dcp_rank, row0, [alias_caches]); returns its outputs
    (xa [T, H], kv, idx, sc[, debug outputs]) instead of a pallas_call.
    alias_caches: () or the (kv, idx, sc) operands' abstract values (attention-only, nl = 1, per-layer caches; for the
    CPU interpreter, which loses a write-through into a plain operand): the caches aliased in -> out and returned
    last, the body writing the output refs (the per-layer c4 reference of ws_period_call(attn="c4"))."""
    if moe == ATTN_DCP4:
        from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer
        assert nl == 1 and dcp4 is not None and not probe and not stack and not unstack, \
            "ATTN_DCP4: one layer per call (the MoE runs between calls), its operands in dcp4="
        kw = dict(dcp4)
        args = [kw.pop(n) for n in ("plan", "meta", "qkv", "cos_sin", "qk_tab", "kv", "idx", "sc", "o_w", "o_s", "me",
                                    "dcp_rank")]
        return dcp4_layer.attn_layer(*args, geom=geom, interpret=interpret, debug=debug, **kw)
    off = dict(stack_offset or {})
    attn = moe == ATTN
    moe_hier = bool(geom.moe_hier) and not attn
    assert not geom.moe_hier or geom.moe_hier in ("full", "ag") or mk.rh_form(geom.moe_hier), geom.moe_hier
    has_tab = moe_hier
    assert not attn or nl == 1, "attention-only: one layer per call (the served MoE runs between calls)"
    # qkvn=False (nl = 1, a segment's last layer before an XLA front; ka_parts / moe built with nq = 0): the call
    # returns (MoE out after the second all-reduce [T, H], residual) instead of (next qkv, residual).
    assert qkvn or nl == 1, "qkvn=False: one layer per call"
    per_names, stacked_names = operand_groups(moe, stack, unstack)
    assert not alias_caches or (attn and nl == 1 and not set(KV_NAMES) & set(stack)), \
        "alias_caches: attention-only, one layer, per-layer caches"
    if moe is not None and not attn:
        from vllm_torchtpu.kernels.experimental.mkb import ep_layer
        ka_parts = moe.ka_parts
    g = geom
    t, h, d, hl = g.t, g.h, g.d, g.nq_heads
    n_sp_write, n_sp_idx = 5, 4
    n_fused_sp = fused_parts[0].num_sp
    tw = int(write_parts[0]["inputs"][0].shape[0])  # write rows (16-padded for T8 / T24, see write_rows)
    assert tw == write_rows(t), (tw, t)
    assert len(write_parts) == nl and len(fused_parts) == nl, (len(write_parts), len(fused_parts), nl)
    pre = g.ka_prestage if (moe is None and not attn and qkvn) else ""  # prestage needs the qkvn wq slot
    assert pre in ("", "entry", "idx"), pre
    ka_scratch = ka_parts.scratch if ka_parts is not None else ()
    pre_specs, pre_bytes = [], 0
    if pre:  # KA's own weight scratch (qkvn wq at 1; wdma gate / w1 / w2 ahead of its 4 + 1 DMA semaphores)
        ksc = list(ka_scratch)
        pre_idx = (len(ksc) - 8, len(ksc) - 7, len(ksc) - 6, 1)
        pre_specs = [ksc[i] for i in pre_idx]
        exp = [(g.e, h), (h, g.is2), (g.is2 // 2, h), (h, g.nq)]
        assert [tuple(x.shape) for x in pre_specs] == exp, ([x.shape for x in pre_specs], exp)
        for i in pre_idx:
            ksc[i] = pltpu.VMEM((8, 128), BF16)  # unused stand-in (the body takes the parent's refs)
        ka_scratch = tuple(ksc)
        pre_bytes = sum(int(np_prod(x.shape)) * jnp.dtype(x.dtype).itemsize for x in pre_specs)

    cand_kern, cand_scr, cand_topk = None, (), 0
    if g.cands:
        ck = dict(g.cands)
        cand_topk = ck["topk"]
        assert ck["num_rows"] == t and ck["num_cols"] == g.pages_per_seq, (ck, t, g.pages_per_seq)
        cand_kern, cand_scr = cands_parts(g.cands)
        for fp_ in fused_parts:  # the fused stage of the candidates form: built without from_scores
            assert "from_scores" not in fp_.kern.keywords and fp_.kern.keywords.get("topk") == cand_topk, \
                "cands: fused parts must be fused_attend_and_merge(parts=True) on [T, 2 * topk] candidates"
            assert len(fp_.in_specs) == 6, ("cands: q, candidates, words, table, kv, scales", len(fp_.in_specs))
    else:
        for fp_ in fused_parts:
            assert "from_scores" in fp_.kern.keywords, "cs form: fused parts built with from_scores (or set cands)"

    # The CPU interpreter loses the grid context inside run_scoped, and the fused body reads pl.program_id: there its
    # scratch is the parent's (stage.run bufs; one set, the layers' fused parts share their shapes).
    fused_bufs = stage.shapes([], [], fused_parts[0].scratch) if interpret else []
    if fused_bufs:
        sig = lambda xs: [(tuple(getattr(x, "shape", ())), str(getattr(x, "dtype", x))) for x in xs]  # noqa: E731
        assert all(sig(f.scratch) == sig(fused_parts[0].scratch) for f in fused_parts), "fused scratch shapes differ"

    def parent(*refs):
        it = iter(refs)
        take = lambda n: [next(it) for _ in range(n)]  # noqa: E731
        me_ref = next(it) if me is not None else None
        wr_sp = take(n_sp_write)
        work_s, tinfo_s, spages_s, nwork_s = take(n_sp_idx)
        (col_s,) = take(1)
        fsp = take(n_fused_sp)
        (l0_s,) = take(1)
        ar_tab = next(it) if has_tab else None
        (qkv_in, res_in, cos_sin, partner, factors, table, words, pos, mask_hbm, s_table) = take(len(SHARED))
        per = [dict(zip(per_names, take(len(per_names)))) for _ in range(nl)]
        stk = dict(zip(stacked_names, take(len(stacked_names))))

        def sref(n, li, row):  # a STACKED / EP_STACKED group's ref for layer li: its own operand if unstacked
            return per[li][n] if n in unstack else stk[n].at[row]
        for li in range(nl):  # stacked per-layer groups: this layer's row of the stack
            for n in stack:
                o = off.get(n, 0)
                mul, add, div = (tuple(o) + (1,))[:3] if isinstance(o, tuple) else (1, o, 1)
                row = mul * (l0_s[0] + li) + add
                if div != 1:  # e.g. the KV scale stack: one page row per `share` layers
                    row = row // div
                # [L, X] vector stacks (o_s / s1 / s2 as the layout stores them) keep the [1, X] row shape
                # the per-layer operand has; [L, 1, X] / weight stacks drop the leading dim.
                per[li][n] = stk[n].at[pl.ds(row, 1)] if len(stk[n].shape) == 2 else stk[n].at[row]
        qkv_out, res_out = take(2)
        dbg_out = take(len(DEBUG_OUTPUTS)) if debug else []
        if alias_caches:  # the aliased outputs are the caches the body reads and writes
            per[0].update(zip(KV_NAMES, take(len(KV_NAMES))))
        (q_v, k_v, v_v, iq_v, ik_v, qrot_v, qrows_v, scores_v, attn_v, xa_v, res_v, qkv_c, res_n, sem,
         bar, ow_v, os_v, tab_v, psem) = take(19)
        # small operands staged up front (persistent VMEM): step-shared ones once per call, per-layer ones at layer
        # entry, all in flight together and waited right before first use (stage.ToVmem would copy each one
        # serially at its stage's entry, on the critical path).
        (cs_v, pa_v, fa_v, wo_v, po_v, mk_v, qt_v, nw_v, bi_v, s1_v, s2_v, n2_v, sq_v, ssem) = take(14)
        kp_v, vp_v, ikp_v = take(3) if tw != t else (None, None, None)
        if pre:
            kg_v, kw1_v, kw2_v, kwq_v, ksem = take(5)
        mo_v = None if qkvn else next(it)
        cand_v = next(it) if g.cands else None
        fbufs = take(len(fused_bufs)) if fused_bufs else None
        shared_cp = [pltpu.make_async_copy(src, dst, ssem.at[i]) for i, (src, dst) in enumerate(
            ((cos_sin, cs_v), (partner, pa_v), (factors, fa_v), (words, wo_v), (pos, po_v), (mask_hbm, mk_v)))]
        for c in shared_cp:
            c.start()

        def cp(src, dst, i=0):
            c = pltpu.make_async_copy(src, dst, sem.at[i]); c.start(); c.wait()

        # carry in: both copies in flight together; qkv waited before rope, the residual before its first reader
        carry_in = [pltpu.make_async_copy(res_in, res_v, sem.at[0]), pltpu.make_async_copy(qkv_in, qkv_c, sem.at[1])]
        for c in carry_in:
            c.start()
        carry_in[1].wait()
        res_waited = False
        hmat = _sylvester(d, BF16)
        for li in range(nl):
            w = per[li]
            wp, fp = write_parts[li], fused_parts[li]
            # o_proj weight / scale / row-scale table: start at layer entry, ride under the attention stages
            # (served XLA overlaps them with the previous calls; on MKB's critical path they cost ~2-4 us).
            # a replicated / heads-fold o_proj weight [blocks, K/TP, N] (sp_o_proj): this rank's block 0
            o_w = w["o_w"].at[0] if len(w["o_w"].shape) == 3 else w["o_w"]
            pf = [pltpu.make_async_copy(src, dst, psem.at[i]) for i, (src, dst) in
                  enumerate(((o_w, ow_v), (w["o_s"], os_v), (s_table, tab_v)))]
            pf_on = "oproj" not in probe
            if pf_on and g.oproj_at == "entry":
                for c in pf:
                    c.start()
            if pre:  # Kernel A's weights for this layer, into the parent's VMEM (waited inside Kernel A)
                kcp = [pltpu.make_async_copy(src, dst, ksem.at[i]) for i, (src, dst) in enumerate(
                    ((w["gate_w"], kg_v), (w["w1"], kw1_v), (w["w2"], kw2_v), (w["wq"], kwq_v)))]
                if pre == "entry":
                    for c in kcp:
                        c.start()
            layer_cp = [pltpu.make_async_copy(src, dst, ssem.at[6 + i]) for i, (src, dst) in enumerate(
                ((w["qk_tab"], qt_v),) if attn else ((w["qk_tab"], qt_v), (w["norm_w"], nw_v),
                 (w["bias"] if moe is None else sref("ep_bias", li, l0_s[0] + li), bi_v), (w["s1"], s1_v), (w["s2"], s2_v),
                 (w["nw2"], n2_v), (w["sq"], sq_v)))]
            for c in layer_cp:
                c.start()
            if li == 0:
                for c in shared_cp[:3]:  # cos_sin, partner, factors: rope
                    c.wait()
            layer_cp[0].wait()  # qk table
            if me_ref is not None:
                fp.kern.keywords["axis"].me_ref = me_ref
            # 1. qk_norm_rope
            rope = functools.partial(qnr._kernel, num_heads=hl, num_kv_heads=1, head_dim=d, rotary_dim=g.rotary,
                                     eps=g.eps, q_head_major=True, rotate_q=False)
            # Timing arms ("probe") replace a removed stage's outputs with valid stand-ins of the same magnitude
            # (raw qkv slices, zeros): stale VMEM would change the data-dependent work downstream (page selection,
            # expert routing -> expert weight DMA) and misattribute its cost (agent A, j-9a55c9ae).
            if "rope" not in probe:
              stage.run(rope, [qkv_c, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
            else:
                for i in range(hl):
                    q_v[i] = qkv_c[:, pl.ds(i * d, d)]
                for j, ref in enumerate((k_v, v_v, iq_v, ik_v)):
                    ref[...] = qkv_c[:, pl.ds((hl + j) * d, d)]
            # 2. fp4 write, write-through
            if "write" not in probe:
              if tw == t:
                wk = (k_v, v_v, ik_v)
              else:
                for src, dst in ((k_v, kp_v), (v_v, vp_v), (ik_v, ikp_v)):
                    dst[...] = jnp.zeros(dst.shape, BF16)
                    dst[pl.ds(0, t), :] = src[...]
                wk = (kp_v, vp_v, ikp_v)
              stage.run(wp["kern"], [*wk, w["kv"], w["idx"], w["sc"]], [w["kv"], w["idx"], w["sc"]],
                        wp["scratch"], lead=tuple(wr_sp))
            # 3. rotations
            qrows_v[...] = jnp.zeros(qrows_v.shape, F32)
            if "rot" in probe:
                qrows_v[pl.ds(0, t), :] = iq_v[...].astype(F32)
                for i in range(hl):
                    qrot_v[i] = q_v[i]
            elif g.iq_round:
                qrows_v[pl.ds(0, t), :] = rotate_rows(iq_v[...], hmat).astype(F32)
            else:
                qrows_v[pl.ds(0, t), :] = jnp.dot(iq_v[...], hmat, preferred_element_type=F32) * (1.0 / d)
            for i in range(hl if "rot" not in probe else 0):
                qrot_v[i] = rotate_rows(q_v[i], hmat)

            # 4. indexer + score-row gather
            def idx_region(out_v, *scr, idx_c=w["idx"]):
                indexer_loop.block_scores_loop_body(work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_c, table,
                                                    out_v, *scr, **dict(g.idx_opts))

                def row(i, c):
                    scores_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                    return c
                lax.fori_loop(0, t, row, 0)
            if "idx" not in probe:
                pl.run_scoped(idx_region, pltpu.VMEM((g.max_tiles * 8, g.pages_per_seq), F32), *idx_scratch)
            else:
                scores_v[...] = jnp.zeros(scores_v.shape, F32)
            if pf_on and g.oproj_at == "idx":
                for c in pf:
                    c.start()
            if pre == "idx":
                for c in kcp:
                    c.start()
            # 4b. candidates form: this rank's top-k from the scores (the served separate candidates call's body)
            if g.cands:
                if li == 0:
                    for c in shared_cp[3:5]:  # words, pos
                        c.wait()
                if "cands" not in probe:
                    stage.run(cand_kern, [po_v, scores_v], [cand_v], cand_scr, lead=(fsp[0].at[pl.ds(0, 1)],))
                else:  # timing arm: a valid stand-in (every pick (-inf, -1): no block attended)
                    cand_v[...] = jnp.zeros(cand_v.shape, F32)
            # 5. fused DCP attention
            with barrier(msa_dcp_fused, bar.at[0]):
              if "fused" not in probe:
                if li == 0 and not g.cands:
                    for c in shared_cp[3:5]:  # words, pos
                        c.wait()
                if g.cands:  # the served candidates form: q, candidates, words, table, kv, scales
                    fops = [qrot_v, cand_v, wo_v, table, w["kv"], w["sc"]]
                else:  # "cs": the block scores and the padded positions in, the pick in-call
                    fops = [qrot_v, scores_v, wo_v, po_v, table, w["kv"], w["sc"]]
                stage.run(fp.kern, fops, [attn_v], fp.scratch, lead=tuple(fsp), bufs=fbufs)
              else:
                attn_v[...] = jnp.zeros(attn_v.shape, BF16)

            # 6. o_proj (weights prefetched at layer entry)
            if pf_on:
                if g.oproj_at == "late":
                    for c in pf:
                        c.start()
                for c in pf:
                    c.wait()
                if "oproj_dot" not in probe:  # timing arm: keep the weight DMA, drop the matmul
                    # oproj_zero (timing arm): the matmul on zeros, not on the fused stage's output
                    x_in = jnp.zeros(attn_v.shape, BF16) if "oproj_zero" in probe else attn_v[...]
                    if g.oproj_mode == "value":
                        xa_v[...] = oproj_split(x_in, ow_v[...], os_v[...], tab_v[...], scale=g.oproj_scale,
                                                ntile=g.oproj_ntile)
                    elif g.oproj_mode == "ref":  # each column tile loads only its slice of the weight
                        xa_v[...] = oproj_split(x_in, ow_v, os_v[...], tab_v[...], scale=g.oproj_scale,
                                                ntile=g.oproj_ntile)
                    else:  # "stage": the standalone stage body (~1 us measured alone)
                        oproj_stage.oproj_body(attn_v, ow_v, os_v, tab_v, xa_v, ntile=g.oproj_ntile)
            if not pf_on or "oproj_dot" in probe:
                xa_v[...] = jnp.zeros(xa_v.shape, BF16)
            if attn:  # Tier A: the o_proj partial is the output; the served MoE op takes it from here
                if li == 0:
                    shared_cp[5].wait()  # mask (staged with the step-shared group; unused here)
                if "fused" in probe and li == 0 and not g.cands:
                    for c in shared_cp[3:5]:
                        c.wait()
                continue
            # 7. Kernel A + qkvn -> carry (EP: Kernel A with the EP routed experts)
            if not res_waited:
                carry_in[0].wait()
                res_waited = True
            if li == 0:
                shared_cp[5].wait()  # mask
            for c in layer_cp[1:]:
                c.wait()
            l = l0_s[0] + li
            kern = ka_parts.kern
            if moe is None:
                gate_op, tw_op, ts_op = w["gate_w"], sref("tw", li, l), sref("ts", li, l)
            else:
                lm = l + moe.moe_offset
                hook = ep_layer.routed_hook(moe, *(sref(n, li, lm) for n in ("ep_w13", "ep_s13", "ep_w2", "ep_s2")),
                                            sref("ep_rx_moves", li, l))
                kern = functools.partial(kern, routed=hook)
                gate_op, tw_op, ts_op = sref("ep_gate", li, l), None, None
            ops = [xa_v, res_v, nw_v, bi_v, mk_v, s1_v, s2_v, gate_op, w["w1"], w["w2"],
                   tw_op, ts_op, n2_v, w["wq"], sq_v]
            if not qkvn:
                ops = ops[:12]
            if pre:
                mk.PRESTAGE[0] = {"w": ((kg_v, kw1_v, kw2_v), kcp[:3]), "wq": (kwq_v, kcp[3])}
            try:
              with barrier(mk, bar.at[1]):
                if "ka" not in probe:
                  stage.run(kern, ops, [qkv_c if qkvn else mo_v, res_n], ka_scratch,
                            lead=(None, ar_tab if moe_hier else None))
                else:
                  res_n[...] = res_v[...]
                  for c in (kcp if pre else ()):
                      c.wait()
            finally:
                mk.PRESTAGE[0] = None
            res_v[...] = res_n[...]
            if "fused" in probe and li == 0 and not g.cands:  # timing arm: drain the staged copies its consumer would wait
                for c in shared_cp[3:5]:
                    c.wait()
        if not res_waited:
            carry_in[0].wait()
        # carry out: both copies in flight together
        outs_cp = [pltpu.make_async_copy(xa_v if attn else (qkv_c if qkvn else mo_v), qkv_out, sem.at[0]),
                   pltpu.make_async_copy(res_v, res_out, sem.at[1])]
        for c in outs_cp:
            c.start()
        for c in outs_cp:
            c.wait()
        for src, dst in zip((q_v, k_v, v_v, iq_v, ik_v, qrows_v, scores_v, attn_v, xa_v), dbg_out):
            cp(src, dst)

    n_smem = (me is not None) + n_sp_write + n_sp_idx + 1 + n_fused_sp + 1 + has_tab
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    n_any = len(SHARED) + nl * len(per_names) + len(stacked_names)
    scratch = [pltpu.VMEM((hl, t, d), BF16)] + [pltpu.VMEM((t, d), BF16)] * 4 + [
        pltpu.VMEM((hl, t, d), BF16), pltpu.VMEM((t + g.q_pad, d), F32), pltpu.VMEM((t, g.pages_per_seq), F32),
        pltpu.VMEM((t, hl * d), BF16), pltpu.VMEM((t, h), BF16), pltpu.VMEM((t, h), BF16),
        pltpu.VMEM((t, g.nq), BF16), pltpu.VMEM((t, h), BF16),
        pltpu.SemaphoreType.DMA((2,)),
        # one barrier semaphore per stage with a barrier round (fused attention, Kernel A): see barrier()
        pltpu.SemaphoreType.REGULAR((2,)),
        # o_proj prefetch targets (persistent: the copies run under the attention stages)
        pltpu.VMEM((hl * d, h), E4M3), pltpu.VMEM((1, h), F32), pltpu.VMEM((1, 768), F32),
        pltpu.SemaphoreType.DMA((3,)),
        # staged small operands: cos_sin, partner, factors, words, pos, mask | qk_tab, norm_w, bias, s1, s2, nw2, sq
        pltpu.VMEM((t, g.rotary), BF16), pltpu.VMEM((d, d), BF16), pltpu.VMEM((2, g.rotary, d), BF16),
        pltpu.VMEM((t, 3), jnp.int32), pltpu.VMEM((1, 128), jnp.int32), pltpu.VMEM((t, 1), F32),
        pltpu.VMEM((11, d), F32), pltpu.VMEM((1, h), F32), pltpu.VMEM((1, g.e), F32),
        pltpu.VMEM((1, g.is2), F32), pltpu.VMEM((1, h), F32), pltpu.VMEM((1, h), F32),
        pltpu.VMEM((1, g.nq), F32), pltpu.SemaphoreType.DMA((13,))] + (
        [pltpu.VMEM((tw, d), BF16)] * 3 if tw != t else []) + (
        [*pre_specs, pltpu.SemaphoreType.DMA((4,))] if pre else []) + ([] if qkvn else [pltpu.VMEM((t, h), BF16)]) + (
        [pltpu.VMEM((t, 2 * cand_topk), F32)] if g.cands else []) + list(fused_bufs)
    ka_vmem = 0 if attn else ka_parts.vmem_used + (moe.sparts["vmem_bytes"] if moe is not None else 0)
    vmem = max(ka_vmem - pre_bytes, fused_parts[0].vmem_limit) + (24 << 20) + pre_bytes
    extra = {"interpret": True} if interpret else {}
    dbg_shapes = []
    if debug:
        dbg_shapes = [jax.ShapeDtypeStruct(sh, dt) for sh, dt in (
            ((hl, t, d), BF16), ((t, d), BF16), ((t, d), BF16), ((t, d), BF16), ((t, d), BF16),
            ((t + g.q_pad, d), F32), ((t, g.pages_per_seq), F32), ((t, hl * d), BF16), ((t, h), BF16))]
    # alias_caches: cache operand index (scalar prefetch included) -> output index; shapes come from the call's args
    ca_shapes, ca_alias = [], {}
    if alias_caches:
        base = n_smem + len(SHARED)
        ca_alias = {base + per_names.index(n): 2 + len(dbg_shapes) + i for i, n in enumerate(KV_NAMES)}
        ca_shapes = [jax.ShapeDtypeStruct(sd.shape, sd.dtype) for sd in alias_caches]
    call = pl.pallas_call(
        parent, **extra,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_smem, grid=(1,), in_specs=[anyspec] * n_any,
            out_specs=(anyspec,) * (2 + len(dbg_shapes) + len(ca_shapes)), scratch_shapes=scratch),
        out_shape=(jax.ShapeDtypeStruct((t, h if (attn or not qkvn) else g.nq), BF16),
                   jax.ShapeDtypeStruct((t, h), BF16),
                   *dbg_shapes, *ca_shapes),
        input_output_aliases=ca_alias,
        # No stage uses the call's barrier semaphore (each has its own REGULAR one), so no collective id.
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=min(vmem, 60 << 20),
                                             disable_bounds_checks=True),
        name=f"mkb_layers_{'attn' if attn else 'ka' if moe is None else 'ep'}-l{nl}-t{t}",
    )
    if interpret:
        return call
    # The caches are written through (no input_output_aliases): pin them to HBM, or XLA, seeing read-only operands,
    # may prefetch a small one into VMEM and the writes land in that copy (c32_layer.hbm_caches).
    base = n_smem + len(SHARED)
    caches = {base + li * len(per_names) + per_names.index(n) for li in range(nl) for n in KV_NAMES
              if n in per_names}
    caches |= {base + nl * len(per_names) + stacked_names.index(n) for n in KV_NAMES if n in stacked_names}

    def pinned(*args):
        return call(*[pltpu.with_memory_space_constraint(a, pltpu.HBM) if i in caches else a
                      for i, a in enumerate(args)])
    return pinned
