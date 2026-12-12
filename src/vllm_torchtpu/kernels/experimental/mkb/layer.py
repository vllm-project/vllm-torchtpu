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

Modes (layers_call moe=): None = Kernel A (layers 3..), an ep_layer.EpMoe = EP, ATTN = Tier A (ends after o_proj),
DENSE = the dense layers 0-2 (step 7 = served TP all-reduce body -> add + norm -> split-e4m3 MLP -> all-reduce ->
the next layer's add + norm + split-e4m3 qkv; DENSE_PER_LAYER operands, SMEM ar_tab).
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
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, dense_stage, indexer_loop, oproj_stage, rotate_stage, stage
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
    # Dense segment (layers_call(moe=DENSE), served layers 0-2): TP ranks / mesh axis of the in-kernel all-reduces,
    # their protocol (dense_stage.served_ar_mode of T under the dash env: "flat" | "hier_full" | "hier_ag"), the
    # MLP's per-rank intermediate I (gate_up [H, 2I], down [I, H]), SwiGLU-OAI (limit, alpha, beta), the activation
    # form (dense_stage.ACTS; dense_xp_act keeps its last product in f32 into the down split), the column tiles of
    # the gate_up / down / next-qkv split dots (one weight DMA per tile, each waited right before its dot), when the
    # weight DMAs start ("late" (default): after the fused attention; "idx": after the indexer, under the fused
    # attention: slower at every T on TPU, HBM contention with the attention's KV reads, j-febcf18c), and where the next
    # layer's qkv weight lands ("own" VMEM buffer, DMA with the others; "reuse": the gate_up buffer, DMA started once
    # the gate_up dot is done: 9.4 MB less VMEM).
    tp: int = 8
    rank_axis: str = "x"
    dense_ar: str = "flat"
    dense_i: int = 1536
    swiglu: tuple = (7.0, 1.702, 1.0)
    dense_act: str = "logistic"
    dense_xp_act: bool = False
    dense_tn1: int = 512
    dense_tn2: int = 512
    dense_tnq: int = 512
    dense_w_at: str = "late"
    dense_wq: str = "own"
    # Kernel A / EP segments: "" (flat), the two-level protocol ("full" | "ag") or "rh" of both in-kernel all-reduces
    # (mega_moe kernel hier; the qkvn epilogue then consumes the chunks in the hier landing order). Non-empty: the
    # call takes the SMEM ar_tab operand after l0, as the dense segment does.
    moe_hier: str = ""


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
STACKABLE = ("o_w", "o_s", "w1", "w2", "s1", "s2", "qk_tab", "norm_w", "nw2")
# (qk_tab / norm_w / nw2 from ea's norm_hoist stacks: qk f32[60, 11, 128] row = decoder layer; the 6144 norms
# f32[121, 6144] with row 2 l = input_layernorm(l), 2 l + 1 = post_attention_layernorm(l), 120 = final norm, Gemma +1
# folded: norm_w(l) = row 2 l + 1, nw2(l) = row 2 (l + 1); stack_offset (mul, add) maps them.)


# Tier A (attention-only, DESIGN.md "Tier A contract"): layers_call(moe=ATTN) ends after o_proj; the served MoE op
# consumes the o_proj partial. Per-layer operands: the attention + o_proj groups only.
ATTN = "attn"
ATTN_PER_LAYER = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s")


# Dense layers (layers_call(moe=DENSE), served layers 0-2, WS10 D3): step 7 is the served dense post-attention half +
# the next layer's front, in-kernel: o_proj all-reduce -> residual add + RMSNorm (norm_w = post-attention norm) ->
# split-e4m3 gate_up (w1 e4m3 [H, 2I], s1 [1, 2I] f32) -> SwiGLU-OAI -> split-e4m3 down (w2 [I, H], s2 [1, H]) ->
# all-reduce -> add + RMSNorm (nw2 = the next layer's input norm) -> split-e4m3 qkv (wq [H, nq], sq [1, nq]).
# Extra SMEM operand after l0: ar_tab i32[16, tp] (tp_all_reduce_hier.layout_table; unused by the flat protocol).
# Kernel A / EP segments take the same operand when LayerGeom.moe_hier is set.
DENSE = "dense"
DENSE_PER_LAYER = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s", "norm_w", "w1", "s1", "w2", "s2", "nw2", "wq", "sq")


def operand_groups(moe=None, stack=(), unstack=()):
    """(PER_LAYER names, STACKED names) of a layers_call segment: Kernel A (moe None), EP (moe an EpMoe) or
    attention-only (moe ATTN), with the `stack` subset of STACKABLE moved from the per-layer operands to the stacked
    ones, and the `unstack` subset of STACKED / EP_STACKED moved the other way (appended to the per-layer names, in
    their stacked order): each layer of the call then reads its own [1-layer] ref, no stack needed (nl > 1 on
    per-layer weights, e.g. before the restacked layout exists)."""
    assert set(stack) <= set(STACKABLE), stack
    if moe == ATTN:
        assert set(stack) <= {"o_w", "o_s", "qk_tab"}, stack
        assert not unstack, unstack
        per, stk = ATTN_PER_LAYER, ()
    elif moe == DENSE:
        assert not unstack, unstack
        per, stk = DENSE_PER_LAYER, ()
    else:
        per, stk = (PER_LAYER, STACKED) if moe is None else (EP_PER_LAYER, EP_STACKED)
    assert set(unstack) <= set(stk), (unstack, stk)
    unstack = tuple(x for x in stk if x in unstack)
    return (tuple(x for x in per if x not in stack) + unstack,
            tuple(x for x in stk if x not in unstack) + tuple(stack))
# layers_call(debug=True) extra outputs: rope q [Hl,T,D], k, v, index q, index k [T,D], indexer q rows f32 [T+pad,D],
# gathered scores f32 [T,P], fused attention out [T,Hl*D], o_proj partial [T,H].
DEBUG_OUTPUTS = ("q", "k", "v", "iq", "ik", "qrows", "scores", "attn", "xa")
# moe=DENSE, debug=True: also the last layer's step-7 intermediates: AR1 out, post-attention normed rows, residual
# after the attention add, gate_up out, activation, down out (pre-AR), AR2 out (all [T, X]).
DENSE_DEBUG = ("ar1", "xn", "res1", "y", "h", "m", "ar2")


def dense_tiles(g):
    """Column tiles (one weight DMA each) of the dense gate_up, down and next-qkv split dots."""
    n1 = 2 * g.dense_i
    assert n1 % g.dense_tn1 == 0 and g.h % g.dense_tn2 == 0 and g.nq % g.dense_tnq == 0, g
    return n1 // g.dense_tn1, g.h // g.dense_tn2, g.nq // g.dense_tnq


def dense_weight_shapes(g):
    """The dense layer's scoped weight region: gate_up [H, 2I], down [I, H] (+ next qkv [H, nq] if dense_wq "own")
    e4m3 and one DMA semaphore per column tile."""
    k1, k2, kq = dense_tiles(g)
    sh = [pltpu.VMEM((g.h, 2 * g.dense_i), E4M3), pltpu.VMEM((g.dense_i, g.h), E4M3)]
    if g.dense_wq == "own":
        sh.append(pltpu.VMEM((g.h, g.nq), E4M3))
    return sh + [pltpu.SemaphoreType.DMA((k1 + k2 + kq,))]


def _dense_weight_copies(g, w, wb):
    """Per column tile copies of this layer's w1 / w2 / wq (HBM, possibly stack rows) into the region wb. With
    dense_wq "reuse" the next-qkv weight lands in columns [0, nq) of the gate_up buffer ("all" leaves its copies
    out: _dense_tail starts them once the gate_up dot is done)."""
    k1, k2, kq = dense_tiles(g)
    if g.dense_wq == "own":
        w1_v, w2_v, wq_v, sem = wb
    else:
        (w1_v, w2_v, sem), wq_v = wb, wb[0]

    def tiles(src, dst, tn, k, s0):
        return [pltpu.make_async_copy(src.at[:, pl.ds(j * tn, tn)], dst.at[:, pl.ds(j * tn, tn)], sem.at[s0 + j])
                for j in range(k)]
    c1 = tiles(w["w1"], w1_v, g.dense_tn1, k1, 0)
    c2 = tiles(w["w2"], w2_v, g.dense_tn2, k2, k1)
    cq = tiles(w["wq"], wq_v, g.dense_tnq, kq, k1 + k2)
    return dict(w1=w1_v, w2=w2_v, wq=wq_v, c1=c1, c2=c2, cq=cq, all=c1 + c2 + (cq if g.dense_wq == "own" else []))


def _dense_tail(g, dw, arp, lead, dbar, xa_v, res_v, nw_v, s1_v, s2_v, n2_v, sq_v, x_v, n_v, m_v, y_v, hh_v, qkv_out,
                tbl=None, snap=None):
    """Step 7 of a dense layer, on parent VMEM: the served TP all-reduce of the o_proj partial (the served kernel's
    body, kernels/collectives tp_all_reduce / _hier parts(), on its own REGULAR barrier semaphore), residual add +
    RMSNorm (post-attention), split-e4m3 gate_up -> SwiGLU-OAI -> split-e4m3 down, all-reduce, add + RMSNorm (the
    next layer's input norm), split-e4m3 qkv -> qkv_out; the residual stays in res_v. tbl: the served row-scale
    table (oproj_stage.scale_table, VMEM [1, 768]) for the three splits. snap(name, ref): debug copies."""
    snap = snap or (lambda name, ref: None)
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat_ar
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar
    mod = flat_ar if g.dense_ar == "flat" else hier_ar
    lim, alpha, beta = g.swiglu
    with barrier(mod, dbar.at[0]):
        stage.run(arp.kern, [xa_v], [x_v], arp.scratch, lead=lead)
    snap("ar1", x_v)
    dense_stage.add_norm_body(x_v, res_v, nw_v, n_v, res_v, eps=g.eps)
    snap("xn", n_v)
    snap("res1", res_v)
    dense_stage.split_dot_tiles(n_v[...], dw["w1"], s1_v, y_v, tn=g.dense_tn1, wait=lambda j: dw["c1"][j].wait(),
                                tbl=tbl)
    snap("y", y_v)
    if g.dense_wq == "reuse":  # the gate_up buffer is free: the next qkv weight into it, under down + AR2
        for c in dw["cq"]:
            c.start()
    hh_v[...] = dense_stage.ACTS[g.dense_act](y_v[...], lim, alpha, beta, f32_out=g.dense_xp_act)
    snap("h", hh_v)
    dense_stage.split_dot_tiles(hh_v[...], dw["w2"], s2_v, m_v, tn=g.dense_tn2, wait=lambda j: dw["c2"][j].wait(),
                                tbl=tbl)
    snap("m", m_v)
    with barrier(mod, dbar.at[1]):
        stage.run(arp.kern, [m_v], [x_v], arp.scratch, lead=lead)
    snap("ar2", x_v)
    dense_stage.add_norm_body(x_v, res_v, n2_v, n_v, res_v, eps=g.eps)
    dense_stage.split_dot_tiles(n_v[...], dw["wq"], sq_v, qkv_out, tn=g.dense_tnq,
                                wait=lambda j: dw["cq"][j].wait(), tbl=tbl)


def dense_tail_standalone(g, *, interpret=False):
    """Step 7 of a dense layer alone in a gridless parent (tests / AOT; the same _dense_tail and weight-region code
    layers_call(moe=DENSE) runs): f(rank i32[1], tab i32[7, tp], xa [T, H] bf16, res [T, H] bf16, norm_w [1, H],
    s1 [1, 2I], s2 [1, H], nw2 [1, H], sq [1, nq], s_table [1, 768] (f32), w1, w2, wq (e4m3, HBM))
    -> (qkv [T, nq], residual)."""
    t, h, n1 = g.t, g.h, 2 * g.dense_i
    arp = dense_stage.ar_parts(t, h, g.tp, g.dense_ar)
    wsh = dense_weight_shapes(g)

    def parent(rank, tab, xa, res, nw, s1, s2, n2, sq, stab, w1, w2, wq, qkv_out, res_out,
               dbar, x_v, n_v, m_v, y_v, hh_v, xa_v, res_v, nw_v, s1_v, s2_v, n2_v, sq_v, qkv_v, tb_v, sem):
        ins = list(zip((xa, res, nw, s1, s2, n2, sq, stab), (xa_v, res_v, nw_v, s1_v, s2_v, n2_v, sq_v, tb_v)))
        cps = [pltpu.make_async_copy(a, b, sem.at[i]) for i, (a, b) in enumerate(ins)]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()

        def body(*wb):
            dw = _dense_weight_copies(g, dict(w1=w1, w2=w2, wq=wq), wb)
            for c in dw["all"]:
                c.start()
            _dense_tail(g, dw, arp, (rank, tab) if g.dense_ar != "flat" else (rank,), dbar, xa_v, res_v, nw_v,
                        s1_v, s2_v, n2_v, sq_v, x_v, n_v, m_v, y_v, hh_v, qkv_v, tbl=tb_v)
        pl.run_scoped(body, *wsh)
        cps = [pltpu.make_async_copy(a, b, sem.at[i]) for i, (a, b) in enumerate(((qkv_v, qkv_out), (res_v, res_out)))]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    scratch = [pltpu.SemaphoreType.REGULAR((2,))] + [pltpu.VMEM((t, h), BF16)] * 3 + [
        pltpu.VMEM((t, n1), BF16), pltpu.VMEM((t, g.dense_i), F32 if g.dense_xp_act else BF16),
        pltpu.VMEM((t, h), BF16), pltpu.VMEM((t, h), BF16), pltpu.VMEM((1, h), F32), pltpu.VMEM((1, n1), F32),
        pltpu.VMEM((1, h), F32), pltpu.VMEM((1, h), F32), pltpu.VMEM((1, g.nq), F32), pltpu.VMEM((t, g.nq), BF16),
        pltpu.VMEM((1, oproj_stage.TABLE_LEN), F32), pltpu.SemaphoreType.DMA((8,))]
    wbytes = sum(int(np_prod(x.shape)) for x in wsh[:-1])
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        parent, **extra,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, grid=(1,), in_specs=[anyspec] * 11,
                                               out_specs=(anyspec, anyspec), scratch_shapes=scratch),
        out_shape=(jax.ShapeDtypeStruct((t, g.nq), BF16), jax.ShapeDtypeStruct((t, h), BF16)),
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=min(
            wbytes + arp.vmem_bytes + (16 << 20), 60 << 20)),
        name=f"mkb_dense_tail-t{t}-{g.dense_ar}")


def layer_call(geom, *, write_parts, fused_parts, ka_parts, idx_scratch, interpret=False, me=None):
    """One KA layer (S1): layers_call with nl = 1."""
    return layers_call(geom, 1, write_parts=[write_parts], fused_parts=[fused_parts], ka_parts=ka_parts,
                       idx_scratch=idx_scratch, interpret=interpret, me=me)


def layers_call(geom, nl, *, write_parts, fused_parts, ka_parts, idx_scratch, interpret=False, me=None, debug=False,
                probe=frozenset(), moe=None, stack=(), stack_offset=None, qkvn=True, unstack=()):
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
    picked statically, so nl > 1 needs no stack for them."""
    off = dict(stack_offset or {})
    attn = moe == ATTN
    dense = moe == DENSE
    moe_hier = bool(geom.moe_hier) and not attn and not dense
    assert geom.moe_hier in ("", "full", "ag", "rh"), geom.moe_hier
    has_tab = dense or moe_hier
    assert not dense or (qkvn and ka_parts is None), "dense: qkvn (the next layer's front) and no Kernel A"
    assert not attn or nl == 1, "attention-only: one layer per call (the served MoE runs between calls)"
    # qkvn=False (nl = 1, a segment's last layer before an XLA front; ka_parts / moe built with nq = 0): the call
    # returns (MoE out after the second all-reduce [T, H], residual) instead of (next qkv, residual).
    assert qkvn or nl == 1, "qkvn=False: one layer per call"
    per_names, stacked_names = operand_groups(moe, stack, unstack)
    if moe is not None and not attn and not dense:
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

    if dense:
        assert g.dense_ar in ("flat", "hier_full", "hier_ag"), g.dense_ar
        assert g.dense_w_at in ("idx", "late") and g.dense_wq in ("own", "reuse"), (g.dense_w_at, g.dense_wq)
        assert g.dense_act in dense_stage.ACTS, g.dense_act
        arp = dense_stage.ar_parts(t, h, g.tp, g.dense_ar)
        dense_wshapes = dense_weight_shapes(g)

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
        dbg_out = take(len(DEBUG_OUTPUTS) + (len(DENSE_DEBUG) if dense else 0)) if debug else []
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
        if dense:  # AR barrier semaphores (AR1, AR2), the rank, AR out / normed / MLP out rows, gate_up / act rows
            dbar, rank_s, x_v, n_v, m_v, y_v, hh_v, s1d_v = take(8)
            rank_s[0] = me_ref[0] if me_ref is not None else lax.axis_index(g.rank_axis).astype(jnp.int32)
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
        rs = [False]  # residual carry-in waited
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
                ((w["qk_tab"], qt_v),) if attn else ((w["qk_tab"], qt_v), (w["norm_w"], nw_v), (w["s1"], s1d_v),
                 (w["s2"], s2_v), (w["nw2"], n2_v), (w["sq"], sq_v)) if dense else ((w["qk_tab"], qt_v), (w["norm_w"], nw_v),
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
                                     eps=g.eps, q_head_major=True)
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
                                                    out_v, *scr)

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
            def tail(wb):  # steps 5-7 (dense: inside the scoped region of the MLP / next-qkv weights, wb)
                if dense:  # this layer's gate_up / down / next-qkv weights, per column tile, into the region
                    dw = _dense_weight_copies(g, w, wb)
                    if g.dense_w_at == "idx":
                        for c in dw["all"]:
                            c.start()
                # 5. fused DCP attention
                with barrier(msa_dcp_fused, bar.at[0]):
                  if "fused" not in probe:
                    if li == 0:
                        for c in shared_cp[3:5]:  # words, pos
                            c.wait()
                    stage.run(fp.kern, [qrot_v, scores_v, wo_v, po_v, table, w["kv"],
                                        w["sc"]], [attn_v], fp.scratch, lead=tuple(fsp))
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
                            xa_v[...] = oproj_split(x_in, ow_v[...], os_v[...], tab_v[...], ntile=g.oproj_ntile)
                        elif g.oproj_mode == "ref":  # each column tile loads only its slice of the weight
                            xa_v[...] = oproj_split(x_in, ow_v, os_v[...], tab_v[...], ntile=g.oproj_ntile)
                        else:  # "stage": the standalone stage body (~1 us measured alone)
                            oproj_stage.oproj_body(attn_v, ow_v, os_v, tab_v, xa_v, ntile=g.oproj_ntile)
                if not pf_on or "oproj_dot" in probe:
                    xa_v[...] = jnp.zeros(xa_v.shape, BF16)
                if attn:  # Tier A: the o_proj partial is the output; the served MoE op takes it from here
                    if li == 0:
                        shared_cp[5].wait()  # mask (staged with the step-shared group; unused here)
                    if "fused" in probe and li == 0:
                        for c in shared_cp[3:5]:
                            c.wait()
                    return
                if dense:  # 7D. dense MLP + the next layer's front -> carry
                    if not rs[0]:
                        carry_in[0].wait()
                        rs[0] = True
                    if li == 0:
                        shared_cp[5].wait()  # mask (staged with the step-shared group; unused here)
                    for c in layer_cp[1:]:
                        c.wait()
                    if g.dense_w_at == "late":
                        for c in dw["all"]:
                            c.start()
                    snap = None
                    if debug and li == nl - 1:
                        snap = lambda name, ref: cp(ref, dbg_out[len(DEBUG_OUTPUTS) + DENSE_DEBUG.index(name)])  # noqa: E731
                    _dense_tail(g, dw, arp, (rank_s, ar_tab) if g.dense_ar != "flat" else (rank_s,), dbar,
                                xa_v, res_v, nw_v, s1d_v, s2_v, n2_v, sq_v, x_v, n_v, m_v, y_v, hh_v, qkv_c,
                                tbl=tab_v if pf_on else None, snap=snap)
                    return
                # 7. Kernel A + qkvn -> carry (EP: Kernel A with the EP routed experts)
                if not rs[0]:
                    carry_in[0].wait()
                    rs[0] = True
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
                if "fused" in probe and li == 0:  # timing arm: drain the staged copies its consumer would wait
                    for c in shared_cp[3:5]:
                        c.wait()
            if dense:
                pl.run_scoped(lambda *b: tail(b), *dense_wshapes)
            else:
                tail(None)
        if not rs[0]:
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
        [*pre_specs, pltpu.SemaphoreType.DMA((4,))] if pre else []) + ([] if qkvn else [pltpu.VMEM((t, h), BF16)])
    if dense:
        n1 = 2 * g.dense_i
        scratch += [pltpu.SemaphoreType.REGULAR((2,)), pltpu.SMEM((1,), jnp.int32)] + [pltpu.VMEM((t, h), BF16)] * 3 + [
            pltpu.VMEM((t, n1), BF16), pltpu.VMEM((t, g.dense_i), F32 if g.dense_xp_act else BF16),
            pltpu.VMEM((1, n1), F32)]
    ka_vmem = 0 if (attn or dense) else ka_parts.vmem_used + (moe.sparts["vmem_bytes"] if moe is not None else 0)
    vmem = max(ka_vmem - pre_bytes, fused_parts[0].vmem_limit) + (24 << 20) + pre_bytes
    if dense:  # the scoped weight region holds through the fused stage
        vmem += sum(int(np_prod(x.shape)) for x in dense_wshapes[:-1]) + arp.vmem_bytes
    # (dense: no CPU interpreter runs the whole call: the old one lacks the all-reduce barriers' remote signals,
    # the TPU one the attention stages' ref bitcasts; step 7 alone: dense_tail_standalone.)
    extra = {"interpret": True} if interpret else {}
    dbg_shapes = []
    if debug:
        dbg_shapes = [jax.ShapeDtypeStruct(sh, dt) for sh, dt in (
            ((hl, t, d), BF16), ((t, d), BF16), ((t, d), BF16), ((t, d), BF16), ((t, d), BF16),
            ((t + g.q_pad, d), F32), ((t, g.pages_per_seq), F32), ((t, hl * d), BF16), ((t, h), BF16))]
        if dense:
            n1 = 2 * g.dense_i
            dbg_shapes += [jax.ShapeDtypeStruct(sh, dt) for sh, dt in (
                ((t, h), BF16), ((t, h), BF16), ((t, h), BF16), ((t, n1), BF16),
                ((t, g.dense_i), F32 if g.dense_xp_act else BF16), ((t, h), BF16), ((t, h), BF16))]
    call = pl.pallas_call(
        parent, **extra,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_smem, grid=(1,), in_specs=[anyspec] * n_any,
            out_specs=(anyspec,) * (2 + len(dbg_shapes)), scratch_shapes=scratch),
        out_shape=(jax.ShapeDtypeStruct((t, h if (attn or not qkvn) else g.nq), BF16),
                   jax.ShapeDtypeStruct((t, h), BF16),
                   *dbg_shapes),
        # No stage uses the call's barrier semaphore (each has its own REGULAR one), so no collective id.
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=min(vmem, 60 << 20),
                                             disable_bounds_checks=True),
        name=f"mkb_layers_{'attn' if attn else 'dense' if dense else 'ka' if moe is None else 'ep'}-l{nl}-t{t}",
    )
    if interpret:
        return call
    # The caches are written through (no input_output_aliases): pin them to HBM, or XLA, seeing read-only operands,
    # may prefetch a small one into VMEM and the writes land in that copy (c32_layer.hbm_caches).
    base = n_smem + len(SHARED)
    caches = {base + li * len(per_names) + per_names.index(n) for li in range(nl) for n in ("kv", "idx", "sc")}

    def pinned(*args):
        return call(*[pltpu.with_memory_space_constraint(a, pltpu.HBM) if i in caches else a
                      for i, a in enumerate(args)])
    return pinned
