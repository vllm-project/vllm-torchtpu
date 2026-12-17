# SPDX-License-Identifier: Apache-2.0
"""c32 Tier A (attention-only MKB, DESIGN.md "Tier A contract") on the c32 dash env (sa1/c32.env, j-0049019a).

The c32 served decode attention is NOT the c16 composition the MKB stages were built against:
  rope -> index-q group exchange (gather over the 4 ranks of this DCP rank) -> msa_write_dcp + msa_dcp.split_candidates
  (this rank's lane = 1/4 of its pages, all 4 index heads) -> parts group exchange (all-to-all) -> fused DCP attention
  with OPT pair+rows+mt+rls+one+pv1+g32+ip(+pes) taking the lanes' candidate lists unmerged ("ip") -> o_proj.
(ops/msa.py split branch; INDEX_SPLIT_MIN_TOKENS=1, MAX=224: every decode bucket T32..T128.)

Cases (WS4 harness factories, `--arms vllm_torchtpu.kernels.experimental.mkb.c32_attn:<name>`):
  served_c32  the served composition above, per rank: (qkv, residual) -> (xa = o_proj partial, residual, caches);
              o_proj is the served form of the bucket (served_c32_oproj: split / bf16 split / VMEM split dot at
              T <= TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS, x @ bf16(w) * w_scale above it).
  served_c32_nosplit  the served path past the split window (T > 224: T256 / T288): no index-q exchange,
              msa_write_and_candidates_dcp, then the fused call at T <= 256 or msa_dcp.attend_and_merge above it,
              then the served o_proj (the timing reference for raising the MKB split window).
  mkb_c32_ns  MKB Tier A layers_call(moe=ATTN) with the in-kernel NON-split indexer and the fused stage taking the
              block scores ("pk", from_scores) under the c32 fused opts (ip off: no parts): the same selection as the
              split + ip path if the split is lossless (both claim bitwise to the unsplit op), so a bitwise pair
              with served_c32 is the check.
  mkb_c32_split  MKB-B (bitwise): mkb.c32_prologue once per step + mkb.c32_layer.c32_split_layer, the served split
              composition as one parent call per layer under the served env and fused opt (ip, pes).
Outputs compared: xa, residual, kv_00, idx_00, scale_SS.

The env: C32_ENV is applied at import (overriding cases.SERVED_ENV's c16 defaults); the MKB fused parts are built
and traced under MKB_FUSED_OPT (pk instead of ip, no pes: the MKB base's msa_dcp_fused has no pes).
"""

import contextlib
import functools
import dataclasses
import os

C32_ENV = {
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS": "256",
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT": "pair+rows+mt+rls+one+pv1+g32+ip+pes",  # dash j-0049019a
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "6",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT": "1",
    "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP": "1",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages128+even",  # ws default (served c32: pages256; same bits, -2.3 us/layer T64)
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_INDEXER_LARGE_PAGES_PER_STEP": "64",
    "TPU_MINIMAX_M3_INDEX_FOLD_OPT": "gather+compose+lookup+heads",
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
    "TPU_MINIMAX_M3_MSA_FP4_WRITE_ROT_MIN_TOKENS": "2048",
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS": "224",
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS": "1",
    "TPU_MINIMAX_M3_MSA_MAX_FREE": "1",
    "TPU_MINIMAX_M3_MSA_MXU_MASK": "1",
    "TPU_MINIMAX_M3_MSA_PAGE_CACHE_SORT": "packed",
    "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": "512",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_DECODE_GLUE_K25": "merge+fold",
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_TIGHT_VMEM": "1",
}
# The dash env's o_proj flags (served o_proj per bucket: oproj_stage.served_oproj_form): T16/32/64/96 the bf16 split
# (exact pow2 row scale), T48 the VMEM split dot (XLA exp2 row scale), T > 96 x @ bf16(w) * w_scale. Applied with
# C32_ENV but not unset in C32_MKB_TRACE_ENV (the c16-style trace arm keeps its own o_proj).
C32_OPROJ_ENV = {
    "TPU_MINIMAX_M3_FP8_SPLIT_BF16": "1",
    "TPU_MINIMAX_M3_FP8_SPLIT_VMEM_LINEARS": ("qkv_proj@16-96;o_proj@48-48;gate_up_proj@48-48;down_proj@48-48;"
                                              "shared_experts.gate_up_proj@32-32;shared_experts.gate_up_proj@64-96;"
                                              "shared_experts.down_proj@64-96"),
}
# C32A_MODE=cs: keep the c16 attention env (cases.SERVED_ENV: non-split indexer, fused rows+mt+pk+rp+et+cs) for the
# quick Tier A arm `mkb_c32_ns` on c32 shapes (a numerics change vs c32 served: flag + GSM; time it against
# served_c32 run in its own process under the c32 env).
CS_MODE = os.environ.get("C32A_MODE", "") == "cs"
# C32A_MODE=trace: the served e2e form of the cs arm. The process keeps the c32 env (served_c32 runs in the same
# process) and mkb_c32_ns traces under C32_MKB_TRACE_ENV (= TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV of the c32 arm):
# every C32_ENV item unset except the cache layout (KV4_SHARED_SCALES), fused rows+mt+pk+rp+et+cs.
TRACE_MODE = os.environ.get("C32A_MODE", "") == "trace"
_KEEP = ("TPU_MINIMAX_M3_KV4_SHARED_SCALES",)
C32_MKB_TRACE_ENV = ";".join(
    [f"{k}=" for k in C32_ENV if k not in _KEEP and k != "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"]
    + ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=rows+mt+pk+rp+et+cs"])
if not CS_MODE:
    for _k, _v in {**C32_ENV, **C32_OPROJ_ENV}.items():
        os.environ[_k] = _v
    if os.environ.get("C32A_DOPT"):  # microbench only: the decode indexer options under test (e.g. pages128)
        os.environ["TPU_MINIMAX_M3_INDEXER_DECODE_OPT"] = os.environ["C32A_DOPT"]
MKB_FUSED_OPT = "rows+mt+pk+rp+et+cs" if CS_MODE else "pair+rows+mt+rls+one+pv1+g32+pk"

import jax  # noqa: E402
import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
DCP, TOPK, D, HQ, PAGE = C.DCP, C.TOPK, C.D, C.HQ, C.PAGE


@contextlib.contextmanager
def fused_opt(spec):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused
    key = msa_dcp_fused.FUSED_OPT_ENV
    old = os.environ.get(key)
    os.environ[key] = spec
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def _row0(cfg, l=0):
    return 2 * ((cfg.first_layer + l) % 4)


# ---- operands ----------------------------------------------------------------------------------------------------

def mixed_step_meta(t, cfg, seed, big=None):
    """A mixed decode step of T rows (C.step_meta's layout rules): (T - big) / 8 verify requests of 8 rows, then one
    request's big-row prefill tail (vLLM's order: decode, verify, mixed). big > 128 rows puts that request in the
    non-split indexer's large class (one index head, block_q 128): the c32ns op's fallback branch."""
    big = MIXED_BIG if big is None else big
    rng = np.random.default_rng(seed + 1000 * t)
    ndec = (t - big) // C.ROWS
    if ndec < 0 or ndec * C.ROWS + big != t:
        raise ValueError(f"mixed step: T={t} is not {big} + a multiple of {C.ROWS}")
    rows = np.array([C.ROWS] * ndec + [big])
    reqs = len(rows)
    lo, hi = cfg.ctx
    seq = rng.integers(lo, hi + 1, reqs) + rows
    logical = -(-seq // (C.DCP * C.PAGE))
    max_seqs = max(cfg.max_seqs, reqs)
    pps = max(cfg.pages_per_seq, int(logical.max()))
    pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, pps), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, :logical[j]] = perm[at:at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq
    cu = np.full(max_seqs + 1, t, np.int32)
    cu[:reqs + 1] = np.concatenate([[0], np.cumsum(rows)])
    dist = np.array([0, ndec, reqs], np.int32)
    return (sl, tables.reshape(-1), cu, dist), pages


MIXED_BIG = int(os.environ.get("C32A_MIXED_BIG", "136"))  # the mixed arms' prefill-tail rows (> 128: large class)


def _operands(t, cfg, mixed=False):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    if mixed:
        step_meta = C.step_meta
        C.step_meta = mixed_step_meta
        try:
            meta_ops, pages = C._meta_operands(t, cfg)
        finally:
            C.step_meta = step_meta
    else:
        meta_ops, pages = C._meta_operands(t, cfg)
    ops = [C.Operand("qkv", (t, (HQ + 4) * D), BF16, True, C.normal(1.0)),
           C.Operand("residual", (t, cfg.h), BF16, True, C.normal(1.0))] + meta_ops
    ops += [C.Operand("qkt_00", (HQ + 3, D), F32, False, C.normal(0.1, 1.0)),
            C.Operand("wo_00", (HQ * D, cfg.h), C.E4M3, True, C.normal(64.0), weight=True),
            C.Operand("so_00", (cfg.h,), BF16, True, C.const(2.0 ** -12))]
    ops += C._cache_operands(cfg, pages, 0)
    ops.append(C.Operand(C._scale_name(cfg, 0), (pages, msa_fp4.SCALE_ROWS, PAGE), F32, True,
                         C.uniform(0.02, 0.1), donate=True))
    return ops, pages


def _case(name, t, cfg, fn, pages, mixed=False):
    ops = _operands(t, cfg, mixed)[0]
    sn = C._scale_name(cfg, 0)
    outs = ("xa", "residual", "kv_00", "idx_00", sn)
    # xa feeds the next call's residual (never read by attention): without it the chain keeps only the cache
    # writes live and XLA drops the indexer / candidates / attention of every chained call.
    carry = {"xa": "residual", "kv_00": "kv_00", "idx_00": "idx_00", sn: sn}
    return C.Case(name, t, cfg, ops, fn, outs, carry, compare=outs,
                  family="c32attn", meta=dict(pages=pages, layers=1))


# ---- the served c32 composition (per rank) -----------------------------------------------------------------------

def group_gather(x, cfg):
    """served tp_group_exchange(x, stride=DCP, gather=True) -> [g, *x.shape] (group order)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar
    g = cfg.n // DCP
    if g == 1:
        return x[None]
    me = lax.axis_index("x").astype(I32).reshape(1)
    # The served op sends a 16-bit x as it is (ops/msa.py: index_q bf16 [T, 1, 128]).
    return tar.group_exchange(x, me, cfg.n, DCP, True).reshape(g, *x.shape)


def group_all_to_all(x, cfg):
    """served tp_group_exchange(x [g, ...], stride=DCP, gather=False)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar
    g = cfg.n // DCP
    if g == 1:
        return x
    me = lax.axis_index("x").astype(I32).reshape(1)
    return tar.group_exchange(x, me, cfg.n, DCP, False)


def served_c32_front(qkv, cos_sin, qkt, kv, idx, sc, row0, meta, cfg, stk=None):
    """served_attention_c32 up to the fused call: (rotated q [8, T, D], the lanes' candidate lists cand
    [lanes, T, 2K], kv, idx, scale pages)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, qk_norm_rope
    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(qkv, cos_sin, qkt, num_heads=HQ, num_kv_heads=1, head_dim=D,
                                                eps=1e-6, q_head_major=True, interpret=cfg.interpret)
    t = qkv.shape[0]
    dr = C._dcp_rank()
    lane = (lax.axis_index("x") // DCP).astype(I32).reshape(1)
    heads = group_gather(iq[:, None], cfg)               # [g, T, 1, D]
    index_q = jnp.transpose(heads[:, :, 0], (1, 0, 2))   # [T, g, D]
    kv, idx, sc_v = msa_dcp.msa_write_dcp(k[:, None], v[:, None], ik, kv, idx, sl, bt, cu, rank=dr, dcp=DCP,
                                          scale_cache=msa_fp4.with_row0(sc, row0), interpret=cfg.interpret,
                                          **(stk or {}))
    parts = msa_dcp.split_candidates(index_q, idx, sl, bt, cu, dist, topk=TOPK,
                                     init_blocks=C.FROM["init_blocks"], local_blocks=C.FROM["local_blocks"],
                                     rank=dr, part=lane, parts=index_q.shape[1], dcp=DCP, cache_heads=1,
                                     scale_cache=sc_v, interpret=cfg.interpret, **(stk or {}))  # [g, T, 2K]
    g = parts.shape[0]
    mine = group_all_to_all(parts.reshape(g, 1, t, -1), cfg)
    cand = mine[:, 0]                                    # [lanes, T, 2K]
    sc = msa_fp4.pages_of(sc_v)
    qr = msa_fp4.rotate_queries(q)
    return qr, cand, kv, idx, sc


def served_c32_fused(dr, qr, kv, cand, sc, row0, meta, had, cfg, axis=None, stk=None):
    """The c32 served fused call (OPT ...+ip: the lanes' lists merged in the call) -> o [T, Hl D]. axis: the
    DCP axis (default cases._attn_axis(cfg))."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4
    sl, bt, cu = meta[:3]
    t = qr.shape[1]
    assert msa_dcp_fused.takes_parts(t), msa_dcp_fused.effective_opt(t)
    o = msa_dcp_fused.fused_attend_and_merge(
        dr, qr, kv, cand, sl, bt, cu, msa_fp4.with_row0(sc, row0), had, axis=axis or C._attn_axis(cfg), dcp=DCP,
        sm_scale=D ** -0.5, topk=TOPK, interpret=cfg.interpret, **(stk or {}))
    return o.reshape(t, -1)


def served_attention_c32(qkv, cos_sin, qkt, kv, idx, sc, row0, meta, had, cfg):
    """One layer's c32 served attention, qkv [T, 1536] -> o [T, 1024] and the updated caches (ops/msa.py split
    branch with kv_heads = 1, parts_to_fused)."""
    qr, cand, kv, idx, sc = served_c32_front(qkv, cos_sin, qkt, kv, idx, sc, row0, meta, cfg)
    o = served_c32_fused(C._dcp_rank(), qr, kv, cand, sc, row0, meta, had, cfg)
    return o, kv, idx, sc


def served_c32_oproj(att, wo, so, cfg):
    """The served o_proj of the attention output att [T, Hl D] at this bucket (oproj_stage.served_oproj_at)."""
    from vllm_torchtpu.kernels.experimental.mkb import oproj_stage
    return oproj_stage.served_oproj_at(att, wo, so, interpret=cfg.interpret)


def served_c32(t, cfg):
    _, pages = _operands(t, cfg)
    sn = C._scale_name(cfg, 0)

    def fn(o):
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        att, kv, idx, sc = served_attention_c32(o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"], o["idx_00"],
                                                o[sn], _row0(cfg), meta, o["hadamard"], cfg)
        # the served o_proj of this bucket (quant.apply's choice under the env; not cases.o_proj's split at every T)
        xa = served_c32_oproj(att, o["wo_00"], o["so_00"], cfg)
        return {"xa": xa, "residual": o["residual"], "kv_00": kv, "idx_00": idx, sn: sc}
    return _case("served_c32", t, cfg, fn, pages)


def served_c32_stk(t, cfg):
    """served_c32 on the KV_STACK stacks (the served ops' layer= / scale_share=, row STK_AT): pair on xa."""
    ops, pages = _stk_operands(t, cfg)
    sn = C._scale_name(cfg, 0)

    def fn(o):
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        layer = jnp.int32(STK_AT)
        if os.environ.get("MKB_STK_TRACED"):  # a layer XLA cannot fold (the served fori index)
            layer = lax.optimization_barrier(layer)
        stk = dict(layer=layer, scale_share=4)
        qr, cand, kv, idx, sc = served_c32_front(o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00_stk"], o["idx_00_stk"],
                                                 o[sn + "_stk"], _row0(cfg), meta, cfg, stk=stk)
        att = served_c32_fused(C._dcp_rank(), qr, kv, cand, sc, _row0(cfg), meta, o["hadamard"], cfg, stk=stk)
        xa = served_c32_oproj(att, o["wo_00"], o["so_00"], cfg)
        return {"xa": xa, "residual": o["residual"], "kv_00_stk": kv, "idx_00_stk": idx, sn + "_stk": sc}
    outs = ("xa", "residual", "kv_00_stk", "idx_00_stk", sn + "_stk")
    carry = {"xa": "residual", "kv_00_stk": "kv_00_stk", "idx_00_stk": "idx_00_stk", sn + "_stk": sn + "_stk"}
    return C.Case("served_c32_stk", t, cfg, ops, fn, outs, carry, compare=("xa",), family="c32attn",
                  meta=dict(pages=pages, layers=1))


# ---- the served c32 NON-split composition (T > INDEX_SPLIT_MAX_TOKENS, e.g. T256 / T288) ---------------------------
# ops/msa.py `_get_msa_dcp_fp4_op.op` past the split window, one KV head per DCP pair (kv_heads = 1): no index-q
# exchange; score_op = msa_write_and_candidates_dcp (this rank's own index head over all its pages, decode_rows =
# 1 + K = 8) + rotate_queries ("cs" is off: the c32 opt has "pair"; QK_NORM_ROPE_ROTATE_Q=2048 starts above these T;
# no packed collectives / early q gather / head-parallel ops in the c32 env), then
#   msa_dcp_fused.eligible(T, FUSED_DECODE_MAX_TOKENS=256)  -> fused_op (fused_attend_and_merge over the merged
#                                                              [T, 2K] candidates; "ip" only reads [lanes, T, 2K])
#   else (T > 256, the fused kernel's MAX_TOKENS)            -> attend_merge_op (msa_dcp.attend_and_merge, XLA
#                                                              permutes + msa_attend_dcp + merge_partials)
# -> o_proj (served_c32_oproj: x @ bf16(w) * w_scale above FP8_SPLIT_MAX_ROWS=96).

def nosplit_route(t):
    """The served non-split attention call at T rows under the current env: "fused" | "attend_merge"."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused
    fused = msa_dcp_fused.eligible(t, envs.TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS, dcp=DCP, kv_heads=1)
    return "fused" if fused else "attend_merge"


@contextlib.contextmanager
def pair_permutes(n):
    """msa_dcp's DCP-2 permutes ([(0, 1), (1, 0)] over `axis`) as pair swaps r <-> r ^ 1 over the n-rank mesh axis
    "x" (the served op runs them over the DCP mesh axis of each pair: the same copies)."""
    orig = jax.lax.ppermute

    def ppermute(x, axis_name, perm):
        if axis_name == "x" and sorted(perm) == [(0, 1), (1, 0)]:
            perm = [(r, r ^ 1) for r in range(n)]
        return orig(x, axis_name, perm)

    jax.lax.ppermute = ppermute
    try:
        yield
    finally:
        jax.lax.ppermute = orig


def served_nosplit_front(qkv, cos_sin, qkt, kv, idx, sc, row0, meta, cfg):
    """served score_op of a non-split step: (rotated q [8, T, D], this rank's merged candidates [T, 2K], kv, idx,
    scale pages)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, qk_norm_rope
    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(qkv, cos_sin, qkt, num_heads=HQ, num_kv_heads=1, head_dim=D,
                                                eps=1e-6, q_head_major=True, interpret=cfg.interpret)
    kv, idx, sc_v, cand = msa_dcp.msa_write_and_candidates_dcp(
        k[:, None], v[:, None], iq[:, None], ik, kv, idx, sl, bt, cu, dist, topk=TOPK,
        init_blocks=C.FROM["init_blocks"], local_blocks=C.FROM["local_blocks"], rank=C._dcp_rank(), dcp=DCP,
        scale_cache=msa_fp4.with_row0(sc, row0), interpret=cfg.interpret, decode_rows=C.ROWS)
    return msa_fp4.rotate_queries(q), cand, kv, idx, msa_fp4.pages_of(sc_v)


def served_nosplit_attend(dr, qr, kv, cand, sc, row0, meta, had, cfg, axis=None):
    """The served non-split attention call (nosplit_route) -> o [T, Hl D]. axis: the DCP axis (default: the
    fused call's cases._attn_axis(cfg); attend_and_merge's pair permutes over "x" via pair_permutes)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_fused, msa_fp4
    sl, bt, cu = meta[:3]
    t = qr.shape[1]
    kw = dict(dcp=DCP, sm_scale=D ** -0.5, topk=TOPK, interpret=cfg.interpret)
    if nosplit_route(t) == "fused":
        o = msa_dcp_fused.fused_attend_and_merge(dr, qr, kv, cand, sl, bt, cu, msa_fp4.with_row0(sc, row0), had,
                                                 axis=axis or C._attn_axis(cfg), **kw)
    else:
        scope = pair_permutes(cfg.n) if axis is None and cfg.n > DCP else contextlib.nullcontext()
        with scope:
            o = msa_dcp.attend_and_merge(dr, qr, kv, cand, sl, bt, cu, msa_fp4.with_row0(sc, row0), had,
                                         axis=axis or "x", **kw)
    return o.reshape(t, -1)


def _served_nosplit_fn(cfg):
    sn = C._scale_name(cfg, 0)

    def fn(o):
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        row0 = _row0(cfg)
        qr, cand, kv, idx, sc = served_nosplit_front(o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"], o["idx_00"],
                                                     o[sn], row0, meta, cfg)
        att = served_nosplit_attend(C._dcp_rank(), qr, kv, cand, sc, row0, meta, o["hadamard"], cfg)
        xa = served_c32_oproj(att, o["wo_00"], o["so_00"], cfg)
        return {"xa": xa, "residual": o["residual"], "kv_00": kv, "idx_00": idx, sn: sc}
    return fn


def served_c32_nosplit(t, cfg):
    """The served c32 composition at T past the split window (T256: fused; T288: attend_and_merge): same operands /
    outputs / carry as served_c32 and mkb_c32_split."""
    _, pages = _operands(t, cfg)
    return _case("served_c32_nosplit", t, cfg, _served_nosplit_fn(cfg), pages)


def served_c32_nosplit_mixed(t, cfg):
    """served_c32_nosplit on a mixed step (mixed_step_meta: a MIXED_BIG-row request + 8-row requests; T160 / 192 /
    224 with 136): the served non-split composition, its indexer's lax.cond taking the large class."""
    _, pages = _operands(t, cfg, mixed=True)
    return _case("served_c32_nosplit_mixed", t, cfg, _served_nosplit_fn(cfg), pages, mixed=True)


# ---- MKB Tier A, non-split indexer + fused pk ------------------------------------------------------------------

def mkb_attn_ns(ops, cfg, *, debug=False):
    """Per rank: layers_call(moe=ATTN) on the _operands dict (non-split in-kernel indexer, fused from scores)."""
    from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, layer as ly, layer_adapter as la
    from vllm_torchtpu.kernels.experimental.mkb import prologue
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4, msa_write
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
    row0 = _row0(cfg)
    sn = C._scale_name(cfg, 0)
    qkv, res = ops["qkv"], ops["residual"]
    t, nq = qkv.shape
    kv, idx, sc = ops["kv_00"], ops["idx_00"], ops[sn]
    interpret = cfg.interpret
    dr = C._dcp_rank()
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=ops["cos_sin"])
    if TRACE_MODE:
        from vllm_torchtpu.models.minimax_m3 import mkb_backbone
        scope = mkb_backbone.env_scope(dict(
            (k, v or None) for k, _, v in (i.partition("=") for i in C32_MKB_TRACE_ENV.split(";"))))
    else:
        scope = fused_opt(MKB_FUSED_OPT)
    with scope:
        plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=DCP,
                                                                      topk=TOPK, decode_rows=C.ROWS))
        wpl = la.write_plan(plan, kv.shape[0], sl.shape[0])
        if plan.attn_table.shape != plan.table.shape:
            raise NotImplementedError("mkb_attn_ns: one table for the indexer and the fused call")
        pps = bt.shape[0] // sl.shape[0]
        k0 = jnp.zeros((ly.write_rows(t), 1, D), BF16)
        wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], wpl["pages"], wpl["slots"],
                                      max_runs=wpl["max_runs"], parts=True)
        fp = msa_dcp_fused.fused_attend_and_merge(
            dr, jnp.zeros((HQ, t, D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
            msa_fp4.with_row0(sc, row0), ops["hadamard"], axis=attn_stage.dcp_partner("x"), dcp=DCP,
            sm_scale=D ** -0.5, topk=TOPK, from_scores=C.FROM, parts=True, interpret=interpret)
        isc = indexer_loop.scratch_shapes(idx.shape, idx.dtype, plan.table.shape, plan.table.dtype)[0]
        geom = ly.LayerGeom(t=t, h=cfg.h, nq_heads=HQ, d=D, rotary=ops["cos_sin"].shape[1], nq=nq,
                            q_pad=plan.q_pad, max_tiles=plan.max_tiles, pages_per_seq=pps, max_runs=wpl["max_runs"],
                            e=cfg.e, is2=2 * cfg.is_)
        me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
        call = ly.layers_call(geom, 1, write_parts=[wp], fused_parts=[fp], ka_parts=None, idx_scratch=isc,
                              interpret=interpret, me=me, debug=debug, moe=ly.ATTN)
        partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(D, ops["cos_sin"].shape[1]))
        smem = [*wpl["tables"], plan.work, plan.tile_info, plan.seq_pages, plan.nwork, plan.col, plan.sp,
                jnp.zeros((1,), I32)]
        shared = dict(qkv=qkv, res=res, cos_sin=ops["cos_sin"], partner=partner, factors=factors, table=plan.table,
                      words=plan.words, pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1),
                      s_table=ops["s_table"] if "s_table" in ops else la._s_table(interpret))
        per = dict(qk_tab=ops["qkt_00"].astype(F32), kv=kv, idx=idx, sc=sc, o_w=ops["wo_00"],
                   o_s=ops["o_s_00"] if "o_s_00" in ops else ops["so_00"].reshape(1, -1).astype(F32))
        xa, r2, *dbg = call(*smem, *[shared[n] for n in ly.SHARED], *[per[n] for n in ly.ATTN_PER_LAYER])
    xa, r2, kv, idx, sc = lax.optimization_barrier((xa, r2, kv, idx, sc))
    out = {"xa": xa, "residual": r2, "kv_00": kv, "idx_00": idx, sn: sc}
    out.update(zip(ly.DEBUG_OUTPUTS, dbg))
    return out


def mkb_c32_ns(t, cfg):
    _, pages = _operands(t, cfg)
    return _case("mkb_c32_ns", t, cfg, functools.partial(mkb_attn_ns, cfg=cfg), pages)


# ---- MKB-B: the bitwise split layer (mkb.c32_layer) ------------------------------------------------------------

def mkb_attn_split(ops, cfg, *, debug=False):
    """Per rank: the _operands dict -> served_c32's outputs through c32_prologue + one c32_split_layer call."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_prologue, layer_adapter as la
    sn = C._scale_name(cfg, 0)
    qkv = ops["qkv"]
    t = qkv.shape[0]
    kv, idx, sc = ops["kv_00"], ops["idx_00"], ops[sn]
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    me = lax.axis_index("x").astype(I32).reshape(1)
    lanes = cfg.n // DCP
    plan = c32_prologue.c32_prologue(sl, bt, cu, dist, ops["hadamard"], num_tokens=t, dcp_rank=C._dcp_rank(),
                                     lane=me // DCP, lanes=lanes, kv_cache=kv, index_cache=idx, scale_cache=sc,
                                     dcp=DCP, topk=TOPK, decode_rows=C.ROWS, q_heads=HQ)
    s_table = ops["s_table"] if "s_table" in ops else la._s_table(cfg.interpret)
    geom = c32_layer.C32Geom(t=t, h=cfg.h, nq_heads=HQ, d=D, rotary=ops["cos_sin"].shape[1], nq=qkv.shape[1],
                             n=cfg.n, dcp=DCP, topk=TOPK, oproj_at=cfg.oproj_at)
    alias = cfg.interpret  # the CPU interpreter does not carry write-through writes out
    xa, kv, idx, sc, *dbg = c32_layer.c32_split_layer(
        plan, (sl, bt, cu), qkv, ops["cos_sin"], ops["qkt_00"], kv, idx, sc, ops["wo_00"],
        ops["so_00"].reshape(1, -1).astype(jnp.float32), s_table, me, row0=_row0(cfg), geom=geom,
        interpret=cfg.interpret, alias_caches=alias, debug=debug)
    if not alias:  # write-through: the caches leave tied to the call
        xa, kv, idx, sc = lax.optimization_barrier((xa, kv, idx, sc))
    out = {"xa": xa, "residual": ops["residual"], "kv_00": kv, "idx_00": idx, sn: sc}
    out.update(zip(c32_layer.DEBUG_OUTPUTS, dbg))
    return out


def mkb_c32_split(t, cfg):
    """MKB-B c32 split layer (served env, served fused opt): same operands / outputs / carry as served_c32, so a
    bitwise pair with it."""
    _, pages = _operands(t, cfg)
    return _case("mkb_c32_split", t, cfg, functools.partial(mkb_attn_split, cfg=cfg), pages)


STK_L = int(os.environ.get("MKB_STK_L", "60"))  # KV_STACK mb: stack rows (layers)
STK_AT = int(os.environ.get("MKB_STK_AT", "30"))  # the layer the stacked arm reads


def _stk_operands(t, cfg):
    """_operands with the layer caches as KV_STACK stacks: kv_stk [L, pages, ...], idx_stk, scale stack [L / 4, ...]."""
    ops, pages = _operands(t, cfg)
    sn = C._scale_name(cfg, 0)
    out = []
    for o in ops:
        if o.name in ("kv_00", "idx_00", sn):
            rows = -(-STK_L // 4) if o.name == sn else STK_L
            # every row = the per-layer operand (cases.Pool builds stacks from `stack`): row STK_AT is the
            # per-layer arm's cache, so xa pairs bitwise with mkb_c32_split
            out.append(dataclasses.replace(o, name=o.name + "_stk", shape=(rows, *o.shape), init=None, stacked=True,
                                           stack=(o,) * rows))
        else:
            out.append(o)
    return out, pages


def mkb_attn_split_stk(ops, cfg):
    """mkb_attn_split on the KV_STACK stacks (c32_split_layer kv_layer=STK_AT: rows read in place)."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_prologue, layer_adapter as la
    sn = C._scale_name(cfg, 0)
    qkv = ops["qkv"]
    t = qkv.shape[0]
    kv, idx, sc = ops["kv_00_stk"], ops["idx_00_stk"], ops[sn + "_stk"]
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    me = lax.axis_index("x").astype(I32).reshape(1)
    lanes = cfg.n // DCP
    plan = c32_prologue.c32_prologue(sl, bt, cu, dist, ops["hadamard"], num_tokens=t, dcp_rank=C._dcp_rank(),
                                     lane=me // DCP, lanes=lanes, kv_cache=kv[0], index_cache=idx[0],
                                     scale_cache=sc[0], dcp=DCP, topk=TOPK, decode_rows=C.ROWS, q_heads=HQ)
    s_table = ops["s_table"] if "s_table" in ops else la._s_table(cfg.interpret)
    geom = c32_layer.C32Geom(t=t, h=cfg.h, nq_heads=HQ, d=D, rotary=ops["cos_sin"].shape[1], nq=qkv.shape[1],
                             n=cfg.n, dcp=DCP, topk=TOPK, oproj_at=cfg.oproj_at)
    alias = cfg.interpret
    xa, kv, idx, sc, *_ = c32_layer.c32_split_layer(
        plan, (sl, bt, cu), qkv, ops["cos_sin"], ops["qkt_00"], kv, idx, sc, ops["wo_00"],
        ops["so_00"].reshape(1, -1).astype(jnp.float32), s_table, me, row0=_row0(cfg), geom=geom,
        interpret=cfg.interpret, alias_caches=alias, kv_layer=jnp.full((1,), STK_AT, I32))
    if not alias:
        xa, kv, idx, sc = lax.optimization_barrier((xa, kv, idx, sc))
    return {"xa": xa, "residual": ops["residual"], "kv_00_stk": kv, "idx_00_stk": idx, sn + "_stk": sc}


def mkb_c32_split_stk(t, cfg):
    """mkb_c32_split reading row STK_AT of KV_STACK stacks: pair with mkb_c32_split on xa (time + bits)."""
    ops, pages = _stk_operands(t, cfg)
    sn = C._scale_name(cfg, 0)
    outs = ("xa", "residual", "kv_00_stk", "idx_00_stk", sn + "_stk")
    carry = {"xa": "residual", "kv_00_stk": "kv_00_stk", "idx_00_stk": "idx_00_stk", sn + "_stk": sn + "_stk"}
    return C.Case("mkb_c32_split_stk", t, cfg, ops, functools.partial(mkb_attn_split_stk, cfg=cfg), outs, carry,
                  compare=("xa",), family="c32attn", meta=dict(pages=pages, layers=1))


# ---- MKB non-split: the served non-split composition as one parent call (mkb.c32_ns) ----------------------------

def mkb_attn_nsx(ops, cfg, *, debug=False):
    """Per rank: the _operands dict -> served_c32_nosplit's outputs through c32_ns.ns_prologue + one c32_ns_layer
    call (served env, served fused opt; candidates handed to the fused body 2-D as the served call gets them)."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_ns, layer_adapter as la
    sn = C._scale_name(cfg, 0)
    qkv = ops["qkv"]
    t = qkv.shape[0]
    kv, idx, sc = ops["kv_00"], ops["idx_00"], ops[sn]
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    me = lax.axis_index("x").astype(I32).reshape(1)
    plan = c32_ns.ns_prologue(sl, bt, cu, dist, ops["hadamard"], num_tokens=t, dcp_rank=C._dcp_rank(), kv_cache=kv,
                              index_cache=idx, scale_cache=sc, dcp=DCP, topk=TOPK, decode_rows=C.ROWS, q_heads=HQ)
    s_table = ops["s_table"] if "s_table" in ops else la._s_table(cfg.interpret)
    geom = c32_layer.C32Geom(t=t, h=cfg.h, nq_heads=HQ, d=D, rotary=ops["cos_sin"].shape[1], nq=qkv.shape[1],
                             n=cfg.n, dcp=DCP, topk=TOPK, oproj_at=cfg.oproj_at)
    alias = cfg.interpret
    xa, kv, idx, sc, *dbg = c32_ns.c32_ns_layer(
        plan, (sl, bt, cu), qkv, ops["cos_sin"], ops["qkt_00"], kv, idx, sc, ops["wo_00"],
        ops["so_00"].reshape(1, -1).astype(jnp.float32), s_table, me, row0=_row0(cfg), geom=geom,
        interpret=cfg.interpret, alias_caches=alias, debug=debug)
    if not alias:
        xa, kv, idx, sc = lax.optimization_barrier((xa, kv, idx, sc))
    out = {"xa": xa, "residual": ops["residual"], "kv_00": kv, "idx_00": idx, sn: sc}
    out.update(zip(c32_ns.DEBUG_OUTPUTS, dbg))
    return out


def mkb_c32_nsx(t, cfg):
    """MKB non-split c32 layer: same operands / outputs / carry as served_c32_nosplit (bitwise pair with it)."""
    _, pages = _operands(t, cfg)
    return _case("mkb_c32_nsx", t, cfg, functools.partial(mkb_attn_nsx, cfg=cfg), pages)


# ---- the c32ns call-site op (mkb_backbone ATTN_KIND=c32ns: padded prologue op body + lax.cond layer op body) --------

C32NS_MAX_T = int(os.environ.get("C32NS_MAX_T", "224"))  # the served MK_BACKBONE_MAX_TOKENS (prologue padding)


def _fallback_stub(kind):
    """c32_ns.c32_ns_fallback_layer stand-ins for the isolation variants: "zeros" (xa = 0, caches untouched: the
    cond with an empty other branch) or "mkb" (the MKB layer again: the cond with two equal branches)."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_ns
    from vllm_torchtpu.kernels.experimental.mkb import layer_adapter as la_

    def stub(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, me, *, row0, geom, decode_rows=8,
             interpret=False, alias_caches=None, debug=False):
        if kind == "zeros":
            return (jnp.zeros((geom.t, geom.h), BF16), kv, idx, sc)
        return c32_ns.c32_ns_layer(plan, meta[:3], qkv, cos_sin, qk_tab, kv, idx, sc, o_w,
                                   o_s.reshape(1, -1).astype(F32), la_._s_table(interpret), me, row0=row0,
                                   geom=geom, interpret=interpret, alias_caches=alias_caches)[:4]
    return stub


def _ns_plan_operands(t, cfg, mixed=False):
    """(c) the padded c32ns prologue op's outputs (but cos_sin) precomputed per rank on the host CPU backend from the
    case's step metadata, as case operands "p_<name>" ([n, *shape] per rank): the layer op body then sees the plan as
    inputs, as served (the prologue runs once per step in its own op), and the mb chain cannot recompute it."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    (sl, bt, cu, dist), pages = (mixed_step_meta if mixed else C.step_meta)(t, cfg, cfg.seed)
    old = mb.MAX_TOKENS
    mb.MAX_TOKENS = max(t, C32NS_MAX_T)
    try:
        pro = jax.jit(mb.ns_prologue_padded(mb._ns_prologue_fn(dcp=DCP, topk=TOPK, decode_rows=C.ROWS, q_heads=HQ)))
        cpu = jax.devices("cpu")[0]
        per = []
        with jax.default_device(cpu):
            had = jnp.asarray(np.asarray(msa_fp4.hadamard(D), np.float32), BF16)
            caches = (jnp.zeros((pages, C.PAGE // 8, 4, 2 * D), jnp.uint8),
                      jnp.zeros((pages, C.PAGE // 8 + 1, 4, D), jnp.uint8),
                      jnp.zeros((pages, msa_fp4.SCALE_ROWS, C.PAGE), F32))
            for r in range(cfg.n):
                outs = pro(jnp.asarray(sl), jnp.asarray(bt), jnp.asarray(cu), jnp.asarray(dist),
                           jnp.arange(t, dtype=I32), jnp.asarray([r % DCP], I32), jnp.zeros((t, 64), BF16), had,
                           *caches)
                per.append([np.asarray(x) for x in outs])
    finally:
        mb.MAX_TOKENS = old
    ops = []
    for i, nm in enumerate(mb.NS_PLAN_OUT):
        if nm == "cos_sin":
            continue
        v = np.stack([per[r][i] for r in range(cfg.n)])
        ops.append(C.Operand(f"p_{nm}", v.shape[1:], v.dtype, True, v))
    return ops


def mkb_attn_c32ns_op(ops, cfg, *, cond=True, pad=True, prologue_only=False, fallback=None, hoisted=False,
                      force_cond=False):
    """Per rank: the _operands dict -> served_c32_nosplit's outputs through the c32ns call site's two op bodies as
    served (mkb_backbone.ns_prologue_padded(_ns_prologue_fn) padded to C32NS_MAX_T, then ns_layer_core =
    c32_ns.c32_ns_or_fallback: lax.cond(small_ok, c32_ns_layer, the served non-split composition)).
    Isolation knobs (bench variants): cond=False calls c32_ns_layer directly on the unpadded plan (the MKB branch,
    no lax.cond); pad=False pads the prologue to this step's T (no padding); prologue_only runs the prologue alone
    (its outputs kept live through xa = residual + 0 * f(outputs)): its per-call cost in the chain; fallback=
    "zeros" / "mkb" replaces the cond's fallback branch (_fallback_stub) at trace time."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_ns
    from vllm_torchtpu.kernels.experimental.mkb import layer_adapter as la_
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    sn = C._scale_name(cfg, 0)
    qkv = ops["qkv"]
    t = qkv.shape[0]
    me = lax.axis_index("x").astype(I32).reshape(1)  # the bench's rank (served: the armed all-reduce rank operand)
    c = mb.C32Cfg(axis="x", n=cfg.n, dcp=DCP, hq=HQ, d=D, topk=TOPK, decode_rows=C.ROWS, eps=1e-6, row0=_row0(cfg),
                  interpret=cfg.interpret)
    old, old_fb, old_rows = mb.MAX_TOKENS, c32_ns.c32_ns_fallback_layer, c32_ns.LARGE_CLASS_ROWS
    if force_cond:  # keep the in-op cond on buckets that cannot hold a large-class request (the 0fdae73da3 skip off)
        c32_ns.LARGE_CLASS_ROWS = 0
    mb.MAX_TOKENS = max(t, C32NS_MAX_T) if pad else t  # trace-time static (the served op's padded sizes)
    if fallback is not None:
        c32_ns.c32_ns_fallback_layer = _fallback_stub(fallback)
    try:
        raw = mb._ns_prologue_fn(dcp=DCP, topk=TOPK, decode_rows=C.ROWS, q_heads=HQ)
        pro = mb.ns_prologue_padded(raw)
        meta = dict(seq_lens=ops["seq_lens"], block_tables=ops["block_tables"], query_start_loc=ops["cu_q_lens"],
                    request_distribution=ops["distribution"], positions=jnp.arange(t, dtype=I32),
                    dcp_rank=C._dcp_rank(), cos_sin_cache=ops["cos_sin"], hadamard=ops["hadamard"],
                    kv0=ops["kv_00"], idx0=ops["idx_00"], sc0=ops[sn])
        if hoisted:  # the plan as operands (cos_sin: the case's rows, the prologue's take at positions 0..T-1)
            p = {nm: ops[f"p_{nm}"] for nm in mb.NS_PLAN_OUT if nm != "cos_sin"}
            p["cos_sin"] = ops["cos_sin"]
            outs = list(p.values())
        else:
            outs = pro(*[meta[nm] for nm in mb.NS_META_IN])
            p = dict(zip(mb.NS_PLAN_OUT, outs))
        kv, idx, sc = ops["kv_00"], ops["idx_00"], ops[sn]
        if prologue_only:
            live = sum(jnp.sum(x.astype(F32)) for x in outs)
            xa = ops["residual"] + (live * 0).astype(BF16)
        elif cond:
            la = dict(p, qkv=qkv, sl=ops["seq_lens"], bt=ops["block_tables"], cu=ops["cu_q_lens"],
                      dist=ops["distribution"], tp_rank=me.reshape(1, 1), qk_tab=ops["qkt_00"], kv=kv, idx=idx,
                      sc=sc, o_w=ops["wo_00"], o_s=ops["so_00"])
            xa, kv, idx, sc = mb.ns_layer_core(c)(*[la[nm] for nm in mb.NS_LAYER_ARGS])
        else:  # ns_layer_core's unpadding, then the MKB branch alone
            plan_fn = mb._ns_plan_fn(DCP, TOPK, C.ROWS, HQ)
            sds = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype)  # noqa: E731
            cs_real, plan_real = jax.eval_shape(plan_fn, *[sds(meta[nm]) for nm in mb.NS_META_IN])
            cut = lambda x, r: x[tuple(slice(0, d) for d in r.shape)]  # noqa: E731
            leaves, tree = jax.tree_util.tree_flatten(plan_real)
            vals = [cut(p[nm], r) for nm, r in zip(mb.NS_PLAN_OUT[1:-1], leaves[:-1])]
            plan = jax.tree_util.tree_unflatten(tree, vals + [p["small_ok"].reshape(-1)[0] != 0])
            cos_sin = cut(p["cos_sin"], cs_real)
            geom = c32_layer.C32Geom(t=t, h=cfg.h, nq_heads=HQ, d=D, rotary=int(cos_sin.shape[1]),
                                     nq=int(qkv.shape[1]), n=cfg.n, dcp=DCP, topk=TOPK)
            xa, kv, idx, sc = c32_ns.c32_ns_layer(
                plan, (ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"]), qkv, cos_sin, ops["qkt_00"], kv,
                idx, sc, ops["wo_00"], ops["so_00"].reshape(1, -1).astype(F32), la_._s_table(cfg.interpret), me,
                row0=_row0(cfg), geom=geom, interpret=cfg.interpret, alias_caches=cfg.interpret)
    finally:
        mb.MAX_TOKENS, c32_ns.c32_ns_fallback_layer, c32_ns.LARGE_CLASS_ROWS = old, old_fb, old_rows
    if not cfg.interpret and not prologue_only:  # write-through: the caches leave tied to the call
        xa, kv, idx, sc = lax.optimization_barrier((xa, kv, idx, sc))
    return {"xa": xa, "residual": ops["residual"], "kv_00": kv, "idx_00": idx, sn: sc}


def _c32ns_variant(name, **kw):
    def factory(t, cfg):
        _, pages = _operands(t, cfg)
        case = _case(name, t, cfg, functools.partial(mkb_attn_c32ns_op, cfg=cfg, **kw), pages)
        if kw.get("hoisted"):
            case.operands = case.operands + _ns_plan_operands(t, cfg)
        return case
    factory.__name__ = name
    factory.__doc__ = f"mkb_c32ns_op isolation variant {kw} (pure decode; pair with served_c32_nosplit)"
    return factory


# isolation variants of mkb_c32ns_op (same operands as served_c32_nosplit; all but the prologue-only one bitwise)
c32ns_nocond = _c32ns_variant("c32ns_nocond", cond=False)                 # (a) padded prologue, MKB branch only
c32ns_unpad = _c32ns_variant("c32ns_unpad", pad=False)                    # (b) cond, prologue at this T's sizes
c32ns_nocond_unpad = _c32ns_variant("c32ns_nocond_unpad", cond=False, pad=False)  # ~ mkb_c32_nsx (control)
c32ns_hoisted = _c32ns_variant("c32ns_hoisted", hoisted=True)       # (c) the plan as operands (served form)
c32ns_hoisted_cond = _c32ns_variant("c32ns_hoisted_cond", hoisted=True, force_cond=True)  # the cond kept at any T
c32ns_hoisted_nocond = _c32ns_variant("c32ns_hoisted_nocond", hoisted=True, cond=False)
c32ns_fb_zeros = _c32ns_variant("c32ns_fb_zeros", fallback="zeros")  # cond, empty fallback branch
c32ns_fb_mkb = _c32ns_variant("c32ns_fb_mkb", fallback="mkb")        # cond, both branches the MKB layer
c32ns_prologue = _c32ns_variant("c32ns_prologue", prologue_only=True)     # (c) the padded prologue alone
c32ns_prologue_unpad = _c32ns_variant("c32ns_prologue_unpad", prologue_only=True, pad=False)


def nsx_prologue_only(t, cfg):
    """mkb_c32_nsx's prologue alone (c32_ns.ns_prologue per call, outputs kept live): subtract from nsx."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_ns
    _, pages = _operands(t, cfg)
    sn = C._scale_name(cfg, 0)

    def fn(o):
        plan = c32_ns.ns_prologue(o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"],
                                  o["hadamard"], num_tokens=t, dcp_rank=C._dcp_rank(), kv_cache=o["kv_00"],
                                  index_cache=o["idx_00"], scale_cache=o[sn], dcp=DCP, topk=TOPK,
                                  decode_rows=C.ROWS, q_heads=HQ)
        live = sum(jnp.sum(x.astype(F32)) for x in jax.tree_util.tree_leaves(plan))
        return {"xa": o["residual"] + (live * 0).astype(BF16), "residual": o["residual"], "kv_00": o["kv_00"],
                "idx_00": o["idx_00"], sn: o[sn]}
    return _case("nsx_prologue_only", t, cfg, fn, pages)


def mkb_c32ns_op(t, cfg):
    """The c32ns call-site op on a pure decode step (small_ok 1, the MKB branch): pair with served_c32_nosplit."""
    _, pages = _operands(t, cfg)
    return _case("mkb_c32ns_op", t, cfg, functools.partial(mkb_attn_c32ns_op, cfg=cfg), pages)


def mkb_c32ns_mixed(t, cfg):
    """The c32ns call-site op on served_c32_nosplit_mixed's step (small_ok 0, the fallback branch): pair with
    served_c32_nosplit_mixed (same operands)."""
    _, pages = _operands(t, cfg, mixed=True)
    return _case("mkb_c32ns_mixed", t, cfg, functools.partial(mkb_attn_c32ns_op, cfg=cfg), pages, mixed=True)


# ---- why the in-op cond costs: bench re-implementations of c32_ns.c32_ns_or_fallback with candidate fixes ----------
# (condprobe, ns_callsite.md "Follow-up 3"). Deviceless HLO of the mb chain at T128 (cond forced) vs no cond:
#   - the MKB kernel's small constants (rope partner [128,128] / factors [2,64,128] bf16, the o_proj scale table
#     f32[1,768]) are sunk into the branch and copied to VMEM (copy-start / done) on every call, ahead of the kernel;
#     without the cond XLA keeps them out of the per-call path;
#   - the branch's result (the widen o_proj output bf16[T,6144]) lands in VMEM (S(1)) and is copied to HBM after the
#     conditional (copy-start of the cond result); without the cond the o_proj fusion writes HBM directly;
#   - the caches pass into the cond by reference (no copies), the plan slices are 3 small s32 slices.

def _cf_plan(ops, cfg, t):
    """The hoisted (c32ns_hoisted) plan operands -> (NsPlan, cos_sin) at this step's sizes."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    sds = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype)  # noqa: E731
    sn = C._scale_name(cfg, 0)
    meta = dict(seq_lens=ops["seq_lens"], block_tables=ops["block_tables"], query_start_loc=ops["cu_q_lens"],
                request_distribution=ops["distribution"], positions=jnp.arange(t, dtype=I32),
                dcp_rank=jnp.zeros((1,), I32), cos_sin_cache=ops["cos_sin"], hadamard=ops["hadamard"],
                kv0=ops["kv_00"], idx0=ops["idx_00"], sc0=ops[sn])
    plan_fn = mb._ns_plan_fn(DCP, TOPK, C.ROWS, HQ)
    _, plan_real = jax.eval_shape(plan_fn, *[sds(meta[nm]) for nm in mb.NS_META_IN])
    cut = lambda x, r: x[tuple(slice(0, d) for d in r.shape)]  # noqa: E731
    leaves, tree = jax.tree_util.tree_flatten(plan_real)
    vals = [cut(ops[f"p_{nm}"], r) for nm, r in zip(mb.NS_PLAN_OUT[1:-1], leaves[:-1])]
    return jax.tree_util.tree_unflatten(tree, vals + [ops["p_small_ok"].reshape(-1)[0] != 0]), ops["cos_sin"]


def mkb_attn_c32ns_condfix(ops, cfg, *, consts=False, oproj_out=False, pin_out=False):
    """c32_ns.c32_ns_or_fallback's lax.cond (always on) re-implemented with candidate fixes, plan as operands:
    consts: the MKB kernel's rope matrices and o_proj scale table built OUTSIDE the cond (optimization_barrier'd
    values, passed in as cond operands rather than constants sunk into the branch); oproj_out: both branches return
    the attention output and the (widen, T > FP8_SPLIT_MAX_ROWS) o_proj runs once after the cond; pin_out: the
    branch result constrained to HBM (not usable in the mb chain: the <hbm> type leaks into the loop carry and
    plain jnp ops reject it; kept for one-shot probes)."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_ns, oproj_stage
    from vllm_torchtpu.kernels.experimental.mkb import layer_adapter as la_
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
    from jax.experimental.pallas import tpu as pltpu
    sn = C._scale_name(cfg, 0)
    qkv = ops["qkv"]
    t = qkv.shape[0]
    interpret = cfg.interpret
    me = lax.axis_index("x").astype(I32).reshape(1)
    plan, cos_sin = _cf_plan(ops, cfg, t)
    meta = (ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"])
    o_w, o_s = ops["wo_00"], ops["so_00"]
    geom = c32_layer.C32Geom(t=t, h=cfg.h, nq_heads=HQ, d=D, rotary=int(cos_sin.shape[1]), nq=int(qkv.shape[1]),
                             n=cfg.n, dcp=DCP, topk=TOPK)
    if oproj_out:
        form = oproj_stage.served_oproj_form(t, HQ * D, cfg.h)
        assert form == "widen", (t, form)  # both branches then end in the same XLA dot
    s_table = la_._s_table(interpret)
    rope = None
    if consts:
        rope = tuple(lax.optimization_barrier(jnp.asarray(m, BF16)) for m in qnr._rope_matrices(D, geom.rotary))
        s_table = lax.optimization_barrier(s_table)
    o_s2 = o_s.reshape(1, -1).astype(F32)
    if consts:
        o_s2 = lax.optimization_barrier(o_s2)
    alias = interpret
    real_oproj, real_rope = oproj_stage.served_oproj_at, qnr._rope_matrices

    def patched(fn, use_rope):
        def run(*a, **k):
            if oproj_out:
                oproj_stage.served_oproj_at = lambda x, *_a, **_k: x
            if use_rope and rope is not None:
                qnr._rope_matrices = lambda *_a, **_k: rope
            try:
                return fn(*a, **k)
            finally:
                oproj_stage.served_oproj_at, qnr._rope_matrices = real_oproj, real_rope
        return run

    def out(res):
        xa, rest = res[0], res[1:4]
        if pin_out and not interpret:
            xa = pltpu.with_memory_space_constraint(xa, pltpu.HBM)
        return (xa, *rest) if alias else xa

    def mkb(o):
        q_, kv_, idx_, sc_ = o
        return out(patched(c32_ns.c32_ns_layer, True)(
            plan, meta[:3], q_, cos_sin, ops["qkt_00"], kv_, idx_, sc_, o_w, o_s2, s_table, me, row0=_row0(cfg), geom=geom, interpret=interpret, alias_caches=alias))

    def fallback(o):
        q_, kv_, idx_, sc_ = o
        return out(patched(c32_ns.c32_ns_fallback_layer, False)(
            plan, meta, q_, cos_sin, ops["qkt_00"], kv_, idx_, sc_, o_w, o_s, me, row0=_row0(cfg), geom=geom,
            decode_rows=C.ROWS, interpret=interpret, alias_caches=alias))

    kv, idx, sc = ops["kv_00"], ops["idx_00"], ops[sn]
    res = lax.cond(plan.small_ok, mkb, fallback, (qkv, kv, idx, sc))
    xa, kv, idx, sc = res if alias else (res, kv, idx, sc)
    if oproj_out:
        xa = real_oproj(xa, o_w, o_s.reshape(-1), interpret=interpret)
    if not interpret:
        xa, kv, idx, sc = lax.optimization_barrier((xa, kv, idx, sc))
    return {"xa": xa, "residual": ops["residual"], "kv_00": kv, "idx_00": idx, sn: sc}


def _condfix_variant(name, mixed=False, **kw):
    def factory(t, cfg):
        _, pages = _operands(t, cfg, mixed)
        case = _case(name, t, cfg, functools.partial(mkb_attn_c32ns_condfix, cfg=cfg, **kw), pages, mixed=mixed)
        case.operands = case.operands + _ns_plan_operands(t, cfg, mixed)
        return case
    factory.__name__ = name
    factory.__doc__ = f"c32ns cond-cost variant {kw} ({'mixed: pair with served_c32_nosplit_mixed' if mixed else 'pair with served_c32_nosplit'})"
    return factory


c32ns_cf_base = _condfix_variant("c32ns_cf_base")                              # the cond as served (control)
c32ns_cf_consts = _condfix_variant("c32ns_cf_consts", consts=True)
c32ns_cf_oproj = _condfix_variant("c32ns_cf_oproj", oproj_out=True)
c32ns_cf_co = _condfix_variant("c32ns_cf_co", consts=True, oproj_out=True)
c32ns_mixed_cf_base = _condfix_variant("c32ns_mixed_cf_base", mixed=True)
c32ns_mixed_cf_co = _condfix_variant("c32ns_mixed_cf_co", mixed=True, consts=True, oproj_out=True)


# ---- KV_STACK experiment: per-layer buffers + lax.switch on the layer (MKB_SW_L buffers) ---------------------------
# Each branch runs the per-layer (unstacked) op on its own layer's caches, so every custom call sees a per-layer-sized
# operand; the layer is traced (optimization_barrier), as the served fori index.

SW_L = int(os.environ.get("MKB_SW_L", "60"))


def served_c32_sw(t, cfg):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, qk_norm_rope
    ops, pages = _operands(t, cfg)
    sn = C._scale_name(cfg, 0)
    nsc = -(-SW_L // 4)
    names = {"kv_00": SW_L, "idx_00": SW_L, sn: nsc}
    out_ops = []
    for o in ops:
        if o.name in names:
            # each buffer = the per-layer operand (so xa pairs bitwise with served_c32)
            out_ops += [dataclasses.replace(o, name=f"{o.name}_r{i}", init=None, derive=(lambda x: x, (o,)))
                        for i in range(names[o.name])]
        else:
            out_ops.append(o)
    row0 = _row0(cfg)

    def fn(o):
        sl, bt, cu, dist = meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        layer = lax.optimization_barrier(jnp.int32(STK_AT))
        kvs = tuple(o[f"kv_00_r{i}"] for i in range(SW_L))
        idxs = tuple(o[f"idx_00_r{i}"] for i in range(SW_L))
        scs = tuple(o[f"{sn}_r{i}"] for i in range(nsc))
        q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(o["qkv"], o["cos_sin"], o["qkt_00"], num_heads=HQ, num_kv_heads=1,
                                                    head_dim=D, eps=1e-6, q_head_major=True, interpret=cfg.interpret)
        dr = C._dcp_rank()
        lane = (lax.axis_index("x") // DCP).astype(I32).reshape(1)
        heads = group_gather(iq[:, None], cfg)
        index_q = jnp.transpose(heads[:, :, 0], (1, 0, 2))

        def write(l):
            def br(kvs, idxs, scs):
                kv, idx, sc = msa_dcp.msa_write_dcp(k[:, None], v[:, None], ik, kvs[l], idxs[l], sl, bt, cu, rank=dr,
                                                    dcp=DCP, scale_cache=msa_fp4.with_row0(scs[l // 4], row0),
                                                    interpret=cfg.interpret)
                kvs, idxs, scs = list(kvs), list(idxs), list(scs)
                kvs[l], idxs[l], scs[l // 4] = kv, idx, msa_fp4.pages_of(sc)
                return tuple(kvs), tuple(idxs), tuple(scs)
            return br
        kvs, idxs, scs = lax.switch(layer, [write(l) for l in range(SW_L)], kvs, idxs, scs)

        def cand(l):
            def br(idxs, scs):
                return msa_dcp.split_candidates(index_q, idxs[l], sl, bt, cu, dist, topk=TOPK,
                                                init_blocks=C.FROM["init_blocks"], local_blocks=C.FROM["local_blocks"],
                                                rank=dr, part=lane, parts=index_q.shape[1], dcp=DCP, cache_heads=1,
                                                scale_cache=msa_fp4.with_row0(scs[l // 4], row0),
                                                interpret=cfg.interpret)
            return br
        parts = lax.switch(layer, [cand(l) for l in range(SW_L)], idxs, scs)
        g = parts.shape[0]
        cnd = group_all_to_all(parts.reshape(g, 1, t, -1), cfg)[:, 0]
        qr = msa_fp4.rotate_queries(q)

        def fused(l):
            def br(kvs, scs):
                return served_c32_fused(dr, qr, kvs[l], cnd, scs[l // 4], row0, meta, o["hadamard"], cfg)
            return br
        att = lax.switch(layer, [fused(l) for l in range(SW_L)], kvs, scs)
        xa = served_c32_oproj(att, o["wo_00"], o["so_00"], cfg)
        r = {"xa": xa, "residual": o["residual"]}
        r.update({f"kv_00_r{i}": x for i, x in enumerate(kvs)})
        r.update({f"idx_00_r{i}": x for i, x in enumerate(idxs)})
        r.update({f"{sn}_r{i}": x for i, x in enumerate(scs)})
        return r
    cache_names = [o.name for o in out_ops if o.name.rsplit("_r", 1)[0] in names and "_r" in o.name]
    outs = ("xa", "residual", *cache_names)
    carry = {"xa": "residual", **{n: n for n in cache_names}}
    return C.Case("served_c32_sw", t, cfg, out_ops, fn, outs, carry, compare=("xa",), family="c32attn",
                  meta=dict(pages=pages, layers=1))
