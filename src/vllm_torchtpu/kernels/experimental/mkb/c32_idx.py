# SPDX-License-Identifier: Apache-2.0
"""c32 decode indexer cost: stage-isolating mb arms of the served NON-split attention (c32_attn.served_c32_nosplit).

The c32 served env (c32_attn.C32_ENV) with TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=0 (no index split at any T).
served_nosplit_front = qk_norm_rope -> msa_write_and_candidates_dcp, which is exactly msa_write_dcp (the writes)
followed by msa_dcp.candidates_dcp (the scoring half: rotate index q, msa._block_scores = msa_indexer.block_scores,
then decode_candidates_packed). The arms cut that composition into a ladder (same operands / outputs / carry as
c32_attn._case, so a Pool shares the operands across arms of a T):

  base_write   rope + KV/index/scale write                                    (no indexer, no attention)
  idx_scores   base_write + index-q rotate + block scores                      (msa_indexer.block_scores)
  idx_cands    idx_scores + decode candidates (top-k picks)                    (== served_nosplit_front's cand)
  attn_only    base_write + q rotate + the served attention call (nosplit_route: fused / attend_and_merge) on FIXED
               candidates (operand cand_fix, host-built: 2K distinct owned blocks per row incl. the newest) + o_proj
  served_ns    c32_attn.served_c32_nosplit (full reference)
  split_cands  the served SPLIT front (c32_attn.served_c32_front, T <= 224 in the dash env) without attention: the
               split indexer + its two group exchanges = split_cands - base_write (what c32 serves at T32..T128)

Stage costs from device_us: scores = idx_scores - base_write; picks = idx_cands - idx_scores; indexer =
idx_cands - base_write (cross-check: served_ns - attn_only).

Liveness: xa feeds the next call's residual (c32_attn._case carry). The front-only arms have no o_proj, so xa is
the residual with element [0, 0] updated by a predicate of one element of the stage's last output (never true for
finite values: xa == residual numerically). A slice of a custom call's output keeps the whole call; the update is
in place on the fori_loop carry.

    M=vllm_torchtpu.kernels.experimental.mkb.c32_idx
    PYTHONPATH=src python3 -m vllm_torchtpu.kernels.experimental.mkb.tools.mb \\
      --tokens 16,32,48,64,96,128,160,192,224,256 \\
      --arms $M:base_write,$M:idx_scores,$M:idx_cands,$M:attn_only,$M:served_ns,$M:split_cands --pairs "" \\
      --reps 8 --iters 20 --prof --set layers=1 --json c32_idx.json
    PYTHONPATH=src python3 -m vllm_torchtpu.kernels.experimental.mkb.c32_idx c32_idx.json   # analyze(): slope, share, e2e
"""

import os

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as A  # applies C32_ENV first

os.environ["TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS"] = "0"

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
DCP, TOPK, D, HQ, PAGE, ROWS = C.DCP, C.TOPK, C.D, C.HQ, C.PAGE, C.ROWS


def _meta(o):
    return (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])


def _live(res, x):
    """residual with [0, 0] += (x's first element > 1e30): a data dependence on x that never changes a value."""
    flag = (x.reshape(-1)[:1].astype(F32) > 1e30).astype(F32)
    v = (res[:1, :1].astype(F32) + flag.reshape(1, 1)).astype(res.dtype)
    return lax.dynamic_update_slice(res, v, (0, 0))


def rope_write(o, cfg):
    """qk_norm_rope + msa_write_dcp (the write half of msa_write_and_candidates_dcp): (q, iq, kv, idx, sc_v)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, qk_norm_rope
    sn = C._scale_name(cfg, 0)
    sl, bt, cu, _ = _meta(o)
    q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(o["qkv"], o["cos_sin"], o["qkt_00"], num_heads=HQ, num_kv_heads=1,
                                                head_dim=D, eps=1e-6, q_head_major=True, interpret=cfg.interpret)
    kv, idx, sc_v = msa_dcp.msa_write_dcp(k[:, None], v[:, None], ik, o["kv_00"], o["idx_00"], sl, bt, cu,
                                          rank=C._dcp_rank(), dcp=DCP,
                                          scale_cache=msa_fp4.with_row0(o[sn], A._row0(cfg)),
                                          interpret=cfg.interpret)
    return q, iq, kv, idx, sc_v


def block_scores(iq, idx, sc_v, meta, cfg):
    """candidates_dcp's decode branch with one index head up to the scores: rotate index q, local lens,
    msa._block_scores -> [T, 1, P] (what return_scores returns)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_fp4, msa_indexer
    sl, bt, cu, dist = meta
    t = iq.shape[0]
    assert not msa_indexer.is_prefill_step(t, sl.shape[0], ROWS), "decode step expected"
    rank = C._dcp_rank()[0]
    index_q = msa_fp4.rotate_queries(iq[:, None])
    local = msa_dcp.local_seq_lens(sl, block_size=PAGE, rank=rank, dcp=DCP)
    return msa._block_scores(index_q, idx, local, bt, cu, dist[2], cfg.interpret, sc_v, msa_fp4.index_scale_row(1))


def candidates(iq, idx, sc_v, meta, cfg):
    """msa_dcp.candidates_dcp exactly as msa_write_and_candidates_dcp calls it (decode_rows = 1 + K) -> [T, 2K]."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    sl, bt, cu, dist = meta
    return msa_dcp.candidates_dcp(iq[:, None], idx, sl, bt, cu, dist, block_size=PAGE, topk=TOPK,
                                  init_blocks=C.FROM["init_blocks"], local_blocks=C.FROM["local_blocks"],
                                  rank=C._dcp_rank(), dcp=DCP, scale_cache=sc_v, interpret=cfg.interpret,
                                  decode_rows=ROWS)


def _out(o, cfg, xa, kv, idx, sc_v):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    sn = C._scale_name(cfg, 0)
    return {"xa": xa, "residual": o["residual"], "kv_00": kv, "idx_00": idx, sn: msa_fp4.pages_of(sc_v)}


# ---- fixed candidates (attn_only) ---------------------------------------------------------------------------------

def fixed_candidates(t, cfg, seed=7):
    """Host-built packed candidates [n, T, 2K] f32 per rank, in the served format (pack_candidates: scores
    descending, then global block ids as f32; missing picks (-inf, -1)): row r of request j (position p) picks
    min(K, owned) distinct blocks b of its context with b % DCP == rank, always the newest owned one."""
    (sl, _, cu, _), _ = C.step_meta(t, cfg, cfg.seed)
    rng = np.random.default_rng(seed + t)
    out = np.zeros((cfg.n, t, 2 * TOPK), np.float32)
    out[..., :TOPK] = -np.inf
    out[..., TOPK:] = -1.0
    reqs = t // ROWS
    for r in range(cfg.n):
        rank = r % DCP
        for j in range(reqs):
            for i in range(cu[j], cu[j + 1]):
                pos = sl[j] - (cu[j + 1] - i)
                nblk = pos // PAGE + 1
                owned = np.arange(rank, nblk, DCP)
                if owned.size == 0:
                    continue
                newest = owned[-1]
                rest = rng.choice(owned[:-1], size=min(TOPK - 1, owned.size - 1), replace=False)
                blks = np.concatenate([[newest], rest]).astype(np.float32)
                sc = np.sort(rng.uniform(0.0, 1.0, blks.size).astype(np.float32))[::-1]
                sc[0] = 1e4  # the forced newest block first
                out[r, i, :blks.size] = sc
                out[r, i, TOPK:TOPK + blks.size] = blks
    return out


def _case(name, t, cfg, fn, extra=()):
    case = A._case(name, t, cfg, fn, A._operands(t, cfg)[1])
    case.operands = case.operands + list(extra)
    case.family = "c32idx"
    return case


# ---- arms ---------------------------------------------------------------------------------------------------------

def base_write(t, cfg):
    def fn(o):
        q, _, kv, idx, sc_v = rope_write(o, cfg)
        return _out(o, cfg, _live(o["residual"], q), kv, idx, sc_v)
    return _case("base_write", t, cfg, fn)


def idx_scores(t, cfg):
    def fn(o):
        q, iq, kv, idx, sc_v = rope_write(o, cfg)
        s = block_scores(iq, idx, sc_v, _meta(o), cfg)
        return _out(o, cfg, _live(_live(o["residual"], q), s), kv, idx, sc_v)
    return _case("idx_scores", t, cfg, fn)


def idx_cands(t, cfg):
    def fn(o):
        q, iq, kv, idx, sc_v = rope_write(o, cfg)
        cand = candidates(iq, idx, sc_v, _meta(o), cfg)
        return _out(o, cfg, _live(_live(o["residual"], q), cand), kv, idx, sc_v)
    return _case("idx_cands", t, cfg, fn)


def attn_only(t, cfg):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    cand_op = C.Operand("cand_fix", (t, 2 * TOPK), F32, True, fixed_candidates(t, cfg))

    def fn(o):
        q, _, kv, idx, sc_v = rope_write(o, cfg)
        sc = msa_fp4.pages_of(sc_v)
        att = A.served_nosplit_attend(C._dcp_rank(), msa_fp4.rotate_queries(q), kv, o["cand_fix"], sc,
                                      A._row0(cfg), _meta(o), o["hadamard"], cfg)
        xa = A.served_c32_oproj(att, o["wo_00"], o["so_00"], cfg)
        return _out(o, cfg, xa, kv, idx, sc_v)
    return _case("attn_only", t, cfg, fn, [cand_op])


def split_cands(t, cfg):
    """The SERVED c32 front at T <= 224 (the split indexer: index-q group gather, write, split_candidates, parts
    all-to-all; c32_attn.served_c32_front) with no attention: split indexer + exchanges = split_cands - base_write.
    Same arm under any INDEX_SPLIT env (it calls split_candidates directly)."""
    def fn(o):
        qr, cand, kv, idx, sc = A.served_c32_front(o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"], o["idx_00"],
                                                    o[C._scale_name(cfg, 0)], A._row0(cfg), _meta(o), cfg)
        sn = C._scale_name(cfg, 0)
        return {"xa": _live(_live(o["residual"], qr), cand), "residual": o["residual"], "kv_00": kv, "idx_00": idx,
                sn: sc}
    return _case("split_cands", t, cfg, fn)


served_ns = A.served_c32_nosplit

ARMS = ("base_write", "idx_scores", "idx_cands", "attn_only", "served_ns", "split_cands")


# ---- analysis of an mb --json over T ------------------------------------------------------------------------------
# c32 decode bucket mixes (steps per bucket) and the step model: 60 MSA layers, step ~13.5 ms.
MIXES = {"rs_ag": {32: 150, 48: 184, 96: 62, 128: 25},
         "port10": {48: 166, 64: 184, 96: 74, 128: 192, 160: 28}}
LAYERS, STEP_US = 60, 13500.0


def _fit(ts, ys):
    a = np.vstack([np.ones(len(ts)), np.asarray(ts, float)]).T
    (c, b), *_ = np.linalg.lstsq(a, np.asarray(ys, float), rcond=None)
    return float(c), float(b)


def analyze(results, cut=(0.1, 0.2, 0.3, 0.5), fit_max_t=160):
    """mb results (list of records) -> dict: per-T stage costs (us per layer per rank), the per-row slope fit over
    T <= fit_max_t (the "defer" regime: past T160 the non-split scores buffer exceeds 10 MiB and leaves VMEM), the
    indexer share of the attention layer, and the e2e fraction of an X% indexer cut per mix (interpolated at the
    bucket T; e2e = X * LAYERS * mean_mix(indexer(T)) / STEP_US)."""
    dev = {}
    for r in results:
        if "device_us" in r and "case" in r:
            dev.setdefault(r["case"], {})[r["t"]] = r["device_us"]
    ts = sorted(set(dev.get("base_write", {})) & set(dev.get("idx_cands", {})))
    rows = {}
    for t in ts:
        b = dev["base_write"][t]
        rec = dict(scores=dev.get("idx_scores", {}).get(t, np.nan) - b, idx=dev["idx_cands"][t] - b)
        rec["picks"] = rec["idx"] - rec["scores"]
        if t in dev.get("served_c32_nosplit", {}):
            rec["served"] = dev["served_c32_nosplit"][t]
            rec["share"] = rec["idx"] / rec["served"]
            if t in dev.get("attn_only", {}):
                rec["idx_xcheck"] = rec["served"] - dev["attn_only"][t]
        if t in dev.get("split_cands", {}):
            rec["split_idx"] = dev["split_cands"][t] - b
        rows[t] = rec
    out = dict(per_t=rows)
    fit_ts = [t for t in ts if t <= fit_max_t]
    for key in ("idx", "scores", "picks", "split_idx"):
        pts = [(t, rows[t][key]) for t in fit_ts if key in rows[t] and np.isfinite(rows[t][key])]
        if len(pts) >= 2:
            c, b = _fit(*zip(*pts))
            out[f"{key}_fit"] = dict(intercept_us=round(c, 2), us_per_row=round(b, 4), us_per_req=round(8 * b, 3),
                                     ms_per_req_step=round(8 * b * LAYERS / 1e3, 3))

    def at(key, t):
        pts = sorted((u, rows[u][key]) for u in rows if key in rows[u])
        return float(np.interp(t, [p[0] for p in pts], [p[1] for p in pts])) if pts else np.nan
    for mix, steps in MIXES.items():
        n = sum(steps.values())
        for key in ("idx", "split_idx"):
            mean = sum(at(key, t) * k for t, k in steps.items()) / n
            out[f"{mix}_{key}_mean_us_per_layer"] = round(mean, 2)
            out[f"{mix}_{key}_e2e_pct_per_cut"] = {f"{int(x * 100)}%": round(100 * x * LAYERS * mean / STEP_US, 2)
                                                   for x in cut}
    return out


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(analyze(json.load(open(sys.argv[1]))), indent=1, default=float))
