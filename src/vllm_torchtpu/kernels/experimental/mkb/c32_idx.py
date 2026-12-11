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

Indexer cut arms (CUT_ARMS, analyze_cuts; idx_cuts.md): idx_cands under a per-arm env (idx_p512, idx_defer12,
idx_rows8, idx_stack, idx_quad, idx_quad512), the plan glue forced into the chain (idx_chain, glue_chain) and the
q-side glue (base_chainq, idx_chainq); quad_numerics: candidate overlap / output change of quad (CPU interpret).
"""

import contextlib
import dataclasses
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


# ---- indexer cut candidates (idx_cuts.md): idx_cands under a per-arm env, applied while the arm's fn traces -------
# The served env's decode tiles: noclamp+defer+lanes+ds+spread+pages256+even (c32_attn.C32_ENV).
DOPT_ENV = "TPU_MINIMAX_M3_INDEXER_DECODE_OPT"
DOPT = A.C32_ENV[DOPT_ENV]


@contextlib.contextmanager
def arm_env(over):
    """os.environ with `over` (None unsets) while an arm traces, restored after. Clears the envs module cache and
    msa_indexer.block_scores' jit cache on entry and exit: block_scores is a jax.jit whose trace reads the env, and
    the arms of one mb process share it (a cached trace of another arm's env would be reused)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    def clear():
        cc = getattr(envs.__getattr__, "cache_clear", None)
        if cc is not None:
            cc()
        msa_indexer.block_scores.clear_cache()
    saved = {k: os.environ.get(k) for k in over}
    try:
        for k, v in over.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        clear()
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        clear()


def _dopt(*extra, drop=()):
    items = [x for x in DOPT.split("+") if x not in drop] + list(extra)
    return {DOPT_ENV: "+".join(items)}


TIGHT = "TPU_MINIMAX_M3_INDEXER_DECODE_TIGHT"  # msa_indexer.DECODE_TIGHT_ENV
# arm -> env. pages512: 512 pages per decode grid step (pps 4096 divides; bitwise). quad: fp8 queries, 4 pages per
# MXU row (numerics change; msa_indexer turns defer and lanes off with it). defer12: defer keeps outputs of up to
# 12 MiB resident (T192-T256: 10.5-11.5 MiB; bitwise). rows8: DECODE_TIGHT rows8 (MTP decode requests have 8 rows:
# 2 S tiles, no large class / conditional; bitwise while that holds).
CUT_ENVS = {
    "idx_p512": _dopt("pages512", drop=("pages256",)),
    "idx_defer12": {TIGHT: "defer12"},
    "idx_rows8": {TIGHT: "rows8"},
    "idx_stack": {**_dopt("pages512", drop=("pages256",)), TIGHT: "rows8"},
    "idx_quad": _dopt("quad"),
    "idx_quad512": _dopt("quad", "pages512", drop=("pages256",)),
}


def _cut(name, env):
    def factory(t, cfg):
        def fn(o):
            with arm_env(env):
                q, iq, kv, idx, sc_v = rope_write(o, cfg)
                cand = candidates(iq, idx, sc_v, _meta(o), cfg)
            return _out(o, cfg, _live(_live(o["residual"], q), cand), kv, idx, sc_v)
        return _case(name, t, cfg, fn)
    factory.__name__ = name
    factory.__doc__ = f"idx_cands under {env}"
    return factory


for _n, _e in CUT_ENVS.items():
    globals()[_n] = _cut(_n, _e)


# ---- per-step plan hoist: the indexer's layer-invariant glue, forced into the chain ------------------------------
# mb's chain is a fori_loop whose carry is (residual, kv, idx, scales): the metadata operands are loop-invariant, so
# XLA hoists every metadata-only computation (the class plan: tiles, work list, tile_info, col; local lens; token
# positions; table prefetch) out of the loop (chain HLO of idx_cands: those fusions sit in ENTRY). idx_cands thus
# times the indexer with a per-STEP plan; idx_chain ties the metadata to the carried residual (an
# optimization_barrier, no compute) so the plan is recomputed in every call, as a served layer that does not share
# it does. glue = idx_chain - idx_cands; glue_chain - base_write times the plan alone (not overlapped).

def _tied(o):
    """(meta, residual) through one optimization_barrier with the carried residual: not loop-invariant."""
    sl, bt, cu, dist, res = lax.optimization_barrier((*_meta(o), o["residual"]))
    return (sl, bt, cu, dist), res


def idx_chain(t, cfg):
    def fn(o):
        meta, res = _tied(o)
        q, iq, kv, idx, sc_v = rope_write(o, cfg)  # the write's own glue stays per step (as in idx_cands)
        cand = candidates(iq, idx, sc_v, meta, cfg)
        return _out(o, cfg, _live(_live(res, q), cand), kv, idx, sc_v)
    return _case("idx_chain", t, cfg, fn)


def plan_glue(iq, idx, meta, cfg):
    """The layer-invariant half of candidates_dcp's decode branch: local lens, token positions, the small class's
    IndexerPlan (work, tile_info, seq_pages, nwork, table, col) as block_scores builds it (no scores)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_fp4, msa_indexer
    sl, bt, cu, dist = meta
    rank = C._dcp_rank()[0]
    local = msa_dcp.local_seq_lens(sl, block_size=PAGE, rank=rank, dcp=DCP)
    _, pos, _ = msa.token_positions(iq.shape[0], sl, cu)
    plan = msa_indexer.class_plan(jnp.zeros((iq.shape[0], 1, iq.shape[-1]), BF16), idx, local, bt, cu, dist[2],
                                  **msa.block_score_options(1), scale_cache=None,
                                  scale_row=msa_fp4.index_scale_row(1), interpret=cfg.interpret,
                                  fp8_q=msa_indexer.fp8_queries_enabled())
    ip = plan.small(plan_only=True)
    return (ip.work, ip.tile_info, ip.seq_pages, ip.nwork, ip.table, ip.col, pos)


def glue_chain(t, cfg):
    def fn(o):
        meta, res = _tied(o)
        q, iq, kv, idx, sc_v = rope_write(o, cfg)
        xa = _live(res, q)
        for x in plan_glue(iq, idx, meta, cfg):
            xa = _live(xa, x)
        return _out(o, cfg, xa, kv, idx, sc_v)
    return _case("glue_chain", t, cfg, fn)


# qkv is not carried either: rope, the index-q rotate and block_scores' padded f32 query copy (per-layer data in
# the served graph) are hoisted out of every arm's chain above. The q-tied pair recomputes them per call:
# q-side indexer glue = (idx_chainq - base_chainq) - (idx_chain - base_write).

def _tied_q(o):
    (sl, bt, cu, dist), res = _tied(o)
    qkv, res = lax.optimization_barrier((o["qkv"], res))
    return {**o, "qkv": qkv}, (sl, bt, cu, dist), res


def base_chainq(t, cfg):
    def fn(o):
        o2, _, res = _tied_q(o)
        q, _, kv, idx, sc_v = rope_write(o2, cfg)
        return _out(o, cfg, _live(res, q), kv, idx, sc_v)
    return _case("base_chainq", t, cfg, fn)


def idx_chainq(t, cfg):
    def fn(o):
        o2, meta, res = _tied_q(o)
        q, iq, kv, idx, sc_v = rope_write(o2, cfg)
        cand = candidates(iq, idx, sc_v, meta, cfg)
        return _out(o, cfg, _live(_live(res, q), cand), kv, idx, sc_v)
    return _case("idx_chainq", t, cfg, fn)


CUT_ARMS = ("idx_chain", "glue_chain", "base_chainq", "idx_chainq", *CUT_ENVS)


# ---- quad numerics (CPU interpret): candidates and attention output with vs without fp8 queries -------------------

def quad_numerics(t, cfg, hot_frac, mesh, quad_env=None):
    """served candidates (DOPT) vs `quad_env` (default idx_quad's) on the same operands, per rank and row: the
    fraction of rows whose picked block SET is identical, the mean pick overlap |A & B| / |A|, the fraction of rows
    with the same top-1, and the attention output (served_nosplit_attend + o_proj on each list) difference."""
    import jax
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.experimental.mkb.tools import harness
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    quad_env = CUT_ENVS["idx_quad"] if quad_env is None else quad_env
    case = idx_cands(t, cfg)
    case.operands = [dataclasses.replace(op, init=C.index_cache_init(hot_frac)) if op.name == "idx_00" else op
                     for op in case.operands]
    names = case.names()
    args = harness.Pool(mesh, seed=cfg.seed).args(case)

    def body(*arrs):
        o = dict(zip(names, arrs))
        meta = _meta(o)
        q, iq, kv, idx, sc_v = rope_write(o, cfg)
        with arm_env(_dopt()):
            ca = candidates(iq, idx, sc_v, meta, cfg)
        with arm_env(quad_env):
            cb = candidates(iq, idx, sc_v, meta, cfg)
        sc = msa_fp4.pages_of(sc_v)
        qr = msa_fp4.rotate_queries(q)
        xs = [A.served_c32_oproj(A.served_nosplit_attend(C._dcp_rank(), qr, kv, c, sc, A._row0(cfg), meta,
                                                         o["hadamard"], cfg), o["wo_00"], o["so_00"], cfg)
              for c in (ca, cb)]
        return ca[None], cb[None], xs[0][None].astype(F32), xs[1][None].astype(F32)

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 4,
                              check_vma=False))
    ca, cb, xa, xb = (np.asarray(x) for x in f(*args))
    k = TOPK
    same_set, overlap, top1, live_rows = [], [], [], 0
    for r in range(ca.shape[0]):
        for i in range(t):
            a = set(ca[r, i, k:][ca[r, i, k:] >= 0].astype(int))
            b = set(cb[r, i, k:][cb[r, i, k:] >= 0].astype(int))
            if not a:
                continue
            live_rows += 1
            same_set.append(a == b)
            overlap.append(len(a & b) / len(a))
            top1.append(ca[r, i, k] == cb[r, i, k])
    # xa: per-rank partial o_proj (the TP sum is the served output); the sum over ranks of the difference.
    da, db = xa.sum(0), xb.sum(0)
    rel = float(np.linalg.norm(da - db) / max(np.linalg.norm(da), 1e-30))
    return dict(t=t, hot_frac=hot_frac, rows=live_rows, same_set=float(np.mean(same_set)),
                mean_overlap=float(np.mean(overlap)), min_overlap=float(np.min(overlap)),
                same_top1=float(np.mean(top1)), out_bitwise=bool((xa == xb).all()),
                out_rel_l2=rel, out_max_abs=float(np.abs(da - db).max()), out_max_ref=float(np.abs(da).max()))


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


def analyze_cuts(results):
    """Per T (us per layer per rank): indexer = idx_cands - base_write; each cut arm's delta vs idx_cands (negative =
    faster) and as % of the indexer; glue (idx_chain - idx_cands: plan recomputed per call), glue_alone (glue_chain -
    base_write), q-side glue ((idx_chainq - base_chainq) - (idx_chain - base_write)); per-mix mean of each delta and
    its e2e % (LAYERS * mean / STEP_US)."""
    dev = {}
    for r in results:
        if "device_us" in r and "case" in r:
            dev.setdefault(r["case"], {})[r["t"]] = r["device_us"]
    rows = {}
    for t in sorted(set(dev.get("idx_cands", {})) & set(dev.get("base_write", {}))):
        ref, base = dev["idx_cands"][t], dev["base_write"][t]
        rec = {"indexer": ref - base}
        for arm in CUT_ENVS:
            if t in dev.get(arm, {}):
                rec[arm] = dev[arm][t] - ref
                rec[arm + "_pct"] = 100 * rec[arm] / rec["indexer"]
        g = dev.get
        if t in g("idx_chain", {}):
            rec["glue"] = dev["idx_chain"][t] - ref
        if t in g("glue_chain", {}):
            rec["glue_alone"] = dev["glue_chain"][t] - base
        if all(t in g(a, {}) for a in ("idx_chain", "idx_chainq", "base_chainq")):
            rec["q_glue"] = (dev["idx_chainq"][t] - dev["base_chainq"][t]) - (dev["idx_chain"][t] - base)
        rows[t] = {k: round(v, 2) for k, v in rec.items()}
    out = {"per_t": rows}
    keys = sorted({k for r in rows.values() for k in r if not k.endswith("_pct")})
    for mix, steps in MIXES.items():
        n = sum(steps.values())
        for key in keys:
            pts = sorted((t, r[key]) for t, r in rows.items() if key in r)
            if not pts:
                continue
            mean = sum(float(np.interp(t, *zip(*pts))) * k for t, k in steps.items()) / n
            out.setdefault(mix, {})[key] = dict(mean_us=round(mean, 2), e2e_pct=round(100 * LAYERS * mean / STEP_US, 2))
    return out


if __name__ == "__main__":
    import json
    import sys
    res = json.load(open(sys.argv[1]))
    print(json.dumps(analyze(res), indent=1, default=float))
    print(json.dumps(analyze_cuts(res), indent=1, default=float))
