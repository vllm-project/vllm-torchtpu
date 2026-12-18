# SPDX-License-Identifier: Apache-2.0
"""DCP-4 decode attention cases (c48 / c56 served shapes) for the MKB bench tools (mb.py, aot_sweep.py).

Plug-in case factories "vllm_torchtpu.kernels.experimental.mkb.tools.cases_dcp4:<name>" -> f(T, cfg) -> Case. Run
with `--env c48 --set dcp_mesh=4` (the served env, served_env.C48, and the served ("lane", "dcp") mesh: 2 DCP
groups of 4 consecutive ranks on 8 TensorCores). A 4-rank cfg (n=4, the CPU tests) is one DCP group on the 1-D
mesh "x" (the CPU interpreter's remote DMAs take a bare index on a 1-D mesh).

Served geometry (TP 8, DCP 4, MiniMax-M3.1): 8 query heads, 1 KV head and 1 index head per rank; 4 KV heads in
all, so a KV head has 2 TP replicas and a DCP group spans G = 2 KV heads (attention.py kv_head_replicas,
dcp_kv_heads); top-16 of 128-token blocks, init 0 / local 1 blocks; 4-bit caches: KV rows [K0|V0|K1|V1]
(pages, 16, 4, 512) u8, index keys with folded scales (pages, 17, 4, 128) u8, scale pages (pages, 8, 128) f32
shared by 2 layers (rows 0.. / 4.., TPU_MINIMAX_M3_KV4_SHARED_SCALES); decode requests of cfg.decode_rows = 8
query rows (DSpark k = 7), contexts uniform in cfg.ctx, logical DCP blocks of 4 * 128 tokens, block tables
[max_seqs, pages_per_seq] (served 1M max model len -> 2048).

The served per-layer decode chain from qkv (post qkv_proj) to o_proj's input (ops/msa.py get_msa_dcp_op ->
_get_msa_dcp_fp4_op op(); a decode-only step of T < max(2048, 2 * max_num_seqs * decode_rows) rows takes the
DCP attention, msa_dcp_heads.uses_dcp_attention, so the else-branch "score_op then heads_op"):
  1. qk_norm_rope.qk_norm_rope (q token-major [T, 8 * D]: q_head_major only at one KV head per DCP group)
  2. ops/msa.gather_group_kv: k / v / index_q of the group's 2 KV heads, one replica-split all-gather (torch op
     glue: re-expressed here in JAX with the same data movement)
  3. score_op = msa_dcp.msa_write_and_candidates_dcp (4-bit K/V + index-key write, indexer: block scores, top-k,
     packed candidates [T, G * 2 * topk]) + msa_fp4.rotate_queries(q)
  4. heads_op = msa_dcp_heads.attend_and_merge: (fused4 when eligible) else _dcp_attend: all-gather q heads,
     all-gather candidates, msa_dcp.msa_attend_dcp (merge_head_candidates, work list, sparse attention per KV
     head), merge_partials (served c48: LSE all-gather + K25 weight_partials + bf16 reduce-scatter; a2a when
     TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS >= T) and the inverse rotation -> [T, 8, D] -> [T, 8 * D].

Factories (arm variants differ only in trace-time env, Case.meta["env"]):
- served_heads            the served chain, served env (MSA_DECODE_OPT=pair+rows, RS merge)           [A]
- served_heads_nopair     A with MSA_DECODE_OPT="" (pair off)
- served_heads_nopair_a2a A with pair off and the all-to-all merge (fused4's bitwise reference chain)
- fused4_idx              A with pair off and TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS=256           [C]
- served_core / served_core_nopair / served_core_nopair_a2a: step 4 alone (attend_and_merge from rotated q and
  the indexer's candidates, built outside the timed program)
- fused4                  step 4 alone with the fused4 flag (pair off)                                  [B]
Pair off is MSA_DECODE_OPT="" rather than "rows": "rows" without "pair" changes no attention kernel
(msa_attention_lse decode_pair_rows needs both) but makes decode_opt() non-empty, which msa_dcp_fused4.eligible
refuses above 128 rows. Every case records what its chain ran (meta["body"], from the served code's own trace-time
proofs and call counts) and the fused4 arms raise if fused4 did not engage (no silent fallback).

meta["layers"] = cfg.layers chained layers (own caches each, layer l + 1's qkv depends on layer l's output);
the core cases are one call (chained through q by the harness).
"""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C

F32, BF16, I32, U8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8
PAGE, D, HL, NKV, DCP, REPS, TOPK = 128, 128, 8, 1, 4, 2, 16
G = DCP // REPS
INIT_BLOCKS, LOCAL_BLOCKS = 0, 1
SM_SCALE = D ** -0.5
QKV_W = (HL + 3 * NKV + 1) * D
FUSED4_ENV = "TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS"
A2A_ENV = "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS"
DECODE_OPT_ENV = "TPU_MINIMAX_M3_MSA_DECODE_OPT"
MKB_ENV = "MKB_DCP4_STAGE"  # bench-only switch (cases_dcp4 reads it at trace time)
MKB_LOCAL_ENV = "MKB_DCP4_LOCAL"

# Arm variants: trace-time env overrides on top of the served c48 env (None = leave as served).
VARIANTS = {
    "served": {},
    "nopair": {DECODE_OPT_ENV: ""},
    "nopair_a2a": {DECODE_OPT_ENV: "", A2A_ENV: "256"},
    "fused4": {DECODE_OPT_ENV: "", FUSED4_ENV: "256"},
    # ops/msa.py op(): early_q_op (EARLY_Q_GATHER, read when the op is built): the group's unrotated q heads
    # gathered ahead of the scoring op, attend_and_merge(q_gathered=True) rotates them after the gather.
    "earlyq": {"TPU_MINIMAX_M3_DCP_EARLY_Q_GATHER": "1"},
    # heads_op = mkb.dcp4_stage.attend_merged (gathers, attention and merge in one call; bitwise vs the a2a
    # merge), served env otherwise (pair + rows).
    "mkb": {MKB_ENV: "1"},
    # mkb with every remote copy sent to the rank itself: the stage's exposed communication = mkb - mkb_local
    # (TPU timing only: wrong outputs).
    "mkb_local": {MKB_ENV: "1", MKB_LOCAL_ENV: "1"},
    "a2a": {A2A_ENV: "512"},  # served (pair + rows) with the a2a merge: mkb's bitwise reference
}
# Exposed-communication variants: the served chain (or its pair-off a2a twin) with collectives replaced by local
# no-comm stand-ins of identical shape / dtype (local_collectives). Exposed(c) = chain - chain with c local.
LOCAL = {
    "local_agq": ("served", ("agq",)),            # all-gather of the query heads (_dcp_attend)
    "local_agcand": ("served", ("agcand",)),      # all-gather of the packed candidates (_dcp_attend)
    "local_rs": ("served", ("aglse", "rs")),      # the RS merge: LSE all-gather + bf16 reduce-scatter
    "local_agkv": ("served", ("agkv",)),          # gather_group_kv's replica-split all-gather
    "local_all": ("served", ("agq", "agcand", "aglse", "rs", "agkv")),
    "a2a_local_a2a": ("nopair_a2a", ("a2a",)),    # the a2a merge's two all-to-alls
    "a2a_local_all": ("nopair_a2a", ("agq", "agcand", "a2a", "agkv")),
}
for _v, (_base, _kinds) in LOCAL.items():
    VARIANTS[_v] = dict(VARIANTS[_base])


def _axis(cfg):
    if cfg.n == DCP:
        return "x"
    assert cfg.dcp_mesh == DCP and cfg.n % DCP == 0, \
        f"cases_dcp4 needs n = 4 or --set dcp_mesh=4 (n = {cfg.n}, dcp_mesh = {cfg.dcp_mesh})"
    return "dcp"


def smoke(**kw):
    """CPU interpret geometry: one DCP group (4 ranks), short contexts, 2 layers (both scale rows)."""
    base = dict(n=4, layers=2, max_seqs=4, pages_per_seq=256, ctx=(1500, 6000), interpret=True)
    base.update(kw)
    return C.Cfg(**base)


def step_meta(t, cfg, seed):
    """Decode-only step: R = T / decode_rows requests; tables [max_seqs, pages_per_seq] of logical DCP blocks
    (logical block j of a request: page tables[j] on every rank, holding that rank's 128-token block)."""
    rows = cfg.decode_rows
    assert t % rows == 0, (t, rows)
    rng = np.random.default_rng(seed + 1000 * t)
    reqs = t // rows
    lo, hi = cfg.ctx
    seq = rng.integers(lo, hi + 1, reqs) + rows
    logical = -(-seq // (DCP * PAGE))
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
    cu[:reqs + 1] = np.arange(reqs + 1) * rows
    dist = np.array([0, 0, reqs], np.int32)
    return (sl, tables.reshape(-1), cu, dist), pages


def _meta_operands(t, cfg):
    (sl, bt, cu, dist), pages = step_meta(t, cfg, cfg.seed)
    ranks = (np.arange(cfg.n, dtype=np.int32) % DCP).reshape(cfg.n, 1)
    return [C.Operand("seq_lens", sl.shape, I32, False, sl), C.Operand("block_tables", bt.shape, I32, False, bt),
            C.Operand("cu_q_lens", cu.shape, I32, False, cu), C.Operand("distribution", dist.shape, I32, False, dist),
            C.Operand("dcp_rank", (1,), I32, True, ranks)], pages


def _layer_operands(cfg, pages, l):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    ops = [C.Operand(f"kv_{l:02d}", (pages, PAGE // 8, 4, 2 * G * D), U8, True, C.randint(0, 256), donate=True),
           C.Operand(f"idx_{l:02d}", (pages, PAGE // 8 + 1, 4, D), U8, True, C.index_cache_init(), donate=True)]
    if l % 2 == 0:  # one scale page per 2 layers (msa_fp4.layers_per_scale_page(2))
        ops.append(C.Operand(_scale(l), (pages, msa_fp4.scale_rows(G), PAGE), F32, True, C.uniform(0.02, 0.1),
                             donate=True))
    return ops


def _scale(l):
    return f"scale_{l // 2:02d}"


def _row0(l):
    return (l % 2) * 2 * G  # attention.py scale_row0 = (layer_id - owner) * 2 * dcp_kv_heads


def _meta(o):
    return o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"]


# ---- the served chain (per rank) ------------------------------------------------------------------------------

def gather_group_kv(k, v, index_q, rank, axis):
    """ops/msa.py _gather_group_rows (replica-split all-gather) in JAX: k / v / index_q [T, 1, D] -> [T, G, D].
    Rank i = h * REPS + j holds KV head h and sends part j of the tokens."""
    t = k.shape[0]
    n = 3
    rows = jnp.concatenate((k, v, index_q), axis=1)  # [T, 3, D]
    part = t // REPS
    mine = jnp.take(rows.reshape(REPS, part, n, D), rank % REPS, axis=0)  # [1, part, 3, D] (index_select)
    parts = lax.all_gather(mine, axis, axis=0, tiled=True)  # [dcp, part, 3, D]
    per_head = parts.reshape(DCP // REPS, REPS, part, n, D).transpose(1, 2, 0, 3, 4).reshape(t, G, n, D)
    return tuple(per_head[:, :, i] for i in range(n))


_MKB_CALLS = [0]


def attend(rank, q, kv, sc, cand, meta, l, cfg, q_gathered=False):
    """heads_op: msa_dcp_heads.attend_and_merge at the layer's scale row (ops/msa.py _get_msa_dcp_heads_op);
    with MKB_DCP4_STAGE=1 mkb.dcp4_stage.attend_merged (rotated q)."""
    import os
    from vllm_torchtpu import envs
    if os.environ.get(MKB_ENV, "0") == "1":
        assert not q_gathered
        from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage
        from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
        sl, bt, cu, _ = meta
        out = dcp4_stage.attend_merged(
            rank, q, kv, msa_fp4.with_row0(sc, _row0(l)), cand, sl, bt, cu, axis=_axis(cfg), dcp=DCP,
            sm_scale=SM_SCALE, topk=TOPK, interpret=cfg.interpret,
            local=os.environ.get(MKB_LOCAL_ENV, "0") == "1")
        _MKB_CALLS[0] += 1
        return out
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads, msa_fp4
    sl, bt, cu, dist = meta
    return msa_dcp_heads.attend_and_merge(
        rank, q, kv, msa_fp4.with_row0(sc, _row0(l)), cand, sl, bt, cu, dist, axis=_axis(cfg), dcp=DCP,
        kv_head_replicas=REPS, sm_scale=SM_SCALE, topk=TOPK, decode_rows=cfg.decode_rows,
        rs_out_precision=envs.TPU_DCP_RS_OUT_PRECISION, interpret=cfg.interpret, q_gathered=q_gathered)


def served_layer(qkv, cos_sin, qkt, kv, idx, sc, rank, meta, l, cfg):
    """One layer's served decode attention: qkv [T, 12 D] -> o [T, 8 D] and the written caches."""
    import os
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_heads, msa_fp4, qk_norm_rope
    t = qkv.shape[0]
    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(qkv, cos_sin, qkt, num_heads=HL, num_kv_heads=NKV,
                                                head_dim=D, eps=1e-6, q_head_major=False,
                                                interpret=cfg.interpret)
    q = q.reshape(t, HL, D)
    k, v, iq = (x.reshape(t, NKV, D) for x in (k, v, iq))
    early = os.environ.get(msa_dcp_heads.EARLY_Q_GATHER_ENV, "0") == "1"
    q_all = lax.all_gather(q, _axis(cfg), axis=1, tiled=True) if early else None  # gather_query_heads
    k, v, iq = gather_group_kv(k, v, iq, rank, _axis(cfg))
    kv, idx, sc_v, cand = msa_dcp.msa_write_and_candidates_dcp(
        k, v, iq, ik, kv, idx, sl, bt, cu, dist, topk=TOPK, init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS,
        rank=rank, dcp=DCP, scale_cache=msa_fp4.with_row0(sc, _row0(l)), interpret=cfg.interpret,
        decode_rows=cfg.decode_rows)
    sc = msa_fp4.pages_of(sc_v)
    if early:  # the score op's rotated q output goes unused (XLA drops it here)
        o = attend(rank, q_all, kv, sc, cand, meta, l, cfg, q_gathered=True)
    else:
        o = attend(rank, msa_fp4.rotate_queries(q), kv, sc, cand, meta, l, cfg)
    return o.reshape(t, HL * D), kv, idx, sc


# ---- what the chain ran (trace-time record) ---------------------------------------------------------------------

def _ag_kind(x, axis, tiled):
    """Which served all-gather this is (by operand shape / dtype; the chain's gathers differ in all four)."""
    if x.dtype == BF16 and tiled and axis == 1 and x.ndim == 3:
        return "agq"  # q [T, Hl, D] -> [T, dcp Hl, D]
    if x.dtype == BF16 and tiled and axis == 0 and x.ndim == 4:
        return "agkv"  # [1, T / reps, 3, D] -> [dcp, ...]
    if x.dtype == F32 and not tiled and axis == 0 and x.ndim == 2 and x.shape[1] == G * 2 * TOPK:
        return "agcand"  # [T, G 2 topk] -> [dcp, T, G 2 topk]
    if x.dtype == F32 and not tiled and axis == 0 and x.ndim == 2 and x.shape[1] == DCP * HL:
        return "aglse"  # token-major LSE [T, H] -> [dcp, T, H]
    return "other"


@contextlib.contextmanager
def local_collectives(kinds, used):
    """Replace the chain's collectives of `kinds` by local stand-ins of the same shape / dtype while tracing
    (jax.lax attributes, as the served modules call them): all-gather -> copies of the local block, reduce-scatter
    -> the local block's first share, all-to-all -> identity. `used` counts the replacements."""
    if not kinds:
        yield
        return
    lx = jax.lax
    ag, ps, a2a = lx.all_gather, lx.psum_scatter, lx.all_to_all

    def all_gather(x, axis_name, *, axis_index_groups=None, axis=0, tiled=False):
        kind = _ag_kind(x, axis, tiled)
        if kind in kinds:
            used[kind] = used.get(kind, 0) + 1
            return jnp.concatenate([x] * DCP, axis=axis) if tiled else jnp.stack([x] * DCP, axis=axis)
        return ag(x, axis_name, axis_index_groups=axis_index_groups, axis=axis, tiled=tiled)

    def psum_scatter(x, axis_name, *, scatter_dimension=0, axis_index_groups=None, tiled=False):
        if "rs" in kinds and tiled and scatter_dimension == 0:
            used["rs"] = used.get("rs", 0) + 1
            return x.reshape(DCP, x.shape[0] // DCP, *x.shape[1:])[0]
        return ps(x, axis_name, scatter_dimension=scatter_dimension, axis_index_groups=axis_index_groups,
                  tiled=tiled)

    def all_to_all(x, axis_name, split_axis, concat_axis, *, axis_index_groups=None, tiled=False):
        if "a2a" in kinds and tiled and split_axis == concat_axis:
            used["a2a"] = used.get("a2a", 0) + 1
            return x
        return a2a(x, axis_name, split_axis, concat_axis, axis_index_groups=axis_index_groups, tiled=tiled)

    lx.all_gather, lx.psum_scatter, lx.all_to_all = all_gather, psum_scatter, all_to_all
    try:
        yield
    finally:
        lx.all_gather, lx.psum_scatter, lx.all_to_all = ag, ps, a2a


@contextlib.contextmanager
def body_recorder(body):
    """Counts the served attention paths taken while tracing (module-attribute wrappers, restored after) and
    collects msa_attention_lse's trace-time proofs (e.g. the decode "pair" loop, the one-call heads)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_dcp_fused4, msa_dcp_heads, msa_fp4
    calls = body.setdefault("calls", {})
    proofs = body.setdefault("proofs", [])
    saved = []

    def wrap(mod, name, record_args=None):
        fn = getattr(mod, name)

        def w(*a, **kw):
            calls[name] = calls.get(name, 0) + 1
            if record_args:
                record_args(*a, **kw)
            return fn(*a, **kw)
        saved.append((mod, name, fn))
        setattr(mod, name, w)

    def proof(flag, detail):
        s = f"{flag}: {detail}"
        if s not in proofs:
            proofs.append(s)

    def route(lever, taken, shape, reason=""):
        proof("K29:" + lever, ("taken " if taken else "skip ") + "x".join(map(str, shape)) + " " + reason)

    wrap(msa_dcp_fused4, "fused_attend_and_merge")
    def dcp_args(*a, **kw):
        if kw.get("q_gathered"):
            calls["dcp_attend_q_gathered"] = calls.get("dcp_attend_q_gathered", 0) + 1
    wrap(msa_dcp_heads, "_dcp_attend", dcp_args)
    wrap(msa_dcp_heads, "_merge_partials_a2a")
    wrap(msa_dcp_heads, "weight_partials")
    wrap(msa_attention_lse, "_proof", proof)
    wrap(msa_fp4, "k29_route", route)
    try:
        yield
    finally:
        for mod, name, fn in reversed(saved):
            setattr(mod, name, fn)


def flag_state(t, cfg):
    """The routing flags as the served code reads them at trace time (inside the case's env)."""
    import os
    from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_attention_lse, msa_dcp_fused4, msa_dcp_heads
    small = msa_dcp_heads.uses_dcp_attention(t, max(cfg.max_seqs, t // cfg.decode_rows), cfg.decode_rows)
    f4 = msa_dcp_heads._fused4_max_tokens()
    try:
        elig = msa_dcp_fused4.eligible(t, f4, dcp=DCP)
    except AttributeError as e:  # a stale constant in eligible() (see README)
        elig = f"error: {e}"
    a2a = msa_dcp_heads._merge_a2a_max_tokens()
    k25 = "merge" in msa.decode_glue_k25() and msa_dcp_heads._weight_partials_fits(
        jax.ShapeDtypeStruct((DCP * HL, t, D), BF16))
    merge = "fused4" if elig is True else "a2a" if 0 < t <= a2a else "rs+k25_weight_partials" if k25 else "rs"
    return dict(decode_opt=os.environ.get(DECODE_OPT_ENV, ""), pair=msa_attention_lse.decode_pair(),
                pair_rows=msa_attention_lse.decode_pair_rows(), small_dcp_step=small, fused4_max_tokens=f4,
                fused4_eligible=elig, merge_a2a_max_tokens=a2a, merge=merge)


def _recorded(fn, case_meta, t, cfg, expect_fused4, calls_per_trace, local=()):
    """fn under the body recorder; meta["body"] = flags + counts of the last trace; fused4 engagement checked;
    `local`: collectives replaced by local stand-ins (each must be found)."""
    def run(o):
        body, used = {}, {}
        with body_recorder(body), local_collectives(set(local), used):
            out = fn(o)
        missing = [k for k in local if not used.get(k)]
        if missing:
            raise RuntimeError(f"local stand-ins not applied: {missing} (applied {used})")
        n4 = body["calls"].get("fused_attend_and_merge", 0)
        if expect_fused4 and n4 != calls_per_trace:
            raise RuntimeError(f"fused4 did not engage: {n4} of {calls_per_trace} calls ({flag_state(t, cfg)})")
        if not expect_fused4 and n4:
            raise RuntimeError(f"fused4 engaged in a non-fused arm ({n4} calls)")
        pair_proof = any("two at a time" in p for p in body["proofs"])
        proofs = [p for p in body["proofs"] if "PREFILL" not in p]  # decode-relevant proofs only
        case_meta["body"] = dict(flag_state(t, cfg), fused4_engaged=n4 > 0, pair_loop_traced=pair_proof,
                                 calls=body["calls"], proofs=proofs, **({"local": used} if local else {}))
        return out
    return run


# ---- cases --------------------------------------------------------------------------------------------------------

def _chain_case(t, cfg, variant, name):
    meta_ops, pages = _meta_operands(t, cfg)
    nl = cfg.layers
    ops = [C.Operand("qkv", (t, QKV_W), BF16, True, C.normal(1.0), donate=True),
           C.Operand("cos_sin", (t, 64), BF16, False, C.uniform(-1.0, 1.0))] + meta_ops
    for l in range(nl):
        ops.append(C.Operand(f"qkt_{l:02d}", (HL + 2 * NKV + 1, D), F32, False, C.normal(0.1, 1.0)))
        ops += _layer_operands(cfg, pages, l)

    def fn(o):
        o = dict(o)
        meta = _meta(o)
        qkv = o["qkv"]
        att = None
        for l in range(nl):
            if att is not None:  # layer l + 1 waits for layer l (served: o_proj + MoE in between)
                qkv = qkv + (att[0, 0] * 0).astype(qkv.dtype)
            att, o[f"kv_{l:02d}"], o[f"idx_{l:02d}"], o[_scale(l)] = served_layer(
                qkv, o["cos_sin"], o[f"qkt_{l:02d}"], o[f"kv_{l:02d}"], o[f"idx_{l:02d}"], o[_scale(l)], o["dcp_rank"], meta, l, cfg)
        out = {"qkv": qkv + (att[0, 0] * 0).astype(qkv.dtype), "o": att}
        out.update({k: o[k] for k in o if k.startswith(("kv_", "idx_", "scale_"))})
        return out

    donated = [x.name for x in ops if x.donate]
    cmp = ("o",) + (tuple(k for k in donated if k != "qkv") if nl <= 2 else ())
    meta = dict(layers=nl, pages=pages, env=dict(VARIANTS[variant]), variant=variant)
    case = C.Case(name, t, cfg, ops, None, tuple(donated) + ("o",), {k: k for k in donated}, compare=cmp,
                  family="dcp4_chain", meta=meta)
    local = LOCAL.get(variant, (None, ()))[1]
    case.fn = _recorded(fn, case.meta, t, cfg, variant == "fused4", nl, local)
    return case


def _cand_fn(t, cfg):
    """Per rank: the indexer's packed candidates of layer 0 (msa_dcp.candidates_dcp; caches as built)."""
    def fn(iq, idx, sc, sl, bt, cu, dist, rank):
        from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp
        kv_like = jnp.zeros((1, PAGE // 8, 4, 2 * G * D), U8)  # page_size() only
        return msa_dcp.candidates_dcp(iq, idx, sl, bt, cu, dist, block_size=msa.page_size(kv_like), topk=TOPK,
                                      init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS,
                                      rank=msa_dcp.rank_array(rank)[0], dcp=DCP, scale_cache=sc,
                                      interpret=cfg.interpret, decode_rows=cfg.decode_rows)
    return fn


def _core_case(t, cfg, variant, name):
    meta_ops, pages = _meta_operands(t, cfg)
    lay = _layer_operands(cfg, pages, 0)
    for x in lay:
        x.donate = False
    kv, idx, sc = lay
    by = {x.name: x for x in meta_ops}
    iq = C.Operand("core_index_q", (t, G, D), BF16, True, C.normal(1.0))
    cand = C.Operand("core_candidates", (t, G * 2 * TOPK), F32, True, None,
                     derive_spmd=(_cand_fn(t, cfg), (iq, idx, sc, by["seq_lens"], by["block_tables"],
                                                     by["cu_q_lens"], by["distribution"], by["dcp_rank"])))
    q = C.Operand("core_q", (t, HL, D), BF16, True, C.normal(1.0))  # rotated query heads (score_op's output)
    ops = [q, cand, kv, sc] + meta_ops + [iq, idx]

    def fn(o):
        out = attend(o["dcp_rank"], o["core_q"], o["kv_00"], o["scale_00"], o["core_candidates"], _meta(o), 0, cfg)
        return {"o": out.reshape(t, HL * D)}

    meta = dict(layers=1, pages=pages, env=dict(VARIANTS[variant]), variant=variant)
    case = C.Case(name, t, cfg, ops, None, ("o",), {}, compare=("o",), family="dcp4_core", meta=meta)
    case.fn = _recorded(fn, case.meta, t, cfg, variant == "fused4", 1)
    return case


def _factory(kind, variant, name):
    def f(t, cfg):
        return (_chain_case if kind == "chain" else _core_case)(t, cfg, variant, name)
    f.__name__ = name
    return f


served_heads = _factory("chain", "served", "served_heads")
served_heads_nopair = _factory("chain", "nopair", "served_heads_nopair")
served_heads_nopair_a2a = _factory("chain", "nopair_a2a", "served_heads_nopair_a2a")
served_heads_earlyq = _factory("chain", "earlyq", "served_heads_earlyq")
served_heads_local_agq = _factory("chain", "local_agq", "served_heads_local_agq")
served_heads_local_agcand = _factory("chain", "local_agcand", "served_heads_local_agcand")
served_heads_local_rs = _factory("chain", "local_rs", "served_heads_local_rs")
served_heads_local_agkv = _factory("chain", "local_agkv", "served_heads_local_agkv")
served_heads_local_all = _factory("chain", "local_all", "served_heads_local_all")
served_heads_nopair_a2a_local_a2a = _factory("chain", "a2a_local_a2a", "served_heads_nopair_a2a_local_a2a")
served_heads_nopair_a2a_local_all = _factory("chain", "a2a_local_all", "served_heads_nopair_a2a_local_all")
fused4_idx = _factory("chain", "fused4", "fused4_idx")
mkb_idx = _factory("chain", "mkb", "mkb_idx")
mkb_idx_local = _factory("chain", "mkb_local", "mkb_idx_local")
mkb_core_local = _factory("core", "mkb_local", "mkb_core_local")
served_heads_a2a = _factory("chain", "a2a", "served_heads_a2a")
served_core_a2a = _factory("core", "a2a", "served_core_a2a")
mkb_core = _factory("core", "mkb", "mkb_core")
served_core = _factory("core", "served", "served_core")
served_core_nopair = _factory("core", "nopair", "served_core_nopair")
served_core_nopair_a2a = _factory("core", "nopair_a2a", "served_core_nopair_a2a")
fused4 = _factory("core", "fused4", "fused4")


# ---- pieces: each step of the served chain as its own case, on the same per-T operands --------------------------
# (matched sub-chains instead of removal probes; per-op split = piece device times, compare their sum to the
# chain's). Inputs a piece takes from an earlier step are built outside the timed program (derive_spmd).

def _piece_case(t, cfg, name, extra, fn, variant="served", outs=("o",), carry=None, local=()):
    meta_ops, pages = _meta_operands(t, cfg)
    lay = _layer_operands(cfg, pages, 0)
    if not carry:
        for x in lay:
            x.donate = False
    by = {x.name: x for x in meta_ops + lay}
    ops = extra(by) + meta_ops + lay
    ops = list({o.name: o for o in ops}.values())
    donated = [x.name for x in ops if x.donate]
    meta = dict(layers=1, pages=pages, env=dict(VARIANTS[variant]), variant=variant, piece=name)
    case = C.Case(name, t, cfg, ops, None, tuple(outs) + tuple(donated), carry or {}, compare=tuple(outs),
                  family="dcp4_piece", meta=meta)
    case.fn = _recorded(lambda o: fn(o, by), case.meta, t, cfg, False, 1, local)
    return case


def _bf16(name, shape):
    return C.Operand(name, shape, BF16, True, C.normal(1.0))


def _cand_operand(t, cfg, by):
    iq = _bf16("core_index_q", (t, G, D))
    return iq, C.Operand("core_candidates", (t, G * 2 * TOPK), F32, True, None,
                         derive_spmd=(_cand_fn(t, cfg), (iq, by["idx_00"], by["scale_00"], by["seq_lens"],
                                                         by["block_tables"], by["cu_q_lens"], by["distribution"],
                                                         by["dcp_rank"])))


def _cand_all_operand(t, cfg, by):
    iq, cand = _cand_operand(t, cfg, by)
    axis = _axis(cfg)

    def fn(c):
        return lax.all_gather(c, axis, axis=0).reshape(DCP * t, -1)  # per rank [dcp, T, G 2 topk], rows flat
    return iq, cand, C.Operand("core_cand_all", (DCP * t, G * 2 * TOPK), F32, True, None,
                               derive_spmd=(fn, (cand,)))


def _attend_args(o, cfg, t):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4
    sl, bt, cu, _ = _meta(o)
    return dict(q=o["piece_q_all"], kv_cache=o["kv_00"], candidates=o["core_cand_all"].reshape(DCP, t, -1),
                seq_lens=sl, block_tables=bt, cu_q_lens=cu, sm_scale=SM_SCALE, topk=TOPK,
                rank=msa_dcp.rank_array(o["dcp_rank"])[0], dcp=DCP, scale_cache=msa_fp4.with_row0(o["scale_00"], 0),
                interpret=cfg.interpret)


def _attend_inputs(t, cfg, by):
    iq, cand, cand_all = _cand_all_operand(t, cfg, by)
    q_all = _bf16("piece_q_all", (t, DCP * HL, D))  # the gathered, rotated query heads of the group
    return [iq, cand, cand_all, q_all]


def _partials(t, cfg, by, variant="served"):
    """(out [32, T, D], lse [32, T]) of msa_attend_dcp, built once (served env)."""
    src = _attend_inputs(t, cfg, by)
    names = [x.name for x in src[2:]] + ["kv_00", "scale_00", "seq_lens", "block_tables", "cu_q_lens",
                                         "distribution", "dcp_rank"]
    allops = {x.name: x for x in src}
    allops.update(by)
    srcs = tuple(allops[n] for n in names)

    def mk(i):
        def fn(*xs):
            from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
            o = dict(zip(names, xs))
            return msa_dcp.msa_attend_dcp(**_attend_args(o, cfg, t))[i]
        return fn
    out = C.Operand("piece_part_out", (DCP * HL, t, D), BF16, True, None, derive_spmd=(mk(0), srcs))
    lse = C.Operand("piece_part_lse", (DCP * HL, t), F32, True, None, derive_spmd=(mk(1), srcs))
    return src + [out, lse]


def piece_norm_rope(t, cfg):
    def extra(by):
        return [C.Operand("qkv", (t, QKV_W), BF16, True, C.normal(1.0)),
                C.Operand("cos_sin", (t, 64), BF16, False, C.uniform(-1.0, 1.0)),
                C.Operand("qkt_00", (HL + 2 * NKV + 1, D), F32, False, C.normal(0.1, 1.0))]

    def fn(o, by):
        from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope
        q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(o["qkv"], o["cos_sin"], o["qkt_00"], num_heads=HL,
                                                    num_kv_heads=NKV, head_dim=D, eps=1e-6, q_head_major=False,
                                                    interpret=cfg.interpret)
        return {"o": q, "k": k, "v": v, "iq": iq, "ik": ik}
    return _piece_case(t, cfg, "piece_norm_rope", extra, fn, outs=("o", "k", "v", "iq", "ik"))


def piece_gather_kv(t, cfg):
    def extra(by):
        return [_bf16("piece_k", (t, NKV, D)), _bf16("piece_v", (t, NKV, D)), _bf16("piece_iq", (t, NKV, D))]

    def fn(o, by):
        k, v, iq = gather_group_kv(o["piece_k"], o["piece_v"], o["piece_iq"], o["dcp_rank"], _axis(cfg))
        return {"o": k, "v": v, "iq": iq}
    return _piece_case(t, cfg, "piece_gather_kv", extra, fn, outs=("o", "v", "iq"))


def piece_score(t, cfg):
    """score_op: 4-bit K/V + index-key write, indexer, rotate_queries (caches carried)."""
    def extra(by):
        return [_bf16("piece_q", (t, HL, D)), _bf16("piece_kg", (t, G, D)), _bf16("piece_vg", (t, G, D)),
                _bf16("piece_iqg", (t, G, D)), _bf16("piece_ik", (t, D))]

    def fn(o, by):
        from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4
        sl, bt, cu, dist = _meta(o)
        kv, idx, sc_v, cand = msa_dcp.msa_write_and_candidates_dcp(
            o["piece_kg"], o["piece_vg"], o["piece_iqg"], o["piece_ik"], o["kv_00"], o["idx_00"], sl, bt, cu, dist,
            topk=TOPK, init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS, rank=o["dcp_rank"], dcp=DCP,
            scale_cache=o["scale_00"], interpret=cfg.interpret, decode_rows=cfg.decode_rows)
        return {"o": cand, "qr": msa_fp4.rotate_queries(o["piece_q"]), "kv_00": kv, "idx_00": idx,
                "scale_00": msa_fp4.pages_of(sc_v)}
    return _piece_case(t, cfg, "piece_score", extra, fn, outs=("o", "qr"),
                       carry={"kv_00": "kv_00", "idx_00": "idx_00", "scale_00": "scale_00"})


def piece_indexer(t, cfg):
    """msa_dcp.candidates_dcp alone (score_op without the writes and the query rotation)."""
    def extra(by):
        return [_bf16("core_index_q", (t, G, D))]

    def fn(o, by):
        return {"o": _cand_fn(t, cfg)(o["core_index_q"], o["idx_00"], o["scale_00"], *_meta(o), o["dcp_rank"])}
    return _piece_case(t, cfg, "piece_indexer", extra, fn)


def piece_rotate_q(t, cfg):
    def extra(by):
        return [_bf16("piece_q", (t, HL, D))]

    def fn(o, by):
        from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
        return {"o": msa_fp4.rotate_queries(o["piece_q"])}
    return _piece_case(t, cfg, "piece_rotate_q", extra, fn)


def piece_ag_q(t, cfg):
    def extra(by):
        return [_bf16("piece_q", (t, HL, D))]

    def fn(o, by):
        return {"o": lax.all_gather(o["piece_q"], _axis(cfg), axis=1, tiled=True)}
    return _piece_case(t, cfg, "piece_ag_q", extra, fn)


def piece_ag_cand(t, cfg):
    def extra(by):
        return list(_cand_operand(t, cfg, by))

    def fn(o, by):
        return {"o": lax.all_gather(o["core_candidates"], _axis(cfg), axis=0).reshape(DCP * t, -1)}
    return _piece_case(t, cfg, "piece_ag_cand", extra, fn)


def _piece_attend(variant, name):
    def f(t, cfg):
        def fn(o, by):
            from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
            out, lse = msa_dcp.msa_attend_dcp(**_attend_args(o, cfg, t))
            return {"o": out, "lse": lse}
        return _piece_case(t, cfg, name, lambda by: _attend_inputs(t, cfg, by), fn, variant=variant,
                           outs=("o", "lse"))
    f.__name__ = name
    return f


def _piece_merge(a2a, name, local=()):
    def f(t, cfg):
        def fn(o, by):
            from vllm_torchtpu import envs
            from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads
            m = msa_dcp_heads.merge_partials(o["piece_part_out"], o["piece_part_lse"], _axis(cfg),
                                             rs_out_precision=envs.TPU_DCP_RS_OUT_PRECISION, a2a=a2a,
                                             interpret=cfg.interpret)
            return {"o": m.reshape(t, HL * D)}
        return _piece_case(t, cfg, name, lambda by: _partials(t, cfg, by), fn, local=local)
    f.__name__ = name
    return f


def piece_ag_lse(t, cfg):
    """The RS merge's LSE all-gather alone (token-major f32 [T, 32])."""
    def extra(by):
        return [C.Operand("piece_lse_tm", (t, DCP * HL), F32, True, C.normal(1.0, 5.0))]

    def fn(o, by):
        return {"o": lax.all_gather(o["piece_lse_tm"], _axis(cfg), axis=0)}
    return _piece_case(t, cfg, "piece_ag_lse", extra, fn)


def piece_rs(t, cfg):
    """The RS merge's reduce-scatter alone (weighted partials, bf16 [32, T, D] -> [8, T, D])."""
    def extra(by):
        return [_bf16("piece_weighted", (DCP * HL, t, D))]

    def fn(o, by):
        return {"o": lax.psum_scatter(o["piece_weighted"], _axis(cfg), scatter_dimension=0, tiled=True)}
    return _piece_case(t, cfg, "piece_rs", extra, fn)


def piece_a2a(t, cfg):
    """The a2a merge's two all-to-alls alone (partials bf16 [4, 8, T, D], LSEs f32 [4, T, 8])."""
    def extra(by):
        return [_bf16("piece_parts", (DCP, HL, t, D)),
                C.Operand("piece_lses", (DCP, t, HL), F32, True, C.normal(1.0, 5.0))]

    def fn(o, by):
        ax = _axis(cfg)
        return {"o": lax.all_to_all(o["piece_parts"], ax, 0, 0, tiled=True),
                "lse": lax.all_to_all(o["piece_lses"], ax, 0, 0, tiled=True)}
    return _piece_case(t, cfg, "piece_a2a", extra, fn, outs=("o", "lse"))


def _piece_ag_cand_attend(variant, name):
    """all-gather of the candidates + msa_attend_dcp as one block (the part of _dcp_attend after the q gather
    and before the merge; fused4 cannot be cut here: its merge is inside the one Pallas call)."""
    def f(t, cfg):
        def extra(by):
            iq, cand = _cand_operand(t, cfg, by)
            return [iq, cand, _bf16("piece_q_all", (t, DCP * HL, D))]

        def fn(o, by):
            from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
            o = dict(o)
            o["core_cand_all"] = lax.all_gather(o["core_candidates"], _axis(cfg), axis=0).reshape(DCP * t, -1)
            out, lse = msa_dcp.msa_attend_dcp(**_attend_args(o, cfg, t))
            return {"o": out, "lse": lse}
        return _piece_case(t, cfg, name, extra, fn, variant=variant, outs=("o", "lse"))
    f.__name__ = name
    return f


def piece_indexer_agq(t, cfg):
    """The indexer and the q all-gather in one program (independent: XLA may overlap them), to compare with
    piece_indexer + piece_ag_q (the early-q-gather overlap)."""
    def extra(by):
        return [_bf16("core_index_q", (t, G, D)), _bf16("piece_q", (t, HL, D))]

    def fn(o, by):
        cand = _cand_fn(t, cfg)(o["core_index_q"], o["idx_00"], o["scale_00"], *_meta(o), o["dcp_rank"])
        return {"o": cand, "q_all": lax.all_gather(o["piece_q"], _axis(cfg), axis=1, tiled=True)}
    return _piece_case(t, cfg, "piece_indexer_agq", extra, fn, outs=("o", "q_all"))


piece_attend = _piece_attend("served", "piece_attend")
piece_ag_cand_attend = _piece_ag_cand_attend("served", "piece_ag_cand_attend")
piece_ag_cand_attend_nopair = _piece_ag_cand_attend("nopair", "piece_ag_cand_attend_nopair")
piece_attend_nopair = _piece_attend("nopair", "piece_attend_nopair")
piece_merge_rs = _piece_merge(False, "piece_merge_rs")
piece_merge_a2a = _piece_merge(True, "piece_merge_a2a")
piece_merge_rs_local = _piece_merge(False, "piece_merge_rs_local", ("aglse", "rs"))
piece_merge_a2a_local = _piece_merge(True, "piece_merge_a2a_local", ("a2a",))

PIECES = ("piece_norm_rope", "piece_gather_kv", "piece_score", "piece_indexer", "piece_rotate_q", "piece_ag_q",
          "piece_ag_cand", "piece_attend", "piece_attend_nopair", "piece_merge_rs", "piece_merge_a2a",
          "piece_ag_cand_attend", "piece_ag_cand_attend_nopair", "piece_indexer_agq", "piece_ag_lse", "piece_rs",
          "piece_a2a", "piece_merge_rs_local", "piece_merge_a2a_local")

LOCAL_ARMS = ("served_heads_local_agq", "served_heads_local_agcand", "served_heads_local_rs",
              "served_heads_local_agkv", "served_heads_local_all", "served_heads_nopair_a2a_local_a2a",
              "served_heads_nopair_a2a_local_all")
ARMS = ("served_heads", "served_heads_nopair", "served_heads_nopair_a2a", "served_heads_earlyq", "fused4_idx",
        "served_core",
        "served_core_nopair", "served_core_nopair_a2a", "fused4")
# (a, b, expect bitwise): fused4 is bitwise to the a2a merge; against the served bf16 RS merge the last bits differ.
PAIRS = (("served_heads_nopair_a2a", "fused4_idx", True), ("served_core_nopair_a2a", "fused4", True),
         ("served_heads_nopair", "fused4_idx", False), ("served_heads", "served_heads_nopair", False),
         ("served_heads", "served_heads_earlyq", True))


# ---- MKB DCP 4 attention layer (mkb.dcp4_layer through layer.layers_call(moe=ATTN_DCP4), S4) ------------------
# One c48 / c56 attention layer + o_proj per rank on the 1-D TP mesh "x" (the layer maps DCP ranks to devices
# itself: lane = rank // 4), served geometry by default: --env c48, n = 8, max_seqs 48 (56 at T288), 2048 pages per
# request. Outputs the o_proj partial xa [T, H] and the written caches. The served S0 attention flags (DCP4 stage,
# FP4 score glue, small AG; INDEX_HEADS_FOLDED_SCALES off as in the served argv) apply while it traces.
#   python -m vllm_torchtpu.kernels.experimental.mkb.tools.aot_sweep --env c48 \
#     --case vllm_torchtpu.kernels.experimental.mkb.tools.cases_dcp4:mkb_attn_dcp4 --tokens 96,128,192,256,288
# MKB_DCP4_UPTO=<stage> (dcp4_layer.STAGES) builds the layer up to that stage (per-stage AOT).
MKB_ATTN_ENV = {"TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": "256", "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT": "1",
                "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES": "65536", "TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES": None,
                "TPU_MINIMAX_M3_FP8_WIDEN_LINEARS": "qkv_proj@97-512;o_proj@97-512"}
H_MODEL = 6144


def _served_seqs(t):
    return 56 if t > 256 else 48


def mkb_attn_dcp4(t, cfg):
    import dataclasses
    import os
    from vllm_torchtpu.kernels.experimental.mkb.tools import served_env
    if cfg.n == 8 and cfg.pages_per_seq == C.Cfg().pages_per_seq and not cfg.interpret:  # served geometry
        cfg = dataclasses.replace(cfg, max_seqs=_served_seqs(t), pages_per_seq=served_env.C48_PAGES_PER_SEQ,
                                  ctx=(40000, 200000))
    assert not cfg.dcp_mesh, "mkb_attn_dcp4: the 1-D TP mesh (the layer maps lanes itself)"
    meta_ops, pages = _meta_operands(t, cfg)
    ops = [C.Operand("qkv", (t, QKV_W), BF16, True, C.normal(1.0)),
           C.Operand("cos_sin", (t, 64), BF16, False, C.uniform(-1.0, 1.0)),
           C.Operand("qkt_00", (HL + 2 * NKV + 1, D), F32, False, C.normal(0.1, 1.0)),
           *_layer_operands(cfg, pages, 0),
           C.Operand("wo_00", (HL * D, H_MODEL), jnp.float8_e4m3fn, False, C.normal(0.5), weight=True),
           C.Operand("so_00", (H_MODEL,), F32, False, C.const(2.0 ** -7)),
           *meta_ops]
    upto = os.environ.get("MKB_DCP4_UPTO", "oproj")

    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer, layer
        from vllm_torchtpu.kernels.experimental.mkb import prologue as pro
        sl, bt, cu, dist = _meta(o)
        me = lax.axis_index("x").reshape(1).astype(I32)
        dr = lax.rem(me, DCP) if cfg.n != DCP else me
        kv, idx, sc = o["kv_00"], o["idx_00"], o[_scale(0)]
        pcfg = pro.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=DCP, dcp4=True, index_heads=G,
                               decode_rows=cfg.decode_rows)
        m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                         positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=o["cos_sin"])
        plan = pro.prologue(m, T=t, cfg=pcfg)
        xa, kv, idx, sc = layer.layers_call(
            dcp4_layer.Dcp4Geom(t=t, h=H_MODEL, upto=upto), 1, moe=layer.ATTN_DCP4, interpret=cfg.interpret,
            dcp4=dict(plan=plan, meta=(sl, bt, cu), qkv=o["qkv"], cos_sin=o["cos_sin"], qk_tab=o["qkt_00"], kv=kv,
                      idx=idx, sc=sc, o_w=o["wo_00"], o_s=o["so_00"], me=me, dcp_rank=dr, row0=_row0(0)))
        xa, kv, idx, sc = lax.optimization_barrier((xa, kv, idx, sc))  # write-through caches: read after the call
        return {"o": xa, "kv_00": kv, "idx_00": idx, _scale(0): sc}

    meta = dict(layers=1, pages=pages, env=dict(MKB_ATTN_ENV), variant="mkb_attn", upto=upto)
    case = C.Case("mkb_attn_dcp4", t, cfg, ops, fn, ("o", "kv_00", "idx_00", _scale(0)), {}, compare=("o",),
                  family="dcp4_mkb_attn", meta=meta)
    return case



# ---- MKB c48 / c56 full layer: DCP 4 attention + EP MoE block + next qkv in one call (S6) ----------------------
# Served per-rank geometry: H 6144, F 3072 (EP: 16 local experts of 128, no redundant experts), shared slice 384,
# bf16 router copy, bf16-pair expert scales, qkv Nq 1536. EP block config (da's c48 mb, 12-18): MKB_KA_SCOPE o+y at
# T96 / T128 / T192, o+a+y at T256 / T288; MKB_EP_SCOPE x+a+g+r+p+k (stream chunk 1536: no c768); routed row chunks of
# 96 (128 where 96 does not divide T); slots 3; AR rh_bf16@4; overlap a+b2+d; qkvn late; the bucket's served qkv
# form. Env overrides (AOT sweeps): MKB_L_KA, MKB_L_SCOPE, MKB_L_SLOTS, MKB_L_AR, MKB_L_RC ("<T>=<n>;*=<n>").
KA_SCOPE_C48 = "96=o+y;128=o+y;192=o+y;*=o+a+y"
EP_SCOPE_C48 = "x+a+g+r+p+k"
# 2 stream slots at T256 / T288: with 3 the EP phase needs 62.6 / 63.4 MiB (> 60; S6.md), with 2 57.9 / 58.7
SLOTS_C48 = "256=2;288=2;*=3"
EP_E, EP_LOCAL, EP_F, EP_IS, NQ = 128, 16, 3072, 384, 1536


def _per_t(spec, t, default):
    if not spec:
        return default
    if "=" not in spec:
        return spec
    table = dict(x.split("=", 1) for x in spec.split(";") if x)
    return table.get(str(t), table.get("*", default))


def rc_for(t):
    return 96 if t % 96 == 0 else 128


def mkb_layer_dcp4(t, cfg):
    import os
    case = mkb_attn_dcp4(t, cfg)
    cfg = case.cfg
    n = cfg.n
    h, f, e, loc, is_ = H_MODEL, EP_F, EP_E, EP_LOCAL, EP_IS
    FP4, E4M3 = jnp.float4_e2m1fn, jnp.float8_e4m3fn
    ops = list(case.operands) + [
        C.Operand("res", (t, h), BF16, True, C.normal(1.0)),
        C.Operand("norm_w", (h,), F32, False, C.normal(0.1, 1.0)),
        C.Operand("gate_w", (e, h), BF16, False, C.normal(0.05), weight=True),
        C.Operand("bias", (e,), F32, False, C.normal(0.01)),
        C.Operand("sh_w1", (h, 2 * is_), E4M3, True, C.normal(1.0), weight=True),
        C.Operand("sh_s1", (2 * is_,), BF16, False, C.const(2.0 ** -10)),
        C.Operand("sh_w2", (is_, h), E4M3, True, C.normal(1.0), weight=True),
        C.Operand("sh_s2", (h,), BF16, False, C.const(2.0 ** -10)),
        C.Operand("w13", (loc, h, 2 * f), FP4, True, C.normal(1.0), weight=True),
        C.Operand("s13", (loc, h // 128, 1, f), I32, True, C.const(0), weight=True),
        C.Operand("w2", (loc, f, h), FP4, True, C.normal(1.0), weight=True),
        C.Operand("s2", (loc, f // 128, 1, h // 2), I32, True, C.const(0), weight=True),
        C.Operand("nw2", (h,), F32, False, C.normal(0.1, 1.0)),
        C.Operand("wq", (h, NQ), E4M3, True, C.normal(1.0), weight=True),
        C.Operand("sq", (NQ,), F32, False, C.const(2.0 ** -10))]
    ka = _per_t(os.environ.get("MKB_L_KA", ""), t, _per_t(KA_SCOPE_C48, t, ""))
    scope = _per_t(os.environ.get("MKB_L_SCOPE", ""), t, EP_SCOPE_C48)
    slots = int(_per_t(os.environ.get("MKB_L_SLOTS", ""), t, _per_t(SLOTS_C48, t, "3")))
    ar = _per_t(os.environ.get("MKB_L_AR", ""), t, "rh_bf16@4")
    rc = int(_per_t(os.environ.get("MKB_L_RC", ""), t, str(rc_for(t))))
    attn_fn = case.fn
    upto = case.meta["upto"]

    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import c32b_mb_tab, dcp4_layer, layer
        from vllm_torchtpu.kernels.experimental.mkb import prologue as pro
        sl, bt, cu, dist = _meta(o)
        me = lax.axis_index("x").reshape(1).astype(I32)
        dr = lax.rem(me, DCP)
        kv, idx, sc = o["kv_00"], o["idx_00"], o[_scale(0)]
        pcfg = pro.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=DCP, dcp4=True, index_heads=G,
                               decode_rows=cfg.decode_rows)
        m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                         positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=o["cos_sin"])
        plan = pro.prologue(m, T=t, cfg=pcfg)
        nl = int(os.environ.get("MKB_L_NL", "1"))
        mk_tail = lambda: dcp4_layer.ep_tail(  # noqa: E731
            t, o["res"], o["norm_w"], o["gate_w"], o["bias"], o["sh_w1"], o["sh_s1"], o["sh_w2"], o["sh_s2"],
            o["w13"][None], o["s13"][None], o["w2"][None], o["s2"][None], jnp.zeros((), I32),
            (o["nw2"], o["wq"], o["sq"]), n=n, rank_axis="x", num_experts=e, local=loc, chunk=1536, slots=slots,
            ar=ar, ar_tab=None if ar == "flat" else c32b_mb_tab.canonical_tab(ar, n), interpret=cfg.interpret,
            overlap="a,b2,d", scope=scope, row_chunk=rc if rc < t else None, ka_scope=ka, qkvn_late=True)
        if nl > 1:  # NL layers in one call (the same weights / caches per layer: a VMEM / compile check)
            la = [dict(plan=plan, meta=(sl, bt, cu), qkv=o["qkv"], cos_sin=o["cos_sin"], qk_tab=o["qkt_00"], kv=kv,
                       idx=idx, sc=sc, o_w=o["wo_00"], o_s=o["so_00"], me=me, dcp_rank=dr, row0=_row0(i),
                       tail=mk_tail()) for i in range(nl)]
            q2, r2, *cs = dcp4_layer.layers_dcp4(la, geom=dcp4_layer.Dcp4Geom(t=t, h=h, upto=upto),
                                                 interpret=cfg.interpret)
            q2, r2, kv, idx, sc = lax.optimization_barrier((q2, r2, *cs[:3]))
            return {"o": q2, "res_next": r2, "kv_00": kv, "idx_00": idx, _scale(0): sc}
        tail = mk_tail()
        q2, r2, kv, idx, sc = layer.layers_call(
            dcp4_layer.Dcp4Geom(t=t, h=h, upto=upto), 1, moe=layer.ATTN_DCP4, interpret=cfg.interpret,
            dcp4=dict(plan=plan, meta=(sl, bt, cu), qkv=o["qkv"], cos_sin=o["cos_sin"], qk_tab=o["qkt_00"], kv=kv,
                      idx=idx, sc=sc, o_w=o["wo_00"], o_s=o["so_00"], me=me, dcp_rank=dr, row0=_row0(0), tail=tail))
        q2, r2, kv, idx, sc = lax.optimization_barrier((q2, r2, kv, idx, sc))
        return {"o": q2, "res_next": r2, "kv_00": kv, "idx_00": idx, _scale(0): sc}

    del attn_fn
    meta = dict(case.meta, variant="mkb_layer", ka=ka, scope=scope, slots=slots, ar=ar, rc=rc)
    return C.Case("mkb_layer_dcp4", t, cfg, ops, fn, ("o", "res_next", "kv_00", "idx_00", _scale(0)), {},
                  compare=("o",), family="dcp4_mkb_layer", meta=meta)
