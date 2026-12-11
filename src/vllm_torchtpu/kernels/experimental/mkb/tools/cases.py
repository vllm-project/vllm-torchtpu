# SPDX-License-Identifier: Apache-2.0
"""Bench / AOT cases for the decode megakernel (MKB) harness (mkb/tools/aot_sweep.py, mkb/tools/mb.py).

A Case is one per-rank program under jax.shard_map over a 1-D 8-rank TP mesh "x" (the served TP8 group; DCP
partner of rank r is r ^ 1, as attn_stage.dcp_partner): its operands (per-rank shapes, sharded = per-rank blocks concatenated on axis 0
with P("x"), else replicated), a per-rank function fn(ops: dict) -> dict of outputs, the carry (output ->
operand it feeds on the next chained call; donated operands must be carried), and the outputs to checksum.
The AOT sweep compiles a case from ShapeDtypeStructs on the deviceless tpu7x topology; the microbench builds the
same operands as device arrays.

Built-in case factories (CASES), each f(T, cfg) -> Case:
- served_layer: L served Kernel A decode layers (layers 3.. of the served c16 config) chained per layer as the
  served program runs them: qk_norm_rope -> msa_write_and_candidates_dcp (fp4 write, indexer, return_scores) +
  q rotate -> msa_dcp_fused (rows+mt+pk+rp+et+cs, from scores) -> o_proj split-e4m3 partial -> mega_moe with
  qkvn (gate_bf16+norank+dsc+wdma+qkvn). Carry: qkv, residual and every layer's caches.
- ka_seq: L sequential served mega_moe calls on per-layer weights (the reference config of mkb.ka_loop:
  wdma + gate_pre, no qkvn), stacked o_proj partials in, residual carried.
- ka_loop: mkb.ka_loop on the [L, ...] stacks of the same weights (bitwise to ka_seq).
- attn_served / attn_stage: one fused DCP attention call, served vs the stage-contract standalone parent.

Plug-ins (resolve()):
- "pkg.mod:attr"                case factory attr(T, cfg) -> Case.
- "fn:<family>:pkg.mod:attr"    drop-in per-rank fn(ops, cfg) -> outputs with the family's served operands
                                (families: layer = served_layer, ka = ka_loop operands, attn = attn_served).
- "stage:<family>:pkg.mod:attr" stage-contract standalone (DESIGN.md "Stage API contract": attr(parts, ...) is
                                the gridless parent `<name>_standalone`); the family builds the parts from its
                                operands (attn: msa_dcp_fused.fused_attend_and_merge(parts=True)).
"""

import dataclasses
import functools
import importlib
import os
from typing import Any, Callable

# The served c16 decode env of the attention chain (attn_chain.md section 0); set before the kernels read it.
SERVED_ENV = {
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS": "64",
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT": "rows+mt+pk+rp+et+cs",
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "6",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes",
    "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": "512",
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": "1",
    "TPU_MINIMAX_M3_MSA_MAX_FREE": "1",
    "TPU_MINIMAX_M3_MSA_MXU_MASK": "1",
    "TPU_TIGHT_VMEM": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K23": "srt64+rot",
    "TPU_MINIMAX_M3_MSA_FP4_WRITE_ROT_MIN_TOKENS": "2048",
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP": "1",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "32",
}
if os.environ.get("MKB_SERVED_ENV", "c16") == "c16":  # other profiles: served_env.apply (mb / aot --env)
    for _k, _v in SERVED_ENV.items():
        os.environ.setdefault(_k, _v)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

F32, BF16, I32, U8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8
E4M3, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn
PAGE, D, HQ, TOPK, DCP, ROWS = 128, 128, 8, 16, 2, 8
FROM = dict(init_blocks=0, local_blocks=1, depth=6)  # served from_scores (attn_chain.md)


@dataclasses.dataclass(frozen=True)
class Cfg:
    """Geometry. served(): the c16 served per-rank shapes; smoke(): CPU-interpret sizes (2 ranks)."""
    n: int = 8
    h: int = 6144
    e: int = 128
    fs: int = 384           # TP-dense expert slice (tw [E, H + H/(2fs)*fs, 2fs])
    is_: int = 384          # shared expert slice
    layers: int = 28
    first_layer: int = 3    # served id of layer 0 (scale-cache row0 = 2 * (id % 4))
    max_seqs: int = 32
    pages_per_seq: int = 4096
    ctx: tuple = (40000, 100000)
    seed: int = 0
    interpret: bool = False
    shared_cn: int = 0      # mega_moe.SHARED_CN override (smoke)
    probe: str = ""         # MKB timing-only removal arms, "+"-joined (layer_adapter; "all" = every stage)
    ep_layers: int = 0      # ep_chain: EP layers after the `layers` KA layers (c16 dash: 23 KA 3-25 + 34 EP 26-59)
    stack: str = ""         # ep_chain: STACKABLE groups from [L, ...] stacks, "+"-joined (o_w+o_s+w1+w2+s1+s2)
    front: str = ""         # ep_chain: "xla" = the served XLA front (add+norm + split-e4m3 qkv) at the KA -> EP boundary
    oproj_at: str = "idx"   # MKB o_proj weight DMA start (layer.LayerGeom.oproj_at: entry | idx | late)
    nl: int = 1             # ep_chain: layers per layers_call (groups aligned to the 4-layer scale-row cycle)
    moe_hier: str = ""      # ep_chain mkb_c16: Kernel A / EP all-reduces ("full" | "ag" | "rh[_mode@p]"; LayerGeom.moe_hier)
    ep_nl: int = 0          # ep_chain: > 0 = EP groups of up to ep_nl layers, no alignment, split at ep_aux and
                            # before the last EP layer (the served TPU_MINIMAX_M3_MK_BACKBONE_NL_EP grouping)
    ep_aux: str = ""        # ep_chain: "+"-joined served ids that start a new EP group (aux hidden-state reads)
    oproj_ntile: int = 1    # MKB o_proj dot as N column tiles (LayerGeom.oproj_ntile)
    oproj_mode: str = "value"  # MKB o_proj form (LayerGeom.oproj_mode: value | ref | stage)
    dcp_mesh: int = 0       # > 0 and < n: a 2-D ("lane", "dcp") mesh of n / dcp_mesh DCP groups (harness.make_mesh)
    decode_rows: int = 8    # cases_dcp4: query rows per decode request (1 + speculative tokens; c48 DSpark k=7)

    @property
    def rows(self):
        return self.h + (self.h // (2 * self.fs)) * self.fs

    @property
    def srows(self):
        return self.h // 128 + (self.h // (2 * self.fs)) * (self.fs // 128)


def served(**kw):
    return Cfg(**kw)


def smoke(**kw):
    base = dict(n=2, h=1024, e=16, fs=256, is_=128, layers=2, max_seqs=4, pages_per_seq=0, ctx=(200, 900),
                interpret=True, shared_cn=512)
    base.update(kw)
    return Cfg(**base)


@dataclasses.dataclass
class Operand:
    """shape: per rank. sharded: global (n * shape[0], ...) with P("x"); else replicated. init: (key, global shape,
    dtype) -> array, or a numpy array (replicated, or per-rank stacked on axis 0 when sharded). stack: the
    per-layer Operands this one stacks on axis 0 (per rank), so its layers equal those operands bitwise.
    weight: weight-shaped (AOT copy check); stacked: an [L, ...] stack (any copy of it fails the sweep)."""
    name: str
    shape: tuple
    dtype: Any
    sharded: bool = True
    init: Any = None
    donate: bool = False
    weight: bool = False
    stacked: bool = False
    stack: tuple = ()
    derive: tuple = ()      # (fn, src Operands): per-rank fn(*srcs) built by the pool outside the timed program
                            # (load-time transforms: casts / reshapes / stacks of the same per-layer arrays)
    derive_spmd: tuple = () # (fn, src Operands): per-rank fn(*srcs) run once by the pool as a jit(shard_map) over the
                            # bench mesh (collectives allowed; e.g. the indexer's candidates of a core-only case)


@dataclasses.dataclass
class Case:
    name: str
    t: int
    cfg: Cfg
    operands: list
    fn: Callable           # per rank: fn(ops: dict) -> dict
    outputs: tuple         # output names (all per rank, P("x"))
    carry: dict            # output name -> operand name (next chained call)
    compare: tuple = ()    # outputs checksummed / compared across a family
    family: str = ""
    meta: dict = dataclasses.field(default_factory=dict)

    def names(self):
        return [o.name for o in self.operands]


# ---- initializers -------------------------------------------------------------------------------------------

def normal(scale=1.0, mean=0.0):
    def f(key, shape, dtype):
        return (jax.random.normal(key, shape, F32) * scale + mean).astype(dtype)
    return f


def uniform(lo, hi):
    def f(key, shape, dtype):
        return jax.random.uniform(key, shape, F32, lo, hi).astype(dtype)
    return f


def const(v):
    def f(key, shape, dtype):
        del key
        return jnp.full(shape, v, dtype)
    return f


def randint(lo, hi):
    def f(key, shape, dtype):
        return jax.random.randint(key, shape, lo, hi, I32).astype(dtype)
    return f


def index_cache_init(hot_frac=0.15):
    """4-bit index cache with folded scales (msa_fp4.pack_rows); a share of pages 10x hotter (top-k structure)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

    def f(key, shape, dtype):
        del dtype
        w = shape[-1]
        m = int(np.prod(shape)) // ((PAGE // 8 + 1) * 4 * w)  # pages (all ranks)
        k1, k2, k3 = jax.random.split(key, 3)
        nib = jax.random.randint(k1, (m, PAGE, w), 0, 16, I32).astype(U8)
        hot = jax.random.uniform(k2, (m, 1)) < hot_frac
        s = jnp.where(hot, 0.5, 0.05) * jax.random.uniform(k3, (m, PAGE), F32, 0.8, 1.2)
        return msa_fp4.pack_rows(nib, s).reshape(shape)
    return f


def step_meta(t, cfg, seed):
    """Decode step metadata as served: T = 8 R verify rows, R requests of ctx tokens, DCP 2 (logical block j on
    DCP rank j % 2), tables [max_seqs, pages_per_seq] (served 32 x 4096). Returns numpy (seq_lens, tables flat,
    cu_q_lens, distribution), the per-rank page count."""
    rng = np.random.default_rng(seed + 1000 * t)
    reqs = t // ROWS
    lo, hi = cfg.ctx
    ctx = rng.integers(lo, hi + 1, reqs)
    seq = ctx + ROWS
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
    cu[:reqs + 1] = np.arange(reqs + 1) * ROWS
    dist = np.array([0, 0, reqs], np.int32)
    return (sl, tables.reshape(-1), cu, dist), pages


# ---- served pieces (per rank) ---------------------------------------------------------------------------------

def _attn_axis(cfg):
    """DCP device ids: on 2 ranks the plain mesh axis (the CPU interpreter's form); on the 8-rank TP mesh the
    attn_stage.dcp_partner callable (partner r ^ 1)."""
    if cfg.n == DCP:
        return "x"
    from vllm_torchtpu.kernels.experimental.mkb import attn_stage
    return attn_stage.dcp_partner("x")


def _dcp_rank():
    return lax.rem(lax.axis_index("x"), DCP).astype(I32).reshape(1)


def served_attention(qkv, cos_sin, qkt, kv, idx, sc, row0, meta, had, cfg):
    """One layer's served attention chain, qkv [T, 1536] -> o [T, 1024] and the updated caches."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_fused, msa_fp4, qk_norm_rope

    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(qkv, cos_sin, qkt, num_heads=HQ, num_kv_heads=1, head_dim=D,
                                                eps=1e-6, q_head_major=True, interpret=cfg.interpret)
    dr = _dcp_rank()
    kv, idx, sc_v, scores = msa_dcp.msa_write_and_candidates_dcp(
        k[:, None], v[:, None], iq[:, None], ik, kv, idx, sl, bt, cu, dist, topk=TOPK, rank=dr, dcp=DCP,
        scale_cache=msa_fp4.with_row0(sc, row0), interpret=cfg.interpret, return_scores=True, decode_rows=ROWS,
        init_blocks=FROM["init_blocks"], local_blocks=FROM["local_blocks"])
    sc = msa_fp4.pages_of(sc_v)
    qr = msa_fp4.rotate_queries(q)
    o = msa_dcp_fused.fused_attend_and_merge(
        dr, qr, kv, scores, sl, bt, cu, msa_fp4.with_row0(sc, row0), had, axis=_attn_axis(cfg), dcp=DCP,
        sm_scale=D ** -0.5, topk=TOPK, interpret=cfg.interpret, from_scores=FROM)
    return o.reshape(o.shape[0], -1), kv, idx, sc


def o_proj(o, wo, so):
    from vllm_torchtpu.models.minimax_m3.fp8_split import split_e4m3_matmul
    return split_e4m3_matmul(o, wo, so)


KA_SERVED = dict(wdma=True, wdma_at="entry", gate_pre=False, ar_shot=0, copts=("dsc",))  # gate_bf16+norank+dsc+wdma


def ka_served(xa, res, w, nxt, cfg):
    """Served Kernel A (v10q B opts), qkvn = (nw2, wq, sq) or None. Returns (qkv_next or out, residual)."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
    t = xa.shape[0]
    q = None if nxt is None else (nxt[0], nxt[1], nxt[2], 1e-6)
    a, r = mk.mega_moe(xa, res, w["norm_w"], w["gate_w"], w["bias"], w["sh_w1"], w["sh_s1"], w["sh_w2"],
                       w["sh_s2"], w["tw"], w["ts"], None, jnp.ones((t,), jnp.bool_), n=cfg.n, topk=4,
                       routed_scale=2.0, eps=1e-6, gate_ek=True, router_prec="bf16", rank_axis="x",
                       interpret=cfg.interpret, qkv_next=q, **KA_SERVED)
    return a[:t], r[:t]


# ---- operand builders --------------------------------------------------------------------------------------------

KA_NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "tw", "ts")
KA_REP = ("norm_w", "gate_w", "bias")


def ka_operands(cfg, l, gate_dtype=BF16):
    h, e = cfg.h, cfg.e
    spec = dict(norm_w=((h,), F32, False, normal(0.1, 1.0)), gate_w=((e, h), gate_dtype, False, normal(0.05)),
                bias=((e,), F32, False, normal(0.01)),
                sh_w1=((h, 2 * cfg.is_), E4M3, True, normal(64.0)), sh_s1=((2 * cfg.is_,), BF16, True, const(2.0 ** -10)),
                sh_w2=((cfg.is_, h), E4M3, True, normal(64.0)), sh_s2=((h,), BF16, True, const(2.0 ** -10)),
                tw=((e, cfg.rows, 2 * cfg.fs), FP4, True, normal(2.0)),
                ts=((e, cfg.srows, 2 * cfg.fs), F32, True, uniform(0.002, 0.008)))
    return [Operand(f"{nm}_{l:02d}", s, d, sh, init, weight=nm not in ("bias",)) for nm, (s, d, sh, init) in spec.items()]


def _meta_operands(t, cfg):
    (sl, bt, cu, dist), pages = step_meta(t, cfg, cfg.seed)
    ops = [Operand("seq_lens", sl.shape, I32, False, sl), Operand("block_tables", bt.shape, I32, False, bt),
           Operand("cu_q_lens", cu.shape, I32, False, cu), Operand("distribution", dist.shape, I32, False, dist),
           Operand("cos_sin", (t, 64), BF16, False, uniform(-1.0, 1.0))]
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    ops.append(Operand("hadamard", (D, D), BF16, False, np.asarray(msa_fp4.hadamard(D), np.float32)))
    return ops, pages


def _cache_operands(cfg, pages, l):
    return [Operand(f"kv_{l:02d}", (pages, PAGE // 8, 4, 2 * D), U8, True, randint(0, 256), donate=True),
            Operand(f"idx_{l:02d}", (pages, PAGE // 8 + 1, 4, D), U8, True, index_cache_init(), donate=True)]


def _scale_name(cfg, l):
    return f"scale_{(cfg.first_layer + l) // 4:02d}"


def _w(ops, nm, l):
    return ops[f"{nm}_{l:02d}"]


# ---- cases --------------------------------------------------------------------------------------------------------

def served_layer(t, cfg, layers=None):
    nl = cfg.layers if layers is None else layers
    meta_ops, pages = _meta_operands(t, cfg)
    ops = [Operand("qkv", (t, (HQ + 4) * D), BF16, True, normal(1.0), donate=True),
           Operand("residual", (t, cfg.h), BF16, True, normal(1.0), donate=True)] + meta_ops
    scales = []
    for l in range(nl):
        ops += [Operand(f"qkt_{l:02d}", (HQ + 3, D), F32, False, normal(0.1, 1.0)),
                Operand(f"wo_{l:02d}", (HQ * D, cfg.h), E4M3, True, normal(64.0), weight=True),
                Operand(f"so_{l:02d}", (cfg.h,), BF16, True, const(2.0 ** -12))]
        ops += ka_operands(cfg, l)
        ops += [Operand(f"nw2_{l:02d}", (cfg.h,), F32, False, normal(0.1, 1.0)),
                Operand(f"wq_{l:02d}", (cfg.h, (HQ + 4) * D), E4M3, True, normal(64.0), weight=True),
                Operand(f"sq_{l:02d}", ((HQ + 4) * D,), BF16, True, const(2.0 ** -10))]
        ops += _cache_operands(cfg, pages, l)
        if _scale_name(cfg, l) not in scales:
            scales.append(_scale_name(cfg, l))
            from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
            ops.append(Operand(_scale_name(cfg, l), (pages, msa_fp4.SCALE_ROWS, PAGE), F32, True,
                               uniform(0.02, 0.1), donate=True))

    def fn(o):
        o = dict(o)
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        qkv, res = o["qkv"], o["residual"]
        for l in range(nl):
            sn = _scale_name(cfg, l)
            att, o[f"kv_{l:02d}"], o[f"idx_{l:02d}"], o[sn] = served_attention(
                qkv, o["cos_sin"], _w(o, "qkt", l), _w(o, "kv", l), _w(o, "idx", l), o[sn],
                2 * ((cfg.first_layer + l) % 4), meta, o["hadamard"], cfg)
            xa = o_proj(att, _w(o, "wo", l), _w(o, "so", l))
            w = {nm: _w(o, nm, l) for nm in KA_NAMES}
            qkv, res = ka_served(xa, res, w, (_w(o, "nw2", l), _w(o, "wq", l), _w(o, "sq", l)), cfg)
        out = {"qkv": qkv, "residual": res}
        out.update({k: o[k] for k in o if k.startswith(("kv_", "idx_", "scale_"))})
        return out

    donated = [x.name for x in ops if x.donate]
    # Small L: the post-call caches are compared too (write-through drop-ins must show the written bytes).
    cmp = ("qkv", "residual") + (tuple(k for k in donated if k not in ("qkv", "residual")) if nl <= 2 else ())
    return Case(f"served_layer_L{nl}", t, cfg, ops, fn, tuple(donated), {k: k for k in donated},
                compare=cmp, family="layer", meta=dict(layers=nl, pages=pages))


# ---- EP layers (WS5): attention + o_proj + the EP MoE block (mkb.ep_layer.ep_moe, Kernel A body + EP routed) ----
EP_F, EP_LOCAL, EP_G = 3072, 16, 18   # served c16: expert intermediate, 128 logical / 8 ranks, + 2 rx2 slots
EP_NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "ep_w13", "ep_s13", "ep_w2", "ep_s2",
            "ep_rx_moves")


def ep_moves(n):
    """A replica-moves table: redundant slot j of rank r holds an expert of rank (r + 3 + j) % n."""
    from vllm_torchtpu.kernels import moe_replica_assign as rxa
    red = EP_G - EP_LOCAL
    shift = 0 if os.environ.get("MKB_EP_NO_MOVES") == "1" else 3  # 0: copies on their own rank, never moved
    rep_l = [((r + shift + j) % n if shift else r) * EP_LOCAL + (r + j) % EP_LOCAL for j in range(red) for r in range(n)]
    rep_p = [r * EP_G + EP_LOCAL + j for j in range(red) for r in range(n)]
    order = [(j, r) for j in range(red) for r in range(n)]
    lg = [0] * (n * red); ph = [0] * (n * red)
    for i, (j, r) in enumerate(order):
        lg[r * red + j], ph[r * red + j] = rep_l[i], rep_p[i]
    return np.asarray(rxa.moves_table(lg, ph, n, red), np.int32)


def ep_operands(cfg, l):
    h, e, f, g = cfg.h, cfg.e, EP_F, EP_G
    ops = [o for o in ka_operands(cfg, l, gate_dtype=F32) if not o.name.startswith(("tw_", "ts_"))]
    ops += [Operand(f"ep_w13_{l:02d}", (g, h, 2 * f), FP4, True, normal(2.0), weight=True),
            Operand(f"ep_s13_{l:02d}", (g, h // 128, 1, 2 * f), F32, True, uniform(0.002, 0.008), weight=True),
            Operand(f"ep_w2_{l:02d}", (g, f, h), FP4, True, normal(2.0), weight=True),
            Operand(f"ep_s2_{l:02d}", (g, f // 128, 1, h), F32, True, uniform(0.002, 0.008), weight=True),
            Operand(f"ep_rx_moves_{l:02d}", (2 * cfg.n * (g - EP_LOCAL),), I32, False, ep_moves(cfg.n))]
    return ops


def ep_served(xa, res, w, nxt, cfg):
    """The EP MoE block (mkb.ep_layer.ep_moe) with qkvn = (nw2, wq, sq) or None."""
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    a, r = ep_layer.ep_moe(xa, res, w["norm_w"], w["gate_w"], w["bias"], w["sh_w1"], w["sh_s1"], w["sh_w2"],
                           w["sh_s2"], w["ep_w13"][None], w["ep_s13"][None], w["ep_w2"][None], w["ep_s2"][None],
                           w["ep_rx_moves"], jnp.zeros((), I32), n=cfg.n, rank_axis="x", num_experts=cfg.e,
                           local=EP_LOCAL, groups=EP_G, qkv_next=nxt, interpret=cfg.interpret)
    return a, r


def served_ep_layer(t, cfg, layers=1):
    """One EP layer as MKB composes it from standalone stages: served attention chain -> o_proj split-e4m3 ->
    ep_moe with qkvn. The reference for mkb_ep_layer (layer_adapter; layers_call(moe=EpMoe)): bitwise."""
    assert layers == 1, "served_ep_layer: L = 1"
    base = served_layer(t, cfg, layers=1)
    ops = [o for o in base.operands if not o.name.startswith(tuple(f"{nm}_" for nm in KA_NAMES))]
    ops += ep_operands(cfg, 0)

    def fn(o):
        o = dict(o)
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        sn = _scale_name(cfg, 0)
        att, o["kv_00"], o["idx_00"], o[sn] = served_attention(
            o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"], o["idx_00"], o[sn], 2 * (cfg.first_layer % 4), meta,
            o["hadamard"], cfg)
        xa = o_proj(att, o["wo_00"], o["so_00"])
        w = {nm: o[f"{nm}_00"] for nm in EP_NAMES}
        qkv, res = ep_served(xa, o["residual"], w, (o["nw2_00"], o["wq_00"], o["sq_00"]), cfg)
        out = {"qkv": qkv, "residual": res}
        out.update({k: o[k] for k in o if k.startswith(("kv_", "idx_", "scale_"))})
        return out

    donated = [x.name for x in ops if x.donate]
    return Case("served_ep_layer_L1", t, cfg, ops, fn, tuple(donated), {k: k for k in donated},
                compare=tuple(donated), family="ep_layer", meta=dict(base.meta))


def _ka_common(t, cfg):
    return [Operand("xa", (cfg.layers, t, cfg.h), BF16, True, normal(0.3)),
            Operand("residual", (t, cfg.h), BF16, True, normal(1.0))]


KA_REF = dict(wdma=True, gate_pre=True)  # mkb.ka_loop's mega_moe config (test_mkb_ka_loop reference)


def ka_seq(t, cfg):
    nl = cfg.layers
    ops = _ka_common(t, cfg)
    for l in range(nl):
        ops += ka_operands(cfg, l)

    def fn(o):
        from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
        res, outs = o["residual"], []
        for l in range(nl):
            a, res = mk.mega_moe(o["xa"][l], res, *[_w(o, nm, l) for nm in KA_NAMES], None, n=cfg.n,
                                 rank_axis="x", interpret=cfg.interpret, **KA_REF)
            outs.append(a[:t])
            res = res[:t]
        return {"out": jnp.stack(outs), "residual": res}

    return Case(f"ka_seq_L{nl}", t, cfg, ops, fn, ("out", "residual"), {"residual": "residual"},
                compare=("out", "residual"), family="ka", meta=dict(layers=nl))


def ka_stacked_operands(t, cfg):
    nl = cfg.layers
    ops = _ka_common(t, cfg)
    per = [ka_operands(cfg, l) for l in range(nl)]
    for j, base in enumerate(per[0]):
        ops.append(Operand(base.name[:-3], (nl, *base.shape), base.dtype, base.sharded, None, weight=base.weight,
                           stacked=True, stack=tuple(p[j] for p in per)))
    return ops


def _ka_loop_fn(impl, cfg):
    def fn(o):
        out, res = impl(o["xa"], o["residual"], *[o[nm] for nm in KA_NAMES], n=cfg.n, rank_axis="x",
                        interpret=cfg.interpret)
        return {"out": out, "residual": res}
    return fn


def ka_loop(t, cfg, impl=None):
    if impl is None:
        from vllm_torchtpu.kernels.experimental.mkb import ka_loop as kl
        impl = kl.ka_loop
    return Case(f"ka_loop_L{cfg.layers}", t, cfg, ka_stacked_operands(t, cfg), _ka_loop_fn(impl, cfg),
                ("out", "residual"), {"residual": "residual"}, compare=("out", "residual"), family="ka",
                meta=dict(layers=cfg.layers))


def _attn_operands(t, cfg):
    meta_ops, pages = _meta_operands(t, cfg)
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    bt = next(o for o in meta_ops if o.name == "block_tables").init
    cols = -(-(bt.shape[0] // max(cfg.max_seqs, t // ROWS)) // 128) * 128  # the score op's [T, 1, P] width
    ops = [Operand("q", (HQ, t, D), BF16, True, normal(1.0)),
           Operand("scores", (t, 1, cols), F32, True, normal(1.0)),
           Operand("kv_00", (pages, PAGE // 8, 4, 2 * D), U8, True, randint(0, 256)),
           Operand("scale_00", (pages, msa_fp4.SCALE_ROWS, PAGE), F32, True, uniform(0.02, 0.1))] + meta_ops
    return ops, pages


def _attn_args(o):
    return (_dcp_rank(), o["q"], o["kv_00"], o["scores"], o["seq_lens"], o["block_tables"], o["cu_q_lens"],
            o["scale_00"], o["hadamard"])


def attn_served(t, cfg):
    ops, pages = _attn_operands(t, cfg)

    def fn(o):
        from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused
        out = msa_dcp_fused.fused_attend_and_merge(*_attn_args(o), axis=_attn_axis(cfg), dcp=DCP, sm_scale=D ** -0.5,
                                                   topk=TOPK, interpret=cfg.interpret, from_scores=FROM)
        return {"o": out}
    return Case("attn_served", t, cfg, ops, fn, ("o",), {}, compare=("o",), family="attn", meta=dict(pages=pages))


def _attn_stage_fn(standalone, cfg):
    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import attn_stage
        from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused
        axis = attn_stage.dcp_partner("x")
        parts = msa_dcp_fused.fused_attend_and_merge(*_attn_args(o), axis=axis, dcp=DCP, sm_scale=D ** -0.5,
                                                     topk=TOPK, interpret=cfg.interpret, from_scores=FROM, parts=True)
        me = lax.axis_index("x").reshape(1).astype(I32) if cfg.interpret else None
        return {"o": standalone(parts, me=me, interpret=cfg.interpret)}
    return fn


def attn_stage(t, cfg, standalone=None):
    if standalone is None:
        from vllm_torchtpu.kernels.experimental.mkb import attn_stage as ast
        standalone = ast.fused_standalone
    ops, pages = _attn_operands(t, cfg)
    return Case("attn_stage", t, cfg, ops, _attn_stage_fn(standalone, cfg), ("o",), {}, compare=("o",),
                family="attn", meta=dict(pages=pages))


CASES = {"served_layer": served_layer, "served_layer1": functools.partial(served_layer, layers=1),
         "ka_seq": ka_seq, "ka_loop": ka_loop, "attn_served": attn_served, "attn_stage": attn_stage,
         "served_ep_layer1": served_ep_layer}
FAMILY_SERVED = {"layer": served_layer, "ka": ka_loop, "attn": attn_served, "ep_layer": served_ep_layer}
STAGE_FAMILIES = {"attn": attn_stage}


def _load(path):
    mod, _, attr = path.rpartition(":")
    return getattr(importlib.import_module(mod), attr)


def resolve(spec: str) -> Callable:
    """Case factory f(T, cfg) for a built-in name or a plug-in spec (module docstring)."""
    if spec in CASES:
        return CASES[spec]
    kind, _, rest = spec.partition(":")
    if kind == "fn":
        family, _, path = rest.partition(":")
        impl = _load(path)

        def factory(t, cfg):
            base = FAMILY_SERVED[family](t, cfg)
            base.name, base.fn = path.rpartition(":")[2], functools.partial(_drop_in, impl, cfg)
            return base
        return factory
    if kind == "stage":
        family, _, path = rest.partition(":")
        return functools.partial(STAGE_FAMILIES[family], standalone=_load(path))
    return _load(spec)


def _drop_in(impl, cfg, ops):
    return impl(ops, cfg)
