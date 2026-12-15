"""Whole-step program MoE module: the TP-only decode MoE (moe_tp_stream v5) as per-layer pieces.

Layout (TPU_MOE_EXPERT_LAYOUT=tp, dual copy with the EP set kept for prefill): every rank holds a 1/8 slice of the
intermediate dim of all E experts, stacked over the program's L layers (l = layer_id - first_mk_layer):
  w1 [L, E, n1, K] fp4 (wide w13, moe_tp_stream.to_wide), s1 [L, E, n1/128, 1, K] f32,
  w2 [L, E, F, N] fp4, s2 [L, E, F/128, 1, N] f32       (n1 = 2F; MiniMax M3 at TP8: F 384, K = N 6144, E 128).

Per layer, inside the program's layer loop (scratch from moe_scratch, allocated by the program with pl.run_scoped;
VMEM by item: moe_bytes):
  num = route(refs, scr, l, x_ref, idc_ref, idr_ref, wr_ref)   # route prep + permute + entry table (SMEM)
  prime(refs, scr, l, num)                                      # start the first `ahead` experts' weight DMAs
  run(refs, scr, l, num)                                        # pipelined expert stream; no DMA left on return
  combine(refs, scr, l, out_ref)                                # out_ref [T, N] = this rank's partial (pre-AR)
Inputs: x_ref [T, K] bf16 (VMEM), idc_ref [T*topk, 1] i32, idr_ref [1, T*topk] i32 (logical expert ids, token-major),
wr_ref [1, T*topk] f32 (routing weights). Results are bitwise equal to tp_stream_v5 (same body).
"""

import dataclasses
from typing import Any

import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.experimental import moe_tp_stream as tps


@dataclasses.dataclass(frozen=True)
class MoeCfg:
    t: int
    topk: int = 4
    e: int = 128
    k: int = 6144
    f: int = 384
    qb: int = 128
    ahead: int = 3
    fuse_act: str = "swigluoai"
    x_dtype: Any = jnp.bfloat16
    w_dtype: Any = jnp.float4_e2m1fn

    @property
    def n1(self):
        return 2 * self.f

    def geometry(self):
        return tps.v5_geometry(self.t, self.topk, self.e, self.k, self.n1, self.f, self.k, self.qb, ahead=self.ahead)

    def _scratch(self):
        return tps.v5_scratch(self.t, self.topk, self.e, self.k, self.n1, self.f, self.k, self.qb,
                              x_dtype=self.x_dtype, w_dtype=self.w_dtype, ahead=self.ahead)


@dataclasses.dataclass(frozen=True)
class MoeRefs:
    """HBM weight stacks [L, E, ...] (see module doc)."""
    w1: Any
    s1: Any
    w2: Any
    s2: Any


_ALL_FIELDS = ("xin", "idc", "idr", "wr", "x_all", "y_all", "h_ref", "a1_ref", "sz_v", "w1_ref", "s1_ref",
               "w2_ref", "s2_ref", "sz_s", "ent_sc", "num_sc", "w1sem", "w2sem", "isem")
SCRATCH_FIELDS = _ALL_FIELDS[4:]  # x / ids / weights are the program's refs (route args)


def scratch_fields(borrow_x: bool = False) -> tuple:
    return tuple(f for f in SCRATCH_FIELDS if not (borrow_x and f == "x_all"))


@dataclasses.dataclass(frozen=True)
class MoeScr:
    cfg: MoeCfg
    refs: tuple  # in scratch_fields(borrow_x) order (what pl.run_scoped hands back for moe_scratch(cfg, borrow_x))
    x_buf: Any = None  # borrow_x: the program's dead VMEM buffer used as x_all, [x_rows(cfg), K] cfg.x_dtype

    def __getattr__(self, name):
        x_buf = self.__dict__["x_buf"]
        if name == "x_all" and x_buf is not None:
            return x_buf
        fields = scratch_fields(x_buf is not None)
        if name in fields:
            return self.refs[fields.index(name)]
        raise AttributeError(name)


def x_rows(cfg: MoeCfg) -> int:
    """Rows of the routed-row buffer x_all (and y_all): Rp + 16 + mcap."""
    buckets, _, _, rp = cfg.geometry()
    return rp + 16 + buckets[-1]


def moe_scratch(cfg: MoeCfg, borrow_x: bool = False) -> list:
    """VMEM + SMEM + DMA-semaphore shapes for one layer's MoE scope, scratch_fields(borrow_x) order. borrow_x: the
    program lends a dead [x_rows(cfg), K] buffer as x_all (MoeScr(cfg, refs, x_buf=buf))."""
    sc = cfg._scratch()[0][4:]
    return [s for f, s in zip(SCRATCH_FIELDS, sc) if not (borrow_x and f == "x_all")]


def moe_bytes(cfg: MoeCfg, borrow_x: bool = False) -> dict:
    """VMEM bytes of the MoE scope by item ('total' = sum; deviceless tpu7x compile of a 4-layer period agrees within
    ~1 MiB: T64 fails at 24, passes at 25 MiB incl. the program's [T, K] x)."""
    buckets, _, ring, rp = cfg.geometry()
    mcap, r, k, f, n1 = buckets[-1], cfg.t * cfg.topk, cfg.k, cfg.f, cfg.n1
    xb = jnp.dtype(cfg.x_dtype).itemsize
    sb = lambda rows: -(-rows // 8) * 8 * k * 4
    d = {
        "x_all": 0 if borrow_x else x_rows(cfg) * k * xb,
        "y_all": x_rows(cfg) * k * xb,
        "h + a1": 2 * mcap * f * xb + mcap * n1 * 4,
        "ring w13": ring * n1 * k // 2,
        "ring w2": ring * f * k // 2,
        "ring scales": ring * (sb(n1 // cfg.qb) + sb(f // cfg.qb)),
        "route temps (one-hot / perm / comb)": 4 * r * max(r, rp) * 4,
    }
    d["total"] = sum(d.values())
    return d


def _parts(refs: MoeRefs, scr: MoeScr, l, x_ref=None, idc=None, idr=None, wr=None) -> tps.V5Parts:
    cfg = scr.cfg
    buckets, max_ent, _, _ = cfg.geometry()
    s = scr
    return tps.V5Parts(l, refs.w1, refs.s1, refs.w2, refs.s2, x_ref, idc, idr, wr, s.x_all, s.y_all, s.h_ref, s.a1_ref, s.sz_v, s.w1_ref, s.s1_ref, s.w2_ref, s.s2_ref, s.sz_s,
                       s.ent_sc, s.num_sc, s.w1sem, s.w2sem, s.isem, max_ent=max_ent, ahead=cfg.ahead,
                       buckets=buckets, topk=cfg.topk, fuse_act=cfg.fuse_act)


def route(refs: MoeRefs, scr: MoeScr, l, x_ref, idc_ref, idr_ref, wr_ref):
    """Route prep for layer l; returns num (entries, traced i32). combine() reads idc_ref / wr_ref again, so they must
    stay live until then (x_ref may be reused once route returns)."""
    return _parts(refs, scr, l, x_ref, idc_ref, idr_ref, wr_ref).route()


def prime(refs: MoeRefs, scr: MoeScr, l, num):
    @pl.when(num > 0)
    def _():
        _parts(refs, scr, l).prime(num)


def run(refs: MoeRefs, scr: MoeScr, l, num):
    _parts(refs, scr, l).run(num)


def combine(refs: MoeRefs, scr: MoeScr, l, out_ref, idc_ref, wr_ref):
    """out_ref [T, N] <- this rank's routed partial (idc_ref / wr_ref: the refs given to route)."""
    _parts(refs, scr, l, None, idc_ref, None, wr_ref).combine(out_ref)
