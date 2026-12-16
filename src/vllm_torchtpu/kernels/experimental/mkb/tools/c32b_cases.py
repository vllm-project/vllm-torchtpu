# SPDX-License-Identifier: Apache-2.0
"""c32 microbench reference: the REAL served decode EP MoE block of one layer, per rank on the 8-rank TP mesh.

Code map: levers/megakernel/c32b/served_ep_moe_map_c32.md (op rows 0-21 + the AR table; tree 8d1028b323, env
sa1/c32.env). Per rank, from the o_proj partial xa [T, H] bf16 and the residual [T, H] bf16 (identical on all ranks):

  xa_sum = TP all-reduce(xa)                        pallas_all_reduce._op_body (the armed op's body; row 0: the o_proj
                                                    RowParallel reduce goes through the same op)
  x, res = fused add + Gemma RMSNorm(xa_sum, res)   ir_ops.fused_add_rms_norm (tpu provider; NORM_WEIGHT_HOIST: w = 1 + w f32)
  logits = f32(x) @ gate_w.T                         GateLinear, f32 params / out (row 1)
  shared = down(act(gate_up(x)))                    quant.apply per bucket (row 2a/2c: oproj_stage.served_oproj_at with the
                                                    shared_experts prefix: VMEM split dot / XLA bf16 split), SiluAndMulWithClamp
  w, ids = router_topk.select_values(sigmoid + bias, sigmoid) -> renorm, x routed_scale -> bf16      (rows 3-5)
  w[valid:] = 0; ids = -1 where w == 0              SKIP_PADDED_TOKENS (rows 6-7)
  phys = replica_moves(ids, moves, refine=1)        128 logical, EP 8, 16 native + 2 rx2 = 18 slots (row 8)
  routed = fused_moe_func's route_prep branch       route_prep -> einsum gather -> gmm_decode_stream_mlp (row mask, bf16-pair
                                                    scales, chunk 1536 slots 3) -> mask -> comb @ out (rows 10-18)
  moe_out = TP all-reduce(shared + routed)          bf16 add (row 20), the served AR form per T (row 21): hier "full" T32/48,
                                                    RH i8 (2 parts) T64, RH bf16 T96 (i8 falls back: 96 % 64 != 0)

Two routed implementations (C32B_ROUTED, read at trace time): "explicit" (default) = the served pieces called one by one
with `interpret` threaded through (CPU interpret works); "fused" = layers/core/fused_moe_gmm.fused_moe_func itself with
nvfp4.py's kwargs (TPU only: gmm_v2 has no interpret mode). On TPU the pair explicit:fused should be bitwise.

Interpret mode (CPU): the hier / RH all-reduce kernels have no interpreter path; both ARs become lax.psum (a gap: the
sum order differs from the served kernels). Everything else runs its served body.

Env: C32B_ENV (sa1/c32.env + the recipe vars of the map) is force-set at import, before any served module is imported
(fused_moe_gmm / moe_redundant / router_topk read some flags at import). Flags read at trace time: the AR knobs
(TPU_TP_PALLAS_ALL_REDUCE_*), TPU_GMM_V2_DECODE_STREAM, TPU_MOE_DECODE_STREAM_ROW_MASK, TPU_MINIMAX_M3_FP8_SPLIT_*.

Cases: `served_ep_c32` (factory f(T, cfg); arm spec vllm_torchtpu.kernels.experimental.mkb.tools.c32b_cases:served_ep_c32);
`served_ep_c32_fn` is the pure per-rank function for comparing against the MKB EP layer.
"""

import dataclasses
import functools
import os

C32B_ENV = {
    "MOE_REQUANTIZE_SCALE_DTYPE": "bfloat16",          # load-time; the operands here are already bf16-pair packed
    "MOE_REQUANTIZE_BLOCK_SIZE": "128",
    "ONEHOT_MOE_PERMUTE_THRESHOLD": "2048",
    "TPU_GMM_V2_DECODE_STREAM": "1536:3@2048",
    "TPU_GMM_V2_DECODE_W13": "3072:2:2",
    "TPU_MOE_DECODE_STREAM_ROW_MASK": "1",
    "TPU_MOE_DECODE_STREAM_FOLD_COMBINE": "768",
    "TPU_MOE_DECODE_STREAM_FOLD_RAGGED": "192",
    "TPU_MOE_ROUTE_PREP": "1",
    "TPU_MOE_ROUTER_TOPK_VALUES": "1",
    "TPU_MOE_REPLICA_ASSIGN_MOVES": "1",
    "TPU_MOE_REPLICA_MOVES_REFINE": "1",
    "VLLM_TPU_MOE_REDUNDANT_EXPERTS": "2",
    "TPU_MOE_NVFP4_SKIP_PADDED": "1",
    "TPU_MOE_SKIP_PADDED_TOKENS": "1",
    "TPU_MOE_SKIP_PADDED_MIN_ROUTES": "2049",
    "TPU_MOE_TC_COMBINE": "1",
    "TPU_MOE_VALID_COUNT_FROM_SORT": "1",
    "TPU_MOE_FLAT_ROUTING_MIN_TOKENS": "1024",
    "TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS": "1",
    "TPU_MINIMAX_M3_FP8_SPLIT_BF16": "1",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_FP8_SPLIT_VMEM_LINEARS": ("qkv_proj@16-96;o_proj@48-48;gate_up_proj@48-48;down_proj@48-48;"
                                              "shared_experts.gate_up_proj@32-32;shared_experts.gate_up_proj@64-96;"
                                              "shared_experts.down_proj@64-96"),
    "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": "1",
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE": "1",
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS": "4096",
    "TPU_TIGHT_VMEM": "1",
    "TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS": "8",
    "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS": "16",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": "32",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": "full",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS": "512",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE": "i8",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q": "0",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS": "2",
    "TPU_TP_QAR_MIN_TOKENS": "1024",
}
for _k, _v in C32B_ENV.items():
    os.environ[_k] = _v

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
E4M3, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn
TOPK, ROUTED_SCALE, EPS = 4, 2.0, 1e-6
SWIGLU = (7.0, 1.702, 1.0)  # (limit, alpha, beta): MiniMax-M3 swiglu_limit / alpha, moe._DEFAULT_SWIGLU_BETA
SHARED_PREFIX = "model.layers.3.block_sparse_moe.shared_experts"  # quant._kernel_plan matches suffixes against this
# The served AR form per bucket (map "All-reduce protocol per T"); served_ar_form must agree.
EXPECTED_AR = {32: "hier_full", 48: "hier_full", 64: "rh_i8", 96: "rh_bf16"}


@dataclasses.dataclass(frozen=True)
class Geom:
    """Per-rank EP MoE geometry. served(): H 6144, F 3072, 128 experts = 8 x 16 + 2 rx2 slots = 18 per rank, shared
    slice 384 (gate_up [H, 768], down [384, H]). Reduced (cfg.h != 6144, CPU smoke): H = cfg.h, F = H / 2, chunk F."""
    h: int = 6144
    f: int = 3072
    ep: int = 8
    local: int = 16
    groups: int = 18
    is_: int = 384
    chunk: int = 1536
    slots: int = 3

    @property
    def e(self):
        return self.ep * self.local

    @property
    def red(self):
        return self.groups - self.local


def geom(cfg):
    if cfg.h == 6144:
        return Geom(ep=cfg.n, is_=cfg.is_)
    f = cfg.h // 2
    return Geom(h=cfg.h, f=f, ep=cfg.n, is_=cfg.is_, chunk=min(1536, f))


def moves(g: Geom, shift=3):
    """A replica-moves table (cases.ep_moves: 16 native / 18 slots): redundant slot j of rank r holds logical
    expert (r + j) % local of rank (r + shift + j) % ep."""
    from vllm_torchtpu.kernels import moe_replica_assign as rxa
    n, red = g.ep, g.red
    lg = [0] * (n * red)
    ph = [0] * (n * red)
    for j in range(red):
        for r in range(n):
            lg[r * red + j] = ((r + shift + j) % n) * g.local + (r + j) % g.local
            ph[r * red + j] = r * g.groups + g.local + j
    return np.asarray(rxa.moves_table(lg, ph, n, red), np.int32)


# ---- the served pieces (per rank) --------------------------------------------------------------------------------

def _rank():
    return lax.axis_index("x").astype(I32)


@functools.lru_cache(maxsize=None)
def _ar_args(n, hidden):
    """pallas_all_reduce.arm's op arguments (mesh, max_bytes, direct_rows, qdq, qar_min_rows, hier_tab, rh_tab) over
    the bench mesh (mb._devices: DCP pairs on one chip, the harness's device order)."""
    from jax.sharding import Mesh

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel
    from vllm_torchtpu.kernels.experimental.mkb.tools import mb
    mesh = Mesh(np.array(mb._devices(n)), ("x",))
    max_bytes = min(envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES, kernel.MAX_VIEW_BYTES)
    direct_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS, 0)
    hier_tab = par._hier_table(mesh, n, hidden)
    rh_tab = par._rh_table(mesh, n)
    qar_min = envs.TPU_TP_QAR_MIN_TOKENS
    if qar_min > 0:
        return (mesh, max_bytes, direct_rows, par._qdq_min_rows(), qar_min, hier_tab, rh_tab)
    return (mesh, max_bytes, direct_rows, par._qdq_min_rows(), 0, hier_tab, rh_tab)


def served_ar_form(rows, hidden, n=8):
    """Which kernel pallas_all_reduce._body picks for [rows, hidden] bf16 under the env (decided as _body does)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar
    rh_min = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 0)
    rh_max = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, 0)
    mode = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE
    if 0 < envs.TPU_TP_QAR_MIN_TOKENS <= rows and not par.rh_extended(rows, hidden, n, rh_min, rh_max, mode):
        return "qar"
    if par.rh_applies(rows, hidden, n, rh_min, rh_max, mode):
        if mode in rh_ar.Q_MODES and not rh_ar.q_supported(rows):
            mode = "bf16"
        return f"rh_{mode}"
    max_bytes = min(envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES, kernel.MAX_VIEW_BYTES)
    if 0 < kernel.view_bytes(rows, hidden, n) <= max_bytes:
        if (envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS > 0 and rows >= envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS
                and par.hier_applies_ar(rows, hidden, n, envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS,
                                        max(envs.TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS, 0))):
            return f"hier_{envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE}"
        return "flat"
    return "psum"


def served_all_reduce(x, *, n, interpret=False):
    """The served TP all-reduce of bf16 x [T, H] (TpuDeviceCommunicator.all_reduce -> pallas_all_reduce op body);
    interpret: lax.psum (no interpreter path for the hier / RH kernels)."""
    if interpret:
        return lax.psum(x, "x")
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    body = par._op_body(*_ar_args(n, x.shape[1]))
    return body(x, _rank().reshape(1, 1))


def add_norm(xa_sum, res, norm_w):
    """post_attention_layernorm(hidden, residual): ir_ops.fused_add_rms_norm, weight = hoisted 1 + w (f32)."""
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    return dense_stage.ref_add_norm(xa_sum, res, norm_w.reshape(1, -1).astype(F32), EPS)


def router(x, gate_w, bias, *, valid, interpret=False):
    """moe_routing.select_experts (sigmoid, rowmax top-k values kernel, renorm, scale) + SKIP_PADDED_TOKENS:
    (weights bf16 [T, K] with padded rows zeroed, logical ids [T, K] i32 with -1 where the weight is 0)."""
    from vllm_torchtpu.kernels import router_topk
    logits = jnp.dot(x.astype(F32), gate_w.astype(F32).T, preferred_element_type=F32)  # GateLinear f32
    scores = jax.nn.sigmoid(logits)
    w, ids = router_topk.select_values(scores + bias.astype(F32)[None, :], scores, TOPK, interpret=interpret)
    w = w / jnp.maximum(w.sum(-1, keepdims=True), 1e-20)
    w = (w * ROUTED_SCALE).astype(BF16)
    t = x.shape[0]
    if valid < t:  # token_padding.zero_routing_weights_for_padding
        w = jnp.where((jnp.arange(t) < valid)[:, None], w, jnp.zeros_like(w))
    ids = jnp.where(w != 0, ids, -1)  # moe_redundant.to_physical (SKIP_PADDED_TOKENS)
    return w, ids.astype(I32)


def shared_expert(x, w1, s1, w2, s2, *, interpret=False):
    """MiniMaxM3MLP.forward (reduce_results=False): quant.apply's per-bucket form for gate_up / down (VMEM split dot,
    XLA bf16 split, ...), SiluAndMulWithClamp.forward_native. Returns the TP partial [T, H] bf16."""
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage, oproj_stage
    t = x.shape[0]
    f1 = oproj_stage.served_oproj_form(t, w1.shape[0], w1.shape[1], prefix=f"{SHARED_PREFIX}.gate_up_proj")
    y = oproj_stage.served_oproj_at(x, w1, s1, form=f1, interpret=interpret)
    a = dense_stage.ref_act(y, *SWIGLU)
    f2 = oproj_stage.served_oproj_form(t, w2.shape[0], w2.shape[1], prefix=f"{SHARED_PREFIX}.down_proj")
    return oproj_stage.served_oproj_at(a, w2, s2, form=f2, interpret=interpret)


def shared_forms(t, g: Geom):
    from vllm_torchtpu.kernels.experimental.mkb import oproj_stage
    return (oproj_stage.served_oproj_form(t, g.h, 2 * g.is_, prefix=f"{SHARED_PREFIX}.gate_up_proj"),
            oproj_stage.served_oproj_form(t, g.is_, g.h, prefix=f"{SHARED_PREFIX}.down_proj"))


def routed_explicit(x, w, phys, w13, s13, w2, s2, experts_start, *, g: Geom, interpret=False):
    """fused_moe_func's EP one-hot route_prep branch (fused_moe_gmm.py: route_prep -> einsum gather -> moe_gmm ->
    gmm_v2_mlp -> gmm_decode_stream_mlp + row mask -> where(mask) -> combine @ out), served bodies called directly."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream as gds
    from vllm_torchtpu.kernels.megablox import moe_route_prep as mrp
    t = x.shape[0]
    rows = t * TOPK
    w = jnp.where(jnp.isfinite(w), w, 0)  # onehot_permute: non-finite weights -> 0
    perm, comb, sizes = mrp.route_prep(phys, w, experts_start, num_groups=g.groups, interpret=interpret)
    hz = jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x))  # _zero_non_finite
    xg = jnp.einsum("tm,th->mh", perm, hz)
    spec = gds.parse_spec(envs.TPU_GMM_V2_DECODE_STREAM)
    chunk, slots = (spec[0], spec[1]) if g.h == 6144 else (g.chunk, g.slots)
    m = -(-rows // 16) * 16  # gmm_v2_mlp pads to the bf16 sublane tiling
    xp = jnp.pad(xg, ((0, m - rows), (0, 0))) if m != rows else xg
    out, mask = gds.gmm_decode_stream_mlp(
        xp, w13, w2, sizes, s13, s2, jnp.zeros((1,), I32), fuse_act="swigluoai", out_dtype=BF16,
        chunk_rows=chunk, slots=slots, max_group_size=t, row_mask=bool(envs.TPU_MOE_DECODE_STREAM_ROW_MASK),
        interpret=interpret)
    out, mask = out[:rows], mask[:rows]
    out = jnp.where(mask != 0, out, 0)
    return (comb @ out).astype(BF16)


def routed_fused(x, w, phys, w13, s13, w2, s2, experts_start, *, g: Geom, layer=None):
    """layers/core/fused_moe_gmm.fused_moe_func with nvfp4.apply_monolithic's kwargs (TPU only)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg
    return fmg.fused_moe_func(
        x, w13, w2, s13, s2, None, None, w, phys, experts_start, topk=TOPK, activation="swigluoai", use_ep=True,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE, onehot_moe_permute_threshold=fmg.resolve_onehot_permute_threshold(),
        skip_padded_tokens=bool(envs.TPU_MOE_NVFP4_SKIP_PADDED), native_experts=g.local,
        **({} if layer is None else {"layer": jnp.full((1,), layer, jnp.int32)}))


def served_ep_c32_fn(xa, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, w13, s13, w2, s2, mv, *, t,
                     valid=None, g: Geom = Geom(), interpret=False, routed_impl=None, layer=None):
    """The served c32 EP MoE block of one layer, per rank (call under shard_map over the 8-rank mesh "x").

    xa [T, H] bf16 (this rank's o_proj partial, pre-AR), residual [T, H] bf16; norm_w [H] f32 (hoisted 1 + w),
    gate_w [E, H] f32, bias [E] f32; shared slice sh_w1 [H, 2 Is] e4m3 + sh_s1 [2 Is] bf16, sh_w2 [Is, H] e4m3 +
    sh_s2 [H] bf16; experts w13 [G, H, 2F] fp4 + s13 [G, H/128, 1, F] i32 (bf16 pairs), w2 [G, F, H] fp4 + s2
    [G, F/128, 1, H/2] i32; mv the replica-moves table. valid: real rows (rows >= valid are padding: weight 0).
    Returns (moe_out [T, H] bf16 after the TP all-reduce, new residual [T, H] bf16)."""
    assert xa.shape == (t, g.h), (xa.shape, t, g.h)
    valid = t if valid is None else int(valid)
    routed_impl = routed_impl or "explicit"
    xs = served_all_reduce(xa, n=g.ep, interpret=interpret)                   # o_proj RowParallel all-reduce
    x, res = add_norm(xs, residual, norm_w)                                   # row 0
    shared = shared_expert(x, sh_w1, sh_s1, sh_w2, sh_s2, interpret=interpret)  # row 2 (runner: shared first)
    w, ids = router(x, gate_w, bias, valid=valid, interpret=interpret)       # rows 1, 3-7
    from vllm_torchtpu.kernels import moe_replica_assign as rxa
    from vllm_torchtpu.layers.adapter import moe_redundant
    phys = rxa.replica_moves(ids, mv, num_experts=g.e, ep=g.ep, local=g.local, slots=g.groups,
                             refine=moe_redundant.MOVES_REFINE, interpret=interpret)  # row 8
    start = (_rank() * g.groups).astype(I32)
    if os.environ.get("C32B_SERVED_PROBE") == "routed_off":  # localization only: the routed experts skipped
        routed = jnp.zeros_like(shared)
    elif routed_impl == "fused":
        assert not interpret, "C32B_ROUTED=fused: TPU only (gmm_v2 has no interpret mode)"
        routed = routed_fused(x, w, phys, w13, s13, w2, s2, start, g=g, layer=layer)
    else:
        routed = routed_explicit(x, w, phys, w13, s13, w2, s2, start, g=g, interpret=interpret)  # rows 10-18
    y = shared + routed                                                       # row 20 (bf16 add)
    return served_all_reduce(y, n=g.ep, interpret=interpret), res             # row 21


# ---- operands / case ------------------------------------------------------------------------------------------

def _scale_pairs(lo, hi):
    """bf16-pair packed scales [*, B, 1, N/2] i32 from uniform(lo, hi) f32 [*, B, 1, N] (scale_pairs.pack)."""
    def f(key, shape, dtype):
        del dtype
        from vllm_torchtpu.kernels.megablox import scale_pairs
        full = (*shape[:-1], 2 * shape[-1])
        return scale_pairs.pack(jax.random.uniform(key, full, F32, lo, hi).astype(BF16).astype(F32))
    return f


TRACE = os.environ.get("MKB_C32B_TRACE", "")  # <T>_p<q>: real-routing inputs (tools.trace_route)
CARRY = {"moe_out": "xa", "residual": "residual"}


def link(case):
    """MKB_C32B_TRACE: tools.trace_route.link (fixed routing, served path kept in the timing loop)."""
    if not TRACE:
        return case
    from vllm_torchtpu.kernels.experimental.mkb.tools import trace_route
    return trace_route.link(case)


def operands(t, cfg, g: Geom, layer=0):
    ops = _operands_plain(t, cfg, g, layer)
    if not TRACE or g.h != 6144:
        return ops
    from vllm_torchtpu.kernels.experimental.mkb.tools import trace_route
    xa_i, gate_i = trace_route.inits(t, TRACE)
    sfx = f"_{layer:02d}"
    rep = {"xa": xa_i, "residual": C.const(0.0), "gate_w" + sfx: gate_i, "bias" + sfx: C.const(0.0)}
    ops = [dataclasses.replace(o, init=rep[o.name]) if o.name in rep else o for o in ops]
    return ops


def _operands_plain(t, cfg, g: Geom, layer=0):
    h, f, gr, is_ = g.h, g.f, g.groups, g.is_
    sfx = f"_{layer:02d}"
    return [
        C.Operand("xa", (t, h), BF16, True, C.normal(0.3)),
        C.Operand("residual", (t, h), BF16, True, C.normal(1.0)),  # sharded: the chain carries outputs as P("x")
        C.Operand("norm_w" + sfx, (h,), F32, False, C.normal(0.1, 1.0)),
        C.Operand("gate_w" + sfx, (g.e, h), F32, False, C.normal(0.05), weight=True),
        C.Operand("bias" + sfx, (g.e,), F32, False, C.normal(0.01)),
        C.Operand("sh_w1" + sfx, (h, 2 * is_), E4M3, True, C.normal(64.0), weight=True),
        C.Operand("sh_s1" + sfx, (2 * is_,), BF16, True, C.const(2.0 ** -10)),
        C.Operand("sh_w2" + sfx, (is_, h), E4M3, True, C.normal(64.0), weight=True),
        C.Operand("sh_s2" + sfx, (h,), BF16, True, C.const(2.0 ** -10)),
        C.Operand("ep_w13" + sfx, (gr, h, 2 * f), FP4, True, C.normal(2.0), weight=True),
        C.Operand("ep_s13" + sfx, (gr, h // 128, 1, f), I32, True, _scale_pairs(0.002, 0.008), weight=True),
        C.Operand("ep_w2" + sfx, (gr, f, h), FP4, True, C.normal(2.0), weight=True),
        C.Operand("ep_s2" + sfx, (gr, f // 128, 1, h // 2), I32, True, _scale_pairs(0.002, 0.008), weight=True),
        C.Operand("ep_rx_moves" + sfx, (2 * g.ep * g.red,), I32, False, moves(g)),
    ]


W_NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "ep_w13", "ep_s13", "ep_w2", "ep_s2",
           "ep_rx_moves")


def served_ep_c32(t, cfg, valid=None, routed_impl=None):
    """Case: (xa, residual) -> (moe_out, residual). Chained calls feed moe_out as the next xa and the new residual.
    routed_impl: "explicit" | "fused" (default C32B_ROUTED, else "explicit")."""
    g = geom(cfg)
    assert g.ep == 8, "EP 8 (128 = 8 x 16 experts)"
    impl = routed_impl or os.environ.get("C32B_ROUTED", "explicit")
    ops = operands(t, cfg, g)

    def fn(o):
        out, res = served_ep_c32_fn(o["xa"], o["residual"], *[o[f"{nm}_00"] for nm in W_NAMES], t=t, valid=valid,
                                    g=g, interpret=cfg.interpret, routed_impl=impl)
        return {"moe_out": out, "residual": res}

    meta = dict(layers=1, geom=dataclasses.asdict(g), valid=t if valid is None else valid,
                ar=served_ar_form(t, g.h, g.ep), shared=shared_forms(t, g), routed=impl)
    name = "served_ep_c32" + ("_fused" if impl == "fused" else "")
    return link(C.Case(name, t, cfg, ops, fn, ("moe_out", "residual"),
                       CARRY, compare=("moe_out", "residual"), family="c32b_ep", meta=meta))


served_ep_c32_fused = functools.partial(served_ep_c32, routed_impl="fused")  # fused_moe_func itself (TPU only)

EP_STK = ("ep_w13", "ep_s13", "ep_w2", "ep_s2")
STK_L = int(os.environ.get("MKB_STK_L", "8"))
STK_AT = int(os.environ.get("MKB_STK_AT", "5"))


def served_ep_c32_fused_stk(t, cfg, valid=None):
    """served_ep_c32_fused with RESTACK EP stacks: the expert weights / bf16-pair scales as [MKB_STK_L, ...] stacks
    (every row = the per-layer operand), fused_moe_func(layer=MKB_STK_AT): pairs bitwise with served_ep_c32_fused."""
    g = geom(cfg)
    ops = []
    for o in operands(t, cfg, g):
        base = o.name[:-3]
        if base in EP_STK:
            o = dataclasses.replace(o, name=base + "_stk", shape=(STK_L, *o.shape), init=None, stacked=True,
                                    stack=(o,) * STK_L)
        ops.append(o)

    def fn(o):
        w = [o[f"{nm}_stk"] if nm in EP_STK else o[f"{nm}_00"] for nm in W_NAMES]
        out, res = served_ep_c32_fn(o["xa"], o["residual"], *w, t=t, valid=valid, g=g, interpret=cfg.interpret,
                                    routed_impl="fused", layer=STK_AT)
        return {"moe_out": out, "residual": res}

    return link(C.Case("served_ep_c32_fused_stk", t, cfg, ops, fn, ("moe_out", "residual"), CARRY,
                       compare=("moe_out", "residual"), family="c32b_ep", meta=dict(layers=1, routed="fused_stk")))
