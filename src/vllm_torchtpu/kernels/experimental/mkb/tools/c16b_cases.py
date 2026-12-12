# SPDX-License-Identifier: Apache-2.0
"""c16 microbench reference: the REAL served decode EP MoE block of one layer, per rank on the 8-rank TP mesh.

The c16 variant of tools/c32b_cases.py (same structure; report levers/megakernel/c32b/served_ep_c16_case.md). Env:
the c16 dash job j-82203d26 (sa1/c16.env, tree 6bf2760dea33). Decode buckets T = 8, 16, 24, 32. Layer: an EP layer
(26-59): TPU_MOE_TP_DENSE_FP4_LAYERS=3:26 gives layers 3-25 a TP-dense copy (T <= 24 dense, T <= 32 Kernel A via
MEGA_MOE_MAX_TOKENS); layers 26-59 take the EP path below at every T. Per rank, from the o_proj partial xa [T, H] bf16
and the residual [T, H] bf16:

  xa_sum = TP all-reduce(xa)                        pallas_all_reduce._op_body
  x, res = fused add + Gemma RMSNorm(xa_sum, res)   ir_ops.fused_add_rms_norm (NORM_WEIGHT_HOIST: w = 1 + w f32)
  logits = f32(x) @ gate_w.T                         GateLinear, f32 params / out
  shared = down(act(gate_up(x)))                    quant.apply: XLA f32 split (fp8_split.split_e4m3_matmul) at T <= 96
                                                    (no FP8_SPLIT_VMEM_LINEARS / FP8_SPLIT_BF16 at c16), f32 scales
  w, ids = router_topk.select_values(sigmoid + bias, sigmoid) -> renorm, x routed_scale -> bf16
                                                    (no SKIP_PADDED_TOKENS: padded rows route as real rows)
  phys = replica_moves(ids, moves, refine=0)        128 logical, EP 8, 16 native + 2 rx2 = 18 slots (no MOVES_REFINE)
  routed = fused_moe_func's route_prep branch       route_prep -> einsum gather -> gmm_decode_stream_mlp (row mask, f32
                                                    scales [18,48,1,6144] / [18,24,1,6144], chunk 1536 slots 3) -> mask
                                                    -> comb @ out. DENSE_FP4_MAX_TOKENS=0: T8 / T16 also go EP.
  moe_out = TP all-reduce(shared + routed)          bf16 add, served AR form per T: flat T8/T16, hier "full" T24/T32

C16B_ROUTED (trace time): "explicit" (default; served pieces one by one, CPU interpret works) | "fused"
(fused_moe_func itself, TPU only). Interpret mode: both ARs are lax.psum.

Env: C16B_ENV is force-set at import, before any served module is imported. NEVER import this module in the same
process as c32b_cases / c32b_mb (each forces its own env at import, and flags such as moe_redundant.MOVES_REFINE and
fused_moe_gmm's constants are frozen by whichever was imported first): mb runs the c16 and c32 arms in separate jobs.

Cases: served_ep_c16 / served_ep_c16_fused (factories f(T, cfg)), mkb_ep_block_c16 (ep_layer.ep_moe on the same
operands). served_ep_c16_fn is the pure per-rank function.
"""

import dataclasses
import functools
import os
import sys

C16B_ENV = {
    # Recipe vars (not in the dash env; same harness as c32): GMM requant path, one-hot threshold.
    "MOE_REQUANTIZE_SCALE_DTYPE": "float32",           # c16: f32 (bfloat16 is refused with TP_DENSE_FP4, nvfp4.py)
    "MOE_REQUANTIZE_BLOCK_SIZE": "128",
    "ONEHOT_MOE_PERMUTE_THRESHOLD": "2048",
    # sa1/c16.env (j-82203d26) MoE / AR / split flags
    "TPU_GMM_V2_DECODE_STREAM": "1536:3@512",
    "TPU_GMM_V2_DECODE_W13": "3072:2:2",
    "TPU_MOE_DECODE_STREAM_ROW_MASK": "1",
    "TPU_MOE_DECODE_STREAM_FOLD_COMBINE": "",          # unset at c16 (no fold)
    "TPU_MOE_DECODE_STREAM_FOLD_RAGGED": "",
    "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "32",        # Kernel A on the TP-dense layers 3:26 only: inert here
    "TPU_MINIMAX_M3_MEGA_MOE_OPTS": "gate_bf16+norank+dsc+wdma+qkvn",
    "TPU_MOE_DENSE_FP4_MAX_TOKENS": "0",
    "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS": "24",           # layers 3:26 only; this case is an EP layer (26-59)
    "TPU_MOE_TP_DENSE_FP4_LAYERS": "3:26",
    "TPU_MOE_TP_DENSE_FP4_BD2": "1",
    "TPU_MOE_ROUTE_PREP": "1",
    "TPU_MOE_ROUTER_TOPK_VALUES": "1",
    "TPU_MOE_REPLICA_ASSIGN_MOVES": "1",
    "TPU_MOE_REPLICA_MOVES_REFINE": "0",
    "VLLM_TPU_MOE_REDUNDANT_EXPERTS": "2",
    "TPU_MOE_NVFP4_SKIP_PADDED": "1",
    "TPU_MOE_SKIP_PADDED_TOKENS": "0",
    "TPU_MOE_SKIP_PADDED_MIN_ROUTES": "2049",
    "TPU_MOE_TC_COMBINE": "1",
    "TPU_MOE_VALID_COUNT_FROM_SORT": "1",
    "TPU_MOE_FLAT_ROUTING_MIN_TOKENS": "1024",
    "TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS": "1",
    "TPU_MINIMAX_M3_FP8_SPLIT_BF16": "0",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_FP8_SPLIT_VMEM_LINEARS": "",
    "TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM": "0",
    "TPU_MINIMAX_M3_FP8_CAST_IN_TORCH": "1",
    "TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS": "1024",
    "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": "1",
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE": "1",
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS": "4096",
    "TPU_MINIMAX_M3_SP_E4M3_SHARED": "0",
    "TPU_TIGHT_VMEM": "1",
    "TPU_TP_HIERARCHICAL_ALL_REDUCE_MIN_TOKENS": "0",
    "TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS": "8",
    "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS": "16",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": "24",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": "full",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS": "0",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE": "bf16",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q": "0",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS": "2",
    "TPU_TP_QAR_MIN_TOKENS": "1024",
}
for _k, _v in C16B_ENV.items():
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
SHARED_PREFIX = "model.layers.40.block_sparse_moe.shared_experts"  # an EP layer (26-59)
TOKENS = (8, 16, 24, 32)
# The served AR form per bucket (pallas_all_reduce._body of tree 6bf2760dea33 under sa1/c16.env); served_ar_form must
# agree: T8 / T16 <= DIRECT_ROWS and < HIER_MIN_ROWS 24 -> flat; T24 / T32 -> hier full; RH starts at 64 rows.
EXPECTED_AR = {8: "flat", 16: "flat", 24: "hier_full", 32: "hier_full"}
EXPECTED_SHARED = ("split", "split")  # gate_up / down: XLA f32 split at every T <= 96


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
    if cfg.h == 6144:  # MKB_C16B_SLOTS / MKB_C16B_CHUNK: stream knobs for the T16 localization sweep (default served)
        return Geom(ep=cfg.n, is_=cfg.is_, slots=int(os.environ.get("MKB_C16B_SLOTS", "3")),
                    chunk=int(os.environ.get("MKB_C16B_CHUNK", "1536")))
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


def _ar_devices(n):
    """The AR tables' devices: on TPU mb._devices(n) (the bench mesh order); without a TPU (deviceless AOT,
    aot_sweep) the first n devices of the abstract tpu7x:2x2x1 topology, the order of aot_sweep's mesh."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import mb
    if jax.devices()[0].platform == "tpu":
        return mb._devices(n)
    from jax.experimental import topologies
    return list(topologies.get_topology_desc("tpu7x:2x2x1", "tpu").devices[:n])


@functools.lru_cache(maxsize=None)
def _ar_args(n, hidden):
    """pallas_all_reduce.arm's op arguments (mesh, max_bytes, direct_rows, qdq, qar_min_rows, hier_tab, rh_tab) over
    _ar_devices(n) (TPU: mb._devices, DCP pairs on one chip, the harness's device order)."""
    from jax.sharding import Mesh

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel
    mesh = Mesh(np.array(_ar_devices(n)), ("x",))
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


def router(x, gate_w, bias, *, interpret=False):
    """moe_routing.select_experts (sigmoid, rowmax top-k values kernel, renorm, scale): (weights bf16 [T, K],
    logical ids [T, K] i32). c16 has no TPU_MOE_SKIP_PADDED_TOKENS: padded rows keep their weights and ids
    (nvfp4.py zeroes them only with NVFP4_SKIP_PADDED and SKIP_PADDED_TOKENS), so they route and load as real rows."""
    from vllm_torchtpu.kernels import router_topk
    logits = jnp.dot(x.astype(F32), gate_w.astype(F32).T, preferred_element_type=F32)  # GateLinear f32
    scores = jax.nn.sigmoid(logits)
    w, ids = router_topk.select_values(scores + bias.astype(F32)[None, :], scores, TOPK, interpret=interpret)
    w = w / jnp.maximum(w.sum(-1, keepdims=True), 1e-20)
    w = (w * ROUTED_SCALE).astype(BF16)
    return w, ids.astype(I32)


def shared_expert(x, w1, s1, w2, s2, *, interpret=False):
    """MiniMaxM3MLP.forward (reduce_results=False): quant.apply's per-bucket form for gate_up / down (c16: XLA f32 split at
    T <= 96), SiluAndMulWithClamp.forward_native. Returns the TP partial [T, H] bf16."""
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


def routed_fused(x, w, phys, w13, s13, w2, s2, experts_start, *, g: Geom):
    """layers/core/fused_moe_gmm.fused_moe_func with nvfp4.apply_monolithic's kwargs (TPU only)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg
    return fmg.fused_moe_func(
        x, w13, w2, s13, s2, None, None, w, phys, experts_start, topk=TOPK, activation="swigluoai", use_ep=True,
        use_sparse_core=envs.USE_MOE_SPARSE_CORE, onehot_moe_permute_threshold=fmg.resolve_onehot_permute_threshold(),
        skip_padded_tokens=bool(envs.TPU_MOE_NVFP4_SKIP_PADDED), native_experts=g.local)


def served_ep_c16_fn(xa, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, w13, s13, w2, s2, mv, *, t,
                     g: Geom = Geom(), interpret=False, routed_impl=None):
    """The served c16 EP MoE block of one layer, per rank (call under shard_map over the 8-rank mesh "x").

    xa [T, H] bf16 (this rank's o_proj partial, pre-AR), residual [T, H] bf16; norm_w [H] f32 (hoisted 1 + w),
    gate_w [E, H] f32, bias [E] f32; shared slice sh_w1 [H, 2 Is] e4m3 + sh_s1 [2 Is] f32, sh_w2 [Is, H] e4m3 +
    sh_s2 [H] f32; experts w13 [G, H, 2F] fp4 + s13 [G, H/128, 1, 2F] f32, w2 [G, F, H] fp4 + s2 [G, F/128, 1, H] f32;
    mv the replica-moves table. Returns (moe_out [T, H] bf16 after the TP all-reduce, new residual [T, H] bf16).
    No `valid`: without SKIP_PADDED_TOKENS the served block treats padded rows as real rows."""
    assert xa.shape == (t, g.h), (xa.shape, t, g.h)
    routed_impl = routed_impl or "explicit"
    from vllm_torchtpu.kernels import moe_replica_assign as rxa
    from vllm_torchtpu.layers.adapter import moe_redundant
    assert moe_redundant.MOVES_REFINE == 0, "c16 env: no MOVES_REFINE (c32b_cases imported in this process?)"
    xs = served_all_reduce(xa, n=g.ep, interpret=interpret)                   # o_proj RowParallel all-reduce
    x, res = add_norm(xs, residual, norm_w)
    shared = shared_expert(x, sh_w1, sh_s1, sh_w2, sh_s2, interpret=interpret)  # runner: shared first
    w, ids = router(x, gate_w, bias, interpret=interpret)
    phys = rxa.replica_moves(ids, mv, num_experts=g.e, ep=g.ep, local=g.local, slots=g.groups, refine=0,
                             interpret=interpret)
    start = (_rank() * g.groups).astype(I32)
    if routed_impl == "fused":
        assert not interpret, "C16B_ROUTED=fused: TPU only (gmm_v2 has no interpret mode)"
        routed = routed_fused(x, w, phys, w13, s13, w2, s2, start, g=g)
    else:
        routed = routed_explicit(x, w, phys, w13, s13, w2, s2, start, g=g, interpret=interpret)
    y = shared + routed                                                       # bf16 add
    return served_all_reduce(y, n=g.ep, interpret=interpret), res


# ---- operands / case ------------------------------------------------------------------------------------------

# Real routing (MKB_C16B_TRACE=<T>_p<q>): layer-26 expert hit sets of c32 decode steps (arm143 dec.npz trace, step
# picked at the p50 / p90 busiest-rank-minus-mean load, native placement, median distinct count). Token i routes to
# S[(4 i + k) % |S|], k < 4 (topk 4, every hit expert used). gate_w = one-hot rows, xa = +8 on the chosen experts'
# lanes over N(0, 0.3) (0.1 on lanes < 128), residual 0, bias 0; no carry, so every chained call routes the same.
TRACE26 = {'16_p50': [3, 11, 15, 18, 23, 24, 35, 41, 44, 47, 53, 54, 55, 56, 58, 61, 68, 70, 71, 72, 77, 78, 84, 87, 91, 94, 98, 100, 102, 106, 124, 127], '16_p90': [0, 1, 3, 6, 10, 11, 12, 15, 20, 23, 25, 28, 30, 35, 36, 42, 53, 54, 56, 63, 75, 76, 77, 80, 82, 84, 86, 87, 90, 91, 94, 96, 99, 117, 120, 123], '32_p50': [0, 6, 9, 10, 14, 15, 18, 19, 20, 21, 22, 23, 24, 30, 35, 40, 41, 43, 45, 53, 54, 55, 56, 57, 58, 59, 66, 67, 68, 70, 72, 77, 80, 81, 82, 84, 85, 86, 87, 91, 94, 99, 101, 106, 110, 112, 114, 116, 117, 123, 125, 126, 127], '32_p90': [3, 12, 18, 20, 21, 23, 26, 29, 31, 33, 35, 36, 40, 41, 43, 45, 46, 49, 54, 55, 56, 58, 65, 70, 71, 72, 75, 77, 82, 84, 86, 87, 88, 91, 92, 93, 94, 96, 98, 99, 100, 103, 104, 106, 107, 108, 111, 112, 114, 120, 123, 126]}


def _trace_inits(t, g):
    key = os.environ.get("MKB_C16B_TRACE")
    if not key or g.h != 6144:
        return None
    if int(key.split("_")[0]) != t:
        raise ValueError(f"MKB_C16B_TRACE={key} at T{t}")
    hit = TRACE26[key]

    def xa_init(k, shape, dtype):  # traced under jit: static numpy mask, jnp noise
        n_all, hh = shape
        sel = np.zeros((t, hh), bool)
        for i in range(t):
            for j in range(4):
                sel[i, hit[(4 * i + j) % len(hit)]] = True
        sc = np.full((1, hh), 0.3, np.float32)
        sc[0, :128] = 0.1
        x = jnp.where(jnp.asarray(sel), 8.0, jax.random.normal(k, (t, hh), F32) * jnp.asarray(sc))
        return jnp.tile(x / 8.0, (n_all // t, 1)).astype(dtype)  # every rank's partial = x / 8: AR sum = x

    def gate_init(k, shape, dtype):
        e, hh = shape
        return jnp.zeros(shape, dtype).at[jnp.arange(e), jnp.arange(e)].set(1.0)

    return xa_init, gate_init


def operands(t, cfg, g: Geom, layer=0):
    """f32 expert scales (c16: no MOE_REQUANTIZE_SCALE_DTYPE=bfloat16) and f32 shared scales (power of two)."""
    h, f, gr, is_ = g.h, g.f, g.groups, g.is_
    sfx = f"_{layer:02d}"
    tr = _trace_inits(t, g)
    if tr is not None:
        xa_i, gate_i = tr
        ops = _operands_plain(t, cfg, g, layer)
        rep = {"xa": xa_i, "residual": C.const(0.0), "gate_w" + sfx: gate_i, "bias" + sfx: C.const(0.0)}
        ops = [dataclasses.replace(o, init=rep[o.name]) if o.name in rep else o for o in ops]
        return ops + [C.Operand("sink", (t, h), BF16, True, C.const(0.0))]
    return _operands_plain(t, cfg, g, layer)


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
        C.Operand("sh_s1" + sfx, (2 * is_,), F32, True, C.const(2.0 ** -10)),
        C.Operand("sh_w2" + sfx, (is_, h), E4M3, True, C.normal(64.0), weight=True),
        C.Operand("sh_s2" + sfx, (h,), F32, True, C.const(2.0 ** -10)),
        C.Operand("ep_w13" + sfx, (gr, h, 2 * f), FP4, True, C.normal(2.0), weight=True),
        C.Operand("ep_s13" + sfx, (gr, h // 128, 1, 2 * f), F32, True, C.uniform(0.002, 0.008), weight=True),
        C.Operand("ep_w2" + sfx, (gr, f, h), FP4, True, C.normal(2.0), weight=True),
        C.Operand("ep_s2" + sfx, (gr, f // 128, 1, h), F32, True, C.uniform(0.002, 0.008), weight=True),
        C.Operand("ep_rx_moves" + sfx, (2 * g.ep * g.red,), I32, False, moves(g)),
    ]


W_NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "ep_w13", "ep_s13", "ep_w2", "ep_s2",
           "ep_rx_moves")
CARRY = {"moe_out": "xa", "residual": "residual"}
if os.environ.get("MKB_C16B_TRACE"):  # fixed routing: moe_out carried into an unused sink operand (whole output
    CARRY = {"moe_out": "sink"}           # stays live; xa / residual fixed, so every chained call routes the same)
elif os.environ.get("MKB_C16B_NOCHAIN") == "1":  # xa fixed across chained calls (routing stays as built)
    CARRY = {"residual": "residual"}


def _geom_check(t, cfg):
    g = geom(cfg)
    assert g.ep == 8, "EP 8 (128 = 8 x 16 experts)"
    return g


def served_ep_c16(t, cfg, routed_impl=None):
    """Case: (xa, residual) -> (moe_out, residual). Chained calls feed moe_out as the next xa and the new residual.
    routed_impl: "explicit" | "fused" (default C16B_ROUTED, else "explicit")."""
    g = _geom_check(t, cfg)
    impl = routed_impl or os.environ.get("C16B_ROUTED", "explicit")
    ops = operands(t, cfg, g)

    def fn(o):
        out, res = served_ep_c16_fn(o["xa"], o["residual"], *[o[f"{nm}_00"] for nm in W_NAMES], t=t, g=g,
                                    interpret=cfg.interpret, routed_impl=impl)
        return {"moe_out": out, "residual": res}

    meta = dict(layers=1, geom=dataclasses.asdict(g), ar=served_ar_form(t, g.h, g.ep), shared=shared_forms(t, g),
                routed=impl)
    name = "served_ep_c16" + ("_fused" if impl == "fused" else "")
    return C.Case(name, t, cfg, ops, fn, ("moe_out", "residual"), CARRY, compare=("moe_out", "residual"),
                  family="c16b_ep", meta=meta)


served_ep_c16_fused = functools.partial(served_ep_c16, routed_impl="fused")  # fused_moe_func itself (TPU only)


# ---- the EP MoE block alone: MKB (ep_layer.ep_moe, Kernel A body + EP routed) on served_ep_c16's operands ----------

def mkb_ep_block_c16(t, cfg):
    """ep_layer.ep_moe on served_ep_c16's operands / outputs (xa, residual) -> (moe_out, residual): refine 0, no
    skip_padded, f32 expert scales (copied from c32b_mb.mkb_ep_block; that module forces the c32 env). Kernel A's AR
    takes the served two-level form where the served block does (c16 T24 / T32: hier full); MKB_C16B_AR=flat keeps the
    flat protocol everywhere. Bits differ from the served block (Kernel A's norm / router / shared / AR forms)."""
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    g = _geom_check(t, cfg)
    ops = operands(t, cfg, g)
    form = served_ar_form(t, g.h, g.ep)
    sel = os.environ.get("MKB_C16B_AR", "served")
    if sel.startswith("hier_"):  # force a two-level form at every T (T16 localization)
        form, sel = sel, "served"
    tab = None
    if sel == "served" and form.startswith("hier_") and not cfg.interpret:
        tab = _ar_args(g.ep, g.h)[5]

    def fn(o):
        w = {nm: o[f"{nm}_00"] for nm in W_NAMES}
        mo, res = ep_layer.ep_moe(o["xa"], o["residual"], w["norm_w"], w["gate_w"], w["bias"], w["sh_w1"], w["sh_s1"],
                                  w["sh_w2"], w["sh_s2"], w["ep_w13"][None], w["ep_s13"][None], w["ep_w2"][None],
                                  w["ep_s2"][None], w["ep_rx_moves"], jnp.zeros((), I32), n=cfg.n, rank_axis="x",
                                  num_experts=g.e, local=g.local, groups=g.groups, refine=0, skip_padded=False,
                                  chunk=g.chunk, slots=g.slots, hier_tab=tab, hier_mode=form[5:] if tab is not None else "full",
                                  interpret=cfg.interpret)
        return {"moe_out": mo, "residual": res}

    return C.Case("mkb_ep_block_c16", t, cfg, ops, fn, ("moe_out", "residual"), CARRY,
                  compare=("moe_out", "residual"), family="c16b_ep",
                  meta=dict(layers=1, ar="flat" if tab is None else form))


# ---- EP block + the next layer's front (residual add + RMSNorm + qkv projection): the qkvn x hier trade ---------
# Kernel A's qkvn epilogue (kernel.py) cannot run with the hier / RH all-reduce, so at c16 T24 / T32 the choice is
# hier AR + the front outside the kernel vs flat AR + qkvn in the kernel. These arms time the whole span.

NQ16 = (8 + 4) * 128  # per-rank qkv width (HQ 8 + q/k/v index heads, D 128), as cases.served_layer


def _front_operands(g):
    return [C.Operand("nw2_00", (g.h,), F32, False, C.normal(0.1, 1.0)),
            C.Operand("wq_00", (g.h, NQ16), E4M3, True, C.normal(64.0), weight=True),
            C.Operand("sq_00", (NQ16,), BF16, True, C.const(2.0 ** -10))]


def front_xla(out, res, nw2, wq, sq, eps=1e-6):
    """The served next-layer front outside the kernel: bf16 residual add, Gemma RMSNorm in f32 (nw2 = 1 + w),
    split-e4m3 qkv_proj. Returns (qkv [T, Nq] bf16, new residual [T, H] bf16)."""
    from vllm_torchtpu.models.minimax_m3.fp8_split import split_e4m3_matmul
    r = (out.astype(F32) + res.astype(F32)).astype(BF16)
    rf = r.astype(F32)
    x = (rf * lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps) * nw2[None, :]).astype(BF16)
    return split_e4m3_matmul(x, wq, sq), r


def _front_case(name, t, cfg, body):
    g = _geom_check(t, cfg)
    ops = operands(t, cfg, g) + _front_operands(g)

    def fn(o):
        qkv, res = body(o, g)
        return {"qkv": qkv, "residual": res}

    return C.Case(name, t, cfg, ops, fn, ("qkv", "residual"), {"residual": "residual"}, compare=("residual",),
                  family="c16b_front", meta=dict(layers=1))


def _mkb_block(o, g, cfg, t, ar, qkvn):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    w = {nm: o[f"{nm}_00"] for nm in W_NAMES}
    kw = {}
    if ar.startswith("hier_") and not cfg.interpret:
        kw = dict(hier_tab=_ar_args(g.ep, g.h)[5], hier_mode=ar[5:])
    nxt = (o["nw2_00"], o["wq_00"], o["sq_00"]) if qkvn else None
    return ep_layer.ep_moe(o["xa"], o["residual"], w["norm_w"], w["gate_w"], w["bias"], w["sh_w1"], w["sh_s1"],
                           w["sh_w2"], w["sh_s2"], w["ep_w13"][None], w["ep_s13"][None], w["ep_w2"][None],
                           w["ep_s2"][None], w["ep_rx_moves"], jnp.zeros((), I32), n=cfg.n, rank_axis="x",
                           num_experts=g.e, local=g.local, groups=g.groups, refine=0, skip_padded=False,
                           chunk=g.chunk, slots=g.slots, qkv_next=nxt, interpret=cfg.interpret, **kw)


def served_ep_c16_front(t, cfg):
    """Served EP block + served front (the real served span)."""
    def body(o, g):
        out, res = served_ep_c16_fn(o["xa"], o["residual"], *[o[f"{nm}_00"] for nm in W_NAMES], t=t, g=g,
                                    interpret=cfg.interpret)
        return front_xla(out, res, o["nw2_00"], o["wq_00"], o["sq_00"])
    return _front_case("served_ep_c16_front", t, cfg, body)


def mkb_ep_c16_flat_qkvn(t, cfg):
    """MKB EP block, flat AR, Kernel A qkvn epilogue (front in the kernel)."""
    return _front_case("mkb_ep_c16_flat_qkvn", t, cfg, lambda o, g: _mkb_block(o, g, cfg, t, "flat", True))


def mkb_ep_c16_hier_front(t, cfg):
    """MKB EP block, served AR form (hier full at T24 / T32), front outside the kernel (XLA)."""
    def body(o, g):
        out, res = _mkb_block(o, g, cfg, t, served_ar_form(t, g.h, g.ep), False)
        return front_xla(out, res, o["nw2_00"], o["wq_00"], o["sq_00"])
    return _front_case("mkb_ep_c16_hier_front", t, cfg, body)
