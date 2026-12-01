# SPDX-License-Identifier: Apache-2.0
"""q38 MOE1P region-trace microbench (car q38-moe1p-rt; non-record, descriptive): where the fused MoE decode call spends its
time at the served rows, so the MOE-1P pieces (P1 prime-early, P2 FOLD=kernel, P3 exchange, P4 replica balance, P5 uncovered /
loop overhead) are ranked on measurement. One 4-chip v7x host (2x2x1, 8 TensorCores), mesh in the served decode order
(devices {0,1,4,5,6,7,2,3}; C: distributed/ep_mesh.py _ep_mesh_order). Tree q38-moe1p (base B3 package 9f0c924d16 + P1, default
off); the MoE code at the base is byte-identical to K3 271cf69f0e and Car K 4c194cff24 (C).

Derived from DMOE-M's MXH288PRE bench tests/q38_dmoe_mxh/tpu_bench_mxh288.py (q38-dmoe-mxh288pre bc3ebeb6ad; itself HIGHC-MXH0 /
DMOE-A2 / L3-ARB1 / RA-BENCH; credit all): the served `_layer` call on synthetic EP8 weights (weight-free), served-like random
routing, long-minus-short chains interleaved per iteration, split halves, a scoped twin for the region trace.

The served MoE settings of both forms (C): FOLD xla, ROUTED_MIN 208, AR2D_MIN 192, EXACT_WIDTH 1, no PADDING_MASK; cap 256 (B3)
or 384 (Car K) only gates kernel vs GMM, so max_tokens 384 serves every row here with the program each form runs. Modes (C):
64 / 96 / 112 dense + flat exact-width; 192 dense + AR2D; 288 routed (block 8, tile 64) + flat exact-width.

Every cfg pins LIBTPU_INIT_ARGS before jax / vllm_torchtpu load (Car I's decode string + --xla_tpu_dvfs_p_state=7 + launch
barrier off; the traced cfgs add --xla_enable_custom_call_region_trace=true).
  u    (untraced) fill, moe_eq (served, equal n = M2 busiest on every rank), moe_sk (served, M2-skewed n per rank), moe_kf
       (FOLD=kernel, equal n), moe_pe (P1 PRIME-EARLY, equal n), A/A twin moe_eqb at 112 / 288. Device bitwise rows: P1 =
       moe_pe vs moe_eq (must be bitwise; live negative: moe_pe on one route weight doubled must differ), P2 = moe_kf vs moe_eq
       (descriptive class).
  rt1  (traced, level 1) moe_eq / moe_sk / moe_pe (served kernels, untraced twins: no scopes) and moes1_eq / moes1_sk /
       moes1_pe (the scoped twin tests/q38_moe1p/fmd_scoped.py at level 1), every row; twin identity on device (moes vs moe,
       identical operands) + live negative.
  rt2  (traced, level 2: + per-expert e_wait / e_coef) moe_eq / moe_sk and moes2_eq / moes2_sk at 64 / 96 / 112 / 288.
Per-call cost = (median long - median short) / (L_LONG - L_SHORT); the reader subtracts the fill arm. Traces: 3 runs of each
traced arm's long program (1 XLA module of L_LONG kernel calls each; the parser excludes the first call of every module by
position, HC1F-4 FIX-B2). Writes --out JSON (q38_moe1p/moe1p_read.py) and traces (q38_moe1p/moe1p_regions.py).
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import logging
import os
import platform
import re
import statistics
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N, H = 8, 2560
ENGINE_ORDER = (0, 1, 4, 5, 6, 7, 2, 3)
L_LONG, L_SHORT = 36, 6
LB = "--xla_tpu_use_enhanced_launch_barrier"
LB_OFF = LB + "=false"
RT = "--xla_enable_custom_call_region_trace"
DVFS = "--xla_tpu_dvfs_p_state"
SERVED_LIBTPU = ("--xla_tpu_use_minor_sharding_for_major_trivial_input=true "
                 "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false")
PIN = {"untraced": SERVED_LIBTPU + " " + DVFS + "=7 " + LB_OFF,
       "traced": SERVED_LIBTPU + " " + DVFS + "=7 " + RT + "=true " + LB_OFF}
CFGS = {"u": "untraced", "rt1": "traced", "rt2": "traced"}
CFG_ORDER = ("u", "rt1", "rt2")
FLASH = dict(H=2560, E=64, I=640, IS=80, ISP=128, K=10)
IGEO = dict(H=2560, E=2, I=128, IS=80, ISP=128, K=2)  # interpret harness only (A2 / MXH288's IGEO)
SERVED = dict(n_ranks=N, topk=10, expert_parallel=True, max_tokens=384, shared_gated=True, routed_scale=1.0,
              fold="xla", routed_min=208, ar2d_min=192, exact_width=True, padding_mask=False)
ROWS = (64, 96, 112, 192, 288)
# Active local experts per rank (I on M2: scratch/dmoe/ep_sim_out.txt, M2 busiest / sim mean at 64 / 112 / 192 / 288; 96 is
# interpolated in ln(rows), I). eq: every rank = busiest (rounded). sk: busiest on rank 0, the sum = 8 x mean (rounded).
N_EQ = {64: 31, 96: 36, 112: 38, 192: 43, 288: 45}
N_SK = {64: (31, 26, 25, 25, 24, 24, 23, 23), 96: (36, 31, 30, 29, 29, 29, 28, 28), 112: (38, 33, 32, 31, 31, 30, 30, 29),
        192: (43, 38, 37, 36, 36, 35, 35, 35), 288: (45, 41, 40, 39, 39, 38, 38, 38)}
N_EQ_I, N_SK_I = 2, (2, 1, 2, 1, 1, 2, 1, 2)
PLAN = {
    "u": {64: ("fill", "moe_eq", "moe_sk", "moe_kf", "moe_pe"), 96: ("fill", "moe_eq", "moe_sk", "moe_kf", "moe_pe"),
          112: ("fill", "moe_eq", "moe_sk", "moe_kf", "moe_pe", "moe_eqb"), 192: ("fill", "moe_eq", "moe_sk", "moe_kf", "moe_pe"),
          288: ("fill", "moe_eq", "moe_sk", "moe_kf", "moe_pe", "moe_eqb")},
    "rt1": {r: ("moe_eq", "moes1_eq", "moe_sk", "moes1_sk", "moe_pe", "moes1_pe") for r in ROWS},
    "rt2": {r: ("moe_eq", "moes2_eq", "moe_sk", "moes2_sk") for r in (64, 96, 112, 288)},
}
TRACE = {"rt1": ("moes1_eq", "moes1_sk", "moes1_pe"), "rt2": ("moes2_eq", "moes2_sk")}
INTERPRET_PLAN = {
    "u": {64: ("moe_eq", "moe_pe", "moe_kf", "moe_sk"), 192: ("moe_eq", "moe_pe"), 288: ("moe_eq", "moe_pe", "moe_kf")},
    "rt1": {64: ("moe_eq", "moes1_eq", "moe_pe", "moes1_pe"), 192: ("moe_eq", "moes1_eq"), 288: ("moe_eq", "moes1_eq")},
    "rt2": {64: ("moe_eq", "moes2_eq", "moe_sk", "moes2_sk"), 288: ("moe_eq", "moes2_eq")},
}
BLOCK, TILE = 8, 64
ROUTED_TAGS = ["rb_8", "rt_64", "rl_vmem", "sa"]
TRACE_HEAD = "Fused MoE decode kernel traced for "
PE_HEAD = "q38 MOE1P PRIME-EARLY engaged for "
_COLL = r"\b(?:all-reduce|all-gather|reduce-scatter|collective-permute|all-to-all)(?:-start)?\("
KNAME = re.compile(r"fused_moe_decode_fold-e_(\d+)-m_(\d+)-h_(\d+)-i_(\d+)-is_(\d+)(?:_bf16)?-n_(\d+)-buffers_(\d+)"
                   r"((?:-(?:ib_\d+|rb_\d+|rt_\d+|rl_[a-z]+|sa|pp|ar2d|vr|pe))*)")
TWIN_FILE = "fmd_scoped.py"
MSC_W = ("w1", "w2", "w1s", "w2s", "sw1", "sw1s", "sw2", "sw2s", "gate")


def parse_arm(arm: str) -> dict:
    """fill | moe_(eq|eqb|sk|kf|pe) | moes<level>_(eq|sk|pe)."""
    if arm == "fill":
        return {"kind": "fill"}
    m = re.fullmatch(r"moe_(eq|eqb|sk|kf|pe)", arm)
    if m:
        v = m[1]
        return {"kind": "moe", "route": "sk" if v == "sk" else "eq", "aa": v == "eqb", "fold": "kernel" if v == "kf" else "xla",
                "pe": v == "pe", "level": 0}
    m = re.fullmatch(r"moes([12])_(eq|sk|pe)", arm)
    if m:
        return {"kind": "moe", "route": "sk" if m[2] == "sk" else "eq", "aa": False, "fold": "xla", "pe": m[2] == "pe",
                "level": int(m[1])}
    raise ValueError(f"unknown arm {arm!r}")


def untraced_of(arm: str) -> str:
    """The served (no-scope) arm a twin arm is compared with: moes<L>_x -> moe_x."""
    return re.sub(r"^moes[12]_", "moe_", arm)


def ar2d_expected(rows: int) -> bool:
    m = rows + (-rows) % 16
    return 0 < SERVED["ar2d_min"] <= m and m % 64 == 0


def routed_expected(rows: int) -> bool:
    m = rows + (-rows) % 16
    return 0 < SERVED["routed_min"] <= m


def want_tags(rows: int, pe: bool = False) -> list:
    return (list(ROUTED_TAGS) if routed_expected(rows) else []) + (["ar2d"] if ar2d_expected(rows) else []) \
        + (["pe"] if pe else [])


def want_trace_tail(rows: int) -> str:
    return (f"{'routed block 8 tile 64' if routed_expected(rows) else 'dense'}, "
            f"{'AR2D exchange' if ar2d_expected(rows) else 'all-to-all exchange'})")


def nvec(arm: str, rows: int, interpret: bool = False):
    p = parse_arm(arm)
    if p["kind"] == "fill":
        return 2
    if interpret:
        return N_SK_I if p["route"] == "sk" else N_EQ_I
    return N_SK[rows] if p["route"] == "sk" else N_EQ[rows]


def plan_cases(cfg, interpret=False):
    src = INTERPRET_PLAN if interpret else PLAN
    return {k: list(v) for k, v in src[cfg].items()}


def plan_ok(plan=None, trace=None) -> list:
    """Car plan rules (prereg section 3)."""
    plan = PLAN if plan is None else plan
    trace = TRACE if trace is None else trace
    bad = []
    if sorted(plan["u"]) != list(ROWS) or sorted(plan["rt1"]) != list(ROWS) or sorted(plan["rt2"]) != [64, 96, 112, 288]:
        bad.append("rows")
    for r, arms in plan["u"].items():
        for a in ("fill", "moe_eq", "moe_sk", "moe_kf", "moe_pe"):
            if a not in arms:
                bad.append(f"u {r} lacks {a}")
        if r in (112, 288) and "moe_eqb" not in arms:
            bad.append(f"u {r} lacks the A/A twin")
    for cfg, arms_t in trace.items():
        for r, arms in plan[cfg].items():
            for a in arms_t:
                if a not in arms or untraced_of(a) not in arms:
                    bad.append(f"{cfg} {r}: {a} or its untraced twin missing")
            for a in arms:
                parse_arm(a)
    for k in ROWS:
        if len(N_SK[k]) != N or max(N_SK[k]) != N_EQ[k] or N_SK[k][0] != N_EQ[k]:
            bad.append(f"n vectors {k}")
    return bad


def check_pin(final: str, cfg: str) -> None:
    toks = final.split()
    if [t for t in toks if t.split("=")[0] == LB] != [LB_OFF]:
        raise SystemExit(f"Q38_PIN_ASSERT FAIL: launch-barrier tokens in {final!r}")
    if [t for t in toks if t.split("=")[0] == DVFS] != [DVFS + "=7"]:
        raise SystemExit(f"Q38_PIN_ASSERT FAIL: cfg {cfg} dvfs tokens (want one =7)")
    want_rt = [RT + "=true"] if CFGS[cfg] == "traced" else []
    if [t for t in toks if t.split("=")[0] == RT] != want_rt:
        raise SystemExit(f"Q38_PIN_ASSERT FAIL: cfg {cfg} region-trace tokens (want {want_rt})")
    if not all(f in toks for f in SERVED_LIBTPU.split()):
        raise SystemExit("Q38_PIN_ASSERT FAIL: a served decode LIBTPU flag is missing")


def apply_cfg(cfg: str) -> str:
    """LIBTPU_INIT_ARGS for this process, pinned before jax / vllm_torchtpu are imported, whatever the pod inherited."""
    final = PIN[CFGS[cfg]]
    check_pin(final, cfg)
    os.environ["LIBTPU_INIT_ARGS"] = final
    return final


def gate_eqns(jaxpr, name: str = "logistic", skip=("pallas_call",)) -> int:
    """Count `name` equations in a jaxpr and its sub-jaxprs, NOT descending into pallas_call (the kernel body). The XLA gate of
    FOLD xla is a logistic outside the kernel; FOLD kernel's sigmoid sits inside pallas_call's own jaxpr. (rec1 j-9d23af8b: JAX
    lowers logistic through exp / div, so neither the compiled HLO nor the lowered StableHLO text carries a logistic op.)"""
    c = 0
    for e in jaxpr.eqns:
        if e.primitive.name == name:
            c += 1
        if e.primitive.name in skip:
            continue
        for v in e.params.values():
            for sub in (v if isinstance(v, (list, tuple)) else [v]):
                j = getattr(sub, "jaxpr", sub)
                if hasattr(j, "eqns"):
                    c += gate_eqns(j, name, skip)
    return c


def hlo_counts(txt: str, gate: int | None = None) -> dict:
    """Counts on the compiled HLO text; `gate` = gate_eqns() of the program's jaxpr (the XLA-gate evidence), when given."""
    names = sorted({m[0] for m in KNAME.finditer(txt)})
    kern = [{"name": nm, "m": int(KNAME.match(nm)[2]), "tags": [t for t in KNAME.match(nm)[8].split("-") if t]}
            for nm in names]
    return {"kernels": kern, "n_kernel_refs": len(KNAME.findall(txt)), "w3072": len(re.findall(r"\[\d+,3072\]", txt)),
            "xla_collective": len(re.findall(_COLL, txt)),
            "logistic": gate if gate is not None else len(re.findall(r"\blogistic\(", txt)),
            "_compiled_logistic": len(re.findall(r"\blogistic\(", txt)),
            "sc_offload": len(re.findall(r"async_execution_thread=\"sparsecore\"", txt))}


def trace_ok(arm: str, lines: list, rows) -> bool:
    """The adapter's trace-time line(s): the served mode line for every MoE arm, plus the P1 engagement line iff pe."""
    p = parse_arm(arm)
    mode = [ln for ln in lines if ln.startswith(TRACE_HEAD)]
    pe = [ln for ln in lines if ln.startswith(PE_HEAD)]
    if p["kind"] != "moe":
        return not mode and not pe
    head = f"{TRACE_HEAD}{rows} tokens (whole experts, ring "
    good = [ln for ln in mode if ln.startswith(head) and ln.endswith(want_trace_tail(int(rows)))]
    pe_ok = (pe == [f"{PE_HEAD}{rows} tokens"] * len(pe) and len(pe) >= 1) if p["pe"] else not pe
    return bool(good) and len(good) == len(mode) and pe_ok


def engaged(arm: str, cnt: dict, rows, lines: list, interpret: bool = False) -> bool:
    """fill: no MoE kernel. MoE: every fused-MoE kernel name is the folded EP8 kernel at these rows with exactly the expected
    tags (routed iff >= 208, ar2d iff 192, pe iff P1), no 3072 width (device / AOT), no XLA collective, the XLA gate (logistic)
    present iff FOLD xla (device / AOT), and the adapter's trace line(s). interpret=True skips the 3072-width and gate rules."""
    p = parse_arm(arm)
    clean = cnt["xla_collective"] == 0 and cnt["sc_offload"] == 0
    if p["kind"] == "fill":
        return clean and not cnt["kernels"] and cnt["n_kernel_refs"] == 0 and trace_ok(arm, lines, rows)
    if not cnt["kernels"] or not clean or (cnt["w3072"] and not interpret):
        return False
    # the interpreter lowers the kernel body (and an in-kernel sigmoid) into the HLO: the gate rule is device / AOT only
    gate_ok = True if interpret else ((cnt["logistic"] >= 1) if p["fold"] == "xla" else (cnt["logistic"] == 0))
    return all(k["m"] == int(rows) and k["tags"] == want_tags(int(rows), p["pe"]) for k in cnt["kernels"]) and gate_ok \
        and trace_ok(arm, lines, rows)


# ---------------------------------------------------------------- routing (A2's r3_routing, per-rank n; credit DMOE-A2)
def r3_routing(m: int, n, E: int, K: int, seed: int = 0, nr: int = N):
    """Served-like random routing. Rank r has exactly n[r] active local experts (n an int: every rank), global ids E r + j,
    j < n[r]. Coverage: every active expert, in a random order, gets one row; fill: each row's remaining slots draw distinct
    active experts uniformly. Weights uniform(0.1, 1) per pick, normalised per row. Returns (weights f32, ids int32)."""
    nv = [int(n)] * nr if isinstance(n, (int, np.integer)) else [int(v) for v in n]
    act = [E * r + j for r in range(nr) for j in range(nv[r])]
    if len(nv) != nr or K > len(act) or max(nv) > E or min(nv) < 1 or len(act) > m * K:
        raise ValueError(f"r3_routing infeasible: m={m} n={nv} E={E} K={K}")
    rng = np.random.default_rng([seed, m, K, 31] + nv)
    sets = [[] for _ in range(m)]
    order = rng.permutation(len(act))
    rperm = rng.permutation(m)
    k = 0
    for idx in order:
        g = act[int(idx)]
        for _ in range(2 * m):
            i = int(rperm[k % m])
            k += 1
            if len(sets[i]) < K and g not in sets[i]:
                sets[i].append(g)
                break
        else:
            raise ValueError(f"r3_routing: no row with room for expert {g}")
    for i in range(m):
        need = K - len(sets[i])
        if need:
            pool = np.array(sorted(set(act) - set(sets[i])), np.int64)
            sets[i].extend(int(v) for v in rng.choice(pool, size=need, replace=False))
    ids = np.array([[sets[i][j] for j in rng.permutation(K)] for i in range(m)], np.int32)
    w = rng.uniform(0.1, 1.0, (m, K))
    return (w / w.sum(axis=1, keepdims=True)).astype(np.float32), ids


def routing_stats(ids, E: int, nr: int = N) -> dict:
    act = [int(len(set(ids[(ids // E) == r].tolist()))) for r in range(nr)]
    picks = [int(((ids // E) == r).sum()) for r in range(nr)]
    return {"active": act, "picks": picks, "busiest": max(act), "mean": round(sum(act) / nr, 3)}


# ---------------------------------------------------------------- numerics helpers
def _bits(a):
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def bitcmp(ref, out) -> dict:
    ref, out = np.asarray(ref, np.float32), np.asarray(out, np.float32)
    if ref.shape != out.shape:
        return {"shape": [list(ref.shape), list(out.shape)], "n_elems": 0, "n_bits_diff": -1, "bitwise": False}
    nd = int(np.count_nonzero(_bits(ref) != _bits(out)))
    return {"shape": list(ref.shape), "n_elems": int(ref.size), "n_bits_diff": nd, "bitwise": nd == 0 and ref.size > 0}


# ---------------------------------------------------------------- programs
def _filler(m, c=1.0):
    import jax.numpy as jnp
    from jax import lax
    y = m.astype(jnp.float32)
    return (y * lax.rsqrt(jnp.mean(y * y, axis=-1, keepdims=True) + 1e-6) * c).astype(jnp.bfloat16)


def msc_specs(geo, m):
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    H_, E, I, ISP, K = geo["H"], geo["E"], geo["I"], geo["ISP"], geo["K"]
    d, rep = P("d"), P()
    f8, bf, f32, i32 = jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32, jnp.int32
    return {"rank": ((N, 2), i32, d), "x": ((m, H_), bf, rep), "tw": ((m, K), bf, rep), "ti": ((m, K), i32, rep),
            "w1": ((N * E, H_, 2 * I), f8, d), "w2": ((N * E, I, H_), f8, d),
            "w1s": ((N * E, 1, 1, 2 * I), f32, d), "w2s": ((N * E, 1, 1, H_), f32, d),
            "sw1": ((N * H_, 2 * ISP), bf, d), "sw1s": ((N * 2 * ISP,), f32, d),
            "sw2": ((N * ISP, H_), bf, d), "sw2s": ((N * H_,), f32, d), "gate": ((1, H_), bf, rep)}


def msc_weights(mesh, geo, seed=0):
    """Random EP8 weights on device (RA1 / MXH0 / MSC-ext / A2 / MXH288 construction, unchanged)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding
    H_, I, ISP, IS = geo["H"], geo["I"], geo["ISP"], geo["IS"]
    E = N * geo["E"]
    sp = msc_specs(geo, 16)
    k = jax.random.split(jax.random.PRNGKey(seed + 17), 7)

    def make():
        w1 = jax.random.normal(k[0], (E, H_, 2 * I), jnp.float32).astype(jnp.float8_e4m3fn)
        w2 = jax.random.normal(k[1], (E, I, H_), jnp.float32).astype(jnp.float8_e4m3fn)
        s1 = ((1.0 + 0.1 * jax.random.uniform(k[2], (E, 1, 1, 2 * I))) / np.sqrt(H_)).astype(jnp.float32)
        s2 = ((1.0 + 0.1 * jax.random.uniform(k[3], (E, 1, 1, H_))) / np.sqrt(I)).astype(jnp.float32)
        col = jnp.arange(2 * ISP) % ISP < IS
        sw1 = (jax.random.normal(k[4], (N, H_, 2 * ISP), jnp.float32) * 0.02 * col).astype(jnp.bfloat16)
        row = (jnp.arange(ISP) < IS)[:, None]
        sw2 = (jax.random.normal(k[5], (N, ISP, H_), jnp.float32) * 0.02 * row).astype(jnp.bfloat16)
        gate = (jax.random.normal(k[6], (1, H_), jnp.float32) * 0.02).astype(jnp.bfloat16)
        return (w1, w2, s1, s2, sw1.reshape(N * H_, 2 * ISP), jnp.ones((N * 2 * ISP,), jnp.float32),
                sw2.reshape(N * ISP, H_), jnp.ones((N * H_,), jnp.float32), gate)

    shs = tuple(NamedSharding(mesh, sp[nm][2]) for nm in MSC_W)
    return dict(zip(MSC_W, jax.jit(make, out_shardings=shs)()))


def host_operands(geo, m, n, seed=0):
    rng = np.random.default_rng([seed, m])
    x = rng.standard_normal((m, geo["H"])).astype(np.float32)
    tw, ti = r3_routing(m, n, geo["E"], geo["K"], seed)
    rank = np.stack([np.arange(N), np.arange(N) * geo["E"]], 1).astype(np.int32)
    return {"rank": rank, "x": x, "tw": tw, "ti": ti}


def layer_kwargs(arm: str) -> dict:
    p = parse_arm(arm)
    kw = dict(SERVED, fold=p["fold"])
    if p["pe"]:
        kw["prime_early"] = True
    return kw


def build_msc(arm, mesh, geo, layers, layer_fn, filler=True):
    """f(rank, x, tw, ti, *W): `layers` x (served `_layer` call -> filler) in a fori_loop (fill: filler only)."""
    import jax
    from jax import lax
    from jax.sharding import PartitionSpec as P

    p = parse_arm(arm)
    sp = msc_specs(geo, 16)
    names = ("rank", "x", "tw", "ti") + MSC_W
    kw = layer_kwargs(arm) if p["kind"] == "moe" else None

    def body(rank, x, tw, ti, *W):
        def layer(_, xc):
            if p["kind"] == "fill":
                return _filler(xc)
            y = layer_fn(rank, xc, *W[:-1], W[-1], tw, ti, **kw)
            return _filler(y) if filler else y
        if layers == 1 and not filler:
            return layer(0, x)[None]
        return lax.fori_loop(0, layers, layer, x)[None]

    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(sp[k][2] for k in names), out_specs=P("d"),
                                 check_vma=False))


@contextlib.contextmanager
def twin_body(adapter, twin, level: int):
    """While lowering a moes<L> arm: the adapter's kernel entry is the scoped twin's fused_moe_decode at scope level L."""
    if not level:
        yield
        return
    saved = adapter._kernel_body
    adapter._kernel_body = twin.fused_moe_decode
    twin._Q38_SCOPES = level
    try:
        yield
    finally:
        adapter._kernel_body = saved
        twin._Q38_SCOPES = 0


class _Grab(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, rec):
        try:
            self.lines.append(rec.getMessage())
        except Exception:  # noqa: BLE001
            self.lines.append(str(rec.msg))


def lower_capture(logger, fn, *args):
    g = _Grab()
    lvl = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(g)
    try:
        out = fn(*args)
    finally:
        logger.removeHandler(g)
        logger.setLevel(lvl)
    return out, [ln for ln in g.lines if ln.startswith(TRACE_HEAD) or ln.startswith(PE_HEAD)]


def split_half_diff(long_s, short_s, calls_long, calls_short):
    n = len(long_s) // 2
    if n < 2:
        return None, None
    f = lambda a, b: round((statistics.median(a) - statistics.median(b)) / (calls_long - calls_short), 3)  # noqa: E731
    return f(long_s[:n], short_s[:n]), f(long_s[n:], short_s[n:])


# ---------------------------------------------------------------- selftest + mutants (no jax)
def _kline(m, tags=""):
    return f"fused_moe_decode_fold-e_64-m_{m}-h_2560-i_640-is_128_bf16-n_8-buffers_6{tags}"


def _tline(rows):
    return f"{TRACE_HEAD}{rows} tokens (whole experts, ring 6, {want_trace_tail(rows)}"


def selftest(eng=engaged, routing=r3_routing, plan=None, pin=check_pin, walk=gate_eqns) -> int:
    bad = 0

    def check(name, cond):
        nonlocal bad
        print(f"MOE1P_BENCH_SELFTEST {name}: {'ok' if cond else 'MISMATCH'}")
        bad += not cond
    pb = plan_ok(plan)
    check(f"plan rules {pb}", not pb)
    for rows in ROWS:
        for route, n in (("eq", N_EQ[rows]), ("sk", N_SK[rows])):
            tw, ti = routing(rows, n, 64, 10, 0)
            st = routing_stats(ti, 64)
            want = [n] * N if isinstance(n, int) else list(n)
            check(f"routing {rows} {route} active {st['active']} == {want}", st["active"] == want and ti.shape == (rows, 10)
                  and np.allclose(tw.sum(1), 1.0, atol=1e-5) and all(len(set(r)) == 10 for r in ti.tolist()))
    a, b = routing(112, N_EQ[112], 64, 10, 0), routing(112, N_EQ[112], 64, 10, 0)
    check("routing deterministic per (seed, rows, n)", np.array_equal(a[1], b[1]) and np.array_equal(a[0], b[0]))
    for rows, tags in ((64, ""), (96, ""), (112, ""), (192, "-ar2d"), (288, "-rb_8-rt_64-rl_vmem-sa")):
        txt = f"%x = bf16[{rows},2560] custom-call(), custom_call_target=\"tpu_custom_call\" name={_kline(rows, tags)} logistic("
        cnt = hlo_counts(txt)
        check(f"engaged moe_eq {rows}", eng("moe_eq", cnt, rows, [_tline(rows)]))
        check(f"refuse moe_pe without -pe {rows}", not eng("moe_pe", cnt, rows, [_tline(rows), f"{PE_HEAD}{rows} tokens"]))
        cpe = hlo_counts(txt.replace(_kline(rows, tags), _kline(rows, tags + "-pe")))
        check(f"engaged moe_pe {rows}", eng("moe_pe", cpe, rows, [_tline(rows), f"{PE_HEAD}{rows} tokens"]))
        check(f"refuse moe_pe without its trace line {rows}", not eng("moe_pe", cpe, rows, [_tline(rows)]))
        check(f"refuse moe_eq with -pe {rows}", not eng("moe_eq", cpe, rows, [_tline(rows)]))
        ckf = hlo_counts(txt.replace(" logistic(", ""))
        check(f"engaged moe_kf {rows}", eng("moe_kf", ckf, rows, [_tline(rows)]))
        check(f"refuse moe_kf with an XLA gate {rows}", not eng("moe_kf", cnt, rows, [_tline(rows)]))
        check(f"refuse moe_eq without an XLA gate {rows}", not eng("moe_eq", ckf, rows, [_tline(rows)]))
        check(f"refuse moe_eq wrong rows {rows}", not eng("moe_eq", cnt, rows + 16, [_tline(rows + 16)]))
        check(f"refuse moe_eq with an XLA collective {rows}",
              not eng("moe_eq", hlo_counts(txt + " all-reduce("), rows, [_tline(rows)]))
    comp = hlo_counts(f"{_kline(112)} %f = f32[112,1] fusion()", gate=1)
    check("jaxpr gate: moe_eq engaged on one logistic outside the kernel", eng("moe_eq", comp, 112, [_tline(112)]))
    check("jaxpr gate: moe_kf refused with a logistic outside the kernel", not eng("moe_kf", comp, 112, [_tline(112)]))
    check("jaxpr gate: compiled 'logistic(' alone is not counted when the jaxpr count is given",
          hlo_counts(f"{_kline(112)} logistic(", gate=0)["logistic"] == 0)

    class _P:
        def __init__(self, n):
            self.name = n

    class _E:
        def __init__(self, n, params=None):
            self.primitive, self.params = _P(n), params or {}

    class _J:
        def __init__(self, eqns):
            self.eqns = eqns

    class _CJ:
        def __init__(self, j):
            self.jaxpr = j
    fake = _J([_E("logistic"), _E("pallas_call", {"jaxpr": _J([_E("logistic"), _E("exp")])}),
               _E("pjit", {"jaxpr": _CJ(_J([_E("while", {"body_jaxpr": _CJ(_J([_E("logistic")]))})]))}), _E("dot_general")])
    check(f"gate walker: 2 outside the kernel (got {walk(fake)}), 0 in a kernel-only program",
          walk(fake) == 2 and walk(_J([_E("pallas_call", {"jaxpr": _J([_E("logistic")])})])) == 0)
    check("refuse 3072 width", not eng("moe_eq", hlo_counts(f"{_kline(112)} bf16[112,3072] logistic("), 112, [_tline(112)]))
    check("fill engaged", eng("fill", hlo_counts("%f = bf16[112,2560] rsqrt()"), 112, []))
    check("fill refuses a MoE kernel", not eng("fill", hlo_counts(_kline(112)), 112, []))
    for cfg in CFGS:
        try:
            pin(PIN[CFGS[cfg]], cfg)
            okp = True
        except SystemExit:
            okp = False
        check(f"pin accepts {cfg}", okp)
        other = PIN["traced" if CFGS[cfg] == "untraced" else "untraced"]
        try:
            pin(other, cfg)
            okn = False
        except SystemExit:
            okn = True
        check(f"pin refuses the wrong trace flag for {cfg}", okn)
    for arm, want in (("moe_eq", ("eq", "xla", False, 0)), ("moe_kf", ("eq", "kernel", False, 0)), ("moe_pe", ("eq", "xla", True, 0)),
                      ("moes2_sk", ("sk", "xla", False, 2)), ("moes1_pe", ("eq", "xla", True, 1))):
        p = parse_arm(arm)
        check(f"parse {arm}", (p["route"], p["fold"], p["pe"], p["level"]) == want)
    check("untraced_of", untraced_of("moes2_sk") == "moe_sk" and untraced_of("moes1_pe") == "moe_pe")
    print(f"MOE1P_BENCH_SELFTEST {'PASS' if not bad else f'FAIL ({bad})'}")
    return 0 if not bad else 1


def mutants() -> int:
    """Every mutant must make selftest FAIL."""
    def eng_no_pe(arm, cnt, rows, lines, interpret=False):  # ignores the pe tag
        p = parse_arm(arm)
        if p["kind"] == "moe":
            cnt = dict(cnt, kernels=[dict(k, tags=[t for t in k["tags"] if t != "pe"]) for k in cnt["kernels"]])
            return engaged(arm.replace("_pe", "_eq"), cnt, rows, [ln for ln in lines if not ln.startswith(PE_HEAD)])
        return engaged(arm, cnt, rows, lines)

    def eng_no_gate(arm, cnt, rows, lines, interpret=False):  # ignores the logistic rule
        return engaged(arm, dict(cnt, logistic=1 if parse_arm(arm).get("fold") == "xla" else 0), rows, lines)

    def routing_flat(m, n, E, K, seed=0, nr=N):  # ignores the per-rank vector
        nn = n if isinstance(n, int) else max(n)
        return r3_routing(m, nn, E, K, seed, nr)

    def pin_lax(final, cfg):
        return None

    def eng_compiled_gate(arm, cnt, rows, lines, interpret=False):  # counts the gate on the compiled text only (dev j-e86d406c defect)
        if cnt.get("_compiled_logistic") is not None:
            cnt = dict(cnt, logistic=cnt["_compiled_logistic"])
        return engaged(arm, cnt, rows, lines, interpret)
    bad_plan = {k: dict(v) for k, v in PLAN.items()}
    bad_plan["u"] = dict(bad_plan["u"])
    bad_plan["u"][112] = tuple(a for a in bad_plan["u"][112] if a != "moe_eqb")
    killed = 0
    muts = (("eng_no_pe", dict(eng=eng_no_pe)), ("eng_no_gate", dict(eng=eng_no_gate)), ("routing_flat", dict(routing=routing_flat)),
            ("plan_no_aa", dict(plan=bad_plan)), ("pin_lax", dict(pin=pin_lax)), ("eng_compiled_gate", dict(eng=eng_compiled_gate)),
            ("walk_into_kernel", dict(walk=lambda j: gate_eqns(j, skip=()))))
    for name, kw in muts:
        rc = selftest(**kw)
        print(f"MOE1P_BENCH_MUTANT {name}: {'killed' if rc else 'SURVIVED'}")
        killed += bool(rc)
    print(f"MOE1P_BENCH_MUTANTS {killed}/{len(muts)} killed -> {'PASS' if killed == len(muts) else 'FAIL'}")
    return 0 if killed == len(muts) else 1


# ---------------------------------------------------------------- main
def main(argv=None):
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        rc = selftest()
        return rc or (mutants() if "--mutants" in sys.argv else 0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, choices=CFG_ORDER)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace-dir")
    ap.add_argument("--hlo-dir")
    ap.add_argument("--aot", action="store_true", help="deviceless tpu7x:2x2x1 compile of every long program, no timing")
    ap.add_argument("--interpret", action="store_true", help="CPU harness (8 host devices, INTERPRET_PLAN): single calls only")
    ap.add_argument("--l-long", type=int, default=L_LONG)
    ap.add_argument("--l-short", type=int, default=L_SHORT)
    a = ap.parse_args(argv)
    inherited = os.environ.get("LIBTPU_INIT_ARGS", "")
    final = apply_cfg(a.cfg)
    import vllm_torchtpu  # noqa: F401  before jax and before any client exists (ARB1 rule)
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    import fmd_scoped as twin
    from vllm_torchtpu.kernels.experimental.fused_moe_decode import fused_moe_decode_kernel as kmod
    from vllm_torchtpu.layers.adapter import fused_moe_decode as adapter

    at_client = os.environ.get("LIBTPU_INIT_ARGS", "")
    check_pin(at_client, a.cfg)
    want_src = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "vllm_torchtpu"))
    got_src = os.path.realpath(os.path.dirname(vllm_torchtpu.__file__))
    if got_src != want_src:
        raise SystemExit(f"Q38_SRC_ASSERT FAIL: vllm_torchtpu from {got_src}, want this tree's {want_src} (PYTHONPATH=src)")
    if os.environ.get("FUSED_MOE_DECODE_KERNEL_PRIME_EARLY", "").strip():
        raise SystemExit("Q38_ENV_ASSERT FAIL: FUSED_MOE_DECODE_KERNEL_PRIME_EARLY set in the environment (the pe arms set it per call)")
    cases = plan_cases(a.cfg, a.interpret)
    if not a.interpret:
        bad_plan = plan_ok()
        if bad_plan:
            raise SystemExit(f"Q38_PLAN_ASSERT FAIL: {bad_plan}")
        print(f"Q38_PLAN cfg {a.cfg} cases {list(cases)} == declared; plan rules ok", flush=True)
    layer_fn = adapter._layer
    twin_path = os.path.realpath(twin.__file__)
    ident = {"layer_fn": f"{layer_fn.__module__}.{layer_fn.__qualname__}", "adapter_file": adapter.__file__,
             "kernel_body_is_src": adapter._kernel_body is kmod.fused_moe_decode, "twin_file": twin_path,
             "twin_sha256": hashlib.sha256(open(twin_path, "rb").read()).hexdigest(), "twin_scopes_default": twin._Q38_SCOPES,
             "kernel_sha256": hashlib.sha256(open(kmod.__file__, "rb").read()).hexdigest()}
    vmem_note = "device"
    if a.aot or a.interpret:
        from jax.experimental.pallas import tpu as pltpu
        info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        pltpu.get_tpu_info = lambda: info
        kmod._vmem_capacity = lambda: info.vmem_capacity_bytes
        twin._vmem_capacity = lambda: info.vmem_capacity_bytes
        vmem_note = f"patched tpu7x {info.vmem_capacity_bytes}"
    if a.interpret:
        adapter._kernel_body = functools.partial(adapter._kernel_body, interpret=True)
        twin.fused_moe_decode = functools.partial(twin.fused_moe_decode, interpret=True)
    if a.aot:
        from jax.experimental import topologies
        devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1").devices
    else:
        devs = jax.devices()
    by_id = {d.id: d for d in devs}
    assert len(by_id) >= N, f"need {N} devices, got {len(by_id)}"
    order = ENGINE_ORDER if all(i in by_id for i in ENGINE_ORDER) else tuple(range(N))
    mesh = Mesh(np.array([by_id[i] for i in order]), ("d",))
    coords = [(d.id, tuple(getattr(d, "coords", ()) or ()), getattr(d, "core_on_chip", None)) for d in mesh.devices.flat]
    geo = IGEO if a.interpret else FLASH
    res = {"host": {"node": platform.node(), "jax": jax.__version__, "kind": devs[0].device_kind, "cfg": a.cfg,
                    "libtpu_inherited": inherited, "libtpu_final": final, "libtpu_at_client": at_client,
                    "argv": sys.argv, "aot": a.aot, "interpret": a.interpret, "iters": a.iters, "layers": [a.l_long, a.l_short],
                    "commit": _commit(), "geo": geo, "vmem": vmem_note, "served": SERVED, "mesh_order": list(order),
                    "coords": coords, "seed": a.seed, "n_eq": N_EQ, "n_sk": {str(k): v for k, v in N_SK.items()}, **ident},
           "plan": {str(k): v for k, v in cases.items()}, "cases": {}, "health": {}, "bitwise": {}, "errors": [], "ok": False}
    print(f"Q38_LIBTPU_FINAL cfg={a.cfg} {final}", flush=True)
    print(f"Q38_LIBTPU_AT_CLIENT cfg={a.cfg} {at_client}", flush=True)
    print(f"MOE1P ident {ident}", flush=True)
    print(f"MOE1P mesh order {list(order)} coords {coords}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.hlo_dir:
        os.makedirs(a.hlo_dir, exist_ok=True)
    names = ("rank", "x", "tw", "ti") + MSC_W
    log = adapter.logger

    def dump():
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)

    def save_hlo(arm, key, txt):
        if a.hlo_dir:
            with open(os.path.join(a.hlo_dir, f"{a.cfg}_{arm}_{key}.hlo.txt"), "w") as f:
                f.write(txt)

    if a.aot:
        bad = 0
        for key, arms in cases.items():
            case = {}
            for arm in arms:
                p = parse_arm(arm)
                t0 = time.time()
                try:
                    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
                        if p["kind"] == "moe":
                            r3_routing(key, nvec(arm, key), geo["E"], geo["K"], a.seed)
                        sp = msc_specs(geo, key)
                        argv_ = [jax.ShapeDtypeStruct(sp[k][0], sp[k][1], sharding=NamedSharding(mesh, sp[k][2])) for k in names]
                        with twin_body(adapter, twin, p.get("level", 0)):
                            low, lines = lower_capture(log, build_msc(arm, mesh, geo, a.l_long, layer_fn).lower, *argv_)
                            ng = gate_eqns(jax.make_jaxpr(build_msc(arm, mesh, geo, a.l_long, layer_fn))(*argv_).jaxpr)
                        txt = low.compile().as_text()
                    cnt = hlo_counts(txt, ng)
                    save_hlo(arm, key, txt)
                    case[arm] = {"compiled": True, "hlo": cnt, "trace": lines, "trace_ok": trace_ok(arm, lines, key),
                                 "engaged": engaged(arm, cnt, key, lines), "compile_s": round(time.time() - t0, 2),
                                 "hlo_sha": hashlib.sha256(txt.encode()).hexdigest()[:16]}
                    bad += not case[arm]["engaged"]
                except Exception as e:  # noqa: BLE001
                    bad += 1
                    case[arm] = {"compiled": False, "error": f"{type(e).__name__}: {str(e)[:2000]}"}
                print(f"MOE1P AOT cfg {a.cfg} {key} {arm}: {json.dumps(case[arm])[:700]}", flush=True)
            res["cases"][str(key)] = case
        res["ok"] = bad == 0
        dump()
        print(f"MOE1P AOT cfg {a.cfg}", "PASS" if not bad else f"FAIL ({bad})", flush=True)
        return 0 if not bad else 1

    W = msc_weights(mesh, geo, a.seed)
    wargs = tuple(W[k] for k in MSC_W)

    def run1(c1, argt):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(jax.device_get(c1(*argt))).astype(np.float32)

    def health(o):
        return {"ranks_equal": bool(all(np.array_equal(_bits(o[0]), _bits(o[i])) for i in range(N))),
                "finite": bool(np.isfinite(o).all()), "shape": list(o.shape)}

    def perturbed(key, vals):
        """One route weight doubled (row key - 3, slot 0): a live negative operand set."""
        twp = np.array(vals["tw"], np.float32, copy=True)
        twp[int(key) - 3, 0] *= 2.0
        spk = msc_specs(geo, key)
        opm = {k: jax.device_put(jnp.asarray(v if k != "tw" else twp, spk[k][1]), NamedSharding(mesh, spk[k][2]))
               for k, v in vals.items()}
        return tuple(opm[k] for k in ("rank", "x", "tw", "ti")) + wargs

    for key, arms in cases.items():
        progs, rep, single, c1s = {}, {}, {}, {}
        for arm in arms:  # one failing arm is recorded and skipped; the others still run
            t0 = time.time()
            p = parse_arm(arm)
            try:
                n = nvec(arm, key, a.interpret)
                vals = host_operands(geo, key, n, a.seed)
                sp = msc_specs(geo, key)
                ops = {k: jax.device_put(jnp.asarray(v, sp[k][1]), NamedSharding(mesh, sp[k][2])) for k, v in vals.items()}
                argt = tuple(ops[k] for k in ("rank", "x", "tw", "ti")) + wargs
                with twin_body(adapter, twin, p.get("level", 0)):
                    ng = gate_eqns(jax.make_jaxpr(build_msc(arm, mesh, geo, a.l_long, layer_fn))(*argt).jaxpr)
                    if a.interpret:
                        low, lines = lower_capture(log, build_msc(arm, mesh, geo, 1, layer_fn, filler=False).lower, *argt)
                        cl = cs = None
                        c1 = low.compile() if p["kind"] == "moe" else None
                    else:
                        low, lines = lower_capture(log, build_msc(arm, mesh, geo, a.l_long, layer_fn).lower, *argt)
                        cl = low.compile()
                        cs = build_msc(arm, mesh, geo, a.l_short, layer_fn).lower(*argt).compile()
                        c1 = build_msc(arm, mesh, geo, 1, layer_fn, filler=False).lower(*argt).compile() \
                            if p["kind"] == "moe" else None
                txt = low.compile().as_text() if a.interpret else cl.as_text()
                cnt = hlo_counts(txt, ng)
                save_hlo(arm, key, txt)
                rep[arm] = {"hlo": cnt, "trace": lines, "trace_ok": trace_ok(arm, lines, key),
                            "engaged": engaged(arm, cnt, key, lines, a.interpret), "compile_s": round(time.time() - t0, 1),
                            "hlo_sha": hashlib.sha256(txt.encode()).hexdigest()[:16], "level": p.get("level", 0), "n": n}
                if c1 is not None:
                    o = run1(c1, argt)
                    single[arm], c1s[arm] = o, (c1, vals)
                    rep[arm]["routing"] = routing_stats(vals["ti"], geo["E"])
                    rep[arm].update(health(o))
                    rep[arm]["ok"] = rep[arm]["ranks_equal"] and rep[arm]["finite"]
                else:
                    rep[arm]["ok"] = True
                if cl is not None:
                    progs[arm] = (cl, cs, argt)
                print(f"MOE1P cfg {a.cfg} {key} {arm}: {json.dumps({k: v for k, v in rep[arm].items() if k != 'hlo'})[:700]}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                res["errors"].append({"key": key, "arm": arm, "error": f"{type(e).__name__}: {str(e)[:1500]}"})
                print(f"MOE1P cfg {a.cfg} {key} {arm} ERROR {type(e).__name__}: {str(e)[:900]}", flush=True)
        res["health"][str(key)] = rep
        # Device (or interpreter) bitwise rows on identical operands, each with a live negative where it decides.
        bw = {}
        pairs = [("p1", "moe_eq", "moe_pe", True), ("p2", "moe_eq", "moe_kf", False)]
        pairs += [(f"twin_{x}", untraced_of(x), x, True) for x in arms if parse_arm(x).get("level")]
        for tag, ref, arm, neg in pairs:
            if ref in single and arm in single:
                bw[tag] = {**bitcmp(single[ref], single[arm]), "pair": [ref, arm]}
                if neg:
                    c1t, vt = c1s[arm]
                    bw[tag]["negative_bits_diff"] = bitcmp(single[ref], run1(c1t, perturbed(key, vt)))["n_bits_diff"]
                print(f"MOE1P BITWISE cfg {a.cfg} {key} {tag}: {bw[tag]}", flush=True)
        res["bitwise"][str(key)] = bw
        single.clear()
        ran = [arm for arm in arms if arm in progs]
        case = {}
        if a.interpret:
            res["cases"][str(key)] = case
            dump()
            continue
        try:
            for arm in ran:
                for _ in range(3):
                    jax.block_until_ready(progs[arm][0](*progs[arm][2]))
                    jax.block_until_ready(progs[arm][1](*progs[arm][2]))
            long_s, short_s = {arm: [] for arm in ran}, {arm: [] for arm in ran}
            for it in range(a.iters):
                for arm in (ran[it % len(ran):] + ran[:it % len(ran)]) if ran else []:
                    cl, cs, arg = progs[arm]
                    for which in (("l", "s") if it % 2 == 0 else ("s", "l")):
                        t0 = time.perf_counter()
                        jax.block_until_ready((cl if which == "l" else cs)(*arg))
                        (long_s if which == "l" else short_s)[arm].append((time.perf_counter() - t0) * 1e6)
            traced = []
            if a.trace_dir and a.cfg in TRACE:
                for arm in TRACE[a.cfg]:
                    if arm not in progs:
                        continue
                    d = os.path.join(a.trace_dir, f"{a.cfg}_rows{key}_{arm}")
                    os.makedirs(d, exist_ok=True)
                    with jax.profiler.trace(d):
                        for _ in range(3):
                            jax.block_until_ready(progs[arm][0](*progs[arm][2]))
                    traced.append(arm)
            for arm in ran:
                cL, cS = a.l_long, a.l_short
                ml, ms = statistics.median(long_s[arm]), statistics.median(short_s[arm])
                ha, hb = split_half_diff(long_s[arm], short_s[arm], cL, cS)
                case[arm] = {"us_per_call_diff": round((ml - ms) / (cL - cS), 3), "chain": [cL, cS],
                             "diff_half_a": ha, "diff_half_b": hb, "long_median_us": round(ml, 2), "short_median_us": round(ms, 2),
                             "samples_long_us": [round(v, 2) for v in long_s[arm]],
                             "samples_short_us": [round(v, 2) for v in short_s[arm]], "traced": arm in traced}
                print(f"MOE1P cfg {a.cfg} {str(key):>3} {arm:10s}: diff {case[arm]['us_per_call_diff']:8.3f} us/call "
                      f"(halves {ha} / {hb}) ok {rep[arm]['ok']} engaged {rep[arm]['engaged']}", flush=True)
        except Exception as e:  # noqa: BLE001  a failing timing loop is recorded; the reader decides
            res["errors"].append({"key": key, "arm": "timing", "error": f"{type(e).__name__}: {str(e)[:1500]}"})
            print(f"MOE1P cfg {a.cfg} {key} timing ERROR {type(e).__name__}: {str(e)[:900]}", flush=True)
        res["cases"][str(key)] = case
        dump()
    if a.interpret:
        res["ok"] = not res["errors"] and all(len(res["health"].get(str(k), {})) == len(v) for k, v in cases.items())
    else:
        res["ok"] = not res["errors"] and all(len(res["cases"].get(str(k), {})) == len(v) for k, v in cases.items())
    dump()
    print(f"MOE1P DONE cfg {a.cfg} ok={res['ok']} -> {a.out}", flush=True)
    return 0 if res["ok"] else 1


def _commit():
    try:
        return open("COMMIT").read().strip()
    except OSError:
        return None


if __name__ == "__main__":
    sys.exit(main())
