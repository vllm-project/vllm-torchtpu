# SPDX-License-Identifier: Apache-2.0
"""q38 FP4D microbench (car q38-fp4d1-mb; DSTEP lane FP4D-1, light dev process): fp8 vs fp4 (W4A8) expert weights in the served fused
MoE decode kernel, weight-only, at the served decode rows of every band (16 / 48 / 64 / 112 / 192 / 288), one 4-chip v7x host
(2x2x1, 8 TensorCores = EP8), mesh in the served decode order. Tree q38-fp4d1 = flat B1 bench tree 00f9aa3066 + the FP4D kernel
edits (fp4 e2m1 expert weights stream from HBM at half the bytes and widen to e4m3 at the matmul feed; fp8 unchanged).

Derived from MOE1P's tests/q38_moe1p/tpu_bench_moe1p.py (q38-moe1p b2e5715332; itself DMOE-M MXH288PRE / HIGHC-MXH0 / DMOE-A2 /
L3-ARB1 / RA-BENCH; credit all): the served adapter `_layer` on synthetic EP8 weights (weight-free), r3_routing with exactly n
active local experts on every rank, long-minus-short chains interleaved per iteration, xplane walk of HC1F-4 FIX-B2 (first kernel
call of every XLA module dropped).

Variants (one compiled program each per row count): fill (filler only), f8 (served fp8 weights), f4 (fp4 weights, W4A8), f4k (fp4,
w1 slab widened in column chunks, _FP4_W1_CHUNK), f8base (fp8 through the UNEDITED kernel fixture c2364f9b; 112 / 288 only).
Arms = variant x n (n_dec, n_alt): n only changes the routing operands, so one program serves both n.
Per call = (median long - median short) / (L_LONG - L_SHORT) wall us (all 8 ranks in lockstep); xprof: per-call kernel op us on
TPU:0 (rank 0) and the mean over planes, from 3 long-program runs per (rows, n_dec, f8 / f4 / f4k).
Checks: BITWISE f4(w4) == f8(w4 widened to e4m3, same scales) (every e2m1 value is exact in e4m3), live negative = f4 with one w1
row of rank 0's active local expert 0 set to 6.0 must differ; KEYOFF f8 == f8base bitwise (112 / 288); ENGAGED compiled kernel names
(m, served mode tags, '-w4' iff fp4, no XLA collective).
Modes: --run (device), --aot (deviceless tpu7x:2x2x1 compile of every program, CPU job), --interpret (CPU, small geometry, bitwise
rows only), --read <json> (the reader; last line 'FP4D-MB FINAL <DATA OK|PARTIAL|VOID>'), --selftest [--mutants] (no jax).
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import glob
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import re
import statistics
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, H = 8, 2560
ENGINE_ORDER = (0, 1, 4, 5, 6, 7, 2, 3)
L_LONG, L_SHORT = 36, 6
LB = "--xla_tpu_use_enhanced_launch_barrier"
LB_OFF = LB + "=false"
RT = "--xla_enable_custom_call_region_trace"
DVFS = "--xla_tpu_dvfs_p_state"
SERVED_LIBTPU = ("--xla_tpu_use_minor_sharding_for_major_trivial_input=true "
                 "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false")
PIN = SERVED_LIBTPU + " " + DVFS + "=7 " + LB_OFF
FLASH = dict(H=2560, E=64, I=640, IS=80, ISP=128, K=10)
IGEO = dict(H=2560, E=2, I=128, IS=80, ISP=128, K=2)  # interpret harness only (MOE1P / A2 IGEO)
SERVED = dict(n_ranks=N, topk=10, expert_parallel=True, max_tokens=384, shared_gated=True, routed_scale=1.0,
              fold="xla", routed_min=208, ar2d_min=192, exact_width=True, padding_mask=False)
ROWS = (16, 48, 64, 112, 192, 288)
# Active local experts per rank (pre-stated, plan fp4d1_plan_v1.txt s3): n_dec decides, n_alt gives the per-expert slope.
# 16 / 48 / 64: M2 busiest bins 15.3 / 27.4 / 30.7 (j-34dbf0c5) and means (PLANNER-8 9.5 / 25.4, I); 112 / 288: bench n 30.6 / 39-43
# (MOE-S1 s1, brief) and served busiest 37.5 / 45.2; 192: MOE1P N_EQ 43 and mean 36.9.
N_DEC = {16: 15, 48: 27, 64: 31, 112: 31, 192: 43, 288: 40}
N_ALT = {16: 10, 48: 22, 64: 25, 112: 38, 192: 37, 288: 45}
BASE_ROWS = (112, 288)
VARIANTS = ("fill", "f8", "f4", "f4k", "f8base")
TRACE_VARIANTS = ("f8", "f4", "f4k")
BITWISE_VARIANTS = ("f8", "f4", "f8base")
F4K_CHUNK, F4K_CHUNK_I = 256, 128
INTERPRET_ROWS = (16, 64, 288)
N_I = 2
KERNEL_BASE_MD5 = "c2364f9b35f424f7362dbd7a534f453a"
MSC_W = ("w1", "w2", "w1s", "w2s", "sw1", "sw1s", "sw2", "sw2s", "gate")
KTOKEN = "fused_moe_decode_fold-"
KNAME = re.compile(r"fused_moe_decode_fold-e_(\d+)-m_(\d+)-h_(\d+)-i_(\d+)-is_(\d+)(?:_bf16)?-n_(\d+)-buffers_(\d+)"
                   r"((?:-(?:ib_\d+|rb_\d+|rt_\d+|rl_[a-z]+|sa|pp|ar2d|vr|pe|w4))*)")
_COLL = r"\b(?:all-reduce|all-gather|reduce-scatter|collective-permute|all-to-all)(?:-start)?\("
TRACE_HEAD = "Fused MoE decode kernel traced for "
CALLS_PER_PROG, LEAD_PER_PROG = L_LONG - 1, 1
LAYERS_PER_STEP = 48  # C: 48 fused MoE calls per decode step (served log 48 of 48 layers)
WIN_FLOOR_US = 1.0
SE_K = 1.2533 / 2.5631


# ---------------------------------------------------------------- plan
def arms_for(rows: int, interpret: bool = False) -> list:
    """(variant, n) arms at `rows`; fill runs once with n = 2 (no MoE kernel)."""
    if interpret:
        return [(v, N_I) for v in ("f8", "f4", "f4k", "f8base")]
    nd, na = N_DEC[rows], N_ALT[rows]
    arms = [("fill", 2), ("f8", nd), ("f4", nd), ("f8", na), ("f4", na), ("f4k", nd)]
    if rows in BASE_ROWS:
        arms.append(("f8base", nd))
    return arms


def arm_key(v: str, n: int) -> str:
    return v if v == "fill" else f"{v}_n{n}"


def plan_ok() -> list:
    bad = []
    if sorted(N_DEC) != list(ROWS) or sorted(N_ALT) != list(ROWS):
        bad.append("n tables")
    for r in ROWS:
        if N_DEC[r] == N_ALT[r]:
            bad.append(f"{r}: n_dec == n_alt")
        if max(N_DEC[r], N_ALT[r]) * N > r * FLASH["K"] or max(N_DEC[r], N_ALT[r]) > FLASH["E"]:
            bad.append(f"{r}: n infeasible")
        a = [arm_key(v, n) for v, n in arms_for(r)]
        for need in ("fill", f"f8_n{N_DEC[r]}", f"f4_n{N_DEC[r]}", f"f8_n{N_ALT[r]}", f"f4_n{N_ALT[r]}", f"f4k_n{N_DEC[r]}"):
            if need not in a:
                bad.append(f"{r} lacks {need}")
        if (f"f8base_n{N_DEC[r]}" in a) != (r in BASE_ROWS):
            bad.append(f"{r} f8base")
    return bad


def check_pin(final: str) -> None:
    toks = final.split()
    if [t for t in toks if t.split("=")[0] == LB] != [LB_OFF]:
        raise SystemExit(f"Q38_PIN_ASSERT FAIL: launch-barrier tokens in {final!r}")
    if [t for t in toks if t.split("=")[0] == DVFS] != [DVFS + "=7"]:
        raise SystemExit("Q38_PIN_ASSERT FAIL: dvfs tokens (want one =7)")
    if [t for t in toks if t.split("=")[0] == RT]:
        raise SystemExit("Q38_PIN_ASSERT FAIL: region-trace token present")
    if not all(f in toks for f in SERVED_LIBTPU.split()):
        raise SystemExit("Q38_PIN_ASSERT FAIL: a served decode LIBTPU flag is missing")


def want_tags(rows: int, v: str) -> list:
    m = rows + (-rows) % 16
    t = ["rb_8", "rt_64", "rl_vmem", "sa"] if 0 < SERVED["routed_min"] <= m else []
    t += ["ar2d"] if (0 < SERVED["ar2d_min"] <= m and m % 64 == 0) else []
    t += ["w4"] if v in ("f4", "f4k") else []
    return t


def hlo_counts(txt: str) -> dict:
    names = sorted({m[0] for m in KNAME.finditer(txt)})
    kern = [{"name": nm, "m": int(KNAME.match(nm)[2]), "tags": [t for t in KNAME.match(nm)[8].split("-") if t]} for nm in names]
    return {"kernels": kern, "n_kernel_refs": len(KNAME.findall(txt)), "xla_collective": len(re.findall(_COLL, txt))}


def engaged(v: str, cnt: dict, rows: int) -> bool:
    if v == "fill":
        return cnt["n_kernel_refs"] == 0 and cnt["xla_collective"] == 0
    return bool(cnt["kernels"]) and cnt["xla_collective"] == 0 and all(
        k["m"] == rows + (-rows) % 16 and k["tags"] == want_tags(rows, v) for k in cnt["kernels"])


# ---------------------------------------------------------------- routing (MOE1P / DMOE-A2 r3_routing, unchanged)
def r3_routing(m: int, n, E: int, K: int, seed: int = 0, nr: int = N):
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
    return {"active": act, "busiest": max(act), "mean": round(sum(act) / nr, 3)}


def _bits(a):
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def bitcmp(ref, out) -> dict:
    ref, out = np.asarray(ref, np.float32), np.asarray(out, np.float32)
    if ref.shape != out.shape:
        return {"n_elems": 0, "n_bits_diff": -1, "bitwise": False}
    nd = int(np.count_nonzero(_bits(ref) != _bits(out)))
    return {"n_elems": int(ref.size), "n_bits_diff": nd, "bitwise": nd == 0 and ref.size > 0}


# ---------------------------------------------------------------- stats + reader (no jax)
def pstats(long_s, short_s) -> dict:
    d = [(a - b) / (L_LONG - L_SHORT) for a, b in zip(long_s, short_s)]
    if len(d) < 4:
        return {"ok": False}
    q = np.percentile(d, [10, 50, 90])
    se = SE_K * (q[2] - q[0]) / math.sqrt(len(d))
    return {"ok": True, "us_call": round((statistics.median(long_s) - statistics.median(short_s)) / (L_LONG - L_SHORT), 3),
            "p10": round(float(q[0]), 3), "p50": round(float(q[1]), 3), "p90": round(float(q[2]), 3), "se": round(float(se), 3),
            "iters": len(d)}


def read_result(res: dict, sign: float = 1.0, slope_swap: bool = False) -> list:
    """The reader: FP4D lines, last line 'FP4D-MB FINAL <DATA OK|PARTIAL|VOID>'. sign / slope_swap exist for the mutants only."""
    out, valid_rows, all_ok = [], 0, True
    for r in ROWS:
        c = res.get("cases", {}).get(str(r), {})
        hl = res.get("health", {}).get(str(r), {})
        bw = res.get("bitwise", {}).get(str(r), {})
        xp = res.get("xprof", {}).get(str(r), {})
        nd, na = N_DEC[r], N_ALT[r]
        for v, n in arms_for(r):
            k = arm_key(v, n)
            s = c.get(k, {})
            out.append(f"FP4D CELL {r} {k} us_call {s.get('us_call')} p10 {s.get('p10')} p90 {s.get('p90')} se {s.get('se')} "
                       f"iters {s.get('iters')} engaged {hl.get(v, {}).get('engaged')}")
        for v in TRACE_VARIANTS:
            x = xp.get(arm_key(v, nd), {})
            out.append(f"FP4D XPROF {r} {arm_key(v, nd)} rank0_op_us {x.get('rank0_op_us')} mean_op_us {x.get('mean_op_us')} "
                       f"planes {x.get('n_planes')} calls_rank0 {x.get('calls_rank0')}")
        b4 = bw.get("f4_vs_f8", {})
        kb = bw.get("keyoff", {})
        num_ok = bool(b4.get("bitwise")) and (b4.get("negative_bits_diff") or 0) > 0
        out.append(f"FP4D BITWISE {r} f4_vs_f8 {b4.get('bitwise')} bits_diff {b4.get('n_bits_diff')} negative_bits_diff "
                   f"{b4.get('negative_bits_diff')} keyoff {kb.get('bitwise') if r in BASE_ROWS else 'n/a'} -> "
                   f"{'NUMERICS OK' if num_ok else 'NUMERICS FAIL'}")
        f8, f4 = c.get(f"f8_n{nd}", {}), c.get(f"f4_n{nd}", {})
        eng = all(hl.get(v, {}).get("engaged") for v in ("f8", "f4"))
        if f8.get("ok") and f4.get("ok") and eng and num_ok:
            d = sign * (f4["us_call"] - f8["us_call"])
            sed = math.sqrt(f4["se"] ** 2 + f8["se"] ** 2)
            bar = max(WIN_FLOOR_US, 2 * sed)
            x8, x4 = xp.get(f"f8_n{nd}", {}).get("rank0_op_us"), xp.get(f"f4_n{nd}", {}).get("rank0_op_us")
            dx = None if x8 is None or x4 is None else round(x4 - x8, 3)
            out.append(f"FP4D DELTA {r} n {nd} D_us {d:.3f} SE_D {sed:.3f} bar {bar:.3f} -> {'WIN' if d <= -bar else 'NO-WIN'} "
                       f"ms_step {LAYERS_PER_STEP * d / 1000:.3f} xprof_D_rank0_us {dx}")
            valid_rows += 1
        else:
            all_ok = False
            out.append(f"FP4D DELTA {r} n {nd} VOID (f8 ok {f8.get('ok')} f4 ok {f4.get('ok')} engaged {eng} numerics {num_ok})")
        a8, a4 = c.get(f"f8_n{na}", {}), c.get(f"f4_n{na}", {})
        if all(s.get("ok") for s in (f8, f4, a8, a4)):
            s8 = (a8["us_call"] - f8["us_call"]) / (na - nd)
            s4 = (a4["us_call"] - f4["us_call"]) / (na - nd)
            if slope_swap:
                s8, s4 = s4, s8
            ratio = s4 / s8 if s8 > 0 else None
            cls = "U" if ratio is None else ("COBOUND" if ratio >= 0.8 else ("DMA-BOUND" if ratio <= 0.6 else "MIXED"))
            out.append(f"FP4D SLOPE {r} s_f8 {s8:.3f} s_f4 {s4:.3f} us/expert ratio {None if ratio is None else round(ratio, 3)} -> {cls}")
        else:
            all_ok = False
            out.append(f"FP4D SLOPE {r} VOID")
        k4 = c.get(f"f4k_n{nd}", {})
        if k4.get("ok") and f4.get("ok"):
            out.append(f"FP4D F4K {r} D_f4k_minus_f4_us {k4['us_call'] - f4['us_call']:.3f}")
        if r in BASE_ROWS:
            b8 = c.get(f"f8base_n{nd}", {})
            if b8.get("ok") and f8.get("ok"):
                out.append(f"FP4D AA {r} f8_minus_f8base_us {f8['us_call'] - b8['us_call']:.3f} keyoff_bitwise {kb.get('bitwise')}")
    errs = res.get("errors", [])
    out.append(f"FP4D ERRORS {len(errs)}" + (f" first: {str(errs[0])[:300]}" if errs else ""))
    final = "DATA OK" if all_ok and valid_rows == len(ROWS) and not errs else ("PARTIAL" if valid_rows else "VOID")
    out.append(f"FP4D-MB FINAL {final}")
    return out


# ---------------------------------------------------------------- xplane walk (MOE1P moe1p_regions.py plane_events / FIX-B2)
def load_pb2():
    p = os.path.normpath(os.path.join(HERE, "..", "..", "src", "vllm_torchtpu", "tools", "xplane_pb2.py"))
    spec = importlib.util.spec_from_file_location("q38_fp4d_xplane_pb2", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _is_kernel(text: str) -> bool:
    return text.split(" = ")[0].strip().lstrip("%").startswith(KTOKEN)


def plane_calls(plane):
    md = {k: (v.name, v.display_name) for k, v in plane.event_metadata.items()}
    lines = {ln.name: ln for ln in plane.lines}
    calls, mods = [], []
    ops = lines.get("XLA Ops")
    if ops is not None:
        base = ops.timestamp_ns * 1000
        for e in ops.events:
            nm, dn = md.get(e.metadata_id, ("", ""))
            if _is_kernel(nm) or _is_kernel(dn):
                s = base + e.offset_ps
                calls.append((s, s + e.duration_ps))
    ml = lines.get("XLA Modules")
    if ml is not None:
        base = ml.timestamp_ns * 1000
        mods = sorted((base + e.offset_ps, base + e.offset_ps + e.duration_ps) for e in ml.events)
    return sorted(calls), mods


def analysed_us(calls, mods) -> tuple:
    """Per-call us of the analysed calls: calls grouped by the module holding their start, the first LEAD_PER_PROG of each dropped."""
    groups, errs = {}, []
    for k, (s, _e) in enumerate(calls):
        m = [j for j, (ms, me) in enumerate(mods) if ms <= s <= me]
        if len(m) != 1:
            errs.append(f"call {k} in {len(m)} modules")
            continue
        groups.setdefault(m[0], []).append(k)
    keep = []
    for j in sorted(groups):
        ks = groups[j]
        if len(ks) != LEAD_PER_PROG + CALLS_PER_PROG:
            errs.append(f"module {j}: {len(ks)} calls")
        keep += ks[LEAD_PER_PROG:]
    return [(calls[k][1] - calls[k][0]) / 1e6 for k in keep], errs


def parse_trace_dir(d: str) -> dict:
    pb2 = load_pb2()
    files = sorted(glob.glob(os.path.join(d, "**", "*.xplane.pb"), recursive=True))
    per, errs = {}, []
    for f in files:
        sp = pb2.XSpace()
        with open(f, "rb") as fh:
            sp.ParseFromString(fh.read())
        for p in sp.planes:
            if not p.name.startswith("/device:TPU:"):
                continue
            dev = int(p.name.rsplit(":", 1)[1])
            cl, mods = plane_calls(p)
            us, e = analysed_us(cl, mods)
            per.setdefault(dev, []).extend(us)
            errs += [f"TPU:{dev}: {x}" for x in e]
    med = {dev: round(statistics.median(v), 3) for dev, v in per.items() if v}
    return {"files": len(files), "n_planes": len(med), "per_plane_median_us": {str(k): v for k, v in sorted(med.items())},
            "rank0_op_us": med.get(ENGINE_ORDER[0]), "calls_rank0": len(per.get(ENGINE_ORDER[0], [])),
            "mean_op_us": round(sum(med.values()) / len(med), 3) if med else None, "errors": errs[:8], "n_errors": len(errs)}


# ---------------------------------------------------------------- selftest + mutants (no jax)
def _synth(d4: float, s4: float, num_ok: bool = True) -> dict:
    """A synthetic bench result: f8 = 30 + 1.5 n us, f4 = 30 + d4 + s4 n us, every check passing unless num_ok is False."""
    res = {"cases": {}, "health": {}, "bitwise": {}, "xprof": {}, "errors": []}
    for r in ROWS:
        c = {}
        for v, n in arms_for(r):
            base = 30.0 + (1.5 * n if v in ("f8", "f8base") else (d4 + s4 * n if v in ("f4", "f4k") else -25.0))
            c[arm_key(v, n)] = {"ok": True, "us_call": round(base, 3), "se": 0.2, "p10": base - 1, "p90": base + 1, "iters": 150}
        res["cases"][str(r)] = c
        res["health"][str(r)] = {v: {"engaged": True} for v in VARIANTS}
        res["bitwise"][str(r)] = {"f4_vs_f8": {"bitwise": num_ok, "n_bits_diff": 0 if num_ok else 7, "negative_bits_diff": 99},
                                  "keyoff": {"bitwise": True}}
        res["xprof"][str(r)] = {arm_key(v, N_DEC[r]): {"rank0_op_us": 50.0, "mean_op_us": 50.0, "n_planes": 8, "calls_rank0": 105}
                                for v in TRACE_VARIANTS}
    return res


def selftest(routing=r3_routing, reader=read_result, walk=analysed_us) -> int:
    bad = 0

    def check(name, cond):
        nonlocal bad
        print(f"FP4D_SELFTEST {name}: {'ok' if cond else 'MISMATCH'}")
        bad += not cond
    pb = plan_ok()
    check(f"plan rules {pb}", not pb)
    for r in ROWS:
        for n in (N_DEC[r], N_ALT[r]):
            tw, ti = routing(r, n, FLASH["E"], FLASH["K"], 0)
            st = routing_stats(ti, FLASH["E"])
            check(f"routing {r} n {n} active == {n}", st["active"] == [n] * N and ti.shape == (r, FLASH["K"])
                  and np.allclose(tw.sum(1), 1.0, atol=1e-5) and all(len(set(x)) == FLASH["K"] for x in ti.tolist())
                  and all(0 in set(ti[(ti // FLASH["E"]) == rk].tolist()) or rk != 0 for rk in range(N)))
    for r in INTERPRET_ROWS:
        tw, ti = routing(r, N_I, IGEO["E"], IGEO["K"], 0)
        check(f"interpret routing {r}", routing_stats(ti, IGEO["E"])["active"] == [N_I] * N)
    # engagement on synthetic compiled names
    for r, v, tags in ((16, "f8", ""), (112, "f4", "-w4"), (192, "f8", "-ar2d"), (288, "f4k", "-rb_8-rt_64-rl_vmem-sa-w4"),
                       (288, "f8base", "-rb_8-rt_64-rl_vmem-sa")):
        nm = f"fused_moe_decode_fold-e_64-m_{r}-h_2560-i_640-is_128_bf16-n_8-buffers_6{tags}"
        check(f"engaged {v} {r}", engaged(v, hlo_counts(f"x custom-call() name={nm}"), r))
        wrong = nm[:-3] if nm.endswith("-w4") else nm + "-w4"
        check(f"refuse {v} {r} with the wrong w4 tag", not engaged(v, hlo_counts(f"x custom-call() name={wrong}"), r))
        check(f"refuse {v} {r} with an XLA collective", not engaged(v, hlo_counts(f"name={nm} all-reduce("), r))
    check("fill engaged without a kernel", engaged("fill", hlo_counts("%f = bf16[16,2560] rsqrt()"), 16))
    # xplane walk: 3 modules x 36 calls, lead dropped
    calls, mods = [], []
    for j in range(3):
        t0 = j * 10_000_000
        mods.append((t0, t0 + 9_000_000))
        calls += [(t0 + 1000 + i * 200_000, t0 + 1000 + i * 200_000 + (90_000_000 if i == 0 else 50_000_000 // 1000)) for i in range(36)]
    us, errs = walk(calls, mods)
    check(f"xplane walk: 105 analysed calls, lead dropped, 0 errors (got {len(us)}, {errs[:2]})",
          len(us) == 105 and not errs and max(us) < 1.0)
    # reader rules
    win = reader(_synth(-10.0, 1.2))
    check("reader: f4 10 us faster + slope 1.2 -> WIN at every row, DATA OK",
          all(" -> WIN " in ln for ln in win if ln.startswith("FP4D DELTA")) and win[-1] == "FP4D-MB FINAL DATA OK")
    check("reader: slope 1.2 vs 1.5 -> COBOUND", all("-> COBOUND" in ln for ln in win if ln.startswith("FP4D SLOPE")))
    nowin = reader(_synth(0.5, 1.5))
    check("reader: f4 slower -> NO-WIN", all("-> NO-WIN" in ln for ln in nowin if ln.startswith("FP4D DELTA")))
    dma = reader(_synth(0.0, 0.75))
    check("reader: slope 0.75 vs 1.5 -> DMA-BOUND", all("-> DMA-BOUND" in ln for ln in dma if ln.startswith("FP4D SLOPE")))
    bad_num = reader(_synth(-10.0, 1.2, num_ok=False))
    check("reader: numerics fail -> every DELTA VOID, FINAL VOID",
          all(" VOID " in ln for ln in bad_num if ln.startswith("FP4D DELTA")) and bad_num[-1] == "FP4D-MB FINAL VOID")
    print(f"FP4D_SELFTEST {'PASS' if not bad else f'FAIL ({bad})'}")
    return 0 if not bad else 1


def mutants() -> int:
    def walk_keep_lead(calls, mods):
        us, errs = analysed_us(calls, mods)
        return us + [90.0], errs

    def routing_off_by_one(m, n, E, K, seed=0, nr=N):
        return r3_routing(m, max(1, int(n) - 1), E, K, seed, nr)
    muts = (("reader_sign", dict(reader=functools.partial(read_result, sign=-1.0))),
            ("reader_slope_swap", dict(reader=functools.partial(read_result, slope_swap=True))),
            ("walk_keep_lead", dict(walk=walk_keep_lead)),
            ("routing_off_by_one", dict(routing=routing_off_by_one)))
    killed = 0
    for name, kw in muts:
        rc = selftest(**kw)
        print(f"FP4D_MUTANT {name}: {'killed' if rc else 'SURVIVED'}")
        killed += bool(rc)
    print(f"FP4D_MUTANTS {killed}/{len(muts)} killed -> {'PASS' if killed == len(muts) else 'FAIL'}")
    return 0 if killed == len(muts) else 1


# ---------------------------------------------------------------- programs (jax)
def _filler(m, c=1.0):
    import jax.numpy as jnp
    from jax import lax
    y = m.astype(jnp.float32)
    return (y * lax.rsqrt(jnp.mean(y * y, axis=-1, keepdims=True) + 1e-6) * c).astype(jnp.bfloat16)


def wdtype(v):
    import jax.numpy as jnp
    return jnp.float4_e2m1fn if v in ("f4", "f4k") else jnp.float8_e4m3fn


def msc_specs(geo, m, v="f8"):
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    H_, E, I, ISP, K = geo["H"], geo["E"], geo["I"], geo["ISP"], geo["K"]
    d, rep = P("d"), P()
    wd, bf, f32, i32 = wdtype(v), jnp.bfloat16, jnp.float32, jnp.int32
    return {"rank": ((N, 2), i32, d), "x": ((m, H_), bf, rep), "tw": ((m, K), bf, rep), "ti": ((m, K), i32, rep),
            "w1": ((N * E, H_, 2 * I), wd, d), "w2": ((N * E, I, H_), wd, d),
            "w1s": ((N * E, 1, 1, 2 * I), f32, d), "w2s": ((N * E, 1, 1, H_), f32, d),
            "sw1": ((N * H_, 2 * ISP), bf, d), "sw1s": ((N * 2 * ISP,), f32, d),
            "sw2": ((N * ISP, H_), bf, d), "sw2s": ((N * H_,), f32, d), "gate": ((1, H_), bf, rep)}


def make_weights(mesh, geo, seed=0):
    """Random EP8 weights on device: fp4 w1 / w2 (normal x 2 clipped to +-6), their exact e4m3 widenings, a perturbed fp4 w1 (row 0 of
    global expert 0 = rank 0's local expert 0 set to 6.0: the live negative), per-channel scales and the MOE1P shared expert."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    H_, I, ISP, IS = geo["H"], geo["I"], geo["ISP"], geo["IS"]
    E = N * geo["E"]
    k = jax.random.split(jax.random.PRNGKey(seed + 17), 7)
    f4, f8 = jnp.float4_e2m1fn, jnp.float8_e4m3fn

    def make():
        w1f = jnp.clip(jax.random.normal(k[0], (E, H_, 2 * I), jnp.float32) * 2.0, -6.0, 6.0)
        w2f = jnp.clip(jax.random.normal(k[1], (E, I, H_), jnp.float32) * 2.0, -6.0, 6.0)
        w1_4, w2_4 = w1f.astype(f4), w2f.astype(f4)
        w1p_4 = w1f.at[0, 0, :].set(6.0).astype(f4)
        s1 = ((1.0 + 0.1 * jax.random.uniform(k[2], (E, 1, 1, 2 * I))) / (2.0 * np.sqrt(H_))).astype(jnp.float32)
        s2 = ((1.0 + 0.1 * jax.random.uniform(k[3], (E, 1, 1, H_))) / (2.0 * np.sqrt(I))).astype(jnp.float32)
        col = jnp.arange(2 * ISP) % ISP < IS
        sw1 = (jax.random.normal(k[4], (N, H_, 2 * ISP), jnp.float32) * 0.02 * col).astype(jnp.bfloat16)
        row = (jnp.arange(ISP) < IS)[:, None]
        sw2 = (jax.random.normal(k[5], (N, ISP, H_), jnp.float32) * 0.02 * row).astype(jnp.bfloat16)
        gate = (jax.random.normal(k[6], (1, H_), jnp.float32) * 0.02).astype(jnp.bfloat16)
        return (w1_4.astype(f8), w2_4.astype(f8), w1_4, w2_4, w1p_4, s1, s2, sw1.reshape(N * H_, 2 * ISP),
                jnp.ones((N * 2 * ISP,), jnp.float32), sw2.reshape(N * ISP, H_), jnp.ones((N * H_,), jnp.float32), gate)

    d, rep = P("d"), P()
    specs = (d, d, d, d, d, d, d, d, d, d, d, rep)
    out = jax.jit(make, out_shardings=tuple(NamedSharding(mesh, s) for s in specs))()
    keys = ("w1_8", "w2_8", "w1_4", "w2_4", "w1p_4", "w1s", "w2s", "sw1", "sw1s", "sw2", "sw2s", "gate")
    return dict(zip(keys, out))


def wargs_for(W, v, perturbed=False):
    if v in ("f4", "f4k"):
        w1, w2 = (W["w1p_4"] if perturbed else W["w1_4"]), W["w2_4"]
    else:
        w1, w2 = W["w1_8"], W["w2_8"]
    return (w1, w2, W["w1s"], W["w2s"], W["sw1"], W["sw1s"], W["sw2"], W["sw2s"], W["gate"])


def build_prog(v, mesh, geo, layers, layer_fn, filler=True):
    """f(rank, x, tw, ti, *W): `layers` x (served `_layer` call -> filler) in a fori_loop (fill: filler only)."""
    import jax
    from jax import lax
    from jax.sharding import PartitionSpec as P
    sp = msc_specs(geo, 16, v)
    names = ("rank", "x", "tw", "ti") + MSC_W
    kw = dict(SERVED) if v != "fill" else None

    def body(rank, x, tw, ti, *W):
        def layer(_, xc):
            if v == "fill":
                return _filler(xc)
            y = layer_fn(rank, xc, *W[:-1], W[-1], tw, ti, **kw)
            return _filler(y) if filler else y
        if layers == 1 and not filler:
            return layer(0, x)[None]
        return lax.fori_loop(0, layers, layer, x)[None]

    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(sp[k][2] for k in names), out_specs=P("d"), check_vma=False))


class _Grab(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, rec):
        try:
            self.lines.append(rec.getMessage())
        except Exception:  # noqa: BLE001
            self.lines.append(str(rec.msg))


@contextlib.contextmanager
def variant_ctx(v, adapter, kmod, base_body, chunk, logger, grab):
    """While lowering variant v: f8base routes the adapter's kernel entry to the unedited fixture; f4k sets _FP4_W1_CHUNK."""
    saved_body, saved_chunk, lvl = adapter._kernel_body, kmod._FP4_W1_CHUNK, logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(grab)
    try:
        if v == "f8base":
            adapter._kernel_body = base_body
        if v == "f4k":
            kmod._FP4_W1_CHUNK = chunk
        yield
    finally:
        adapter._kernel_body, kmod._FP4_W1_CHUNK = saved_body, saved_chunk
        logger.removeHandler(grab)
        logger.setLevel(lvl)


def host_operands(geo, m, n, seed=0):
    rng = np.random.default_rng([seed, m])
    x = rng.standard_normal((m, geo["H"])).astype(np.float32)
    tw, ti = r3_routing(m, n, geo["E"], geo["K"], seed)
    rank = np.stack([np.arange(N), np.arange(N) * geo["E"]], 1).astype(np.int32)
    return {"rank": rank, "x": x, "tw": tw, "ti": ti}


# ---------------------------------------------------------------- main
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--selftest":
        rc = selftest()
        return rc or (mutants() if "--mutants" in argv else 0)
    if argv and argv[0] == "--read":
        res = json.load(open(argv[1]))
        lines = read_result(res)
        txt = "\n".join(lines) + "\n"
        if len(argv) > 3 and argv[2] == "--out":
            with open(argv[3], "w") as f:
                f.write(txt)
        sys.stdout.write(txt)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("run", "aot", "interpret"))
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace-dir")
    ap.add_argument("--hlo-dir")
    a = ap.parse_args(argv)
    inherited = os.environ.get("LIBTPU_INIT_ARGS", "")
    if a.mode == "run":
        check_pin(PIN)
        os.environ["LIBTPU_INIT_ARGS"] = PIN
    import vllm_torchtpu  # noqa: F401  before jax and before any client exists (ARB1 rule)
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding

    from vllm_torchtpu.kernels.experimental.fused_moe_decode import fused_moe_decode_kernel as kmod
    from vllm_torchtpu.layers.adapter import fused_moe_decode as adapter

    at_client = os.environ.get("LIBTPU_INIT_ARGS", "")
    if a.mode == "run":
        check_pin(at_client)
    want_src = os.path.realpath(os.path.join(HERE, "..", "..", "src", "vllm_torchtpu"))
    got_src = os.path.realpath(os.path.dirname(vllm_torchtpu.__file__))
    if got_src != want_src:
        raise SystemExit(f"Q38_SRC_ASSERT FAIL: vllm_torchtpu from {got_src}, want this tree's {want_src} (PYTHONPATH=src)")
    for key in ("FUSED_MOE_DECODE_KERNEL_PRIME_EARLY",):
        if os.environ.get(key, "").strip():
            raise SystemExit(f"Q38_ENV_ASSERT FAIL: {key} set in the environment")
    bpath = os.path.join(HERE, "fixtures", "base_fused_moe_decode_kernel.py")
    if hashlib.md5(open(bpath, "rb").read()).hexdigest() != KERNEL_BASE_MD5:
        raise SystemExit("Q38_FIXTURE_ASSERT FAIL: base kernel fixture md5 != c2364f9b")
    spec = importlib.util.spec_from_file_location("q38_fp4d_base_fmd", bpath)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    if not hasattr(kmod, "_FP4_W1_CHUNK") or kmod._FP4_W1_CHUNK != 0:
        raise SystemExit("Q38_TREE_ASSERT FAIL: the kernel lacks the FP4D edits (_FP4_W1_CHUNK == 0 default)")
    body_is_src = adapter._kernel_body is kmod.fused_moe_decode  # recorded (MOE1P ident), not fatal
    base_body = base.fused_moe_decode
    interp = a.mode == "interpret"
    if a.mode in ("aot", "interpret"):
        from jax.experimental.pallas import tpu as pltpu
        info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        pltpu.get_tpu_info = lambda: info
        kmod._vmem_capacity = lambda: info.vmem_capacity_bytes
        base._vmem_capacity = lambda: info.vmem_capacity_bytes
    if interp:
        adapter._kernel_body = functools.partial(kmod.fused_moe_decode, interpret=True)
        base_body = functools.partial(base.fused_moe_decode, interpret=True)
        # the tree check above ran before the interpreter wrap
    if a.mode == "aot":
        from jax.experimental import topologies
        devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1").devices
    else:
        devs = jax.devices()
    by_id = {d.id: d for d in devs}
    assert len(by_id) >= N, f"need {N} devices, got {len(by_id)}"
    order = ENGINE_ORDER if all(i in by_id for i in ENGINE_ORDER) else tuple(range(N))
    mesh = Mesh(np.array([by_id[i] for i in order]), ("d",))
    geo = IGEO if interp else FLASH
    chunk = F4K_CHUNK_I if interp else F4K_CHUNK
    rows_all = INTERPRET_ROWS if interp else ROWS
    res = {"host": {"node": platform.node(), "jax": jax.__version__, "kind": devs[0].device_kind, "mode": a.mode,
                    "libtpu_inherited": inherited, "libtpu_at_client": at_client, "argv": sys.argv, "iters": a.iters,
                    "layers": [L_LONG, L_SHORT], "commit": _commit(), "geo": geo, "served": SERVED, "mesh_order": list(order),
                    "n_dec": N_DEC, "n_alt": N_ALT, "f4k_chunk": chunk, "kernel_body_is_src": body_is_src,
                    "kernel_sha256": hashlib.sha256(open(kmod.__file__, "rb").read()).hexdigest(),
                    "adapter_sha256": hashlib.sha256(open(adapter.__file__, "rb").read()).hexdigest()},
           "cases": {}, "health": {}, "bitwise": {}, "xprof": {}, "routing": {}, "errors": [], "ok": False}
    print(f"FP4D host {json.dumps(res['host'])[:1500]}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.hlo_dir:
        os.makedirs(a.hlo_dir, exist_ok=True)
    names = ("rank", "x", "tw", "ti") + MSC_W
    log = adapter.logger
    layer_fn = adapter._layer

    def dump():
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)

    def save_hlo(tag, txt):
        if a.hlo_dir:
            with open(os.path.join(a.hlo_dir, f"{tag}.hlo.txt"), "w") as f:
                f.write(txt)

    if a.mode == "aot":
        bad = 0
        for r in rows_all:
            rep = {}
            for v in VARIANTS:
                if v == "f8base" and r not in BASE_ROWS:
                    continue
                t0 = time.time()
                g = _Grab()
                try:
                    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
                        sp = msc_specs(geo, r, v)
                        args = [jax.ShapeDtypeStruct(sp[k][0], sp[k][1], sharding=NamedSharding(mesh, sp[k][2])) for k in names]
                        with variant_ctx(v, adapter, kmod, base_body, chunk, log, g):
                            txt = build_prog(v, mesh, geo, L_LONG, layer_fn).lower(*args).compile().as_text()
                    cnt = hlo_counts(txt)
                    save_hlo(f"aot_r{r}_{v}", txt)
                    rep[v] = {"compiled": True, "hlo": cnt, "engaged": engaged(v, cnt, r), "compile_s": round(time.time() - t0, 1),
                              "trace": [ln for ln in g.lines if ln.startswith(TRACE_HEAD)][:2]}
                    bad += not rep[v]["engaged"]
                except Exception as e:  # noqa: BLE001
                    bad += 1
                    rep[v] = {"compiled": False, "error": f"{type(e).__name__}: {str(e)[:2000]}"}
                print(f"FP4D AOT {r} {v}: {json.dumps(rep[v])[:800]}", flush=True)
            res["health"][str(r)] = rep
            dump()
        res["ok"] = bad == 0
        dump()
        print("FP4D AOT", "PASS" if not bad else f"FAIL ({bad})", flush=True)
        return 0 if not bad else 1

    W = make_weights(mesh, geo, a.seed)

    def run1(c1, argt):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(jax.device_get(c1(*argt))).astype(np.float32)

    for r in rows_all:
        arms = arms_for(r, interp)
        variants = [v for v in VARIANTS if any(v == av for av, _ in arms)]
        ops, rep, progs, c1s = {}, {}, {}, {}
        try:
            for n in sorted({n for _, n in arms}):
                vals = host_operands(geo, r, n, a.seed)
                sp = msc_specs(geo, r)
                ops[n] = tuple(jax.device_put(jnp.asarray(vals[k], sp[k][1]), NamedSharding(mesh, sp[k][2]))
                               for k in ("rank", "x", "tw", "ti"))
                res["routing"].setdefault(str(r), {})[str(n)] = routing_stats(vals["ti"], geo["E"])
        except Exception as e:  # noqa: BLE001
            res["errors"].append({"rows": r, "arm": "operands", "error": f"{type(e).__name__}: {str(e)[:1500]}"})
            dump()
            continue
        nd = arms[1][1] if not interp else N_I
        for v in variants:  # one failing variant is recorded and skipped; the others still run
            t0 = time.time()
            g = _Grab()
            try:
                argt = ops[nd] + wargs_for(W, v)
                with variant_ctx(v, adapter, kmod, base_body, chunk, log, g):
                    if interp:
                        c1 = build_prog(v, mesh, geo, 1, layer_fn, filler=False).lower(*argt).compile()
                        cl = cs = None
                        txt = ""
                    else:
                        low = build_prog(v, mesh, geo, L_LONG, layer_fn).lower(*argt)
                        cl = low.compile()
                        cs = build_prog(v, mesh, geo, L_SHORT, layer_fn).lower(*argt).compile()
                        c1 = (build_prog(v, mesh, geo, 1, layer_fn, filler=False).lower(*argt).compile()
                              if v in BITWISE_VARIANTS else None)
                        txt = cl.as_text()
                cnt = hlo_counts(txt)
                if txt:
                    save_hlo(f"run_r{r}_{v}", txt)
                rep[v] = {"hlo": cnt, "engaged": True if interp else engaged(v, cnt, r), "compile_s": round(time.time() - t0, 1),
                          "trace": [ln for ln in g.lines if ln.startswith(TRACE_HEAD)][:2],
                          "hlo_sha": hashlib.sha256(txt.encode()).hexdigest()[:16] if txt else None}
                if c1 is not None:
                    c1s[v] = c1
                if cl is not None:
                    progs[v] = (cl, cs)
                print(f"FP4D {r} {v}: {json.dumps({k: x for k, x in rep[v].items() if k != 'hlo'})[:700]}", flush=True)
            except Exception as e:  # noqa: BLE001
                res["errors"].append({"rows": r, "arm": v, "error": f"{type(e).__name__}: {str(e)[:1500]}"})
                print(f"FP4D {r} {v} ERROR {type(e).__name__}: {str(e)[:900]}", flush=True)
        res["health"][str(r)] = rep
        bw = {}
        try:
            outs = {v: run1(c1s[v], ops[nd] + wargs_for(W, v)) for v in c1s}
            for v, o in outs.items():
                rep[v]["finite"] = bool(np.isfinite(o).all())
                rep[v]["ranks_equal"] = bool(all(np.array_equal(_bits(o[0]), _bits(o[i])) for i in range(N)))
            if "f8" in outs and "f4" in outs:
                bw["f4_vs_f8"] = bitcmp(outs["f8"], outs["f4"])
                bw["f4_vs_f8"]["negative_bits_diff"] = bitcmp(
                    outs["f8"], run1(c1s["f4"], ops[nd] + wargs_for(W, "f4", perturbed=True)))["n_bits_diff"]
            if "f4k" in c1s and "f8" in outs:
                bw["f4k_vs_f8"] = bitcmp(outs["f8"], run1(c1s["f4k"], ops[nd] + wargs_for(W, "f4k")))
            if "f8base" in outs and "f8" in outs:
                bw["keyoff"] = bitcmp(outs["f8"], outs["f8base"])
        except Exception as e:  # noqa: BLE001
            res["errors"].append({"rows": r, "arm": "bitwise", "error": f"{type(e).__name__}: {str(e)[:1500]}"})
        res["bitwise"][str(r)] = bw
        print(f"FP4D BITWISE {r}: {json.dumps(bw)}", flush=True)
        if interp:
            dump()
            continue
        case = {}
        ran = [(v, n) for v, n in arms if v in progs]
        try:
            for v, n in ran:
                cl, cs = progs[v]
                argt = ops[n] + wargs_for(W, v)
                for _ in range(3):
                    jax.block_until_ready(cl(*argt))
                    jax.block_until_ready(cs(*argt))
            long_s = {arm_key(v, n): [] for v, n in ran}
            short_s = {arm_key(v, n): [] for v, n in ran}
            argts = {arm_key(v, n): ops[n] + wargs_for(W, v) for v, n in ran}
            for it in range(a.iters):
                for v, n in (ran[it % len(ran):] + ran[:it % len(ran)]) if ran else []:
                    cl, cs = progs[v]
                    key = arm_key(v, n)
                    for which in (("l", "s") if it % 2 == 0 else ("s", "l")):
                        t0 = time.perf_counter()
                        jax.block_until_ready((cl if which == "l" else cs)(*argts[key]))
                        (long_s if which == "l" else short_s)[key].append((time.perf_counter() - t0) * 1e6)
            for v, n in ran:
                key = arm_key(v, n)
                case[key] = {**pstats(long_s[key], short_s[key]), "long_median_us": round(statistics.median(long_s[key]), 2),
                             "short_median_us": round(statistics.median(short_s[key]), 2)}
                print(f"FP4D {r:>3} {key:12s}: {case[key].get('us_call')} us/call (p10 {case[key].get('p10')} p90 "
                      f"{case[key].get('p90')} se {case[key].get('se')}) engaged {rep[v]['engaged']}", flush=True)
            if a.trace_dir:
                xp = {}
                for v in TRACE_VARIANTS:
                    if v not in progs:
                        continue
                    key = arm_key(v, nd)
                    d = os.path.join(a.trace_dir, f"rows{r}_{key}")
                    os.makedirs(d, exist_ok=True)
                    with jax.profiler.trace(d):
                        for _ in range(3):
                            jax.block_until_ready(progs[v][0](*argts[key]))
                    try:
                        xp[key] = parse_trace_dir(d)
                    except Exception as e:  # noqa: BLE001
                        xp[key] = {"error": f"{type(e).__name__}: {str(e)[:600]}"}
                    print(f"FP4D XPROF {r} {key}: {json.dumps(xp[key])[:600]}", flush=True)
                res["xprof"][str(r)] = xp
        except Exception as e:  # noqa: BLE001  a failing timing loop is recorded; the reader decides
            res["errors"].append({"rows": r, "arm": "timing", "error": f"{type(e).__name__}: {str(e)[:1500]}"})
            print(f"FP4D {r} timing ERROR {type(e).__name__}: {str(e)[:900]}", flush=True)
        res["cases"][str(r)] = case
        dump()
    if interp:
        ok_rows = [r for r in rows_all if res["bitwise"].get(str(r), {}).get("f4_vs_f8", {}).get("bitwise")
                   and (res["bitwise"][str(r)]["f4_vs_f8"].get("negative_bits_diff") or 0) > 0
                   and res["bitwise"][str(r)].get("keyoff", {}).get("bitwise")
                   and res["bitwise"][str(r)].get("f4k_vs_f8", {}).get("bitwise")]
        res["ok"] = not res["errors"] and len(ok_rows) == len(rows_all)
        print(f"FP4D INTERPRET bitwise rows ok {ok_rows} of {list(rows_all)} -> {'PASS' if res['ok'] else 'FAIL'}", flush=True)
    else:
        res["ok"] = not res["errors"] and all(len(res["cases"].get(str(r), {})) == len(arms_for(r)) for r in rows_all)
    dump()
    print(f"FP4D DONE mode {a.mode} ok={res['ok']} -> {a.out}", flush=True)
    return 0 if res["ok"] else 1


def _commit():
    try:
        return open("COMMIT").read().strip()
    except OSError:
        return None


if __name__ == "__main__":
    sys.exit(main())
