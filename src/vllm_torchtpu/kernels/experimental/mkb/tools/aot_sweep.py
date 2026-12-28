# SPDX-License-Identifier: Apache-2.0
"""Deviceless tpu7x AOT sweep of an MKB entry point over decode buckets (the MKB stage gate).

Per bucket T, in its own process (up to --jobs at once): build the case (mkb/tools/cases.py: a built-in name
or a plug-in spec, see cases.resolve), lower jit(shard_map(case fn)) over 8 abstract "tpu7x:2x2x1" devices
(1-D mesh "x", the TP8 group) and compile. Reports compile OK / FAIL, temp / alias / argument / output bytes,
peak (argument + output - alias + temp), and the copy ops of the optimized HLO that are weight-shaped (shape =
a weight operand's per-rank shape or its per-layer slice) or at least --copy-min-mib.

Exit status 1 when any bucket fails to compile, any copy has the shape of a stacked operand or of one of its
layers (a stacked-slice copy, MK v3-style HBM blowup), or temp exceeds the limit: --max-temp-mib (absolute),
or --ref (a reference case, e.g. the served per-layer composition) temp + --temp-growth-mib at the same T.

    PYTHONPATH=src python -m vllm_torchtpu.kernels.experimental.mkb.tools.aot_sweep --case ka_loop \\
        --tokens 8,16,24,32 --ref ka_seq --temp-growth-mib 1 --jobs 4
    ... --case served_layer1 --tokens 8,16,24,32      # the served layer itself compiles (baseline)
    ... --case stage:attn:vllm_torchtpu.kernels.experimental.mkb.attn_stage:fused_standalone --ref attn_served
    ... --case my.mod:factory --set layers=4         # Cfg overrides
"""

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import re
import sys
import time

_COPY = re.compile(r"=\s*\(?([a-z0-9]+)\[([0-9,]*)\](\{[^}]*\})?[^=\n]*?\s(copy|copy-start)\((.*)$")
_COMP = re.compile(r"^(?:ENTRY\s+)?%?([\w.\-]+)\s*\(.*\{\s*$")
_CALLER = re.compile(r"=\s*[^\n]*?\bfusion\([^\n]*?calls=%?([\w.\-]+)")


def _copy_sites(hlo):
    """(dtype, dims, line) of the HBM copies in the optimized HLO: top-level copy / copy-start, and copies inside a
    fusion that is not in place. Skipped: results in VMEM (S(1)), cross-program prefetches, and copies inside a
    fusion with output_to_operand_aliasing (an in-place relayout of a buffer already copied)."""
    inplace = set()
    for ln in hlo.splitlines():
        m = _CALLER.search(ln)
        if m and "output_to_operand_aliasing" in ln:
            inplace.add(m.group(1))
    comp = None
    for ln in hlo.splitlines():
        if ln and not ln.startswith(" "):
            m = _COMP.match(ln)
            comp = m.group(1) if m else comp
            continue
        m = _COPY.search(ln)
        if not m or comp in inplace or "cross_program_prefetch" in ln or "S(1)" in (m.group(3) or ""):
            continue
        yield m.group(1), _dims(m.group(2)), ln


def _dims(s):
    return tuple(int(x) for x in s.split(",") if x)


def _strip(d):
    d = tuple(d)
    while d and d[0] == 1:
        d = d[1:]
    return d


_BYTES = {"f4e2m1fn": 0.5, "u4": 0.5, "s4": 0.5, "u8": 1, "s8": 1, "f8e4m3fn": 1, "f8e5m2": 1, "pred": 1,
          "bf16": 2, "f16": 2, "s16": 2, "u16": 2, "f32": 4, "s32": 4, "u32": 4, "f64": 8, "s64": 8}


def hlo_copies(hlo, case, copy_min_mib):
    """Copy ops in the optimized HLO text: (weight-shaped, stacked-operand copies, all large copies)."""
    weight = {}
    stacked = set()
    for o in case.operands:
        shp = _strip(o.shape)
        if o.stacked:
            stacked.add(shp)
            stacked.add(_strip(o.shape[1:]))
            weight[shp] = o.name
            weight[_strip(o.shape[1:])] = o.name + "[l]"
        elif o.weight:
            weight[shp] = o.name
    wcop, scop, big = [], [], []
    for dt, dims, _ in _copy_sites(hlo):
        dims = _strip(dims)
        nbytes = _BYTES.get(dt, 4)
        for x in dims:
            nbytes *= x
        rec = f"{dt}[{','.join(map(str, dims))}] {nbytes / 2**20:.1f}MiB"
        if dims in weight:
            wcop.append(rec + f" ({weight[dims]})")
        if dims in stacked:
            scop.append(rec)
        if nbytes >= copy_min_mib * 2**20:
            big.append(rec)
    return wcop, scop, big


def _parse_set(items):
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if k == "ctx":
            out[k] = tuple(int(x) for x in v.split(":"))
        elif v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v  # string keys (probe=idx+fused)
    return out


def compile_one(spec, t, overrides, copy_min_mib, dump, env="c16"):
    """In a fresh process: compile `spec` at T on the deviceless topology; returns a result dict."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")  # parallel deviceless compiles (libtpu lockfile)
    from vllm_torchtpu.kernels.experimental.mkb.tools import served_env
    served_env.apply(env)
    import numpy as np
    import jax
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    pltpu.get_tpu_info = lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases, harness

    served_env.configure_max_free(env)
    cfg = cases.served(**overrides)
    if cfg.shared_cn:
        from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
        mk.SHARED_CN = cfg.shared_cn
    topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    mesh = harness.make_mesh(np.array(topo.devices[:cfg.n]), cfg)
    t0 = time.time()
    res = dict(case=spec, t=t)
    try:
        case = cases.resolve(spec)(t, cfg)
        res["name"] = case.name
        one, _, _, _ = harness.programs(case, mesh)
        if case.meta.get("env"):
            res["env"] = case.meta["env"]
        with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
            c = one.lower(*harness.abstract_args(case, mesh)).compile()
        m = c.memory_analysis()
        hlo = c.as_text()
        if dump:
            os.makedirs(dump, exist_ok=True)
            with open(os.path.join(dump, f"{case.name}_T{t}.hlo.txt"), "w") as f:
                f.write(hlo)
        wcop, scop, big = hlo_copies(hlo, case, copy_min_mib)
        mib = lambda x: round(x / 2**20, 2)  # noqa: E731
        temp, alias = m.temp_size_in_bytes, m.alias_size_in_bytes
        res["code_mib"] = round(getattr(m, "generated_code_size_in_bytes", 0) / 2**20, 2)
        arg, out = m.argument_size_in_bytes, m.output_size_in_bytes
        peak = getattr(m, "peak_memory_in_bytes", 0) or (arg + out - alias + temp)
        kernels = sorted(set(re.findall(r'custom_call_target="tpu_custom_call"[^\n]*?kernel_name="?([\w\-.]+)', hlo))
                         | set(re.findall(r'op_name="[^"]*?/([\w\-.]+)/pallas_call', hlo)))
        res["n_pallas_calls"] = len(re.findall(r'custom_call_target="tpu_custom_call"', hlo))
        if "body" in case.meta:
            res["body"] = case.meta["body"]
        res.update(ok=True, temp_mib=mib(temp), alias_mib=mib(alias), arg_mib=mib(arg), out_mib=mib(out),
                   peak_mib=mib(peak), n_operands=len(case.operands), weight_copies=len(wcop),
                   stacked_copies=len(scop), big_copies=len(big), copies=(wcop + [b for b in big if b not in wcop])[:12],
                   custom_calls=hlo.count("custom-call("), kernels=kernels[:24])
    except Exception as e:  # noqa: BLE001
        msg = repr(e); res.update(ok=False, err=msg if len(msg) < 3000 else msg[:800] + " ... " + msg[-2200:])
    res["secs"] = round(time.time() - t0, 1)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True, help="cases.resolve spec")
    p.add_argument("--tokens", default="8,16,24,32")
    p.add_argument("--jobs", type=int, default=4, help="buckets compiled in parallel (<= 4 on the shared VM)")
    p.add_argument("--set", action="append", default=[], help="Cfg override k=v (layers=4, ctx=a:b, ...)")
    p.add_argument("--ref", default="", help="reference case for the temp-growth check (same T, same Cfg)")
    p.add_argument("--temp-growth-mib", type=float, default=1.0)
    p.add_argument("--max-temp-mib", type=float, default=-1.0, help="absolute temp limit (-1: off)")
    p.add_argument("--copy-min-mib", type=float, default=1.0, help="also list copies of at least this size")
    p.add_argument("--allow-weight-copies", action="store_true",
                   help="do not fail on weight-shaped copies of per-layer (unstacked) operands")
    p.add_argument("--dump", default="", help="directory for the optimized HLO text per bucket")
    p.add_argument("--json", default="")
    p.add_argument("--env", default="c16", help="served env profile (served_env.py): c16 | c48")
    a = p.parse_args(argv)
    tokens = [int(x) for x in a.tokens.split(",") if x]
    ov = _parse_set(a.set)
    jobs = max(1, min(a.jobs, 4))
    work = [(a.case, t) for t in tokens] + ([(a.ref, t) for t in tokens] if a.ref else [])
    with cf.ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(compile_one, s, t, ov, a.copy_min_mib, a.dump, a.env): (s, t) for s, t in work}
        results = {}
        for f in cf.as_completed(futs):
            r = f.result()
            results[(r["case"], r["t"])] = r
            tag = "REF " if r["case"] == a.ref and a.ref != a.case else ""
            if r["ok"]:
                print(f"AOT {tag}{r['name']} T{r['t']} COMPILE_OK {r['secs']}s code {r.get('code_mib')} MiB temp {r['temp_mib']} alias "
                      f"{r['alias_mib']} peak {r['peak_mib']} MiB ops {r['n_operands']} weight_copies "
                      f"{r['weight_copies']} stacked_copies {r['stacked_copies']} big_copies {r['big_copies']} "
                      f"{r['copies'][:4]} pallas_calls {r.get('n_pallas_calls')} kernels {r['kernels']} body {r.get('body')}",
                      flush=True)
            else:
                print(f"AOT {tag}{r['case']} T{r['t']} FAIL {r['secs']}s {r["err"][:600]} ... {r["err"][-1500:]}", flush=True)
    bad = []
    for t in tokens:
        r = results[(a.case, t)]
        if not r["ok"]:
            bad.append(f"T{t} compile")
            continue
        if r["stacked_copies"]:
            bad.append(f"T{t} stacked-operand copies {r['stacked_copies']}")
        if r["weight_copies"] and not a.allow_weight_copies:
            bad.append(f"T{t} weight-shaped copies {r['weight_copies']}")
        if a.max_temp_mib >= 0 and r["temp_mib"] > a.max_temp_mib:
            bad.append(f"T{t} temp {r['temp_mib']} > {a.max_temp_mib} MiB")
        if a.ref:
            ref = results[(a.ref, t)]
            if ref["ok"] and r["temp_mib"] > ref["temp_mib"] + a.temp_growth_mib:
                bad.append(f"T{t} temp {r['temp_mib']} > ref {ref['temp_mib']} + {a.temp_growth_mib} MiB")
    if a.json:
        with open(a.json, "w") as f:
            json.dump([results[k] for k in sorted(results, key=lambda k: (k[0], k[1]))], f, indent=1)
    print("AOT_SWEEP", "FAIL: " + "; ".join(bad) if bad else "PASS", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
