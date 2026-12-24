# SPDX-License-Identifier: Apache-2.0
"""MKB microbench: served decode-layer sequence vs MKB stages, on one tpu7x 2x2x1 (8 TensorCores, TP8 mesh).

Per T and per arm (a case of mkb/tools/cases.py: built-in name or plug-in spec, see cases.resolve):
- device_us: slope of `chain` (reps dependent calls in one jit, fori_loop): (t(R) - t(1)) / (R - 1), median
  walls; no launch / host cost. With --prof also the per-call device time from a profiler trace (XLA module
  time / R) and the per-kernel breakdown (summed op time per call, by op name).
- host_us: time to dispatch one `one` call (no block), median of --iters back-to-back dispatches.
- wall_us: one blocking `one` call (launch + device + sync), median.
- checksum: sha1 of the compare outputs of the first call from the initial operands; --pairs a:b compares
  arm a and b bitwise (count of differing elements per output).
Operands are shared across arms of a T by name (cases.Pool): ka_seq and ka_loop see the same weights, and
ka_loop's stacks are built from them.

    PYTHONPATH=src python -m vllm_torchtpu.kernels.experimental.mkb.tools.mb --tokens 8,16,24 \\
        --arms served_layer1,served_layer,ka_seq,ka_loop --pairs ka_seq:ka_loop --prof
    --smoke: 2 CPU devices in Pallas interpret mode, small shapes (harness check, no timing meaning).

--env c48: the served c48/c56 env (served_env.py) instead of the c16 one, set before any kernel import; with
cases_dcp4 arms add --set dcp_mesh=4 (the served (lane, dcp) mesh). A case's meta["body"] (what its attention
chain ran, recorded while it traced) is printed as an MB_BODY line and kept in the arm's record. --prof keeps the
trace under --prof-dir/<case>_T<T> and reports per-op device time per call (top --prof-top ops, Pallas kernels
labelled by kernel name when the event stats carry it) and per category (collectives, Pallas, other XLA).
"""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
import time


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", default="8,16,24")
    p.add_argument("--arms", default="served_layer1,served_layer,ka_seq,ka_loop")
    p.add_argument("--pairs", default="ka_seq:ka_loop",
                   help="a:b,... bitwise comparisons of arm outputs (arm spec or case name, e.g. served_layer_L1:mkb_layer)")
    p.add_argument("--set", action="append", default=[], help="Cfg override k=v (layers=28, ctx=a:b, seed=0)")
    p.add_argument("--reps", type=int, default=8, help="chained calls for the device slope")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--prof", action="store_true", help="profiler device time + per-kernel breakdown")
    p.add_argument("--prof-dir", default="/tmp/mkb_prof", help="profiler trace root (kept)")
    p.add_argument("--prof-top", type=int, default=40)
    p.add_argument("--env", default="c16", help="served env profile (served_env.py): c16 | c48")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--json", default="")
    return p.parse_args(argv)


def _cfg(a):
    from vllm_torchtpu.kernels.experimental.mkb.tools import aot_sweep, cases
    ov = aot_sweep._parse_set(a.set)
    return cases.smoke(**ov) if a.smoke else cases.served(**ov)


def _devices(n):
    """n devices, DCP pairs (r, r ^ 1) on one chip: sorted by chip coords, then core."""
    import jax
    devs = jax.devices()
    if devs[0].platform == "tpu":
        devs = sorted(devs, key=lambda d: (tuple(getattr(d, "coords", ())), getattr(d, "core_on_chip", 0), d.id))
    return devs[:n]


def _median_wall(f, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def _digest(arrs):
    import numpy as np
    h = hashlib.sha1()
    for x in arrs:
        h.update(np.ascontiguousarray(np.asarray(x)).view(np.uint8).tobytes())
    return h.hexdigest()[:16]


def _bits(x):
    import numpy as np
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[x.dtype.itemsize])


def _diff_detail(a, b):
    """Where two outputs differ: rows (leading index, per rank block) with a difference, the first few, and the
    largest |a - b| for floats."""
    import numpy as np
    d = _bits(a) != _bits(b)
    rows = np.nonzero(d.reshape(d.shape[0], -1).any(axis=1))[0]
    out = {"rows": int(rows.size), "first_rows": rows[:12].tolist()}
    if np.issubdtype(np.asarray(a).dtype, np.floating) or np.asarray(a).dtype.name == "bfloat16":
        fa, fb = np.asarray(a, np.float32), np.asarray(b, np.float32)
        out["maxabs"] = float(np.nanmax(np.abs(fa - fb)))
        out["ref_absmax"] = float(np.nanmax(np.abs(fa)))
        out["rel_l2"] = float(np.linalg.norm(np.nan_to_num(fa - fb)) / max(float(np.linalg.norm(np.nan_to_num(fb))), 1e-30))
    return out


def _hlo_segs(hlo_text):
    """{instruction name: seg} from compiled HLO text: the seg_<x> named scope in each instruction's op_name."""
    out = {}
    for ln in hlo_text.splitlines():
        m = re.match(r"\s*(?:ROOT\s+)?%?([\w.\-]+) = ", ln)
        if not m:
            continue
        s = re.search(r'op_name="[^"]*?seg_([a-z0-9]+)', ln)
        if s:
            out[m.group(1)] = s.group(1)
    return out


def _prof(chain, args, reps_arr, tag, hlo_text=None):
    """Per-call device time and per-op breakdown of chain(reps) from a profiler trace (TPU:0)."""
    import jax
    import numpy as np
    hsegs = _hlo_segs(hlo_text) if hlo_text else {}
    d = f"/tmp/mkb_prof/{tag}"
    shutil.rmtree(d, ignore_errors=True)
    jax.profiler.start_trace(d)
    out = chain(reps_arr, *args)
    jax.block_until_ready(out)
    jax.profiler.stop_trace()
    files = glob.glob(f"{d}/**/*.xplane.pb", recursive=True)
    if not files:
        return {"prof_err": "no xplane"}, out
    from xprof import profile_data
    pd = profile_data.ProfileData.from_serialized_xspace(open(files[0], "rb").read())
    ops, mods, scopes, segs, segops, stat_names = {}, [], {}, {}, {}, None
    # MB_PROF_DEVICES="mk_s26_routed,mk_s27_ar2": these scopes per device (TPU:0..n-1), e.g. the EP per-rank spread
    per_dev_keys = [k for k in os.environ.get("MB_PROF_DEVICES", "").split(",") if k]
    per_dev = {}
    if per_dev_keys:
        for plane in pd.planes:
            m = re.match(r"/device:TPU:(\d+)$", plane.name)
            if not m:
                continue
            dv = per_dev.setdefault(int(m.group(1)), {})
            for ln in plane.lines:
                for e in ln.events:
                    if e.name in per_dev_keys:
                        dv[e.name] = dv.get(e.name, 0.0) + e.duration_ns / 1e3
    # MB_PROF_TIMELINE=1: the named-scope events of the LAST call on TPU:0 (start relative to that call, duration), for an
    # in-period timeline (which stage holds the weight stream, where HBM idles)
    tl = []
    if os.environ.get("MB_PROF_TIMELINE", "") == "1":
        for plane in pd.planes:
            if plane.name != "/device:TPU:0":
                continue
            mod_ev = [e for ln in plane.lines if ln.name == "XLA Modules" for e in ln.events]
            last = max(mod_ev, key=lambda e: e.start_ns) if mod_ev else None
            for ln in plane.lines:
                if ln.name in ("XLA Modules", "XLA Ops"):
                    continue
                for e in ln.events:
                    if e.name.startswith(("mk_s", "x_")) and (last is None or e.start_ns >= last.start_ns):
                        tl.append((round((e.start_ns - (last.start_ns if last else 0)) / 1e3, 2), round(e.duration_ns / 1e3, 2),
                                   e.name, ln.name))
        tl.sort()
    # MB_PROF_DEVTL="mk_s26_routed,mk_s27_ar2": per device, those scopes' durations in order within the LAST call
    # (one entry per layer): which rank is slow at each layer
    devtl = dev_timeline(pd.planes, [k for k in os.environ.get("MB_PROF_DEVTL", "").split(",") if k])
    for plane in pd.planes:
        if not plane.name.startswith("/device:TPU:0") or "SparseCore" in plane.name:
            continue
        for ln in plane.lines:
            if ln.name != "XLA Modules":
                # named-scope regions inside kernels (--xla_enable_custom_call_region_trace), e.g. mk_s01_rope
                for e in ln.events:
                    if e.name.startswith("mk_s"):
                        scopes[e.name] = scopes.get(e.name, 0.0) + e.duration_ns / 1e3
            if ln.name == "XLA Ops":
                for e in ln.events:
                    k = re.sub(r"[.\d]+$", "", e.name)
                    ops[k] = ops.get(k, 0.0) + e.duration_ns / 1e3
                    # jax.named_scope("seg_<x>") segments (op_name metadata in the event stats), e.g. post_c16
                    nm = re.match(r"%?([\w.\-]+)", e.name)
                    seg = hsegs.get(nm.group(1) if nm else "", None) or _seg_of(e)
                    if stat_names is None:
                        stat_names = [str(sn) for sn, _ in e.stats][:24]
                    segs[seg] = segs.get(seg, 0.0) + e.duration_ns / 1e3
                    sk = f"{seg}|{_opkey(e.name)}"
                    segops[sk] = segops.get(sk, 0.0) + e.duration_ns / 1e3
            elif ln.name == "XLA Modules":
                mods += [e.duration_ns / 1e3 for e in ln.events]
        break
    r = int(np.asarray(reps_arr)[0])
    top = sorted(ops.items(), key=lambda kv: -kv[1])[:int(os.environ.get("MB_PROF_TOP", "14"))]
    stop = sorted(segops.items(), key=lambda kv: -kv[1])[:int(os.environ.get("MB_PROF_TOP", "14"))]
    return {"prof_device_us": round(max(mods) / r, 1) if mods else None,
            "prof_ops_us": {k: round(v / r, 1) for k, v in top},
            "prof_scopes_us": {k: round(v / r, 2) for k, v in sorted(scopes.items())},
            "prof_segs_us": {k: round(v / r, 2) for k, v in sorted(segs.items())} if len(segs) > 1 else {},
            "prof_segops_us": {k: round(v / r, 2) for k, v in stop} if len(segs) > 1 else {},
            "prof_ops_n": len(ops), "prof_stat_names": stat_names or [],
            **({"prof_timeline": tl} if tl else {}),
            **({"prof_dev_tl": devtl} if devtl else {}),
            **({"prof_dev_scopes_us": {dv: {k: round(v / r, 2) for k, v in sorted(x.items())}
                                       for dv, x in sorted(per_dev.items())}} if per_dev else {})}, out


def _opkey(name):
    """'%fusion.62 = bf16[8,1280]{1,0:T(8,128)} fusion(...)' -> 'fusion bf16[8,1280]'."""
    m = re.match(r"%?([^ =]+)\s*=\s*(\(?[a-z0-9]+\[[0-9,]*\])", name)
    if not m:
        return name[:60]
    return re.sub(r"\.\d+$", "", m.group(1)) + " " + m.group(2)


def _seg_of(e):
    """The seg_<x> scope of an XLA op event (from any string stat, e.g. the op_name / tf_op), else "other"."""
    for _, v in e.stats:
        if isinstance(v, str) and "seg_" in v:
            m = re.search(r"seg_([a-z0-9]+)", v)
            if m:
                return m.group(1)
    return "other"


def run_arm(spec, t, cfg, mesh, pool, a):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases, harness

    jax.clear_caches()  # arms may differ in trace-time env (case meta["env"]): no inner-jit trace reuse across arms
    case = cases.resolve(spec)(t, cfg)
    rec = dict(arm=spec, case=case.name, t=t, operands=len(case.operands))
    if case.meta.get("env"):
        rec["env"] = case.meta["env"]
    t0 = time.perf_counter()
    args = pool.args(case)
    jax.block_until_ready(args)
    rec["init_s"] = round(time.perf_counter() - t0, 1)
    one, chain, outs, chained = harness.programs(case, mesh)
    names = case.names()
    out_pos = {k: i for i, k in enumerate(outs)}
    carry_back = [(out_pos[k], names.index(v)) for k, v in case.carry.items()]
    t0 = time.perf_counter()
    first = one(*args)
    jax.block_until_ready(first)
    rec["compile_one_s"] = round(time.perf_counter() - t0, 1)
    if "body" in case.meta:
        rec["body"] = case.meta["body"]
        print("MB_BODY", json.dumps(dict(arm=spec, t=t, **case.meta["body"])), flush=True)
    cmp = {k: np.asarray(first[out_pos[k]]) for k in case.compare}
    rec["checksum"] = _digest([cmp[k] for k in case.compare])
    rec["finite"] = all(bool(np.isfinite(np.asarray(v, np.float32)).all()) for v in cmp.values())
    rec["absmax"] = {k: float(np.abs(np.asarray(v, np.float32)).max()) for k, v in cmp.items()}

    def feed(res):  # donated / carried operands take this call's outputs
        for i, j in carry_back:
            args[j] = res[i]

    feed(first)
    if cfg.interpret:  # smoke: one more call through the chain, no timing
        r1 = jnp.ones((1,), jnp.int32)
        res = chain(r1, *args)
        jax.block_until_ready(res)
        rec["chain_ok"] = True
        return rec, cmp

    # wall: blocking single calls
    def call_block():
        r = one(*args)
        jax.block_until_ready(r)
        feed(r)
    call_block()
    rec["wall_us"] = round(_median_wall(call_block, a.iters) * 1e6, 1)

    # host: dispatch time of back-to-back calls
    hs = []
    for _ in range(a.iters):
        t1 = time.perf_counter()
        r = one(*args)
        hs.append(time.perf_counter() - t1)
        feed(r)
    jax.block_until_ready(r)
    rec["host_us"] = round(statistics.median(hs) * 1e6, 1)

    # device: chain slope
    def run_chain(reps):
        ra = jax.device_put(jnp.full((1,), reps, jnp.int32))

        def go():
            res = chain(ra, *args)
            jax.block_until_ready(res)
            for j, i in enumerate(chained):
                args[i] = res[j]
        return go
    t0 = time.perf_counter()
    run_chain(1)()
    rec["compile_chain_s"] = round(time.perf_counter() - t0, 1)
    run_chain(a.reps)()
    w1 = _median_wall(run_chain(1), max(5, a.iters // 2))
    wr = _median_wall(run_chain(a.reps), max(5, a.iters // 2))
    rec["chain1_us"] = round(w1 * 1e6, 1)
    rec["device_us"] = round((wr - w1) / (a.reps - 1) * 1e6, 1)
    layers = case.meta.get("layers")
    if layers:
        rec["layers"] = layers
        rec["device_us_per_layer"] = round(rec["device_us"] / layers, 2)
    if a.prof:
        try:
            ra = jax.device_put(jnp.full((1,), a.reps, jnp.int32))
            hlo = None
            if case.family == "post_c16":  # per-op seg_<x> scopes from the chain's compiled HLO
                hlo = chain.lower(ra, *args).compile().as_text()
            p, res = _prof(chain, args, ra, f"{case.name}_T{t}", hlo)
            for j, i in enumerate(chained):
                args[i] = res[j]
            rec.update(p)
        except Exception as e:  # noqa: BLE001
            rec["prof_err"] = repr(e)[:300]
        if os.environ.get("MB_PROF_ONE"):
            try:
                rec.update(_prof_one(one, args, feed, f"{case.name}_T{t}_one",
                                     one.lower(*args).compile().as_text(), int(os.environ["MB_PROF_ONE"])))
            except Exception as e:  # noqa: BLE001
                rec["one_prof_err"] = repr(e)[:300]
    del args
    return rec, cmp


def dev_timeline(planes, keys):
    """{device: {scope: [duration us, in start order]}} of the named scopes in each TPU device's last XLA module."""
    out = {}
    if not keys:
        return out
    for plane in planes:
        m = re.match(r"/device:TPU:(\d+)$", plane.name)
        if not m:
            continue
        mods = [e for ln in plane.lines if ln.name == "XLA Modules" for e in ln.events]
        if not mods:
            continue
        last = max(mods, key=lambda e: e.start_ns)
        end = last.start_ns + last.duration_ns
        evs = sorted((e.start_ns, e.name, e.duration_ns) for ln in plane.lines if ln.name not in ("XLA Modules", "XLA Ops")
                     for e in ln.events if e.name in keys and last.start_ns <= e.start_ns < end)
        dv = out.setdefault(int(m.group(1)), {})
        for _, nm, du in evs:
            dv.setdefault(nm, []).append(round(du / 1e3, 2))
    return out


def _prof_one(one, args, feed, tag, hlo_text, calls):
    """Per-execution device time of `one` (MB_PROF_ONE=<calls> back-to-back calls, each its own program run, as the
    served programs run): median XLA module duration on TPU:0, and per call the op time per seg_<x> scope, the op
    busy union and its idle, plus the op sequence of the median call (MB_PROF_SEQ=1)."""
    import jax
    hsegs = _hlo_segs(hlo_text)
    d = f"/tmp/mkb_prof/{tag}"
    shutil.rmtree(d, ignore_errors=True)
    for _ in range(3):
        r = one(*args)
        feed(r)
    jax.block_until_ready(r)
    jax.profiler.start_trace(d)
    for _ in range(calls):
        r = one(*args)
        feed(r)
    jax.block_until_ready(r)
    jax.profiler.stop_trace()
    files = glob.glob(f"{d}/**/*.xplane.pb", recursive=True)
    if not files:
        return {"one_prof_err": "no xplane"}
    from xprof import profile_data
    pd = profile_data.ProfileData.from_serialized_xspace(open(files[0], "rb").read())
    mods, ops = [], []
    for plane in pd.planes:
        if not plane.name.startswith("/device:TPU:0") or "SparseCore" in plane.name:
            continue
        for ln in plane.lines:
            if ln.name == "XLA Modules":
                mods += [(e.start_ns, e.duration_ns) for e in ln.events]
            elif ln.name == "XLA Ops":
                ops += [(e.start_ns, e.duration_ns, e.name) for e in ln.events]
        break
    mods.sort()
    ops.sort()
    if not mods:
        return {"one_prof_err": "no modules"}
    per = []
    for ms, md in mods:
        segs, segops, iv = {}, {}, []
        for s0, du, nm in ops:
            if s0 < ms or s0 >= ms + md:
                continue
            m = re.match(r"%?([\w.\-]+)", nm)
            sg = hsegs.get(m.group(1) if m else "", "other")
            segs[sg] = segs.get(sg, 0.0) + du / 1e3
            k = f"{sg}|{_opkey(nm)}"
            segops[k] = segops.get(k, 0.0) + du / 1e3
            iv.append((s0, s0 + du, nm, sg))
        union, end = 0.0, None
        for a0, a1, _, _ in sorted(iv):
            if end is None or a0 >= end:
                union += a1 - a0
                end = a1
            elif a1 > end:
                union += a1 - end
                end = a1
        per.append((md / 1e3, segs, segops, union / 1e3, ms, iv))
    per.sort(key=lambda x: x[0])
    med = per[len(per) // 2]
    top = int(os.environ.get("MB_PROF_TOP", "14"))
    out = {"one_calls": len(per), "one_device_us": round(med[0], 1),
           "one_device_us_all": [round(x[0], 1) for x in per][:40],
           "one_busy_union_us": round(med[3], 1), "one_idle_us": round(med[0] - med[3], 1),
           "one_segs_us": {k: round(v, 2) for k, v in sorted(med[1].items())},
           "one_segops_us": {k: round(v, 2) for k, v in sorted(med[2].items(), key=lambda kv: -kv[1])[:top]}}
    seq = os.environ.get("MB_PROF_SEQ", "")
    if seq == "1" or tag.rsplit("_T", 1)[0] in seq.split(","):
        ms = med[4]
        out["one_seq"] = [f"{(a0 - ms) / 1e3:.2f} {(a1 - a0) / 1e3:.2f} {sg} {_opkey(nm)}"
                          for a0, a1, nm, sg in sorted(med[5]) if a1 - a0 >= 300][:400]
    return out


def main(argv=None):
    a = _parse(argv)
    if a.smoke:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
    from vllm_torchtpu.kernels.experimental.mkb.tools import served_env
    served_env.apply(a.env)  # before any kernel import (module-level env reads)
    import jax
    from vllm_torchtpu.kernels.experimental.mkb.tools import harness

    served_env.configure_max_free(a.env)  # served MSA_MAX_FREE + MXU_MASK
    cfg = _cfg(a)
    if cfg.shared_cn:
        from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
        mk.SHARED_CN = cfg.shared_cn
        mk._build.cache_clear()
    devs = _devices(cfg.n)
    mesh = harness.make_mesh(devs, cfg)
    print(json.dumps({"devices": [(d.id, tuple(getattr(d, "coords", ())), getattr(d, "core_on_chip", None))
                                  for d in devs], "jax": jax.__version__, "cfg": str(cfg), "env": a.env,
                      "mesh": dict(mesh.shape)}), flush=True)
    arms = [x for x in a.arms.split(",") if x]
    pairs = [tuple(p.split(":")) for p in a.pairs.split(",") if p]
    results = []
    pool = harness.Pool(mesh, cfg.seed)  # weights are T-independent: shared by every T
    for t in [int(x) for x in a.tokens.split(",") if x]:
        cmps = {}
        for arm in arms:
            try:
                rec, cmp = run_arm(arm, t, cfg, mesh, pool, a)
                cmps[arm] = cmp
                cmps.setdefault(rec["case"], cmp)  # pairs may name the case (plug-in specs contain ':')
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                rec = dict(arm=arm, t=t, err=repr(e)[:1500])
            results.append(rec)
            print("MB", json.dumps(rec), flush=True)
        for x, y in pairs:
            if x in cmps and y in cmps:
                nd = {k: int((_bits(cmps[x][k]) != _bits(cmps[y][k])).sum()) for k in cmps[x] if k in cmps[y]}
                rec = dict(pair=f"{x}:{y}", t=t, bitwise=all(v == 0 for v in nd.values()), ndiff=nd,
                           size={k: int(cmps[x][k].size) for k in nd},
                           detail={k: _diff_detail(cmps[x][k], cmps[y][k]) for k, v in nd.items() if v})
                results.append(rec)
                print("MB", json.dumps(rec), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)
    print("MB_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
