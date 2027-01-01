#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-op XProf + PJRT analyzer for the prefill profiles a q38pb-prefill job captures.

Computes exact non-overlapping self-time per XLA Op on /device:TPU:0 (and /device:TPU:1)
for every captured forward step, grouped into 8 buckets:
  attention, GDN, routed experts, shared expert, dense projections,
  PCP/EP collectives, PP hand-off, other.
"""

import glob
import gzip
import json
import os
import re
import sys
from collections import defaultdict

# --- Zero-dependency XSpace protobuf wire parser for /device:TPU:* planes ---


def _read_varint(buf, pos):
    b = buf[pos]
    if b < 0x80:
        return b, pos + 1
    val = b & 0x7F
    shift = 7
    pos += 1
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if b < 0x80:
            return val, pos
        shift += 7


def _iter_fields(buf, start, end):
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_no = tag >> 3
        wire = tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field_no, wire, val
        elif wire == 1:
            yield field_no, wire, (pos, pos + 8)
            pos += 8
        elif wire == 2:
            n, pos = _read_varint(buf, pos)
            yield field_no, wire, (pos, pos + n)
            pos += n
        elif wire == 5:
            yield field_no, wire, (pos, pos + 4)
            pos += 4
        else:
            raise ValueError(f"Unsupported wire {wire}")


def _parse_stat_meta_entry(buf, start, end):
    key, name = 0, ""
    for fn, w, v in _iter_fields(buf, start, end):
        if fn == 1 and w == 0:
            key = v
        elif fn == 2 and w == 2:
            for sfn, sw, sv in _iter_fields(buf, v[0], v[1]):
                if sfn == 2 and sw == 2:
                    name = bytes(buf[sv[0] : sv[1]]).decode("utf-8", "replace")
    return key, name


def _parse_xstat(buf, start, end):
    mid, val = 0, None
    for fn, w, v in _iter_fields(buf, start, end):
        if fn == 1 and w == 0:
            mid = v
        elif fn == 5 and w == 2:
            val = bytes(buf[v[0] : v[1]]).decode("utf-8", "replace")
        elif fn == 7 and w == 0:
            val = ("ref", v)
        elif fn in (3, 4) and w == 0:
            val = v
    return mid, val


def _parse_event_meta_full(buf, start, end):
    key, name, disp, stats = 0, "", "", {}
    for fn, w, v in _iter_fields(buf, start, end):
        if fn == 1 and w == 0:
            key = v
        elif fn == 2 and w == 2:
            for efn, ew, ev in _iter_fields(buf, v[0], v[1]):
                if efn == 2 and ew == 2:
                    name = bytes(buf[ev[0] : ev[1]]).decode("utf-8", "replace")
                elif efn == 4 and ew == 2:
                    disp = bytes(buf[ev[0] : ev[1]]).decode("utf-8", "replace")
                elif efn == 5 and ew == 2:
                    smid, sval = _parse_xstat(buf, ev[0], ev[1])
                    stats[smid] = sval
    return key, name, disp, stats


def _parse_xevent(buf, start, end):
    mid = off = dur = 0
    for fn, w, v in _iter_fields(buf, start, end):
        if fn == 1 and w == 0:
            mid = v
        elif fn == 2 and w == 0:
            off = v
        elif fn == 3 and w == 0:
            dur = v
    return (off, dur, mid)


def _parse_xline(buf, start, end, wanted_lines):
    name = disp = ""
    ts_ns = 0
    ev_spans = []
    for fn, w, v in _iter_fields(buf, start, end):
        if fn == 2 and w == 2:
            name = bytes(buf[v[0] : v[1]]).decode("utf-8", "replace")
        elif fn == 11 and w == 2:
            disp = bytes(buf[v[0] : v[1]]).decode("utf-8", "replace")
        elif fn == 3 and w == 0:
            ts_ns = v
        elif fn == 4 and w == 2:
            ev_spans.append(v)
    eff = name or disp
    if wanted_lines is not None and eff not in wanted_lines:
        return eff, ts_ns, None
    return eff, ts_ns, [_parse_xevent(buf, s, e) for s, e in ev_spans]


def load_tpu_plane(
    path,
    plane_name="/device:TPU:0",
    wanted_lines=("XLA Modules", "XLA Ops", "Async XLA Ops"),
):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        data = f.read()
    buf = memoryview(data)
    wset = set(wanted_lines)
    for fn, w, v in _iter_fields(buf, 0, len(buf)):
        if fn != 1 or w != 2:
            continue
        ps, pe = v
        pname = ""
        line_spans, emeta_spans, smeta_spans = [], [], []
        for pfn, pw, pv in _iter_fields(buf, ps, pe):
            if pfn == 2 and pw == 2:
                pname = bytes(buf[pv[0] : pv[1]]).decode("utf-8", "replace")
            elif pfn == 3 and pw == 2:
                line_spans.append(pv)
            elif pfn == 4 and pw == 2:
                emeta_spans.append(pv)
            elif pfn == 5 and pw == 2:
                smeta_spans.append(pv)
        if pname != plane_name:
            continue
        smeta = dict(_parse_stat_meta_entry(buf, ss, se) for ss, se in smeta_spans)
        emeta = {}
        for ms, me in emeta_spans:
            k, nm, dn, st = _parse_event_meta_full(buf, ms, me)
            st_named = {}
            for sk, sv in st.items():
                sn = smeta.get(sk, str(sk))
                if isinstance(sv, tuple) and sv[0] == "ref":
                    sv = smeta.get(sv[1], str(sv[1]))
                st_named[sn] = sv
            emeta[k] = (nm, dn, st_named)
        lines = {}
        for ls, le in line_spans:
            ln, ts_ns, evs = _parse_xline(buf, ls, le, wset)
            if evs is not None:
                lines[ln] = (ts_ns, evs)
        return emeta, lines
    raise RuntimeError(f"{plane_name} not found in {path}")


def norm_op_base(raw):
    n = raw.split(" = ")[0].lstrip("%")
    n = re.sub(r"\.\d+(\.cloned(\.\d+)?)?(\.(lhs_ref|rhs_ref|clone))?", "", n)
    n = re.sub(r"\.\d+$", "", n)
    return n


BUCKET_ORDER = [
    "attention",
    "GDN",
    "routed experts",
    "shared expert",
    "dense projections",
    "PCP/EP collectives",
    "PP hand-off",
    "other",
]


def compute_self_times(emeta, mops):
    """Exact non-overlapping self-time per op with upward + downward while context."""
    ev = sorted(mops, key=lambda x: (x[0], -(x[0] + x[1])))
    # Pass 1: build tree parent pointers and child coverage
    n = len(ev)
    parent = [-1] * n
    child_cov = [0] * n
    child_tfs = [defaultdict(int) for _ in range(n)]
    stack = []  # indices into ev
    for i, (s, d, mid) in enumerate(ev):
        while stack and (ev[stack[-1]][0] + ev[stack[-1]][1]) <= s:
            pi = stack.pop()
            ps, pd, pmid = ev[pi]
            pe = ps + pd
            if stack:
                gi = stack[-1]
                gs, gd, _ = ev[gi]
                ov = max(0, min(gs + gd, pe) - max(gs, ps))
                child_cov[gi] += ov
                ptf = emeta[pmid][2].get("tf_op", "")
                if ptf and (
                    "layers." in ptf or "embed_tokens" in ptf or "lm_head" in ptf
                ):
                    child_tfs[gi][ptf] += pd
                for k, v in child_tfs[pi].items():
                    child_tfs[gi][k] += v
        if stack:
            parent[i] = stack[-1]
        stack.append(i)
    while stack:
        pi = stack.pop()
        ps, pd, pmid = ev[pi]
        pe = ps + pd
        if stack:
            gi = stack[-1]
            gs, gd, _ = ev[gi]
            ov = max(0, min(gs + gd, pe) - max(gs, ps))
            child_cov[gi] += ov
            ptf = emeta[pmid][2].get("tf_op", "")
            if ptf and ("layers." in ptf or "embed_tokens" in ptf or "lm_head" in ptf):
                child_tfs[gi][ptf] += pd
            for k, v in child_tfs[pi].items():
                child_tfs[gi][k] += v

    # Pass 2: resolve effective tf_op (own -> child dominant -> enclosing ancestor
    # dominant)
    eff_tf = [""] * n
    for i in range(n):
        tf = emeta[ev[i][2]][2].get("tf_op", "")
        if tf and (
            "layers." in tf or "embed_tokens" in tf or "lm_head" in tf or "model[" in tf
        ):
            eff_tf[i] = tf
        elif child_tfs[i]:
            eff_tf[i] = max(child_tfs[i].items(), key=lambda x: x[1])[0]
        elif parent[i] != -1 and eff_tf[parent[i]]:
            eff_tf[i] = eff_tf[parent[i]]
        else:
            eff_tf[i] = tf

    out = []
    for i, (s, d, mid) in enumerate(ev):
        self_ps = max(0, d - child_cov[i])
        out.append((s, d, self_ps, mid, eff_tf[i]))
    return out


def classify_op(nm, cat, eff_tf):
    base = norm_op_base(nm)
    low_nm = nm.lower()
    low_tf = eff_tf.lower()
    low_cat = cat.lower()

    # 1. Explicit PP hand-off (if inside XLA)
    if any(
        k in low_tf
        for k in (
            "pipeline_send",
            "pipeline_recv",
            "pp_send",
            "pp_recv",
            "send_intermediate",
            "recv_intermediate",
        )
    ):
        return "PP hand-off"

    # 2. PCP/EP/TP collectives (explicit XLA collective ops)
    if low_cat in (
        "ragged-all-to-all",
        "all-to-all",
        "all-gather",
        "reduce-scatter",
        "all-reduce",
        "collective-permute",
    ) or any(
        base.startswith(p)
        for p in (
            "ragged-all-to-all",
            "all-to-all",
            "all_to_all",
            "all-gather",
            "all_gather",
            "reduce-scatter",
            "reduce_scatter",
            "all-reduce",
            "all_reduce",
            "collective-permute",
        )
    ):
        return "PCP/EP collectives"

    # 3. Shared expert (router gate[TpuGateLinear] in overlap closure belongs to routed
    #    experts)
    if "gate[tpugatelinear]" in low_tf:
        return "routed experts"
    if (
        "shared_expert" in low_tf
        or "sharedexperts" in low_tf
        or "qwen2moemlp" in low_tf
    ):
        return "shared expert"

    # 4. Routed experts (fused EP MoE kernel, slab scatter/gather, combine, router gate)
    if (
        "experts[" in low_tf
        or "adaptive_fused_moe" in low_nm
        or "moe_v2_combine" in low_nm
        or "gmm" in low_nm
        or ("mlp[" in low_tf and "/gate[" in low_tf)
        or "sparsemoeblock" in low_tf
    ):
        return "routed experts"

    # 5. Dense projections (standalone FP8/BF16 linear projections)
    if any(
        p in low_tf
        for p in ("qkv_proj", "o_proj", "in_proj_qkvz", "in_proj_ba", "out_proj")
    ):
        return "dense projections"

    # 6. Attention
    if (
        "self_attn[" in low_tf
        or "pcp_streaming_attention" in low_nm
        or "pcp_write_captured_kv" in low_nm
        or "rpa_" in low_nm
    ):
        return "attention"

    # 7. GDN
    if "linear_attn[" in low_tf or "gateddeltanet" in low_tf or "gdn" in low_nm:
        return "GDN"

    return "other"


def norm_base_group(nm):
    b = norm_op_base(nm)
    if b.startswith("fused_pcp_qkvz_projection_gdn_per_seq"):
        return "fused_pcp_qkvz_projection_gdn_per_seq"
    return b


def infer_tokens(emeta, mops, pcp_size, ep_size):
    """Infer attn_local_T (T_global/PCP), moe_local_T (T_global/EP), and global_T."""
    attn_local_t = None
    moe_local_t = None
    for _, _, mid in mops:
        nm = emeta[mid][0]
        if moe_local_t is None:
            m = re.search(r"moe_v2_combine_t(\d+)_k\d+", nm)
            if m:
                moe_local_t = int(m.group(1))
        if attn_local_t is None:
            m = re.search(
                r"pcp_streaming_attention_history_output[^=]+=\s*\w+\[(\d+),", nm
            )
            if m:
                attn_local_t = int(m.group(1))
        if attn_local_t is not None and moe_local_t is not None:
            break
    global_t = None
    if moe_local_t is not None:
        global_t = moe_local_t * ep_size
    elif attn_local_t is not None:
        global_t = attn_local_t * pcp_size
    return attn_local_t, moe_local_t, global_t


def analyze_xplane(path, pcp_size, ep_size, plane_name="/device:TPU:0"):
    emeta, lines = load_tpu_plane(path, plane_name)
    mods = sorted(lines.get("XLA Modules", (0, []))[1])
    ops = sorted(lines.get("XLA Ops", (0, []))[1])

    mod_reports = []
    for idx, (moff, mdur, mmid) in enumerate(mods):
        mname = emeta[mmid][0]
        mops = [(o, d, m) for o, d, m in ops if moff <= o < moff + mdur]
        st_ops = compute_self_times(emeta, mops)
        buckets = {k: 0 for k in BUCKET_ORDER}
        sub_by_bucket = {k: defaultdict(lambda: [0, 0, ""]) for k in BUCKET_ORDER}
        for s, dur, sps, mid, eff_tf in st_ops:
            nm, _, st = emeta[mid]
            cat = st.get("hlo_category", "")
            bk = classify_op(nm, cat, eff_tf)
            buckets[bk] += sps
            bbase = norm_base_group(nm)
            tf_norm = re.sub(r"layers\.\d+", "layers.*", eff_tf)
            tf_norm = re.sub(
                r"pallas_gdn_attention_pooled_pcp_fused_model_layers_\d+_linear_attn",
                "pallas_gdn_..._layers_*_linear_attn",
                tf_norm,
            )
            tf_short = "/".join(tf_norm.split("/")[:4])
            rec = sub_by_bucket[bk][(bbase, cat, tf_short)]
            rec[0] += sps
            rec[1] += 1
            if not rec[2]:
                rec[2] = nm[:160]

        attn_local_t, moe_local_t, global_t = infer_tokens(
            emeta, mops, pcp_size, ep_size
        )
        sum_self_ms = sum(buckets.values()) / 1e9
        wall_ms = mdur / 1e9

        top_sub = {}
        for bk in BUCKET_ORDER:
            entries = sorted(sub_by_bucket[bk].items(), key=lambda x: -x[1][0])[:10]
            top_sub[bk] = [
                {
                    "base": k[0],
                    "cat": k[1],
                    "tf": k[2],
                    "self_ms": round(v[0] / 1e9, 4),
                    "count": v[1],
                    "example": v[2],
                }
                for k, v in entries
                if v[0] / 1e9 >= 0.05
            ]

        mod_reports.append(
            {
                "idx": idx,
                "module": mname,
                "off_ms": round(moff / 1e9, 3),
                "wall_ms": round(wall_ms, 3),
                "sum_self_ms": round(sum_self_ms, 3),
                "n_ops": len(mops),
                "attn_local_tokens": attn_local_t,
                "moe_local_tokens": moe_local_t,
                "global_tokens": global_t,
                "buckets_ms": {k: round(buckets[k] / 1e9, 4) for k in BUCKET_ORDER},
                "top_ops_by_bucket": top_sub,
            }
        )

    # Compute inter-module gaps between main forward modules (>10ms)
    fwd_mods = [m for m in mod_reports if m["wall_ms"] >= 10.0]
    gaps = []
    for i in range(1, len(fwd_mods)):
        prev_end = fwd_mods[i - 1]["off_ms"] + fwd_mods[i - 1]["wall_ms"]
        gaps.append(round(fwd_mods[i]["off_ms"] - prev_end, 3))

    return {
        "file": os.path.basename(path),
        "plane": plane_name,
        "total_modules": len(mod_reports),
        "forward_modules": fwd_mods,
        "all_modules_summary": [
            {
                "idx": m["idx"],
                "module": m["module"],
                "off_ms": m["off_ms"],
                "wall_ms": m["wall_ms"],
                "attn_local_tokens": m["attn_local_tokens"],
                "moe_local_tokens": m["moe_local_tokens"],
                "global_tokens": m["global_tokens"],
            }
            for m in mod_reports
        ],
        "inter_fwd_gaps_ms": gaps,
    }


def main():
    if len(sys.argv) < 5:
        print("Usage: xspace_parse.py <arm_dir> <pcp_size> <ep_size> <out_json>")
        sys.exit(1)
    arm_dir = sys.argv[1]
    pcp_size = int(sys.argv[2])
    ep_size = int(sys.argv[3])
    out_json = sys.argv[4]

    if os.path.isfile(arm_dir):
        rank0_path = arm_dir
        rank2_paths = []
    else:
        xplanes = sorted(
            glob.glob(
                os.path.join(
                    arm_dir, "results/xprof/plugins/profile/*/rank0_*.xplane.pb*"
                )
            )
        )
        if not xplanes:
            raise RuntimeError(f"No rank0 xplane found under {arm_dir}")
        rank0_path = xplanes[0]
        rank2_paths = sorted(
            glob.glob(
                os.path.join(
                    arm_dir, "results/xprof/plugins/profile/*/rank2_*.xplane.pb*"
                )
            )
        )
    rep0 = analyze_xplane(rank0_path, pcp_size, ep_size, "/device:TPU:0")
    rep1 = analyze_xplane(rank0_path, pcp_size, ep_size, "/device:TPU:1")
    rep2 = (
        analyze_xplane(rank2_paths[0], pcp_size, ep_size, "/device:TPU:0")
        if rank2_paths
        else None
    )

    result = {
        "arm_dir": arm_dir,
        "pcp_size": pcp_size,
        "ep_size": ep_size,
        "rank0_tpu0": rep0,
        "rank0_tpu1": rep1,
        "rank2_tpu0": rep2,
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Wrote {out_json}")
    for label, rep in [
        ("rank0 /device:TPU:0", rep0),
        ("rank0 /device:TPU:1", rep1),
        ("rank2 /device:TPU:0", rep2),
    ]:
        if rep is None:
            continue
        print(f"\n=== {label} ({rep['file']}) ===")
        for m in rep["forward_modules"]:
            print(
                f"  mod[{m['idx']:2d}] {m['module']} attn_T={m['attn_local_tokens']} "
                f"moe_T={m['moe_local_tokens']} global_T={m['global_tokens']} "
                f"wall={m['wall_ms']:.3f}ms sum_self={m['sum_self_ms']:.3f}ms"
            )
            for bk in BUCKET_ORDER:
                v = m["buckets_ms"][bk]
                pct = 100.0 * v / m["wall_ms"] if m["wall_ms"] else 0.0
                print(f"    {bk:20s}: {v:8.3f} ms ({pct:5.2f}%)")
            if label == "rank0 /device:TPU:0":
                for bk in (
                    "attention",
                    "GDN",
                    "routed experts",
                    "shared expert",
                    "dense projections",
                    "PCP/EP collectives",
                    "other",
                ):
                    top5 = m["top_ops_by_bucket"][bk][:5]
                    if top5:
                        s = "; ".join(
                            f"{e['base'][:38]}={e['self_ms']:.2f}ms(x{e['count']})"
                            for e in top5
                        )
                        print(f"      [{bk}] {s}")


if __name__ == "__main__":
    main()
