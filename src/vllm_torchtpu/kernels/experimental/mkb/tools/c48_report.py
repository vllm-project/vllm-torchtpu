# SPDX-License-Identifier: Apache-2.0
"""Tables of a c48attn microbench run (mb.py JSON of the cases_dcp4 arms and pieces): per-layer chain times,
exposed communication per bucket, the per-step piece split, the pair / fusion / early-q effects and the bitwise
pairs. Reads JSON only (no trace parsing).

    python -m vllm_torchtpu.kernels.experimental.mkb.tools.c48_report mb.json [mb_pieces.json] > report.md
"""

import json
import sys

# exposed-comm rows: (label, local arm, base arm, standalone pieces summed)
EXPOSED = (
    ("AG q", "served_heads_local_agq", "served_heads", ("piece_ag_q",)),
    ("AG candidates", "served_heads_local_agcand", "served_heads", ("piece_ag_cand",)),
    ("RS merge (LSE AG + RS)", "served_heads_local_rs", "served_heads", ("piece_ag_lse", "piece_rs")),
    ("AG K/V/index_q (gather_group_kv)", "served_heads_local_agkv", "served_heads", ("piece_gather_kv",)),
    ("all of the above", "served_heads_local_all", "served_heads",
     ("piece_ag_q", "piece_ag_cand", "piece_ag_lse", "piece_rs", "piece_gather_kv")),
    ("a2a merge (2 all-to-all), pair-off a2a twin", "served_heads_nopair_a2a_local_a2a", "served_heads_nopair_a2a",
     ("piece_a2a",)),
    ("all, pair-off a2a twin", "served_heads_nopair_a2a_local_all", "served_heads_nopair_a2a",
     ("piece_ag_q", "piece_ag_cand", "piece_a2a", "piece_gather_kv")),
)
EFFECTS = (
    ("pair effect (served_heads - served_heads_nopair)", "served_heads", "served_heads_nopair"),
    ("RS vs a2a merge, pair off (nopair - nopair_a2a)", "served_heads_nopair", "served_heads_nopair_a2a"),
    ("fusion, chain (nopair_a2a - fused4_idx)", "served_heads_nopair_a2a", "fused4_idx"),
    ("fusion vs served-merge twin (nopair - fused4_idx)", "served_heads_nopair", "fused4_idx"),
    ("served chain vs fused4_idx (served_heads - fused4_idx)", "served_heads", "fused4_idx"),
    ("early q gather (served_heads - served_heads_earlyq)", "served_heads", "served_heads_earlyq"),
    ("fusion, core (served_core_nopair_a2a - fused4)", "served_core_nopair_a2a", "fused4"),
    ("served core vs fused4 (served_core - fused4)", "served_core", "fused4"),
)


def _load(paths):
    arms, pairs = {}, []
    for p in paths:
        for r in json.load(open(p)):
            if "pair" in r:
                pairs.append(r)
            elif "err" not in r:
                arms[(r["case"], r["t"])] = r
            else:
                arms[(r["arm"].rpartition(":")[2], r["t"])] = r
    return arms, pairs


def _per_layer(r):
    if not r or "device_us" not in r:
        return None
    return r["device_us"] / (r.get("layers") or 1)


def _f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:])
    arms, pairs = _load(paths)
    ts = sorted({t for _, t in arms})
    names = sorted({n for n, _ in arms})
    out = ["# c48attn microbench tables", "", "device_us = chain slope per call; per layer = / layers (chain arms "
           "run `layers` layers per call). prof columns from the profiler when present.", ""]
    out += ["## Per-layer device time (us)", "", "| case | " + " | ".join(f"T{t}" for t in ts) + " |",
            "|---|" + "---|" * len(ts)]
    for n in names:
        row = []
        for t in ts:
            r = arms.get((n, t))
            row.append("ERR" if r and "err" in r else _f(_per_layer(r), 2))
        out.append(f"| {n} | " + " | ".join(row) + " |")
    out += ["", "## Exposed communication per bucket (us per layer)", "",
            "exposed = served chain - the same chain with that collective as a local no-comm stand-in (same "
            "shape / dtype); standalone = the collective's own piece; hidden = standalone - exposed. % of the "
            "served chain per layer.", "",
            "| collective | " + " | ".join(f"T{t} exposed / standalone (% chain)" for t in ts) + " |",
            "|---|" + "---|" * len(ts)]
    for label, local, base, pieces in EXPOSED:
        row = []
        for t in ts:
            b, l = _per_layer(arms.get((base, t))), _per_layer(arms.get((local, t)))
            st = [_per_layer(arms.get((p, t))) for p in pieces]
            stand = None if any(x is None for x in st) else sum(st)
            exp = None if b is None or l is None else b - l
            pct = None if exp is None or not b else 100 * exp / b
            row.append(f"{_f(exp, 2)} / {_f(stand, 2)} ({_f(pct)}%)")
        out.append(f"| {label} | " + " | ".join(row) + " |")
    out += ["", "## Effects (us per layer, a - b)", "", "| effect | " + " | ".join(f"T{t}" for t in ts) + " |",
            "|---|" + "---|" * len(ts)]
    for label, a, b in EFFECTS:
        row = []
        for t in ts:
            x, y = _per_layer(arms.get((a, t))), _per_layer(arms.get((b, t)))
            row.append(_f(None if x is None or y is None else x - y, 2))
        out.append(f"| {label} | " + " | ".join(row) + " |")
    row = []
    for t in ts:
        a, b, c = (_per_layer(arms.get((p, t))) for p in ("piece_indexer", "piece_ag_q", "piece_indexer_agq"))
        row.append(_f(None if None in (a, b, c) else a + b - c, 2))
    out.append("| q-AG / indexer overlap (piece_indexer + piece_ag_q - piece_indexer_agq) | " + " | ".join(row) + " |")
    out += ["", "## Profiler split (us per call, per layer for chain arms)", ""]
    for n in names:
        for t in ts:
            r = arms.get((n, t)) or {}
            ops = r.get("prof_ops_us_per_layer") or r.get("prof_ops_us")
            if ops:
                out.append(f"- {n} T{t}: device {r.get('prof_device_us')} cat {r.get('prof_cat_us')} ops "
                           + ", ".join(f"{k} {v}" for k, v in list(ops.items())[:12]))
    out += ["", "## Bodies (what each arm ran)", ""]
    for n in names:
        r = next((arms.get((n, t)) for t in ts if (arms.get((n, t)) or {}).get("body")), None)
        if r:
            b = r["body"]
            out.append(f"- {n}: decode_opt={b.get('decode_opt')!r} pair_loop={b.get('pair_loop_traced')} "
                       f"merge={b.get('merge')} fused4={b.get('fused4_engaged')} local={b.get('local', {})} "
                       f"q_gathered={b.get('calls', {}).get('dcp_attend_q_gathered', 0)}")
    out += ["", "## Pairs", ""]
    for p in pairs:
        det = {k: {kk: v[kk] for kk in ("maxabs", "rows") if kk in v} for k, v in p.get("detail", {}).items()}
        out.append(f"- {p['pair']} T{p['t']}: bitwise={p['bitwise']} ndiff={p['ndiff']} {det}")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
