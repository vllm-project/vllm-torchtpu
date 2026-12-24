# SPDX-License-Identifier: Apache-2.0
"""decode_tap.py dumps -> solve_layout.py's input.

    python convert.py <tap dir> <label> <out.npz> [--ranks 16]

Steps are aligned on each layer's call counter (DP lockstep: call i is the same step on every rank).
"""
import argparse
import re

import numpy as np


def align(per_rank):
    """[(rows [n, E], calls)] per rank -> [steps, ranks, E] over the calls every rank still holds."""
    lo = max(c - len(r) for r, c in per_rank)
    hi = min(c for _, c in per_rank)
    if hi <= lo:
        raise SystemExit(f"no common calls: {[c for _, c in per_rank]}")
    return np.stack([r[lo - (c - len(r)) : hi - (c - len(r))] for r, c in per_rank], axis=1)


def group(zs, names):
    tabs = [align([(z[f"c/{n}"], int(z[f"calls/{n}"])) for z in zs]) for n in names]
    n = min(map(len, tabs))
    return np.stack([t[-n:] for t in tabs], axis=1).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tap")
    ap.add_argument("label")
    ap.add_argument("out")
    ap.add_argument("--ranks", type=int, default=16)
    a = ap.parse_args()
    zs = [np.load(f"{a.tap}/rank-{r}-{a.label}.npz") for r in range(a.ranks)]
    names = [k[2:] for k in zs[0].files if k.startswith("c/")]
    num = lambda n: int(re.search(r"layers\.(\d+)", n).group(1))  # noqa: E731
    out = {}
    for prefix, experts in (("", 384), ("draft_", 128)):
        sel = sorted((n for n in names if zs[0][f"c/{n}"].shape[1] == experts), key=num)
        if not sel:
            continue
        c = group(zs, sel)
        out[f"{prefix}counts"], out[f"{prefix}layers"] = c, np.array([num(n) for n in sel])
        rows = c[:, 0].sum(-1)
        print(f"{prefix or 'target_'}{c.shape} layers {out[f'{prefix}layers'].tolist()} "
              f"picks per rank per step: median {np.median(rows):.0f}, max {rows.max()}, idle {np.mean(rows == 0):.3f}")
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
