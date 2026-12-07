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
"""Byte check of the GLM DCP fold: folded decode pages against producer source pages.

Reads the ``glm_dcp_fold_digest`` JSON lines a fold start logs under
TPU_RAIDEN_GLM_DCP_FOLD_CHECK (or the ``check_every`` smoke setting) from the
prefill and decode server logs, plain or gzipped. Each record holds, for one
rank and one checked load, a 32-bit digest per interleave chunk of every page:
over every pool (``digests``) and over each pool role's pools
(``role_digests``: latent, rotary, index).

For decode DCP rank d, folded page o and chunk c = g * k + q (g = src_dcp /
dst_dcp), the fold's mapping says the bytes came from producer rank d +
dst_dcp * q, source page o // g, chunk (chunks_per_page / g) * (o % g) + k.
Every chunk whose positions all lie below the request's num_tokens is
compared, per role and over all pools; chunks past the prompt (shipped whole,
their bytes undefined) are counted apart. A copy of bytes is checked, so the
reading is equality: the exit status is 1 when any compared chunk differs or
nothing was compared.

Run: python3 -I glm_dcp_fold_check_digests.py --prefill <log>... --decode <log>...
         [--src-dcp 16] [--dst-dcp 4] [--page 256] [--interleave 4] [--out summary.json]
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator

import numpy as np

_RECORD = re.compile(r'(\{.*"event": "glm_dcp_fold_digest".*\})')


def records(paths: Iterable[str]) -> Iterator[dict]:
    """The digest records in the given logs, in file order."""
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", errors="replace") as f:
            for line in f:
                if "glm_dcp_fold_digest" not in line:
                    continue
                match = _RECORD.search(line)
                if match is None:
                    continue
                try:
                    yield json.loads(match.group(1))
                except json.JSONDecodeError:
                    continue


def _rows(text: str, pages: int, chunks: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype="<u4").reshape(-1, chunks)[
        :pages
    ]


def _digest_sets(rec: dict, chunks: int) -> dict[str, dict[int, np.ndarray]]:
    """{"all" or a role: {page ordinal: chunk digests}} of one record."""
    pages = len(rec["ordinals"])
    texts = {"all": rec["digests"], **rec.get("role_digests", {})}
    return {
        name: dict(zip(rec["ordinals"], _rows(text, pages, chunks)))
        for name, text in texts.items()
    }


def source_chunk(
    *, dcp_rank: int, page: int, chunk: int, src_dcp: int, dst_dcp: int, chunks: int
) -> tuple[int, int, int]:
    """(producer rank, source page, source chunk) of a decode rank's folded
    page and chunk under the fold's mapping."""
    fold = src_dcp // dst_dcp
    run = chunks // fold
    k, q = divmod(chunk, fold)
    j, h = divmod(page, fold)
    return dcp_rank + dst_dcp * q, j, run * h + k


def check(
    prefill: Iterable[dict],
    decode: Iterable[dict],
    *,
    src_dcp: int,
    dst_dcp: int,
    page: int,
    interleave: int,
) -> dict:
    """Compares every decode record with its producer records; returns the
    counts per digest set and the loads with a mismatch."""
    if src_dcp % dst_dcp:
        raise ValueError(f"src_dcp {src_dcp} is not a multiple of dst_dcp {dst_dcp}")
    fold = src_dcp // dst_dcp
    chunks = page // interleave
    src: dict[tuple[str, int], tuple[int, dict]] = {}
    for rec in prefill:
        if rec.get("role") == "src":
            src[(rec["req_id"], rec["tp_rank"])] = (
                int(rec["num_tokens"]),
                _digest_sets(rec, chunks),
            )
    stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)
    bad: list[dict] = []
    loads: set[str] = set()
    for rec in decode:
        if rec.get("role") != "dst":
            continue
        req, d = rec["req_id"], int(rec["dcp_rank"])
        have = [src.get((req, d + dst_dcp * q)) for q in range(fold)]
        if any(h is None for h in have):
            totals["dst_records_without_all_sources"] += 1
            continue
        num_tokens = have[0][0]
        loads.add(req)
        totals["dst_records"] += 1
        got_sets = _digest_sets(rec, chunks)
        for name, got_pages in got_sets.items():
            counts = stats[name]
            mismatched = 0
            for o, got in got_pages.items():
                for c in range(chunks):
                    rank, j, src_c = source_chunk(
                        dcp_rank=d,
                        page=int(o),
                        chunk=c,
                        src_dcp=src_dcp,
                        dst_dcp=dst_dcp,
                        chunks=chunks,
                    )
                    q = (rank - d) // dst_dcp
                    last = (
                        o * page * dst_dcp
                        + c * interleave * dst_dcp
                        + d * interleave
                        + interleave
                        - 1
                    )
                    want_pages = have[q][1].get(name)
                    if want_pages is None or j not in want_pages:
                        counts["chunks_missing_source"] += 1
                        continue
                    want = want_pages[j][src_c]
                    if last < num_tokens:
                        counts["chunks_compared"] += 1
                        if want != got[c]:
                            counts["chunks_mismatched"] += 1
                            mismatched += 1
                    else:
                        counts["chunks_past_prompt"] += 1
                        counts["chunks_past_prompt_equal"] += int(want == got[c])
            if mismatched:
                bad.append(
                    {
                        "req_id": req,
                        "dcp_rank": d,
                        "tp_rank": rec.get("tp_rank"),
                        "set": name,
                        "mismatched_chunks": mismatched,
                    }
                )
    totals["loads_checked"] = len(loads)
    totals["src_records"] = len(src)
    return {
        "geometry": {
            "src_dcp": src_dcp,
            "dst_dcp": dst_dcp,
            "page": page,
            "interleave": interleave,
        },
        "totals": dict(totals),
        "by_set": {name: dict(counts) for name, counts in sorted(stats.items())},
        "bad_loads": bad[:50],
        "bad_load_count": len(bad),
    }


def passed(summary: dict) -> bool:
    """Every compared chunk equal, and at least one chunk compared in every
    pool role and over all pools."""
    by_set = summary["by_set"]
    needed = ("all", "latent", "rotary", "index")
    return (
        summary["bad_load_count"] == 0
        and all(by_set.get(name, {}).get("chunks_compared", 0) > 0 for name in needed)
        and all(by_set[name].get("chunks_mismatched", 0) == 0 for name in needed)
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefill", nargs="+", required=True)
    ap.add_argument("--decode", nargs="+", required=True)
    ap.add_argument("--src-dcp", type=int, default=16)
    ap.add_argument("--dst-dcp", type=int, default=4)
    ap.add_argument("--page", type=int, default=256)
    ap.add_argument("--interleave", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()
    summary = check(
        records(args.prefill),
        records(args.decode),
        src_dcp=args.src_dcp,
        dst_dcp=args.dst_dcp,
        page=args.page,
        interleave=args.interleave,
    )
    summary["passed"] = passed(summary)
    print(json.dumps(summary, indent=1, sort_keys=True))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
