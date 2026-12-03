#!/usr/bin/env python3
"""Byte check of the GLM DCP identity transfer: decode token rows against the
producer's.

Reads the ``glm_copy_digest`` JSON lines a start logs under
TPU_RAIDEN_GLM_COPY_CHECK from the prefill and decode server logs, plain or
gzipped. Each record holds, for one TP rank and one checked load, a 32-bit
digest of every token's row of every page, per pool role (latent, rotary,
index), with the request page each row of digests belongs to (``ordinals``).

The identity transfer copies producer TP rank r's request page o whole into
decode TP rank r's page o, so the decode record of (request, rank r) is
compared with the producer record of the same request and rank, page by page
and slot by slot. Slot s of page o on DCP rank d holds sequence position
o * P * N + (s // I) * N * I + d * I + s % I (page P, DCP size N, interleave
I). Every token below the request's num_tokens is compared in every role;
tokens past it (shipped whole, their bytes undefined) are counted apart. A
copy of bytes is checked, so the reading is equality: the exit status is 1
when any compared token differs, a role compared nothing, or the peers'
geometry or pool counts differ.

Run: python3 -I glm_copy_check_digests.py --prefill <log>... --decode <log>...
         [--out summary.json]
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

EVENT = "glm_copy_digest"
ROLES = ("latent", "rotary", "index")
_RECORD = re.compile(r'(\{.*"event": "glm_copy_digest".*\})')
_GEOMETRY = ("dcp_size", "interleave", "page_tokens")


def records(paths: Iterable[str]) -> Iterator[dict]:
    """The digest records in the given logs, in file order."""
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", errors="replace") as f:
            for line in f:
                if EVENT not in line:
                    continue
                match = _RECORD.search(line)
                if match is None:
                    continue
                try:
                    yield json.loads(match.group(1))
                except json.JSONDecodeError:
                    continue


def _rows(text: str, pages: int, page_tokens: int) -> np.ndarray:
    rows = np.frombuffer(base64.b64decode(text), dtype="<u4")
    return rows.reshape(-1, page_tokens)[:pages]


def _pages(rec: dict) -> dict[str, dict[int, np.ndarray]]:
    """{role: {request page: token digests}} of one record."""
    pages = len(rec["ordinals"])
    return {
        role: dict(
            zip(
                (int(o) for o in rec["ordinals"]),
                _rows(text, pages, int(rec["page_tokens"])),
            )
        )
        for role, text in rec["digests"].items()
    }


def positions(
    *, page: int, dcp_rank: int, dcp_size: int, interleave: int, page_tokens: int
) -> np.ndarray:
    """Sequence positions of a DCP rank's slots on one request page."""
    slots = np.arange(page_tokens, dtype=np.int64)
    return (
        page * page_tokens * dcp_size
        + (slots // interleave) * dcp_size * interleave
        + dcp_rank * interleave
        + slots % interleave
    )


def check(prefill: Iterable[dict], decode: Iterable[dict]) -> dict:
    """Compares every decode record with its producer record; returns the
    counts per role and the records with a mismatch."""
    totals: dict[str, int] = defaultdict(int)
    src: dict[tuple[str, int], dict] = {}
    for rec in prefill:
        if rec.get("side") != "src":
            continue
        key = (rec["req_id"], int(rec["tp_rank"]))
        if key in src:
            totals["src_duplicates"] += 1
            continue
        src[key] = rec
    stats: dict[str, dict[str, int]] = {role: defaultdict(int) for role in ROLES}
    bad: list[dict] = []
    loads: set[str] = set()
    seen_dst: set[tuple[str, int]] = set()
    for rec in decode:
        if rec.get("side") != "dst":
            continue
        key = (rec["req_id"], int(rec["tp_rank"]))
        if key in seen_dst:
            totals["dst_duplicates"] += 1
            continue
        seen_dst.add(key)
        have = src.get(key)
        if have is None:
            totals["dst_records_without_source"] += 1
            continue
        totals["dst_records"] += 1
        if any(int(rec[k]) != int(have[k]) for k in _GEOMETRY) or int(
            rec["dcp_rank"]
        ) != int(have["dcp_rank"]):
            totals["geometry_mismatches"] += 1
            bad.append({"req_id": key[0], "tp_rank": key[1], "geometry": True})
            continue
        if rec.get("pools") != have.get("pools"):
            totals["pool_count_mismatches"] += 1
            bad.append(
                {
                    "req_id": key[0],
                    "tp_rank": key[1],
                    "pools": {"src": have.get("pools"), "dst": rec.get("pools")},
                }
            )
            continue
        num_tokens = int(have["num_tokens"])
        if int(rec["num_tokens"]) != num_tokens:
            totals["num_tokens_mismatches"] += 1
        loads.add(key[0])
        geometry = {k: int(rec[k]) for k in _GEOMETRY}
        got_pages, want_pages = _pages(rec), _pages(have)
        for role in ROLES:
            counts = stats[role]
            got_role = got_pages.get(role)
            want_role = want_pages.get(role)
            if got_role is None or want_role is None:
                counts["records_without_role"] += 1
                continue
            mismatched: list[int] = []
            for page, got in got_role.items():
                want = want_role.get(page)
                if want is None:
                    counts["pages_missing_source"] += 1
                    continue
                pos = positions(page=page, dcp_rank=int(rec["dcp_rank"]), **geometry)
                live = pos < num_tokens
                equal = got == want
                counts["tokens_compared"] += int(live.sum())
                counts["tokens_mismatched"] += int((live & ~equal).sum())
                counts["tokens_past_prompt"] += int((~live).sum())
                counts["tokens_past_prompt_equal"] += int((~live & equal).sum())
                mismatched.extend(int(p) for p in pos[live & ~equal])
            if mismatched:
                bad.append(
                    {
                        "req_id": key[0],
                        "tp_rank": key[1],
                        "role": role,
                        "mismatched_tokens": len(mismatched),
                        "first_positions": sorted(mismatched)[:16],
                    }
                )
    totals["loads_checked"] = len(loads)
    totals["src_records"] = len(src)
    return {
        "totals": dict(totals),
        "by_role": {role: dict(counts) for role, counts in stats.items()},
        "bad_records": bad[:50],
        "bad_record_count": len(bad),
    }


def passed(summary: dict) -> bool:
    """Every compared token equal in every role, at least one token compared
    in each role, and no record with differing geometry or pool counts."""
    by_role = summary["by_role"]
    return summary["bad_record_count"] == 0 and all(
        by_role[role].get("tokens_compared", 0) > 0
        and by_role[role].get("tokens_mismatched", 0) == 0
        for role in ROLES
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefill", nargs="+", required=True)
    ap.add_argument("--decode", nargs="+", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    summary = check(records(args.prefill), records(args.decode))
    summary["passed"] = passed(summary)
    print(json.dumps(summary, indent=1, sort_keys=True))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
