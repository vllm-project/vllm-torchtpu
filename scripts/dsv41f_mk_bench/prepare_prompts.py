# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the decode benchmark prompts: distinct real-text token-ID prompts of
8K, 128K and 256K tokens from LongBench-v2 contexts.

Each 8K and 128K prompt is BOS + a window of one document's tokens. The 128K
set takes non-overlapping windows from the documents with enough tokens; the
8K set uses only documents the 128K set does not, so no two prompts share a
prefix. A 256K prompt joins two consecutive 128K prompts (one BOS), so prompts
are distinct within a set but a 256K prompt starts with a 128K one.

    python prepare_prompts.py --dataset-dir DIR --tokenizer MODEL_DIR --out-dir OUT

DIR holds the parquet files of recursal/longbench-v2 (data/*/*.parquet).
Writes OUT/prompts-{8k,128k,256k}.json.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

COUNT = 64
SHORT, LONG = 8192, 131072


def load_documents(dataset_dir: Path, tok):
    files = sorted(dataset_dir.glob("data/*/*.parquet"))
    docs = []
    for f in files:
        docs += pq.read_table(f, columns=["_id", "domain", "context"]).to_pylist()
    docs.sort(key=lambda d: d["_id"])
    encoded, seen = [], set()
    for d in docs:
        # 2M characters hold several 128K-token windows.
        ids = tok.encode(d["context"][:2_000_000], add_special_tokens=False)
        # Several questions share one context: keep it once.
        if tuple(ids[:256]) in seen:
            continue
        seen.add(tuple(ids[:256]))
        encoded.append((d["_id"], d["domain"], ids))
    return encoded


def round_robin(encoded, keep):
    """Documents in domain round-robin order, so each set mixes content types."""
    by_domain: dict[str, list] = {}
    for e in encoded:
        if keep(e):
            by_domain.setdefault(e[1], []).append(e)
    queues = [by_domain[k] for k in sorted(by_domain)]
    while any(queues):
        for q in queues:
            if q:
                yield q.pop(0)


def build(encoded, bos):
    body_long, body_short = LONG - 1, SHORT - 1
    long_rows, used = [], set()
    for e in round_robin(encoded, lambda e: len(e[2]) >= body_long):
        if len(long_rows) == COUNT:
            break
        long_rows.append([bos] + e[2][:body_long])
        used.add(e[0])
    # Further non-overlapping windows from the longest documents.
    longest = sorted(
        (e for e in encoded if len(e[2]) >= 2 * body_long), key=lambda e: -len(e[2])
    )
    k = 1
    while len(long_rows) < COUNT:
        progressed = False
        for e in longest:
            off = k * body_long
            if off + body_long > len(e[2]) or len(long_rows) == COUNT:
                continue
            long_rows.append([bos] + e[2][off : off + body_long])
            progressed = True
        if not progressed:
            break
        k += 1
    short_rows = []
    for e in round_robin(
        encoded, lambda e: len(e[2]) >= body_short and e[0] not in used
    ):
        if len(short_rows) == COUNT:
            break
        short_rows.append([bos] + e[2][:body_short])
    if len(long_rows) < COUNT or len(short_rows) < COUNT:
        raise SystemExit(
            f"dataset too small: {len(long_rows)} 128K and {len(short_rows)} 8K "
            f"windows, need {COUNT} each"
        )
    joined = [
        [bos] + long_rows[2 * i][1:] + long_rows[2 * i + 1][1:]
        for i in range(COUNT // 2)
    ]
    return {"8k": short_rows, "128k": long_rows, "256k": joined}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    bos = tok.bos_token_id if tok.bos_token_id is not None else 0
    sets = build(load_documents(args.dataset_dir, tok), bos)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        assert len({tuple(r[1:257]) for r in rows}) == len(rows), (
            f"{name}: shared prefix"
        )
        path = args.out_dir / f"prompts-{name}.json"
        path.write_text(json.dumps({"prompts": rows}))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{path}: {len(rows)} prompts x {len(rows[0])} tokens, sha256 {digest}")


if __name__ == "__main__":
    main()
