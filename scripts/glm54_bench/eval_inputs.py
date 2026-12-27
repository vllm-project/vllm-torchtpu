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
"""Build the offline accuracy bundle from local JSONL, CSV and parquet splits.

The CLI reads raw files from INPUTS and writes a fresh gzip package OUTPUT.
Install duckdb for the parquet reader. Supply --hashes with SHA-256 digests as
a JSON mapping from input filename to digest. No references are sent to chat.
"""

import argparse
import csv
import gzip
import hashlib
import json
import random
import string
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path


def item(key: str | int, question: str, gold: str, subject: str = "") -> dict:
    return dict(id=str(key), question=question, gold=gold, subject=subject)


def choices(question: str, options: list[str]) -> str:
    return (
        question.strip()
        + "\n"
        + "\n".join(
            f"{k}) {v.strip()}" for k, v in zip(string.ascii_uppercase, options)
        )
    )


def science(rows: Iterable[dict]) -> list[dict]:
    # Same first permutation pass as openai/simple-evals gpqa_eval.py.
    rng = random.Random(0)
    result = []
    for row in rows:
        perm = rng.sample(range(4), 4)
        options = [row["Correct Answer"]] + [
            row[f"Incorrect Answer {i}"] for i in range(1, 4)
        ]
        result.append(
            item(
                row["Record ID"],
                choices(row["Question"], [options[i] for i in perm]),
                "ABCD"[perm.index(0)],
                row["High-level domain"],
            )
        )
    return result


def stratified(rows: Iterable[dict], quota: int = 20) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row["answer"] != string.ascii_uppercase[row["answer_index"]]:
            raise ValueError("Inconsistent answer index")
        label = row["category"]
        groups[label].append(
            item(
                row["question_id"],
                choices(row["question"], row["options"]),
                row["answer"],
                label,
            )
        )
    rng = random.Random(0)
    return [q for label in sorted(groups) for q in rng.sample(groups[label], quota)]


def validate(items: list[dict], count: int) -> None:
    if len(items) != count or len({q["id"] for q in items}) != count:
        raise ValueError(f"Expected {count} unique question IDs")
    if not all(q["question"].strip() and q["gold"] for q in items):
        raise ValueError("Missing question or reference")


def package(folder: Path, hashes: dict) -> bytes:
    import duckdb

    def source(name):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Unexpected digest for {name}")
        return path

    def rows(name):
        return list(map(json.loads, source(name).read_bytes().splitlines()))

    def parquet(name):
        table = duckdb.read_parquet(str(source(name)))
        return [dict(zip(table.columns, r, strict=True)) for r in table.fetchall()]

    data = {}
    for name in ("test", "shots"):
        data[name] = [
            item(i, r["question"], r["answer"])
            for i, r in enumerate(rows(f"{name}.jsonl"))
        ]
    data["math500"] = [
        item(r["unique_id"], r["problem"], r["answer"], r["subject"])
        for r in rows("math500.jsonl")
    ]
    data["aime24"] = [
        item(r["id"], r["problem"], str(int(r["answer"])))
        for r in parquet("aime24.parquet")
    ]
    data["aime25"] = [
        item(i, r["question"], str(int(r["answer"].removesuffix(r"^\circ"))))
        for i, r in enumerate(rows("aime25i.jsonl") + rows("aime25ii.jsonl"))
    ]
    with source("gpqa_diamond.csv").open(newline="") as stream:
        data["gpqa"] = science(csv.DictReader(stream))
    data["mmlu"] = stratified(parquet("mmlu.parquet"))
    with gzip.open(source("HumanEval.jsonl.gz")) as stream:
        data["humaneval"] = [
            item(r["task_id"], r["prompt"], r["entry_point"])
            for r in map(json.loads, stream)
        ]
    for name, count in dict(
        test=1319,
        shots=8,
        math500=500,
        aime24=30,
        aime25=30,
        gpqa=198,
        mmlu=280,
        humaneval=164,
    ).items():
        validate(data[name], count)
    return gzip.compress(
        json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode(), mtime=0
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hashes", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.hashes.read_text())
    payload = package(args.inputs, metadata.get("hashes", metadata))
    with args.output.open("xb") as f:
        f.write(payload)
    print(hashlib.sha256(payload).hexdigest(), args.output)


if __name__ == "__main__":
    main()
