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
"""Cross-check per-question output against pinned inputs and offline judge results.

Run as a module. Requires math-verify[antlr4_13_2]==0.9.0 for MATH-500.
The top-level summary and scores use the primary rule. Where present,
summary.comparison and scores[].comparison describe the secondary rule.
The input directory may also include a separate max-effort run.
Only consume test verdicts from a separately isolated HumanEval runner.
"""

import argparse
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from scripts.glm54_bench.eval_protocol import (
    MAX_TASKS,
    MAX_TOKENS,
    PLAN,
    mtp_delta,
    parse_raw,
    score,
    summarize,
    validate_finish,
)


def reference_choice(name: str, answer: str) -> str | None:
    """Compare with the external extractor only, using the same final response."""
    if name == "gpqa":
        # openai/simple-evals common.py, ANSWER_PATTERN_MULTICHOICE.
        patterns = [r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?"]
    elif name == "mmlu":
        answer = answer.replace("**", "")
        # TIGER-AI-Lab/MMLU-Pro evaluate_from_api.py, extract_answer and fallbacks.
        patterns = [
            r"answer is \(?([A-J])\)?",
            r".*[aA]nswer:\s*([A-J])",
            r"(?s)\b([A-J])\b(?!.*\b[A-J]\b)",
        ]
    else:
        raise ValueError("Expected a multiple choice dataset")
    for pattern in patterns:
        match = re.search(pattern, answer)
        if match:
            return match[1]
    return None


def math_equal(gold: str, candidate: str | None) -> bool:
    from math_verify import LatexExtractionConfig, parse, verify

    if not candidate:
        return False
    if gold.strip() == candidate.strip():
        return True

    def expression(s: str):
        return parse(
            f"${s}$",
            extraction_config=[LatexExtractionConfig()],
            fallback_mode="no_fallback",
        )

    expected = expression(gold)
    actual = expression(candidate)
    return bool(expected and actual and verify(expected, actual, strict=True))


def by_id(rows: list[dict], references: list[dict]) -> dict:
    lookup = {row["id"]: row for row in rows}
    if len(rows) != len(lookup) or set(lookup) != {q["id"] for q in references}:
        raise ValueError("Missing, duplicate or unexpected question IDs")
    return lookup


def _answer(name: str, row: dict, stats: dict) -> str:
    raw = row.get("raw")
    if not isinstance(raw, str):
        raise ValueError("Missing decoded response")
    if row["finish"] == "error":
        if (
            raw
            or row["answer"]
            or row["completion"] != 0
            or not row["failures"]
            or row.get("server_finish") is not None
            or row.get("client_stop")
            or row.get("unfinished_thinking")
        ):
            raise ValueError("Unexpected response for failed request")
        return ""
    parsed = parse_raw(
        raw, anchor=name == "anchor", stop_markers=stats.get("stop_markers")
    )
    if (raw and row.get("completion") == 0) or any(
        type(row.get(k)) is not type(v) or row[k] != v for k, v in parsed.items()
    ):
        raise ValueError(f"Stored response disagrees with raw for {name} {row['id']}")
    if "server_finish" not in row or row["finish"] != validate_finish(
        row["server_finish"],
        parsed["client_stop"],
        row["completion"],
        stats["max_tokens"],
    ):
        raise ValueError(f"Lost server finish in {name} for {row['id']}")
    return parsed["answer"]


def _code_passed(verdict: dict, candidate: str | None) -> bool:
    if type(verdict["correct"]) is not bool or verdict["correct"] != (
        verdict["result"] == "pass"
    ):
        raise ValueError("Invalid test verdict")
    digest = hashlib.sha256((candidate or "").encode()).hexdigest()
    if digest != verdict["candidate_sha256"]:
        raise ValueError("Stale HumanEval verdict")
    return verdict["correct"]


def _judge(name: str, q: dict, answer: str, fields: dict, code: dict) -> dict:
    prediction = fields["prediction"]
    correct = fields["correct"]
    result = {}
    if name in ("gpqa", "mmlu", "math500"):
        result["comparison"] = dict(prediction=prediction, correct=correct)
        if name == "math500":
            correct = math_equal(q["gold"], prediction)
        else:
            prediction = reference_choice(name, answer)
            correct = prediction == q["gold"]
    elif name in ("anchor", "gsm8k"):
        flexible = fields["flexible"]
        result["comparison"] = dict(
            prediction=flexible, correct=flexible == fields["gold"]
        )
    elif name == "humaneval":
        correct = _code_passed(code[q["id"]], prediction)
    if correct and not answer:
        raise ValueError("Unexpected credit for missing answer")
    return dict(result, prediction=prediction, correct=correct)


def _metrics(rule: str, scores: list[dict], *, comparison: bool = False) -> dict:
    def totals(items: list[dict]) -> dict:
        n = len(items)
        correct = sum(item["correct"] for item in items)
        return dict(
            n=n,
            correct=correct,
            accuracy=correct / n,
            unparsed=sum(item["prediction"] is None for item in items),
        )

    records = []
    subjects = defaultdict(list)
    at_limit = 0
    for row in scores:
        item = row["comparison"] if comparison else row
        records.append(item)
        if row["subject"]:
            subjects[row["subject"]].append(item)
        if row["finish"] == "length" and item["correct"]:
            at_limit += 1
    return dict(
        totals(records),
        rule=rule,
        correct_at_limit=at_limit,
        category={key: totals(items) for key, items in subjects.items()},
    )


def check_dataset(
    name: str,
    data: dict,
    stats: dict,
    rows: list[dict],
    verdicts: list[dict],
) -> tuple[dict, list[dict]]:
    questions = data["test" if name in ("anchor", "gsm8k") else name]
    lookup = by_id(rows, questions)
    code = by_id(verdicts, questions) if name == "humaneval" else {}
    if "stop_markers" in stats:
        markers = stats["stop_markers"]
        if (
            not isinstance(markers, list)
            or not markers
            or len(markers) != len(stats.get("stop_token_ids", []))
            or not all(isinstance(marker, str) and marker for marker in markers)
        ):
            raise ValueError("Invalid decoded stop markers")
    scores = []
    for i, q in enumerate(questions):
        row = lookup[q["id"]]
        if i != row["index"] or row["subject"] != q["subject"]:
            raise ValueError(f"Input mismatch in {name} at {i}")
        answer = _answer(name, row, stats)
        fields = score(name, answer, q["gold"])
        if any(row[k] != v for k, v in fields.items()):
            raise ValueError(f"Stored score mismatch in {name} at {i}")
        scores.append(
            dict(
                id=q["id"],
                finish=row["finish"],
                subject=q["subject"],
                **_judge(name, q, answer, fields, code),
            )
        )

    # Validate the original client counts before replacing them with primary scores.
    measures = summarize(name, rows, stats["wall_s"])
    measures["mtp"] = mtp_delta(stats["before"], stats["after"])
    for key, val in measures.items():
        if stats[key] != val:
            raise ValueError(f"Summary mismatch in {name} for {key}")
    task = PLAN[name]
    measures.update(_metrics(task.rule, scores))
    measures["adjudicated_correct"] = measures["correct"]
    if task.comparison:
        measures["comparison"] = _metrics(task.comparison, scores, comparison=True)
        measures["changed_predictions"] = sum(
            item["prediction"] != item["comparison"]["prediction"] for item in scores
        )
    return measures, scores


def read_rows(path: Path) -> list[dict]:
    return list(map(json.loads, path.read_text().splitlines()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    blob = args.inputs.read_bytes()
    data = json.loads(gzip.decompress(blob))
    digest = hashlib.sha256(blob).hexdigest()
    verdicts = read_rows(args.verdicts)
    report = {}
    runs: dict[str, str] = {}
    extra = {
        p.stem
        for extension in ("json", "jsonl")
        for p in args.results.glob(f"*_max.{extension}")
    }
    for key in [*PLAN, *sorted(extra)]:
        name = key.removesuffix("_max")
        high = key != name
        if high and name not in MAX_TASKS:
            raise ValueError(f"Unexpected max-effort task {key}")
        summary = args.results / f"{key}.json"
        responses = args.results / f"{key}.jsonl"
        if not summary.is_file() or not responses.is_file():
            raise ValueError(f"Missing summary or JSONL for {key}")
        stats = json.loads(summary.read_text())
        if stats["input_sha"] != digest:
            raise ValueError(f"Input digest mismatch for {key}")
        run_id = stats["run_id"]
        group = "max" if high else "initial"
        if (
            not isinstance(run_id, str)
            or not run_id
            or runs.setdefault(group, run_id) != run_id
            or (high and runs["initial"] == run_id)
        ):
            raise ValueError(f"Mixed or reused run IDs for {key}")
        effort = "max" if high else None if name == "anchor" else "low"
        if stats["effort"] != effort or stats["max_tokens"] != (
            MAX_TOKENS if high else PLAN[name].max_tokens
        ):
            raise ValueError(f"Incorrect effort or token budget for {key}")
        measures, scores = check_dataset(
            name, data, stats, read_rows(responses), verdicts
        )
        report[key] = dict(
            run_id=run_id,
            effort=effort,
            max_tokens=stats["max_tokens"],
            summary=measures,
            scores=scores,
        )
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
