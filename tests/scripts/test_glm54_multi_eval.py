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
"""Offline checks for the GLM Loop accuracy protocol."""

import gzip
import hashlib
import json
import sys

import pytest

from scripts.glm54_bench import eval_protocol as protocol
from scripts.glm54_bench import rescore_eval as audit


@pytest.mark.parametrize(
    ("name", "answer", "gold", "prediction", "correct"),
    [
        ("anchor", "#### $1,200.00.\nQuestion: 1", "#### 1200", "1200", True),
        ("gsm8k", "12 apples", "#### 12", None, False),
        (
            "math500",
            r"\boxed{2} or \boxed{\frac{1}{3}}",
            r"\frac{1}{3}",
            r"\frac{1}{3}",
            True,
        ),
        ("math500", r"\boxed{3}\boxed{5", "3", None, False),
        ("math500", r"\boxed{\frac{\boxed{1}}{2}}", "1", None, False),
        ("math500", r"\boxed{\{1,2\}}", r"\{1,2\}", r"\{1,2\}", True),
        ("aime24", r"\boxed{023}", "23", "23", True),
        ("aime25", r"\boxed{23.5}", "23", None, False),
        ("gpqa", "Answer: A\nAnswer: B.", "B", "B", True),
        ("mmlu", "A or B", "A", None, False),
        ("humaneval", "```python\ndef f(): pass\n```", "f", "def f(): pass", None),
    ],
)
def test_score(name, answer, gold, prediction, correct):
    row = protocol.score(name, answer, gold)
    assert row["prediction"] == prediction
    assert row["correct"] is correct


def test_mtp():
    def sample(n):
        return {
            f"spec_decode_num_{k}_total": {str(i): v * n for i in range(16)}
            for k, v in (("drafts", 1), ("draft_tokens", 5), ("accepted_tokens", 3))
        }

    assert protocol.mtp_delta(sample(2), sample(4))["acceptance"] == 0.6
    assert "error" in protocol.mtp_delta(sample(2), sample(1))
    assert "error" in protocol.mtp_delta({}, sample(1))


@pytest.mark.parametrize(
    ("gold", "pred", "ok"),
    [
        (r"\frac{3}{4}", "0.75", True),
        (r"\frac{3}{4}", "0.74", False),
        ("1", None, False),
    ],
)
def test_verify_math(gold, pred, ok):
    pytest.importorskip("math_verify")
    assert audit.math_equal(gold, pred) is ok


def stats_for(name, rows, cap):
    stats = protocol.summarize(name, rows, 1)
    stats.update(before={}, after={}, mtp=protocol.mtp_delta({}, {}), max_tokens=cap)
    return stats


def archived(name, q, answer, index=0):
    return dict(
        index=index,
        id=q["id"],
        subject=q["subject"],
        finish="stop",
        server_finish="stop",
        answer=answer,
        raw=f"reason</think>{answer}<|user|>",
        client_stop=False,
        unfinished_thinking=False,
        failures=[],
        prompt=3,
        completion=7,
        **protocol.score(name, answer, q["gold"]),
    )


def test_audit_identity_and_finish():
    data = {"gpqa": [dict(id="a", subject="physics", gold="B")]}
    row = archived("gpqa", data["gpqa"][0], "Answer: B")
    row.update(finish="length", server_finish="length")
    stats = stats_for("gpqa", [row], 7)
    result, _ = audit.check_dataset("gpqa", data, stats, [row], [])
    assert result["correct_at_limit"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        audit.check_dataset("gpqa", data, stats, [row, row], [])


def test_archived_stop_markers():
    q = dict(id="a", subject="physics", gold="B")
    row = archived("gpqa", q, "Answer: B")
    row["raw"] = "reason</think>Answer: B<extra_eos>"
    stats = stats_for("gpqa", [row], 8)
    stats.update(stop_token_ids=[42], stop_markers=["<extra_eos>"])
    summary, _ = audit.check_dataset("gpqa", {"gpqa": [q]}, stats, [row], [])
    assert summary["comparison"]["correct"] == 1
    stats["stop_markers"] = []
    with pytest.raises(ValueError, match="stop markers"):
        audit.check_dataset("gpqa", {"gpqa": [q]}, stats, [row], [])


@pytest.mark.parametrize(
    "update",
    [
        dict(raw="unfinished"),
        dict(answer="Answer: A"),
        dict(raw="</think><think>Answer: B"),
        dict(unfinished_thinking=True),
        dict(server_finish=None),
        dict(server_finish="length"),
        dict(server_finish="other", finish="other"),
        dict(completion=9),
        dict(completion=0),
        dict(completion=True),
        dict(finish="length", server_finish="length"),
    ],
)
def test_audit_rejects_inconsistent_response(update):
    q = dict(id="a", subject="physics", gold="B")
    row = archived("gpqa", q, "Answer: B")
    row.update(update)
    with pytest.raises(ValueError):
        audit.check_dataset(
            "gpqa", {"gpqa": [q]}, stats_for("gpqa", [row], 8), [row], []
        )


def test_audit_client_stop():
    q = dict(id="x", subject="", gold="#### 11")
    row = archived("anchor", q, q["gold"])
    row.update(raw="#### 11\n\nQuestion: If", client_stop=True, server_finish=None)
    stats = stats_for("anchor", [row], 1024)
    summary, _ = audit.check_dataset("anchor", {"test": [q]}, stats, [row], [])
    assert summary["correct"] == summary["client_stop"] == 1
    row.update(completion=1024, finish="length", server_finish="length")
    stats = stats_for("anchor", [row], 1024)
    summary, _ = audit.check_dataset("anchor", {"test": [q]}, stats, [row], [])
    assert summary["correct_at_limit"] == 1
    row["raw"] = row["answer"]
    with pytest.raises(ValueError):
        audit.check_dataset("anchor", {"test": [q]}, stats, [row], [])


@pytest.mark.parametrize(
    ("name", "answer", "expected"),
    [
        ("gpqa", "Answer: $D$", "D"),
        ("gpqa", "Answer: B\nAnswer: C", "B"),
        ("gpqa", "Answer: J", None),
        ("mmlu", "The answer is (E).", "E"),
        ("mmlu", "The answer is **(E)**, not A.", "E"),
        ("mmlu", "Answer: F", "F"),
        ("mmlu", "A or B\nJ.", "J"),
        ("mmlu", "", None),
    ],
)
def test_reference_choice(name, answer, expected):
    assert audit.reference_choice(name, answer) == expected


def test_rescore_rounds(monkeypatch, tmp_path):
    # Simplified strict-line disagreements from the archived multiple-choice runs.
    examples = {
        "gpqa": [
            ("Biology", "A", "**Answer: A) Mutant 2**", "A"),
            ("Biology", "A", "**Answer: C**", "C"),
            ("Chemistry", "A", "**Answer: A) Red**", "A"),
        ],
        "mmlu": [("math", "F", "**Answer: D**\nD is the only option.", "D")],
        "aime24": [("", "4", r"\boxed{4}", "4")],
    }
    monkeypatch.setattr(audit, "PLAN", {k: protocol.PLAN[k] for k in examples})
    data = {
        k: [dict(id=str(i), subject=t[0], gold=t[1]) for i, t in enumerate(items)]
        for k, items in examples.items()
    }
    blob = gzip.compress(json.dumps(data).encode())
    inputs, verdicts, output = (tmp_path / p for p in ("data.gz", "verdicts", "out"))
    inputs.write_bytes(blob)
    verdicts.write_text("")
    (tmp_path / "aime24_max.audit.json").write_text("{}")
    for key in (*examples, "aime24_max"):
        name = key.removesuffix("_max")
        rows = [
            archived(name, q, examples[name][i][2], i) for i, q in enumerate(data[name])
        ]
        first = key == name
        stats = stats_for(
            name, rows, protocol.PLAN[name].max_tokens if first else 65536
        )
        stats.update(
            run_id="1" if first else "2",
            effort="low" if first else "max",
            input_sha=hashlib.sha256(blob).hexdigest(),
        )
        (tmp_path / f"{key}.json").write_text(json.dumps(stats))
        (tmp_path / f"{key}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    monkeypatch.setattr(
        sys, "argv", ["rescore", *map(str, [inputs, tmp_path, verdicts, output])]
    )
    audit.main()
    report = json.loads(output.read_bytes())
    assert report["aime24_max"]["summary"]["correct"] == 1
    assert report["aime24_max"]["run_id"] != report["aime24"]["run_id"]
    for name, rule, n in [("gpqa", "simple-evals", 2), ("mmlu", "mmlu-pro", 0)]:
        stats = report[name]["summary"]
        scores = report[name]["scores"]
        assert stats["rule"] == rule
        assert stats["correct"] == stats["adjudicated_correct"] == n
        assert stats["accuracy"] == n / len(scores)
        assert stats["unparsed"] == 0
        assert [r["prediction"] for r in scores] == [t[3] for t in examples[name]]
        assert sum(r["correct"] for r in scores) == n
        strict = stats["comparison"]
        assert strict["rule"] == "strict-line"
        assert strict["accuracy"] == strict["correct"] == 0
        assert strict["unparsed"] == len(scores)
        assert all(
            r["comparison"] == dict(prediction=None, correct=False) for r in scores
        )
        for subject, group in stats["category"].items():
            rows = [r for r in scores if r["subject"] == subject]
            assert group["correct"] == sum(r["correct"] for r in rows)
            assert group["unparsed"] == 0
            assert strict["category"][subject]["unparsed"] == len(rows)
    output.unlink()
    last = tmp_path / "aime24_max.json"
    last.write_text(json.dumps(dict(json.loads(last.read_bytes()), run_id="1")))
    with pytest.raises(ValueError, match="run ID"):
        audit.main()
    last.unlink()
    with pytest.raises(ValueError, match="Missing summary"):
        audit.main()
