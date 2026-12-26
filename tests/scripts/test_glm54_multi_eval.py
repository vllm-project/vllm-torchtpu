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
"""Offline checks for the GLM Loop accuracy suite."""

import asyncio
import gzip
import hashlib
import json
import sys
from argparse import Namespace
from collections import Counter
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest

from scripts.glm54_bench import eval_protocol as protocol
from scripts.glm54_bench import rescore_eval as audit

if TYPE_CHECKING:
    from aiohttp import ClientSession
    from tokenizers import Tokenizer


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


def test_options_are_aligned():
    from scripts.glm54_bench.eval_inputs import science, stratified, validate

    raw = {
        "Question": "Q",
        "Correct Answer": "right",
        "Record ID": "1",
        "High-level domain": "physics",
    }
    raw.update({f"Incorrect Answer {i}": str(i) for i in range(1, 4)})
    [row] = science([raw])
    assert f"{row['gold']}) right" in row["question"]
    examples = [
        dict(
            category=category,
            answer="B",
            answer_index=1,
            question="Q",
            options=["wrong", "right"],
            question_id=f"{category}-{i}",
        )
        for category in ("a", "b")
        for i in range(3)
    ]
    items = stratified(examples, quota=2)
    assert [q["subject"] for q in items] == ["a", "a", "b", "b"]
    assert items == stratified(examples, quota=2)
    validate(items, 4)
    with pytest.raises(ValueError, match="unique"):
        validate([row, row], 2)
    with pytest.raises(ValueError, match="index"):
        stratified([dict(examples[0], answer="A")], quota=1)


def test_template():
    def render(messages, **kw):
        assert messages == [{"role": "user", "content": "example"}]
        assert kw == dict(
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            reasoning_effort="low",
            clear_thinking=False,
        )
        return [17, 22]

    chat = SimpleNamespace(
        apply_chat_template=render,
        decode=lambda *a, **k: "[gMASK]<sop><|system|>Reasoning Effort: Low"
        "<|user|>example<|assistant|><think>",
    )
    assert protocol.chat_ids(chat, "example", "low") == [17, 22]
    chat.decode = lambda *a, **k: "example"
    with pytest.raises(ValueError, match="template"):
        protocol.chat_ids(chat, "example", "low")


class Fake:
    def __init__(self, chunks, reason="stop", dp=2):
        self.chunks = chunks
        self.reason = reason
        self.dp = dp

    def token_to_id(self, token):
        return 42 if token == "<extra_eos>" else None

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(
            {
                1: "#### 11",
                2: "\nQue",
                3: "stion:",
                4: "</think>Answer: B",
                5: "<|user|>",
                6: "<think>Answer: B",
                7: "</think>",
                12: "[gMASK]<sop><|system|>Reasoning Effort: Low"
                "<|user|>example<|assistant|><think>",
                42: "" if skip_special_tokens else "<extra_eos>",
            }[t]
            for t in tokens
        )

    @asynccontextmanager
    async def post(self, url, *, json, headers):
        assert url == "/v1/completions" and json["prompt"] == [12]
        assert json["temperature"] == 0 and json["return_token_ids"]
        assert headers["X-data-parallel-rank"] == str(self.dp)
        yield SimpleNamespace(raise_for_status=lambda: None, content=self.events())

    async def events(self):
        for i, chunk in enumerate(self.chunks):
            reason = self.reason if i + 1 == len(self.chunks) else None
            event = {"choices": [dict(token_ids=chunk, finish_reason=reason)]}
            yield b"data: " + json.dumps(event).encode()
        usage = dict(prompt_tokens=1, completion_tokens=sum(map(len, self.chunks)))
        yield b"data: " + json.dumps({"usage": usage}).encode()


@pytest.mark.parametrize(
    ("chunks", "reason", "expected"),
    [
        ([[1, 2, 3]], "length", "length"),
        ([[1, 2], [3]], None, "stop"),
        ([[1], [2, 3]], "stop", "stop"),
    ],
)
def test_anchor_finish(chunks, reason, expected):
    fake = Fake(chunks, reason)
    row = asyncio.run(
        protocol.complete(
            cast("ClientSession", fake),
            cast("Tokenizer", fake),
            [12],
            [5],
            "x",
            2,
            3,
            anchor=True,
        )
    )
    assert row["finish"] == expected and row["server_finish"] == reason
    assert row["client_stop"] and row["answer"] == "#### 11"


@pytest.mark.parametrize(
    ("chunks", "reason", "answer", "unfinished"),
    [
        ([[1]], "length", "", True),
        ([[1, 4, 5]], "stop", "Answer: B", False),
        ([[1, 4]], "length", "Answer: B", False),
        ([[7, 6]], "length", "", True),
        ([[7, 6, 4]], "stop", "", True),
        ([[1, 7, 5]], "stop", "", False),
    ],
)
def test_chat(chunks, reason, answer, unfinished):
    fake = Fake(chunks, reason)
    row = asyncio.run(
        protocol.complete(
            cast("ClientSession", fake),
            cast("Tokenizer", fake),
            [12],
            [5],
            "x",
            2,
            sum(map(len, chunks)),
            anchor=False,
        )
    )
    assert row["finish"] == reason and row["answer"] == answer
    assert row["unfinished_thinking"] is unfinished


class Stream(Fake):
    def __init__(self, events):
        super().__init__([])
        self.frames = events

    async def events(self):
        for event in self.frames:
            data = event if event == "[DONE]" else json.dumps(event)
            yield f"data: {data}\n".encode()


TOKEN = {"choices": [{"token_ids": [4], "finish_reason": "stop"}]}
USAGE = {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


@pytest.mark.parametrize(
    "frames",
    [
        ["[DONE]", TOKEN, USAGE],
        [TOKEN, {"usage": {"prompt_tokens": 1}}],
        [TOKEN, {"usage": {"completion_tokens": True, "prompt_tokens": 1}}],
        [TOKEN, {"usage": []}],
        [None, TOKEN, USAGE],
        [{"choices": {}}, TOKEN, USAGE],
        [{"choices": [None]}, TOKEN, USAGE],
        [{"choices": TOKEN["choices"] * 2}, USAGE],
        [{"choices": [{"finish_reason": "stop"}]}, USAGE],
        [{"choices": [{"token_ids": 4, "finish_reason": "stop"}]}, USAGE],
        [{"choices": [{"token_ids": [True], "finish_reason": "stop"}]}, USAGE],
        [{"choices": [{"token_ids": [4], "finish_reason": "length"}]}, USAGE],
    ],
)
def test_invalid_sse(frames):
    fake = Stream(frames)
    with pytest.raises(ValueError):
        asyncio.run(
            protocol.complete(
                cast("ClientSession", fake),
                cast("Tokenizer", fake),
                [12],
                [5],
                "x",
                2,
                3,
                anchor=False,
            )
        )


def test_checkpoint_eos_round_trip(tmp_path):
    (tmp_path / "config.json").write_text('{"eos_token_id": 42}')
    fake = Fake([[4, 42]])
    tokenizer = cast("Tokenizer", fake)
    stops = protocol.stop_ids(tmp_path, tokenizer)
    assert stops == [42]
    result = asyncio.run(
        protocol.complete(
            cast("ClientSession", fake), tokenizer, [12], stops, "x", 2, 8, anchor=False
        )
    )
    assert result["raw"] == "</think>Answer: B<extra_eos>"
    assert result["answer"] == "Answer: B"
    q = dict(id="a", subject="physics", gold="B")
    row = dict(archived("gpqa", q, result["answer"]), **result)
    stats = stats_for("gpqa", [row], 8)
    stats.update(
        stop_token_ids=stops, stop_markers=protocol.stop_markers(tokenizer, stops)
    )
    summary, _ = audit.check_dataset("gpqa", {"gpqa": [q]}, stats, [row], [])
    assert summary["comparison"]["correct"] == 1


@pytest.fixture
def suite():
    pytest.importorskip("aiohttp")
    from scripts.glm54_bench import multi_eval

    return multi_eval


def test_low_round_rescores_saved_eos(suite, monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text('{"eos_token_id": 42}')
    fake = Fake([[4, 42]], dp=0)
    chat = SimpleNamespace(
        backend_tokenizer=fake,
        decode=fake.decode,
        apply_chat_template=lambda *a, **kw: [12],
    )
    args = Namespace(
        model=tmp_path, output=tmp_path / "results", deadline=100, sha256="test"
    )
    data = {"gpqa": [dict(id="a", question="example", subject="physics", gold="B")]}
    monkeypatch.setattr(suite, "PLAN", {"gpqa": suite.PLAN["gpqa"]})
    monkeypatch.setattr(suite, "wait_server_idle", AsyncMock())
    monkeypatch.setattr(suite, "counters", AsyncMock(return_value={}))
    asyncio.run(suite.run(args, cast("ClientSession", fake), chat, data))
    stats = json.loads((args.output / "gpqa.json").read_text())
    rows = audit.read_rows(args.output / "gpqa.jsonl")
    assert stats["effort"] == "low" and stats["stop_markers"] == ["<extra_eos>"]
    summary, _ = audit.check_dataset("gpqa", data, stats, rows, [])
    assert summary["correct"] == summary["comparison"]["correct"] == 1


def test_bad_stream_isolated_from_other_slots(suite, monkeypatch, tmp_path):
    attempts = Counter()

    @asynccontextmanager
    async def post(url, *, json, headers):
        key = headers["X-data-parallel-rank"]
        attempts[key] += 1
        usage = {"usage": {"prompt_tokens": 1}} if key == "0" else USAGE
        frames = Stream([TOKEN, usage, "[DONE]", TOKEN])
        yield SimpleNamespace(raise_for_status=lambda: None, content=frames.events())

    sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: sleep(0))
    items = [dict(id=i, subject="s", gold="B") for i in range(2)]
    path = tmp_path / "results.jsonl"
    rows = asyncio.run(
        suite.batch(
            cast("ClientSession", SimpleNamespace(post=post)),
            Fake([]),
            [5],
            "gpqa",
            [[12]] * 2,
            items,
            "run",
            path,
        )
    )
    assert audit.read_rows(path) == rows
    bad, good = sorted(rows, key=lambda row: row["id"])
    assert attempts == {"0": 3, "1": 1}
    assert bad["finish"] == "error" and len(bad["failures"]) == 3
    assert good["correct"] and good["completion"] == 1


def test_batch_retry_and_dp_cap(suite, monkeypatch, tmp_path):
    peak = Counter()
    active = Counter()
    salts = set()

    async def mock(session, tokenizer, prompt, stops, salt, dp, max_tokens, *, anchor):
        assert salt not in salts
        salts.add(salt)
        if salt == "run-129-0":
            raise TimeoutError("temporary")
        active[dp] += 1
        await asyncio.sleep(0)
        peak[dp] = max(peak[dp], active[dp])
        active[dp] -= 1
        return dict(answer="Answer: A", finish="stop", completion=1, prompt=1)

    monkeypatch.setattr(suite, "complete", mock)
    p = tmp_path / "results.jsonl"
    items = [dict(id=i, subject="s", gold="A") for i in range(130)]
    rows = asyncio.run(
        suite.batch(
            cast("ClientSession", Fake([])),
            None,
            [],
            "gpqa",
            [[1]] * 130,
            items,
            "run",
            p,
        )
    )
    assert len(salts) == 131
    assert sorted(r["id"] for r in rows) == list(range(130))
    assert list(map(json.loads, p.read_text().splitlines())) == rows
    assert peak == {i: 8 for i in range(16)}
    assert suite.summarize("gpqa", rows, 1)["retried"] == 1


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (1499, ["aime24", "aime25"]),
        (1500, ["aime24", "aime25", "gpqa"]),
    ],
)
def test_max_rounds(suite, monkeypatch, tmp_path, seconds, expected):
    from scripts.glm54_bench import max_eval

    original = suite.PLAN.copy()
    monkeypatch.setattr(max_eval.time, "time", lambda: 100)
    marker = tmp_path / "aime24.jsonl"
    marker.write_text("original")
    args = Namespace(
        model=tmp_path,
        output=tmp_path,
        hard_end=100 + seconds,
        end=2000,
        sha256="fixed",
    )
    data = {
        k: [{"question": "example", "id": "x", "gold": "0", "subject": "test"}]
        for k in ("aime24", "aime25", "gpqa")
    }
    recorded = []

    def render(messages, **kw):
        assert kw["reasoning_effort"] == "max"
        assert messages[0]["content"].endswith("example")
        return [12]

    def decode(ids, skip_special_tokens):
        assert ids == [12] and not skip_special_tokens
        return (
            "[gMASK]<sop><|system|>Reasoning Effort: Max"
            "<|user|>example<|assistant|><think>"
        )

    async def idle(session, dp):
        assert dp == 16

    async def collect(session):
        return {}

    async def send(session, tokenizer, prompt, stops, salt, dp, max_tokens, *, anchor):
        assert max_tokens == (24576 if salt.startswith("low-") else 65536)
        assert prompt == [12] and not anchor
        recorded.append(salt)
        return dict(answer=r"\boxed{0}", finish="stop", completion=2, prompt=1)

    (tmp_path / "config.json").write_text('{"eos_token_id": 42}')
    backend = SimpleNamespace(
        decode=lambda ids, **kw: "<extra_eos>" if ids == [42] else decode(ids, **kw),
        token_to_id=lambda token: None,
    )
    chat = SimpleNamespace(
        backend_tokenizer=backend, decode=decode, apply_chat_template=render
    )
    monkeypatch.setattr(suite, "wait_server_idle", idle)
    monkeypatch.setattr(suite, "counters", collect)
    monkeypatch.setattr(suite, "complete", send)
    session = cast("ClientSession", Fake([]))
    asyncio.run(max_eval.evaluate(args, session, chat, data))
    assert marker.read_text() == "original"
    assert len(recorded) == len(expected)
    for key, salt in zip(expected, recorded, strict=True):
        assert f"-{key}_max-" in salt
        stats = json.loads((tmp_path / f"{key}_max.json").read_text())
        assert stats["stop_token_ids"] == [42] and stats["stop_markers"] == [
            "<extra_eos>"
        ]
        assert stats["effort"] == "max" and stats["max_tokens"] == 65536
        assert stats["temperature"] == 0 and stats["instruction"] == suite.PLAN[key][1]
        assert (tmp_path / f"{key}_max.jsonl").is_file()
    with pytest.raises(FileExistsError):
        asyncio.run(max_eval.evaluate(args, session, chat, data))
    assert original == suite.PLAN
    asyncio.run(suite.request(session, None, [12], [], "aime24", "low", 0))
    assert max_eval.remaining(args) == seconds
    args.end = 150
    assert max_eval.remaining(args) == 50
