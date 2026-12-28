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
"""CPU tests for the GLM Loop prefix probe."""

import json
import sys
from collections import Counter

import pytest

from scripts.glm54_bench import smoke


@pytest.mark.parametrize("fault", [None, "empty", "divergence", "no_hit", "truncated"])
def test_cold_and_extend(monkeypatch, fault):
    sent = []

    def complete(port, rank, payload):
        assert (port, rank) == (8000, 1)
        sent.append(payload)
        count = payload["max_tokens"]
        warm = len(sent) == 3
        ids = [4] * count
        if fault == "empty":
            ids = []
        if warm and fault == "divergence":
            ids[-1] += 1
        return {
            "choices": [{"token_ids": ids}],
            "usage": {
                "prompt_tokens": len(payload["prompt"]),
                "completion_tokens": count - int(fault == "truncated"),
                "prompt_tokens_details": {
                    "cached_tokens": 4096 if warm and fault != "no_hit" else 0
                },
            },
        }

    monkeypatch.setattr(smoke, "_complete", complete)
    if fault:
        with pytest.raises(ValueError, match="DP 1"):
            smoke.probe(8000, 1, 0)
        return
    assert smoke.probe(8000, 1, 0)["token_ids"] == [4] * 16
    cold, prime, warm = sent
    assert cold["prompt"] == warm["prompt"]
    assert cold["cache_salt"] != prime["cache_salt"] == warm["cache_salt"]
    assert prime["prompt"][:4112] == warm["prompt"][:4112]
    assert prime["prompt"][4112] != warm["prompt"][4112]


def test_short_prompt_skips_priming(monkeypatch):
    calls = []

    def request(port, rank, prompt, salt, expected_hit, count):
        calls.append((len(prompt), expected_hit, count))
        return [42] * count

    monkeypatch.setattr(smoke, "_request", request)
    assert "cached_tokens" not in smoke.probe(8000, 0, 11, 127, 8)
    assert calls == [(127, 0, 8)]


def test_decode_wave_sends_eight_distinct_requests_per_rank(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    requests = []

    def request(port, rank, prompt, salt, expected_hit, count):
        if count == 64:
            requests.append((rank, tuple(prompt), salt))
        return [42] * count

    monkeypatch.setattr(smoke, "_request", request)
    monkeypatch.setattr(
        sys, "argv", ["smoke.py", "--decode-batch", "--output", str(output)]
    )
    smoke.main()
    assert Counter(r for r, _, _ in requests) == {0: 8, 1: 8, 2: 8, 3: 8}
    assert len({p for _, p, _ in requests}) == 32
    assert len({s for _, _, s in requests}) == 32
    assert len(json.loads(output.read_text())["decode"]) == 32


def test_wait_ready_polls_until_healthy_and_records_elapsed(tmp_path, monkeypatch):
    from unittest.mock import Mock

    attempts = iter([OSError("booting"), 503, 200])
    sleeps = []
    ticks = iter([10.0, 12.0, 14.0, 17.5])

    def make_conn(host, port, timeout):
        assert (host, port, timeout) == ("127.0.0.1", 8000, 10)
        conn = Mock()
        outcome = next(attempts)
        if isinstance(outcome, Exception):
            conn.request.side_effect = outcome
        else:
            conn.getresponse.return_value.status = outcome
            conn.getresponse.return_value.read.return_value = b""
        return conn

    monkeypatch.setattr(smoke, "HTTPConnection", make_conn)
    monkeypatch.setattr(smoke.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(smoke.time, "sleep", sleeps.append)
    monkeypatch.setattr(smoke, "probe", lambda port, rank, seed: {"ok": True})
    out = tmp_path / "ready.json"
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--wait-ready", "--output", str(out)])
    smoke.main()
    payload = json.loads(out.read_text())
    assert payload["ready_wait_s"] == 7.5
    assert payload["probe"] == {"ok": True}
    assert sleeps == [2.0, 2.0]


def test_wait_ready_times_out_when_server_stays_unhealthy(monkeypatch):
    from unittest.mock import Mock

    conn = Mock()
    conn.request.side_effect = OSError("refused")
    ticks = iter([100.0, 115.0])
    monkeypatch.setattr(smoke, "HTTPConnection", lambda *a, **k: conn)
    monkeypatch.setattr(smoke.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    with pytest.raises(TimeoutError, match="within 12s"):
        smoke.wait_ready(8000, 12)
