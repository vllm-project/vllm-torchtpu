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
from array import array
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


@pytest.mark.parametrize("fault", [None, "single", "concurrent", "recovery"])
def test_pipeline_probe(monkeypatch, fault):
    closed = []
    seen = set()

    def request(port, rank, prompt, salt, expected_hit, count):
        key = (rank, prompt[0])
        bad = (
            (fault == "single" and rank == 1 and len(prompt) == 1024)
            or (fault == "concurrent" and key in seen and len(prompt) == 4225)
            or (fault == "recovery" and bool(closed))
        )
        seen.add(key)
        return [prompt[0] + int(bad)] * count

    def disconnect(port, rank, payload):
        assert rank == 0 and payload["stream"]
        closed.append(True)
        return {"id": "request"}

    monkeypatch.setattr(smoke, "_request", request)
    monkeypatch.setattr(smoke, "_complete", disconnect)
    if fault:
        with pytest.raises(ValueError):
            smoke.pipeline_probe(8000)
    else:
        result = smoke.pipeline_probe(8000)
        assert result["disconnected"] == "request"
        assert len({ids[0] for ids in result["serial"]}) == 4


@pytest.mark.parametrize(
    ("mode", "dp", "prime", "warm", "length", "hit", "output"),
    [
        ("prefill", 2, 49153, 1, 61440, 49152, 1),
        ("decode", 4, 89986, 64, 90000, 88064, 1024),
    ],
)
def test_long_context(monkeypatch, mode, dp, prime, warm, length, hit, output):
    primed = {}

    def request(port, rank, prompt, salt, expected_hit, count):
        if not expected_hit:
            assert (len(prompt), count) == (prime, warm)
            primed[salt] = rank, prompt
        else:
            assert len(primed) == dp
            prev_rank, previous = primed[salt]
            assert (prev_rank, len(prompt), expected_hit, count) == (
                rank,
                length,
                hit,
                output,
            )
            shared = 49152 if mode == "prefill" else 89984
            assert previous[:shared] == prompt[:shared]
            assert previous[shared] != prompt[shared]
        return [rank] * count

    monkeypatch.setattr(smoke, "_request", request)
    report = smoke.long_context(8000, mode, per_rank=1)
    assert report["token_ids"] == [[i] * output for i in range(dp)]
    assert report["cached_tokens"] == hit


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


@pytest.mark.parametrize(
    ("chips", "mode", "dp", "clients", "hit", "output"),
    [
        (8, "prefill", 4, 16, 49152, 1),
        (8, "prefill", 4, 32, 49152, 1),
        (16, "decode", 16, 128, 88064, 1024),
        (16, "decode", 16, 128, 98304, 1024),
    ],
)
def test_long_context_trials(
    tmp_path, monkeypatch, chips, mode, dp, clients, hit, output
):
    report = tmp_path / "long.json"
    args = [
        "smoke.py",
        "--chips",
        str(chips),
        "--long-context",
        mode,
        "--output",
        str(report),
        "--trials",
        "3",
    ]
    if hit == 98304:
        args.extend(["--decode-length", "100000"])
    if clients == 32:
        args.extend(["--concurrency", "32", "--timeout", "9300"])
    monkeypatch.setattr(sys, "argv", args)
    clock = iter([0, 3, 14, 20, 27, 30, 40, 45, 53])
    monkeypatch.setattr(smoke.time, "perf_counter", lambda: next(clock))
    primes = {}
    extended = []

    def complete(port, rank, payload, *, timeout):
        assert timeout == (9300 if clients == 32 else 7200)
        assert payload["return_token_ids"] and payload["ignore_eos"]
        salt = payload["cache_salt"]
        prompt = payload["prompt"]
        count = payload["max_tokens"]
        hot = salt in primes
        if hot:
            assert count == output
            assert len(primes) % clients == 0
            assert primes[salt] == (rank, prompt[0])
            extended.append(salt)
        else:
            assert len(extended) % clients == 0
            assert salt not in primes
            primes[salt] = rank, prompt[0]
        return {
            "choices": [{"token_ids": [rank] * count}],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": count,
                "prompt_tokens_details": {"cached_tokens": hit if hot else 0},
            },
        }

    monkeypatch.setattr(smoke, "_complete", complete)
    smoke.main()
    data = json.loads(report.read_text())
    assert len(primes) == len(extended) == clients * 3
    assert set(primes) == set(extended)
    assert Counter(r for r, _ in primes.values()) == {
        rank: 3 * clients // dp for rank in range(dp)
    }
    assert data["per_rank"] == clients // dp
    assert (data["warm_cached_tokens"], data["cached_tokens"]) == (0, hit)
    assert data["warm_wall_s"] == 5
    assert data["hot_wall_s"] == 8
    assert [t["hot_wall_s"] for t in data["timings"]] == [11, 3, 8]
    measured = 12288 if mode == "prefill" else output
    assert data["hot_tokens_per_s_per_chip"] == clients * measured / 8 / chips
    assert data["token_ids"] == [[i % dp] * output for i in range(clients)]


@pytest.mark.parametrize(
    "options",
    [
        "--chips 8",
        "--long-context prefill --decode-length 100000",
        "--chips 8 --long-context decode",
        "--chips 16 --long-context prefill",
        "--chips 16 --long-context decode --concurrency 32",
        "--chips 8 --long-context prefill --concurrency 24",
        "--long-context prefill --concurrency 32",
        "--long-context prefill --output-len 0",
        "--long-context decode --trials 0",
        "--long-context prefill --timeout -1",
        "--wait-ready 0",
        "--long-context decode --wait-ready -5",
        "--pipeline --output-len 16",
        "--pipeline --trials 3",
    ],
)
def test_invalid_long_context(tmp_path, monkeypatch, options):
    path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["smoke.py", "--output", str(path), *options.split()]
    )
    with pytest.raises(SystemExit) as error:
        smoke.main()
    assert error.value.code == 2
    assert not path.exists()


def test_long_context_posts_token_ids(monkeypatch):
    from unittest.mock import Mock

    connection = Mock()
    connection.return_value.getresponse.return_value.status = 200
    connection.return_value.getresponse.return_value.read.return_value = b"{}"
    monkeypatch.setattr(smoke, "HTTPConnection", connection)
    prompt = array("H", [32, 31999]) * 45000
    smoke._complete(8000, 15, {"prompt": prompt}, timeout=7200)
    connection.assert_called_once_with("127.0.0.1", 8000, timeout=7200)
    method, path, body, headers = connection.return_value.request.call_args.args
    assert (method, path) == ("POST", "/v1/completions")
    assert headers["X-data-parallel-rank"] == "15"
    assert json.loads(body)["prompt"] == prompt.tolist()


@pytest.mark.parametrize("mode,dp", [("prefill", 2), ("decode", 4)])
def test_original_long_context_defaults(tmp_path, monkeypatch, mode, dp):
    path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["smoke.py", "--output", str(path), "--long-context", mode]
    )
    calls = []

    def request(port, rank, prompt, salt, expected_hit, count):
        calls.append(rank)
        return [42] * count

    monkeypatch.setattr(smoke, "_request", request)
    smoke.main()
    data = json.loads(path.read_text())
    assert (data["chips"], data["trials"], data["per_rank"]) == (4, 1, 8)
    assert data["output_tokens"] == (1 if mode == "prefill" else 1024)
    assert Counter(calls) == {rank: 16 for rank in range(dp)}


def test_long_context_prefill_output_len_and_c8_override(tmp_path, monkeypatch):
    path = tmp_path / "c8.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke.py",
            "--output",
            str(path),
            "--long-context",
            "prefill",
            "--concurrency",
            "8",
            "--output-len",
            "16",
        ],
    )
    hot_counts = []

    def request(port, rank, prompt, salt, expected_hit, count):
        if expected_hit:
            hot_counts.append(count)
        return [42] * count

    monkeypatch.setattr(smoke, "_request", request)
    smoke.main()
    data = json.loads(path.read_text())
    assert (data["concurrency"], data["output_tokens"]) == (8, 16)
    assert hot_counts == [16] * 8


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
