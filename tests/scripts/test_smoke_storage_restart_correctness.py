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
"""CPU unit tests for scripts/vllm/integration/smoke_storage_restart_correctness.py."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_INTEGRATION_DIR = str(
    Path(__file__).resolve().parents[2] / "scripts" / "vllm" / "integration"
)
if _INTEGRATION_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATION_DIR)

import smoke_storage_restart_correctness as restart_smoke  # noqa: E402


@dataclass
class _FakeServerState:
    hit_block_size: int = 128
    max_model_len: int = 1024
    local_hits: int = 0
    ext_hits: int = 0
    disk_hits: int = 0
    mode: str = "cold"  # cold | disk_hit | local_hit | miss | partial | host_only
    output_tokens: list[int] = field(default_factory=lambda: [11, 22, 33])
    output_text: str = "deterministic answer"
    token_offset: int = 0
    emit_disk_metric: bool = True
    lazy_disk_metric: bool = False
    seen_max_tokens: list[int] = field(default_factory=list)

    def tokenize_prompt(self, text: str) -> list[int]:
        words = text.split()
        return [100 + self.token_offset + i for i in range(len(words) + 4)]

    def metrics_text(self) -> str:
        lines = [
            f"vllm:prefix_cache_queries_total {self.local_hits + self.ext_hits}",
            f"vllm:prefix_cache_hits_total {self.local_hits}",
            f"vllm:external_prefix_cache_queries_total {self.ext_hits}",
            f"vllm:external_prefix_cache_hits_total {self.ext_hits}",
        ]
        if self.emit_disk_metric and (not self.lazy_disk_metric or self.disk_hits > 0):
            lines.append(
                "vllm:prompt_tokens_cached_by_source_total"
                '{engine="0",model_name="test-model",source="disk"} '
                f"{self.disk_hits}"
            )
        return "\n".join(lines) + "\n"


@contextmanager
def _fake_vllm_server(state: _FakeServerState) -> Iterator[str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path != "/metrics":
                self.send_error(404)
                return
            raw = state.metrics_text().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            text = body["messages"][0]["content"]
            prompt_ids = state.tokenize_prompt(text)
            n_toks = len(prompt_ids)

            if self.path == "/tokenize":
                self._send_json(
                    200, {"count": n_toks, "max_model_len": state.max_model_len}
                )
                return

            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return

            if "max_tokens" in body:
                state.seen_max_tokens.append(int(body["max_tokens"]))

            expected = ((n_toks - 1) // state.hit_block_size) * state.hit_block_size
            cached = 0
            if state.mode == "disk_hit":
                state.ext_hits += expected
                state.disk_hits += expected
                cached = expected
            elif state.mode == "host_only":
                state.ext_hits += expected
                cached = expected
            elif state.mode == "partial":
                half = max(1, expected // 2)
                state.ext_hits += half
                state.disk_hits += half
                cached = half
            elif state.mode == "local_hit":
                state.local_hits += expected
                cached = expected

            self._send_json(
                200,
                {
                    "prompt_token_ids": prompt_ids,
                    "usage": {
                        "prompt_tokens": n_toks,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    },
                    "choices": [
                        {
                            "token_ids": list(state.output_tokens),
                            "message": {"content": state.output_text},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_record_and_verify_round_trip(tmp_path: Path) -> None:
    snap = tmp_path / "snapshot.json"
    boot1 = _FakeServerState(mode="cold")
    with _fake_vllm_server(boot1) as base1:
        rc = restart_smoke.main(
            [
                "record",
                "--base",
                base1,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--hit-block-size",
                "128",
                "--settle-s",
                "0",
            ]
        )
    assert rc == 0
    assert snap.is_file()

    boot2 = _FakeServerState(mode="disk_hit")
    with _fake_vllm_server(boot2) as base2:
        rc = restart_smoke.main(
            [
                "verify",
                "--base",
                base2,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--require-disk-source",
            ]
        )
    assert rc == 0


def test_record_fails_without_writing_snapshot_when_cold_hits(tmp_path: Path) -> None:
    snap = tmp_path / "snapshot.json"
    warm_boot = _FakeServerState(mode="local_hit")
    with _fake_vllm_server(warm_boot) as base:
        rc = restart_smoke.main(
            [
                "record",
                "--base",
                base,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--hit-block-size",
                "128",
                "--settle-s",
                "0",
            ]
        )
    assert rc == 1
    assert not snap.exists()


@pytest.mark.parametrize(
    ("verify_kwargs", "verify_model", "expected_error"),
    [
        ({"mode": "local_hit"}, "test-model", "local HBM hits"),
        ({"mode": "miss"}, "test-model", "no external hits"),
        ({"mode": "partial"}, "test-model", "partial storage recall"),
        ({"mode": "host_only"}, "test-model", "disk source hit delta"),
        (
            {"mode": "disk_hit", "emit_disk_metric": False},
            "test-model",
            "disk source hit delta=None",
        ),
        (
            {"mode": "disk_hit", "output_tokens": [99, 88], "output_text": "wrong"},
            "test-model",
            "diverged from cold output",
        ),
        ({"mode": "disk_hit", "token_offset": 500}, "test-model", "tokenized"),
        ({"mode": "disk_hit"}, "other-model", "does not match --model"),
    ],
)
def test_verify_rejects_broken_storage_recall(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    verify_kwargs: dict[str, Any],
    verify_model: str,
    expected_error: str,
) -> None:
    snap = tmp_path / "snapshot.json"
    with _fake_vllm_server(_FakeServerState(mode="cold")) as base1:
        assert (
            restart_smoke.main(
                [
                    "record",
                    "--base",
                    base1,
                    "--model",
                    "test-model",
                    "--snapshot",
                    str(snap),
                    "--hit-block-size",
                    "128",
                    "--settle-s",
                    "0",
                ]
            )
            == 0
        )

    boot2 = _FakeServerState(**verify_kwargs)
    with _fake_vllm_server(boot2) as base2:
        rc = restart_smoke.main(
            [
                "verify",
                "--base",
                base2,
                "--model",
                verify_model,
                "--snapshot",
                str(snap),
                "--require-disk-source",
            ]
        )
    assert rc == 1
    assert expected_error in capsys.readouterr().out


def test_verify_rejects_corrupt_or_unsupported_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = tmp_path / "bad.json"
    snap.write_text('{"schema_version": 99, "rungs": []}', encoding="utf-8")
    with _fake_vllm_server(_FakeServerState(mode="disk_hit")) as base:
        rc = restart_smoke.main(
            [
                "verify",
                "--base",
                base,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
            ]
        )
    assert rc == 1
    assert "unsupported snapshot schema_version=99" in capsys.readouterr().out


def test_verify_accepts_lazy_disk_metric_registration(tmp_path: Path) -> None:
    snap = tmp_path / "snapshot.json"
    with _fake_vllm_server(_FakeServerState(mode="cold")) as base1:
        assert (
            restart_smoke.main(
                [
                    "record",
                    "--base",
                    base1,
                    "--model",
                    "test-model",
                    "--snapshot",
                    str(snap),
                    "--hit-block-size",
                    "128",
                    "--settle-s",
                    "0",
                ]
            )
            == 0
        )

    boot2 = _FakeServerState(mode="disk_hit", lazy_disk_metric=True)
    with _fake_vllm_server(boot2) as base2:
        rc = restart_smoke.main(
            [
                "verify",
                "--base",
                base2,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--require-disk-source",
            ]
        )
    assert rc == 0


def test_verify_uses_snapshot_max_tokens_by_default(tmp_path: Path) -> None:
    snap = tmp_path / "snapshot.json"
    with _fake_vllm_server(_FakeServerState(mode="cold")) as base1:
        assert (
            restart_smoke.main(
                [
                    "record",
                    "--base",
                    base1,
                    "--model",
                    "test-model",
                    "--snapshot",
                    str(snap),
                    "--hit-block-size",
                    "128",
                    "--max-tokens",
                    "192",
                    "--settle-s",
                    "0",
                ]
            )
            == 0
        )

    boot2 = _FakeServerState(mode="disk_hit")
    with _fake_vllm_server(boot2) as base2:
        rc = restart_smoke.main(
            [
                "verify",
                "--base",
                base2,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--require-disk-source",
            ]
        )
    assert rc == 0
    assert boot2.seen_max_tokens == [192, 192, 192]


def test_verify_rejects_mismatched_max_tokens_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = tmp_path / "snapshot.json"
    with _fake_vllm_server(_FakeServerState(mode="cold")) as base1:
        assert (
            restart_smoke.main(
                [
                    "record",
                    "--base",
                    base1,
                    "--model",
                    "test-model",
                    "--snapshot",
                    str(snap),
                    "--hit-block-size",
                    "128",
                    "--max-tokens",
                    "192",
                    "--settle-s",
                    "0",
                ]
            )
            == 0
        )

    with _fake_vllm_server(_FakeServerState(mode="disk_hit")) as base2:
        rc = restart_smoke.main(
            [
                "verify",
                "--base",
                base2,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--max-tokens",
                "32",
            ]
        )
    assert rc == 1
    assert "verify max_tokens=32 does not match snapshot max_tokens=192" in (
        capsys.readouterr().out
    )


def test_verify_rejects_non_dict_rung_in_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = tmp_path / "malformed.json"
    snap.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": "test-model",
                "salt": "s",
                "hit_block_size": 128,
                "max_tokens": 64,
                "rungs": ["not-a-dict"],
            }
        ),
        encoding="utf-8",
    )
    with _fake_vllm_server(_FakeServerState(mode="disk_hit")) as base:
        rc = restart_smoke.main(
            [
                "verify",
                "--base",
                base,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
            ]
        )
    assert rc == 1
    assert "each snapshot rung must be a JSON object" in capsys.readouterr().out


def test_record_rejects_empty_token_ids(tmp_path: Path) -> None:
    snap = tmp_path / "snapshot.json"
    with (
        _fake_vllm_server(_FakeServerState(mode="cold", output_tokens=[])) as base,
        pytest.raises(SystemExit, match="non-empty"),
    ):
        restart_smoke.main(
            [
                "record",
                "--base",
                base,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--hit-block-size",
                "128",
                "--settle-s",
                "0",
            ]
        )


def test_record_generates_fresh_salt_by_default(tmp_path: Path) -> None:
    snap1 = tmp_path / "snap1.json"
    snap2 = tmp_path / "snap2.json"
    with _fake_vllm_server(_FakeServerState(mode="cold")) as base:
        for snap in (snap1, snap2):
            assert (
                restart_smoke.main(
                    [
                        "record",
                        "--base",
                        base,
                        "--model",
                        "test-model",
                        "--snapshot",
                        str(snap),
                        "--hit-block-size",
                        "128",
                        "--settle-s",
                        "0",
                    ]
                )
                == 0
            )
    s1 = restart_smoke.RestartSnapshot.from_json(snap1.read_text(encoding="utf-8"))
    s2 = restart_smoke.RestartSnapshot.from_json(snap2.read_text(encoding="utf-8"))
    assert s1.salt.startswith("restart-")
    assert s2.salt.startswith("restart-")
    assert s1.salt != s2.salt


def test_record_rejects_empty_salt(tmp_path: Path) -> None:
    snap = tmp_path / "snap.json"
    with (
        _fake_vllm_server(_FakeServerState(mode="cold")) as base,
        pytest.raises(SystemExit, match="--salt must be non-empty"),
    ):
        restart_smoke.main(
            [
                "record",
                "--base",
                base,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--salt",
                "",
                "--hit-block-size",
                "128",
                "--settle-s",
                "0",
            ]
        )


def test_record_logs_skipped_rungs_when_max_model_len_is_small(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = tmp_path / "snap.json"
    # With hit_block_size=128 and max_tokens=64, 4*128 + 16 = 528 > 400 - 64 = 336,
    # so the 4-block rung is dropped while 1- and 2-block rungs fit.
    with _fake_vllm_server(_FakeServerState(mode="cold", max_model_len=400)) as base:
        rc = restart_smoke.main(
            [
                "record",
                "--base",
                base,
                "--model",
                "test-model",
                "--snapshot",
                str(snap),
                "--hit-block-size",
                "128",
                "--settle-s",
                "0",
            ]
        )
    assert rc == 0
    assert "skipping the [4]-block rungs" in capsys.readouterr().out
    parsed = restart_smoke.RestartSnapshot.from_json(snap.read_text(encoding="utf-8"))
    assert [rung.prefix_blocks for rung in parsed.rungs] == [1, 2]
