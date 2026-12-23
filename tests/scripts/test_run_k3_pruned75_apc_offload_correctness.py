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
"""CPU harness tests for run_k3_pruned75_apc_offload_correctness.sh.

Runs the real shell script and the real ``smoke_storage_restart_correctness.py``
against a local stub ``vllm`` HTTP server with stubbed ``pkill``, ``pgrep``,
and ``sleep`` on a private ``PATH``, so host processes are never touched and
CLI drift between the shell wrapper and the Python smoke fails in PR CI.

Note: because the shell script uses ``record``'s built-in 15 s settle wait,
the two-boot round-trip test sleeps 15 s once during Boot 1.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import signal
import socket
import stat
import subprocess
import sys
import textwrap

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = (
    _REPO_ROOT
    / "scripts"
    / "vllm"
    / "integration"
    / "run_k3_pruned75_apc_offload_correctness.sh"
)

_FAKE_VLLM_BODY = """\
import hashlib
import contextlib
import json
import os
import pathlib
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def _parse_flag(args: list[str], flag: str, default: str = "") -> str:
    for idx, arg in enumerate(args):
        if arg == flag and idx + 1 < len(args):
            return args[idx + 1]
    return default

def main() -> int:
    args = sys.argv[1:]
    log_dir = pathlib.Path(os.environ["STUB_LOG_DIR"])
    with (log_dir / "vllm_boots.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(args) + "\\n")

    if os.environ.get("FAKE_VLLM_FAIL_STARTUP") == "1":
        print("simulated startup failure", flush=True)
        return 1

    port = int(_parse_flag(args, "--port", "8000"))
    max_model_len = int(_parse_flag(args, "--max-model-len", "8192"))
    served_model = _parse_flag(args, "--served-model-name", "mgoin/Kimi-K3-pruned75")
    hit_block_size = int(os.environ.get("FAKE_VLLM_HIT_BLOCK_SIZE", "680"))
    kvt_raw = _parse_flag(args, "--kv-transfer-config", "{}")
    kvt = json.loads(kvt_raw) if kvt_raw else {}
    extra = kvt.get("kv_connector_extra_config") or {}
    storage_dir_raw = extra.get("raiden_storage_path", "")
    storage_dir = pathlib.Path(storage_dir_raw) if storage_dir_raw else None

    state = {
        "local_hits": 0,
        "ext_hits": 0,
        "host_hits": 0,
        "disk_hits": 0,
        "hbm_keys": set(),
    }

    class _ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *msg_args: object) -> None:
            del format, msg_args

        def _send_json(self, code: int, payload: dict[str, object]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/metrics":
                lines = [
                    "vllm:prefix_cache_queries_total "
                    f"{state['local_hits'] + state['ext_hits']}",
                    f"vllm:prefix_cache_hits_total {state['local_hits']}",
                    f"vllm:external_prefix_cache_queries_total {state['ext_hits']}",
                    f"vllm:external_prefix_cache_hits_total {state['ext_hits']}",
                    "vllm:prompt_tokens_cached_by_source_total"
                    f'{{engine="0",model_name="{served_model}",source="device"}} '
                    f"{state['local_hits']}",
                    "vllm:prompt_tokens_cached_by_source_total"
                    f'{{engine="0",model_name="{served_model}",source="host"}} '
                    f"{state['host_hits']}",
                    "vllm:prompt_tokens_cached_by_source_total"
                    f'{{engine="0",model_name="{served_model}",source="disk"}} '
                    f"{state['disk_hits']}",
                ]
                raw = ("\\n".join(lines) + "\\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/completions":
                self._send_json(200, {"choices": [{"text": "ok"}]})
                return

            text = body["messages"][0]["content"]
            prompt_ids = [100 + i for i in range(len(text.split()) + 4)]
            n_toks = len(prompt_ids)
            if self.path == "/tokenize":
                self._send_json(
                    200, {"count": n_toks, "max_model_len": max_model_len}
                )
                return
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return

            expected = ((n_toks - 1) // hit_block_size) * hit_block_size
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            shard = storage_dir / f"{key}.bin" if storage_dir is not None else None
            cached = 0
            if key in state["hbm_keys"]:
                state["local_hits"] += expected
                cached = expected
            elif shard is not None and shard.is_file():
                state["ext_hits"] += expected
                state["disk_hits"] += expected
                state["hbm_keys"].add(key)
                cached = expected
            else:
                state["hbm_keys"].add(key)
                if shard is not None:
                    shard.write_bytes(b"stub-kv-shard")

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
                            "token_ids": [11, 22, 33],
                            "message": {"content": "deterministic answer"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    server = _ReusableHTTPServer(("127.0.0.1", port), _Handler)

    def _shutdown(signum: int, frame: object) -> None:
        del signum, frame
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"Using KV cache block size: {hit_block_size}", flush=True)
    print(f"KV cache attention shape=(64, {hit_block_size}, 1, 576)", flush=True)
    print("KVCacheStore up", flush=True)
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
    return 0

if __name__ == "__main__":
    sys.exit(main())
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


def _write_executable(path: pathlib.Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class _Harness:
    """Runs the K3 offload shell script with hermetic CLI stubs."""

    def __init__(self, tmp_path: pathlib.Path) -> None:
        self.tmp_path = tmp_path
        self.run_root = tmp_path / "run_root"
        self.tmpdir = tmp_path / "tmpdir"
        self.tmpdir.mkdir()
        self.stub_logs = tmp_path / "stub_logs"
        self.stub_logs.mkdir()
        self.bin_dir = tmp_path / "bin"
        self.bin_dir.mkdir()

        _write_executable(
            self.bin_dir / "vllm",
            f"#!{sys.executable}\n{_FAKE_VLLM_BODY}",
        )
        _write_executable(
            self.bin_dir / "pkill",
            textwrap.dedent(
                """\
                #!/bin/bash
                printf '%s\\n' "$*" >> "$STUB_LOG_DIR/pkill.calls"
                exit 0
                """
            ),
        )
        _write_executable(
            self.bin_dir / "pgrep",
            textwrap.dedent(
                """\
                #!/bin/bash
                printf '%s\\n' "$*" >> "$STUB_LOG_DIR/pgrep.calls"
                exit 1
                """
            ),
        )
        _write_executable(
            self.bin_dir / "sleep",
            f"#!{sys.executable}\n"
            "import os, pathlib, sys, time\n"
            'with (pathlib.Path(os.environ["STUB_LOG_DIR"]) / "sleep.calls")'
            '.open("a", encoding="utf-8") as fh:\n'
            '    fh.write(" ".join(sys.argv[1:]) + "\\n")\n'
            "time.sleep(0.05)\n",
        )

    def run(
        self, *args: str, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        port = _free_port()
        controller_port = _free_port()
        while controller_port == port:
            controller_port = _free_port()

        py_dir = str(pathlib.Path(sys.executable).parent)
        run_env = {
            "PATH": f"{self.bin_dir}:{py_dir}:/usr/bin:/bin",
            "STUB_LOG_DIR": str(self.stub_logs),
            "RUN_ROOT": str(self.run_root),
            "TMPDIR": str(self.tmpdir),
            "MODEL": "stub-model-dir",
            "PORT": str(port),
            "RAIDEN_CONTROLLER_PORT": str(controller_port),
            "STARTUP_TIMEOUT_S": "30",
            **(env or {}),
        }
        proc = subprocess.Popen(
            ["bash", str(_SCRIPT_PATH), *args],
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=120)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            if proc.poll() is None:
                proc.wait()
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)

    def pkill_calls(self) -> list[str]:
        log = self.stub_logs / "pkill.calls"
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def vllm_boots(self) -> list[list[str]]:
        log = self.stub_logs / "vllm_boots.jsonl"
        if not log.exists():
            return []
        return [
            json.loads(line)
            for line in log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


def _kvt_from_vllm_args(argv: list[str]) -> dict[str, object]:
    idx = argv.index("--kv-transfer-config")
    return json.loads(argv[idx + 1])


def test_storage_restart_two_boot_round_trip(tmp_path: pathlib.Path) -> None:
    harness = _Harness(tmp_path)
    proc = harness.run("--storage-restart")

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "STORAGE_RESTART_RECORD_OK" in proc.stdout
    assert "STORAGE_RESTART_VERIFY_OK" in proc.stdout
    assert "K3_APC_OFFLOAD_OK" in proc.stdout
    assert (harness.run_root / "logs" / "restart_snapshot.json").is_file()

    boots = harness.vllm_boots()
    assert len(boots) == 2
    extra1 = _kvt_from_vllm_args(boots[0])["kv_connector_extra_config"]
    extra2 = _kvt_from_vllm_args(boots[1])["kv_connector_extra_config"]
    assert isinstance(extra1, dict) and isinstance(extra2, dict)
    storage_dir = pathlib.Path(str(extra1["raiden_storage_path"]))
    assert storage_dir == pathlib.Path(str(extra2["raiden_storage_path"]))
    assert storage_dir.parent == harness.tmpdir.resolve()
    assert extra1["raiden_storage_model_name"] == "mgoin/Kimi-K3-pruned75"
    assert extra2["raiden_storage_model_name"] == "mgoin/Kimi-K3-pruned75"
    assert extra1["raiden_storage_properties"] == "direct_io=false"
    assert extra2["raiden_storage_properties"] == "direct_io=false"
    assert not storage_dir.exists()
    assert harness.pkill_calls()


@pytest.mark.parametrize(
    "bad_args",
    [
        ("--unknown-flag",),
        ("--storage-dir", "/tmp"),
        ("--direct-io", "true"),
        ("--settle-s", "1"),
    ],
)
def test_removed_and_unknown_flags_rejected_before_launch(
    tmp_path: pathlib.Path, bad_args: tuple[str, ...]
) -> None:
    harness = _Harness(tmp_path)
    proc = harness.run(*bad_args)

    assert proc.returncode == 1
    assert "K3_APC_OFFLOAD_FAIL: unknown argument:" in proc.stdout
    assert harness.vllm_boots() == []
    assert harness.pkill_calls() == []


def test_post_trap_prelaunch_failure_never_calls_pkill_and_cleans_storage_dir(
    tmp_path: pathlib.Path,
) -> None:
    harness = _Harness(tmp_path)
    proc = harness.run("--storage-restart", env={"CPU_BYTES_TO_USE": "not-an-int"})

    assert proc.returncode == 1
    assert "failed to build --kv-transfer-config" in proc.stdout
    assert harness.vllm_boots() == []
    assert harness.pkill_calls() == []
    assert list(harness.tmpdir.iterdir()) == []


def test_startup_failure_still_stops_server_and_cleans_storage_dir(
    tmp_path: pathlib.Path,
) -> None:
    harness = _Harness(tmp_path)
    proc = harness.run("--storage-restart", env={"FAKE_VLLM_FAIL_STARTUP": "1"})

    assert proc.returncode == 1
    assert "exited during startup" in proc.stdout
    assert len(harness.vllm_boots()) == 1
    assert harness.pkill_calls()
    assert list(harness.tmpdir.iterdir()) == []
