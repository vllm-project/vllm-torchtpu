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
"""Unit tests for `scripts/vllm/integration/run_prod_serve_smoke.sh`."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "vllm" / "integration" / "run_prod_serve_smoke.sh"

_FAKE_VLLM = """#!{python}
import http.server
import json
import signal
import sys

port = int(sys.argv[sys.argv.index("--port") + 1])
model = sys.argv[2]


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
        elif self.path == "/v1/models":
            self._send_json({{"data": [{{"id": model}}]}})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.path == "/v1/completions":
            self._send_json({{"choices": [{{"text": " Paris."}}]}})
        elif self.path == "/v1/chat/completions":
            self._send_json(
                {{"choices": [{{"message": {{"content": '{{"city": "Paris"}}'}}}}]}}
            )
        else:
            self.send_response(404)
            self.end_headers()


server = http.server.HTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
server.serve_forever()
"""

_FAKE_DPKG_QUERY = """#!{python}
import json
import os
import pathlib
import sys

args = sys.argv[1:]
log_path = pathlib.Path(os.environ["TEST_DPKG_LOG"])
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

if args != ["-W", "-f=${{Status}}", "ninja-build"]:
    sys.exit(2)

status = {status!r}
if status is None:
    sys.exit(1)
print(status, end="")
"""


def _find_preload_lib() -> str:
    """Return an existing shared library path safe to pass in LD_PRELOAD."""
    maps_path = pathlib.Path("/proc/self/maps")
    if maps_path.is_file():
        for line in maps_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 6 and "libc.so" in parts[-1]:
                candidate = parts[-1]
                if os.path.exists(candidate):
                    return candidate
    raise unittest.SkipTest("Could not locate libc shared library for LD_PRELOAD")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_exec(path: pathlib.Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class TestProdServeSmoke(unittest.TestCase):
    """Hermetic tests for prod-image preflight assertions and smoke flow."""

    def _run_smoke(
        self,
        *,
        extra_tools: tuple[str, ...] = (),
        dpkg_ninja_status: str | None = None,
        include_dpkg_query: bool = True,
        ld_preload: str | None = "AUTO",
    ) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            dpkg_log = tmp / "dpkg_calls.jsonl"

            # Expose only the minimal runtime commands expected in prod.
            for cmd in ("bash", "curl", "ps", "sleep"):
                real = shutil.which(cmd)
                self.assertIsNotNone(real, f"Host missing required tool {cmd!r}")
                (bin_dir / cmd).symlink_to(real)
            (bin_dir / "python3").symlink_to(sys.executable)

            _write_exec(
                bin_dir / "vllm",
                _FAKE_VLLM.format(python=sys.executable),
            )
            if include_dpkg_query:
                _write_exec(
                    bin_dir / "dpkg-query",
                    _FAKE_DPKG_QUERY.format(
                        python=sys.executable, status=dpkg_ninja_status
                    ),
                )

            for tool in extra_tools:
                _write_exec(bin_dir / tool, "#!/usr/bin/env bash\nexit 0\n")

            env = {
                "PATH": str(bin_dir),
                "PORT": str(_free_port()),
                "STARTUP_TIMEOUT_S": "30",
                "TEST_DPKG_LOG": str(dpkg_log),
            }
            if ld_preload == "AUTO":
                env["LD_PRELOAD"] = _find_preload_lib()
            elif ld_preload is not None:
                env["LD_PRELOAD"] = ld_preload

            proc = subprocess.run(
                [str(bin_dir / "bash"), str(_SCRIPT)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            dpkg_calls = (
                [
                    json.loads(line)
                    for line in dpkg_log.read_text(encoding="utf-8").splitlines()
                ]
                if dpkg_log.exists()
                else []
            )
            return proc, dpkg_calls

    def test_allows_pypi_ninja_when_debian_ninja_build_is_absent(self) -> None:
        proc, dpkg_calls = self._run_smoke(
            extra_tools=("ninja",), dpkg_ninja_status=None
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("PROD_SERVE_SMOKE_OK", proc.stdout)
        self.assertEqual(dpkg_calls, [["-W", "-f=${Status}", "ninja-build"]])

    def test_allows_removed_not_purged_debian_ninja_build(self) -> None:
        proc, dpkg_calls = self._run_smoke(
            extra_tools=("ninja",), dpkg_ninja_status="deinstall ok config-files"
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("PROD_SERVE_SMOKE_OK", proc.stdout)
        self.assertEqual(dpkg_calls, [["-W", "-f=${Status}", "ninja-build"]])

    def test_rejects_debian_ninja_build_package(self) -> None:
        proc, dpkg_calls = self._run_smoke(
            extra_tools=("ninja",), dpkg_ninja_status="install ok installed"
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn(
            "PROD_SERVE_SMOKE_FAIL: unexpected Debian package "
            "'ninja-build' in prod image",
            proc.stderr,
        )
        self.assertEqual(dpkg_calls, [["-W", "-f=${Status}", "ninja-build"]])

    def test_rejects_missing_dpkg_query(self) -> None:
        proc, dpkg_calls = self._run_smoke(include_dpkg_query=False)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(
            "PROD_SERVE_SMOKE_FAIL: expected dpkg-query in prod image", proc.stderr
        )
        self.assertEqual(dpkg_calls, [])

    def test_rejects_disallowed_os_build_tools(self) -> None:
        for tool in ("gcc", "g++", "cmake", "git"):
            with self.subTest(tool=tool):
                proc, _ = self._run_smoke(extra_tools=(tool,))
                self.assertEqual(proc.returncode, 1)
                self.assertIn(
                    f"PROD_SERVE_SMOKE_FAIL: unexpected build tool "
                    f"'{tool}' in prod image",
                    proc.stderr,
                )

    def test_rejects_missing_ld_preload(self) -> None:
        for ld_preload in (None, "/nonexistent/libtcmalloc.so.4"):
            with self.subTest(ld_preload=ld_preload):
                proc, _ = self._run_smoke(ld_preload=ld_preload)
                self.assertEqual(proc.returncode, 1)
                self.assertIn(
                    "PROD_SERVE_SMOKE_FAIL: LD_PRELOAD is unset or missing",
                    proc.stderr,
                )


if __name__ == "__main__":
    unittest.main()
