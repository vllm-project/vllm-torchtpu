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
"""Stub commands for the CI shell script tests.

write_stub puts an executable named after a command (docker, buildkite-agent,
...) in a directory the test puts first on PATH. Each call appends
{"cmd", "args", "env"} to the JSON-lines file named by TEST_CALL_LOG, where
"env" holds the variables named in TEST_LOG_ENV (comma-separated), then runs
the stub's own body, which sees `args` (sys.argv[1:]).
"""

from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
import sys

STUB_TEMPLATE = """#!{python}
import json
import os
import pathlib
import sys

log_path = pathlib.Path(os.environ["TEST_CALL_LOG"])
args = sys.argv[1:]
logged_env = {{
    k: os.environ.get(k) for k in os.environ.get("TEST_LOG_ENV", "").split(",") if k
}}
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"cmd": {cmd!r}, "args": args, "env": logged_env}}) + "\\n")
{body}
"""


def write_stub(bin_dir: pathlib.Path, cmd: str, body: str) -> None:
    path = bin_dir / cmd
    path.write_text(
        STUB_TEMPLATE.format(python=sys.executable, cmd=cmd, body=body.lstrip()),
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def read_calls(log_path: pathlib.Path) -> list[dict[str, object]]:
    if not log_path.exists():
        return []
    return [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
    ]


def docker_calls(calls: list[dict[str, object]], subcmd: str) -> list[list[str]]:
    return [
        c["args"]
        for c in calls
        if c["cmd"] == "docker"
        and isinstance(c["args"], list)
        and c["args"][:1] == [subcmd]
    ]


def meta_sets(calls: list[dict[str, object]]) -> list[tuple[str, str]]:
    return [
        (c["args"][2], c["args"][3])
        for c in calls
        if c["cmd"] == "buildkite-agent"
        and isinstance(c["args"], list)
        and c["args"][:2] == ["meta-data", "set"]
    ]


def agent_calls(
    calls: list[dict[str, object]], *prefix: str
) -> list[dict[str, object]]:
    """The buildkite-agent calls whose arguments start with `prefix`."""
    return [
        c
        for c in calls
        if c["cmd"] == "buildkite-agent"
        and isinstance(c["args"], list)
        and c["args"][: len(prefix)] == list(prefix)
    ]


def git_env() -> dict[str, str]:
    """The environment for a test's own git calls: no GIT_* from the caller,
    no global or system config (say commit.gpgsign), a fixed identity."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return {
        **env,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }


def git(repo: pathlib.Path, *args: str) -> str:
    """Runs git in `repo` with git_env(); returns its stripped output."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=git_env(),
    ).stdout.strip()
