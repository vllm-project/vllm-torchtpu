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
"""Tests for endpoint_url.py, run_benchmarks.sh, and run_eval_flow.sh flags.

Every test runs against a hermetic copy of ``scripts/vllm/benchmarking`` under
``tmp_path`` with fixture configs, stubbed client CLIs (``lm_eval``,
``evalscope``, ``vllm``, ``curl``), and a stubbed ``cleanup_server.sh``. The
``json_schema`` suite runs the real ``eval_json_schema.py`` against the fixture
gateway. Nothing writes to the repository tree or kills host processes.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import pathlib
import shutil
import socket
import stat
import subprocess
import sys
from typing import Any

import pytest
import yaml
from jax.experimental.pallas import tpu as pltpu

from tests.scripts.conftest import _Gateway, chat_completion

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BENCHMARKING_SRC = _REPO_ROOT / "scripts" / "vllm" / "benchmarking"
_COPIED_FILES = (
    "endpoint_url.py",
    "eval_env.sh",
    "eval_json_schema.py",
    "run_eval_flow.sh",
    "run_benchmarks.sh",
    "upload_results.py",
    "agentx_points.py",
    "bench_metrics.py",
    "bq_utils.py",
    "check_baseline_updates.py",
    "check_regression.py",
    "baseline_policy.py",
    "roofline_gate.py",
    "agentx_gate.py",
    "publish_perf_dashboard.py",
    "validate_evals.py",
    "engine_config.py",
)
# Data the flow's suites read: lm_eval task definitions, and the json_schema
# suite's task configs with the schemas and the dataset they point at.
_COPIED_DIRS = (
    "lm_eval_tasks",
    "task_configs",
    "structured_schemas",
    "datasets",
    "schema",
    "loads",
)
_JSON_SCHEMA_PASS_RULE = "baselines/eval/json_schema.pass_rule.baseline.json"

_FIXTURE_CONFIG = "fixture-model"
_MULTIMODAL_CONFIG = "fixture-multimodal"
_CONFIG_MODEL = "FixtureOrg/Fixture-Model"
_FIXTURE_CONFIG_BODY = f"""MODEL="{_CONFIG_MODEL}"
TENSOR_PARALLELISM=1
DATA_PARALLELISM=1
ISL_OSL_CONFIGS="128:64"
CONCURRENCY_OPTIONS="1"
NUM_PROMPTS=4
RANDOM_RANGE_RATIO=0.1
EVAL_TOLERANCE=0.05
"""

# Shaped like configs/qwen3-0.6b-ngram.sh: spec_bench configs set no
# RANDOM_RANGE_RATIO or EVAL_TOLERANCE.
_SPEC_BENCH_CONFIG = "fixture-spec-bench"
_SPEC_BENCH_CONFIG_BODY = f"""MODEL="{_CONFIG_MODEL}"
TENSOR_PARALLELISM=1
DATA_PARALLELISM=1
BENCHMARK_MODE="spec_bench"
SPEC_METHOD="ngram"
SPEC_K_LIST="0 2"
SPEC_BS_LIST="1"
"""

_spec = importlib.util.spec_from_file_location(
    "endpoint_url", _BENCHMARKING_SRC / "endpoint_url.py"
)
assert _spec is not None and _spec.loader is not None
endpoint_url = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(endpoint_url)

_RECORD_ARGV = """#!/bin/bash
printf '%s\\n' "$@" >> "$STUB_LOG_DIR/$(basename "$0").args"
"""

_VLLM_STUB = """#!/bin/bash
printf '%s\\n' "$@" >> "$STUB_LOG_DIR/vllm.args"
if [ "${1:-}" = "serve" ]; then
    echo "$$" > "$STUB_LOG_DIR/vllm_serve.pid"
    touch "$STUB_LOG_DIR/server.ready"
    exec sleep 30
fi
"""

_CURL_STUB = """#!/bin/bash
case "$*" in
    */health*)
        [ -f "$STUB_LOG_DIR/server.ready" ] && exit 0
        exit 7
        ;;
esac
exit 1
"""

_CLEANUP_STUB = """#!/bin/bash
echo "cleanup" >> "$STUB_LOG_DIR/cleanup_server.args"
if [ -f "$STUB_LOG_DIR/vllm_serve.pid" ]; then
    kill "$(cat "$STUB_LOG_DIR/vllm_serve.pid")" 2>/dev/null || true
    rm -f "$STUB_LOG_DIR/vllm_serve.pid" "$STUB_LOG_DIR/server.ready"
fi
"""

# Stands in for a repo Python script, so a test can read the arguments the flow
# gave it and the script never reaches a database or the network. Guarded by
# __main__ so importing a stubbed script from a sibling (such as
# upload_results.py importing check_regression) never records the importer's
# argv into the stub's log.
_PYTHON_RECORD_ARGV = """import os
import pathlib
import sys

if __name__ == "__main__":
    log = pathlib.Path(os.environ["STUB_LOG_DIR"]) / (
        pathlib.Path(__file__).stem + ".args"
    )
    with log.open("a") as f:
        f.writelines(arg + "\\n" for arg in sys.argv[1:])
"""

# evalscope must leave a report behind, or the flow fails the suite.
_EVALSCOPE_STUB = (
    _RECORD_ARGV
    + """
while [ $# -gt 0 ]; do
    if [ "$1" = "--work-dir" ]; then work_dir="$2"; fi
    shift
done
mkdir -p "$work_dir/reports/stub"
echo '{"score": 0.5, "num": 4}' > "$work_dir/reports/stub/mmmu_pro.json"
"""
)


class _Flow:
    """Runs scripts in a hermetic copy of ``scripts/vllm/benchmarking``."""

    def __init__(self, tmp_path: pathlib.Path, server: _Gateway):
        # The already-running server of --host runs: it lists the fixture
        # config's MODEL, which the flow checks before it sends a request.
        self.server = server
        self.host_args = ("--host", "127.0.0.1", "--port", str(server.port))
        self._tmp_path = tmp_path
        self._repo = tmp_path / "repo"
        self._bench_dir = self._repo / "scripts" / "vllm" / "benchmarking"
        self._configs_dir = self._bench_dir / "configs"
        self._configs_dir.mkdir(parents=True)
        self._evals_dir = (
            self._repo
            / "src"
            / "vllm_torchtpu"
            / "models"
            / "fixture_model"
            / "validation"
            / "evals"
        )
        self._evals_dir.mkdir(parents=True)
        qwen_val_rel = pathlib.Path("src/vllm_torchtpu/models/qwen3_5/validation")
        shutil.copytree(_REPO_ROOT / qwen_val_rel, self._repo / qwen_val_rel)
        self._qwen_evals_dir = self._repo / qwen_val_rel / "evals"
        (self._bench_dir / "baselines" / "eval").mkdir(parents=True)
        (self._bench_dir / "baselines" / "perf").mkdir(parents=True)
        for name in _COPIED_DIRS:
            shutil.copytree(_BENCHMARKING_SRC / name, self._bench_dir / name)
        for name in (*_COPIED_FILES, _JSON_SCHEMA_PASS_RULE):
            shutil.copy2(_BENCHMARKING_SRC / name, self._bench_dir / name)

        cleanup_script = self._bench_dir / "cleanup_server.sh"
        cleanup_script.write_text(_CLEANUP_STUB)
        cleanup_script.chmod(cleanup_script.stat().st_mode | stat.S_IXUSR)

        self.write_config(_FIXTURE_CONFIG, _FIXTURE_CONFIG_BODY)
        self.write_config(_MULTIMODAL_CONFIG, _FIXTURE_CONFIG_BODY)
        self.write_config(_SPEC_BENCH_CONFIG, _SPEC_BENCH_CONFIG_BODY)
        self.results_dir = tmp_path / "results"

        self._stub_logs = tmp_path / "stub_logs"
        self._stub_logs.mkdir()
        self._bin = tmp_path / "bin"
        self._bin.mkdir()
        for name, body in (
            ("lm_eval", _RECORD_ARGV),
            ("vllm", _VLLM_STUB),
            ("curl", _CURL_STUB),
            ("evalscope", _EVALSCOPE_STUB),
        ):
            stub = self._bin / name
            stub.write_text(body)
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

        # run_benchmarks.sh checks that the vllm package can be found.
        self._site = tmp_path / "site"
        (self._site / "vllm").mkdir(parents=True)
        (self._site / "vllm" / "__init__.py").write_text("")

    def write_config(self, name: str, body: str) -> str:
        (self._configs_dir / f"{name}.sh").write_text(body)
        return name

    def stub_python_script(self, name: str) -> None:
        """Replaces ``<name>.py`` with a stub; ``argv(name)`` reads its calls."""
        (self._bench_dir / f"{name}.py").write_text(_PYTHON_RECORD_ARGV)

    def write_perf_baseline(
        self,
        config: str = _FIXTURE_CONFIG,
        payload: dict[str, Any] | None = None,
        chip: str = "v7x",
    ) -> str:
        """Writes a per-chip perf baseline; returns the path the flow passes on."""
        relative = (
            f"scripts/vllm/benchmarking/baselines/perf/{chip}/{config}.baseline.json"
        )
        (self._repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (self._repo / relative).write_text(json.dumps(payload or {}))
        return relative

    def write_roofline_targets(self, payload: dict[str, Any], chip: str = "v7x") -> str:
        """Writes a per-chip roofline_targets.json; returns its repo-relative path."""
        relative = (
            f"scripts/vllm/benchmarking/baselines/perf/{chip}/roofline_targets.json"
        )
        (self._repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (self._repo / relative).write_text(json.dumps(payload))
        return relative

    def write_perf_result(self, cell_key: str, payload: dict[str, Any]) -> pathlib.Path:
        """Writes a bench_serve cell JSON inside ``self.results_dir``."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / f"{cell_key}.json"
        path.write_text(json.dumps(payload))
        return path

    def _base_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        py_bin = pathlib.Path(sys.executable).parent
        return {
            "PYTHONPATH": f"{self._site}{os.pathsep}{_REPO_ROOT / 'src'}",
            "PATH": f"{self._bin}{os.pathsep}{py_bin}{os.pathsep}/usr/bin:/bin",
            "STUB_LOG_DIR": str(self._stub_logs),
            "LM_EVAL_REQUEST_CACHE_ROOT": str(self._tmp_path / "cache"),
            **(extra or {}),
        }

    def run(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        config: str = _FIXTURE_CONFIG,
        skip_upload_and_perf_check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        proc = self.run_unchecked(
            *args,
            env=env,
            config=config,
            skip_upload_and_perf_check=skip_upload_and_perf_check,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return proc

    def run_unchecked(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        config: str = _FIXTURE_CONFIG,
        skip_upload_and_perf_check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        skip_flags = (
            ["--skip-db-upload", "--skip-perf-check"]
            if skip_upload_and_perf_check
            else []
        )
        return subprocess.run(
            [
                "bash",
                str(self._bench_dir / "run_eval_flow.sh"),
                "--config",
                config,
                "--results-dir",
                str(self.results_dir),
                *skip_flags,
                *args,
            ],
            cwd=str(self._repo),
            env=self._base_env(env),
            capture_output=True,
            text=True,
        )

    def run_benchmarks(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        config: str = _FIXTURE_CONFIG,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "bash",
                str(self._bench_dir / "run_benchmarks.sh"),
                "--config",
                config,
                "--results-dir",
                str(self._tmp_path / "bench_results"),
                *args,
            ],
            cwd=str(self._repo),
            env=self._base_env(env),
            capture_output=True,
            text=True,
        )

    def argv(self, client: str) -> list[str]:
        """The arguments of every call to ``client``, or [] if it never ran."""
        log = self._stub_logs / f"{client}.args"
        return log.read_text().splitlines() if log.exists() else []

    def clear_argv(self, client: str) -> None:
        """Clears recorded arguments for ``client`` between calls in one test."""
        (self._stub_logs / f"{client}.args").unlink(missing_ok=True)

    def values(self, client: str, flag: str) -> list[str]:
        """Each value ``client`` was given for ``flag``, in call order."""
        argv = self.argv(client)
        return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]

    def option(self, client: str, flag: str) -> set[str]:
        """Every distinct value ``client`` was given for ``flag``, over all calls."""
        return set(self.values(client, flag))


@pytest.fixture
def flow(tmp_path, make_gateway):
    return _Flow(tmp_path, make_gateway("", [_CONFIG_MODEL]))


# --- Shared endpoint URL helper tests ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("gw.example.com", "http://gw.example.com:8000"),
        ("gw.example.com/prefix", "http://gw.example.com:8000/prefix"),
        ("gw.example.com:9000/v1", "http://gw.example.com:9000"),
        ("v1", "http://v1:8000"),
        ("http://v1", "http://v1"),
        ("http://v1/v1", "http://v1"),
        ("http://v1/v1/", "http://v1"),
        ("http://gw.example.com", "http://gw.example.com"),
        ("https://gw.example.com", "https://gw.example.com"),
        ("https://gw.example.com:8443/prefix/", "https://gw.example.com:8443/prefix"),
        ("https://gw.example.com/prefix/v1/", "https://gw.example.com/prefix"),
        ("http://[::1]:8000", "http://[::1]:8000"),
        ("[::1]", "http://[::1]:8000"),
    ],
)
def test_normalize_base_url_valid(raw, expected):
    assert endpoint_url.normalize_base_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "ftp://gw.example.com",
        "http://",
        "http://gw.example.com/v1?key=1",
        "http://gw.example.com#frag",
        "http://gw.example.com:notaport",
        "http://user:secret@gw.example.com",
        "http://gw.example.com /bad",
        "http://gw.example.com/v1/chat/completions",
        "https://gw.example.com/prefix/v1/chat/completions",
        "http://gw.example.com/v1/models",
        "http://gw.example.com/v1/v1",
        "gw.example.com:",
        "http://gw.example.com:",
        "http:/gw.example.com",
    ],
)
def test_normalize_base_url_rejects_invalid_and_route_urls(raw):
    with pytest.raises(ValueError, match="Invalid --base-url"):
        endpoint_url.normalize_base_url(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "http://user:s3cret@gw.example.com",
        "user:s3cret@gw.example.com",
        "http://user:s3cret@gw.example.com /bad",
        "http://user:s3cret@gw.example.com:notaport",
        "http://user:s3cret@gw.example.com/v1/models",
        "ftp://user:s3cret@gw.example.com",
    ],
)
def test_normalize_base_url_error_does_not_show_a_value_with_userinfo(raw):
    with pytest.raises(ValueError, match="Invalid --base-url") as excinfo:
        endpoint_url.normalize_base_url(raw)

    assert "s3cret" not in str(excinfo.value)
    assert "user:" not in str(excinfo.value)


def test_normalize_base_url_error_shows_a_value_without_userinfo():
    with pytest.raises(ValueError, match="Invalid --base-url: ftp://gw.example.com$"):
        endpoint_url.normalize_base_url("ftp://gw.example.com")


def test_list_served_models_sends_bearer_token(make_gateway):
    gateway = make_gateway("/gw", ["authed-model"], required_api_key="secret-token")

    with pytest.raises(endpoint_url.ModelLookupError, match="401"):
        endpoint_url.list_served_models(gateway.url)
    assert endpoint_url.list_served_models(gateway.url, api_key="secret-token") == [
        "authed-model"
    ]
    assert gateway.seen_auth_headers == [None, "Bearer secret-token"]


@pytest.mark.parametrize("model_ids", [[], ["only-model"], ["model-a", "model-b"]])
def test_list_served_models_returns_every_listed_id(make_gateway, model_ids):
    gateway = make_gateway("", model_ids)

    assert endpoint_url.list_served_models(gateway.url) == model_ids


def test_list_served_models_skips_entries_without_a_string_id(make_gateway):
    body = json.dumps({"data": [{"id": 7}, "text", {"id": "only-model"}]}).encode()
    gateway = make_gateway("", [], models_reply=(200, body))

    assert endpoint_url.list_served_models(gateway.url) == ["only-model"]


@pytest.mark.parametrize(
    ("models_reply", "message"),
    [
        pytest.param((500, b"{}"), "HTTP Error 500", id="http_error"),
        pytest.param((200, b"not json"), "Expecting value", id="malformed_json"),
        pytest.param((200, b"[]"), "not a JSON model list", id="json_not_an_object"),
        pytest.param(
            (200, b'{"error": "no models"}'),
            "not a JSON model list",
            id="no_data_list",
        ),
    ],
)
def test_list_served_models_raises_when_the_lookup_fails(
    make_gateway, models_reply, message
):
    gateway = make_gateway("", ["unused"], models_reply=models_reply)

    with pytest.raises(endpoint_url.ModelLookupError, match=message):
        endpoint_url.list_served_models(gateway.url)


def test_list_served_models_raises_when_nothing_is_listening():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

        with pytest.raises(endpoint_url.ModelLookupError, match="Connection refused"):
            endpoint_url.list_served_models(f"http://127.0.0.1:{port}")


@pytest.mark.parametrize(
    ("listed", "served_model_name", "expected"),
    [
        pytest.param(["cfg"], None, "cfg", id="config_model_listed"),
        pytest.param(["a", "cfg"], None, "cfg", id="several_with_config_model"),
        pytest.param(["a", "b"], "b", "b", id="explicit_name_listed"),
        pytest.param(["b"], "b", "b", id="explicit_name_is_the_single_one"),
    ],
)
def test_choose_served_model_returns_a_listed_name(listed, served_model_name, expected):
    name = endpoint_url.choose_served_model(
        listed,
        config_model="cfg",
        served_model_name=served_model_name,
    )

    assert name == expected


@pytest.mark.parametrize(
    ("listed", "served_model_name", "message"),
    [
        pytest.param(
            [],
            None,
            "the config's MODEL 'cfg' is not a model the endpoint serves "
            "(it lists: no models)",
            id="no_ids",
        ),
        pytest.param(
            ["a", "b"],
            None,
            "the config's MODEL 'cfg' is not a model the endpoint serves "
            "(it lists: a, b)",
            id="several_without_config_model",
        ),
        pytest.param(
            ["a"],
            None,
            "the config's MODEL 'cfg' is not a model the endpoint serves (it lists: a)",
            id="single_other_name_not_adopted",
        ),
        pytest.param(
            ["a", "cfg"],
            "x",
            "--served-model-name 'x' is not a model the endpoint serves "
            "(it lists: a, cfg)",
            id="explicit_name_not_listed",
        ),
    ],
)
def test_choose_served_model_raises_for_a_name_the_endpoint_does_not_list(
    listed, served_model_name, message
):
    with pytest.raises(endpoint_url.ModelNotServedError) as excinfo:
        endpoint_url.choose_served_model(
            listed,
            config_model="cfg",
            served_model_name=served_model_name,
        )

    assert str(excinfo.value) == message


def test_resolve_model_info_and_cli_subcommand(make_gateway, monkeypatch, capsys):
    gw = make_gateway(
        "/gw",
        ["model-a", "model-b"],
        required_api_key="gw-secret",
        max_model_len=65536,
    )
    assert endpoint_url.resolve_model_info(gw.url, api_key="gw-secret") == (
        "model-a",
        65536,
    )
    assert endpoint_url.resolve_model_info(
        gw.url, model="model-b", api_key="gw-secret"
    ) == ("model-b", 65536)

    monkeypatch.setenv("OPENAI_API_KEY", "gw-secret")
    assert endpoint_url.main(["model-info", gw.url, "--model", "model-b"]) == 0
    assert capsys.readouterr().out.strip() == "model-b\t65536"

    assert endpoint_url.main(["model-info", gw.url, "--model", "missing"]) == 3
    err = capsys.readouterr().err
    assert "missing" in err and "model-a, model-b" in err


@pytest.mark.parametrize(
    ("raw_cards", "expected_len"),
    [
        pytest.param([{"id": "m"}], None, id="absent"),
        pytest.param([{"id": "m", "max_model_len": 0}], None, id="zero"),
        pytest.param([{"id": "m", "max_model_len": -1}], None, id="negative"),
        pytest.param([{"id": "m", "max_model_len": True}], None, id="bool"),
        pytest.param([{"id": "m", "max_model_len": "4096"}], None, id="string"),
        pytest.param([{"id": "m", "max_model_len": 32768}], 32768, id="valid_int"),
    ],
)
def test_resolve_model_info_validates_max_model_len(
    make_gateway, raw_cards, expected_len
):
    body = json.dumps({"data": raw_cards}).encode("utf-8")
    gw = make_gateway("", [], models_reply=(200, body))
    assert endpoint_url.resolve_model_info(gw.url) == ("m", expected_len)


def test_model_info_cli_exits_1_on_empty_or_malformed_models(make_gateway, capsys):
    empty_gw = make_gateway("", [])
    assert endpoint_url.main(["model-info", empty_gw.url]) == 1
    assert "no model ids" in capsys.readouterr().err

    bad_gw = make_gateway("", [], models_reply=(200, b"{not json"))
    assert endpoint_url.main(["model-info", bad_gw.url]) == 1
    assert "Could not list the served models" in capsys.readouterr().err


# --- Direct run_benchmarks.sh validation tests ---


def test_run_benchmarks_normalizes_base_url_and_keeps_v1_host(flow):
    proc = flow.run_benchmarks("--base-url", "http://v1/v1/")

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert flow.option("vllm", "--base-url") == {"http://v1"}
    assert flow.option("vllm", "--host") == set()
    assert flow.option("vllm", "--port") == set()


@pytest.mark.parametrize(
    ("args", "expected_stream", "expected_text"),
    [
        (
            ["--base-url", "http://user:s3cret@gw.example.com"],
            "stderr",
            "Invalid --base-url",
        ),
        (
            ["--base-url", "http://gw.example.com/v1/chat/completions"],
            "stderr",
            "Invalid --base-url",
        ),
        (
            ["--base-url", ""],
            "stdout",
            "ERROR: --base-url cannot be empty",
        ),
        (
            ["--base-url", "http://gw.example.com", "--host", "gw.example.com"],
            "stdout",
            "ERROR: --base-url cannot be combined with --host or --port",
        ),
        (
            ["--base-url", "http://gw.example.com", "--port", "9000"],
            "stdout",
            "ERROR: --base-url cannot be combined with --host or --port",
        ),
        (
            ["--served-model-name", "other-model"],
            "stdout",
            "ERROR: --served-model-name needs a running server",
        ),
        (
            ["--host", "gw.example.com", "--served-model-name", ""],
            "stdout",
            "ERROR: --served-model-name cannot be empty",
        ),
    ],
)
def test_run_benchmarks_rejects_bad_endpoint_flags(
    flow, args, expected_stream, expected_text
):
    proc = flow.run_benchmarks(*args)

    assert proc.returncode == 1
    output = proc.stderr if expected_stream == "stderr" else proc.stdout
    assert expected_text in output
    assert "s3cret" not in proc.stdout + proc.stderr
    assert flow.argv("vllm") == []


@pytest.mark.parametrize(
    "args",
    [
        ["--results-dir", "--dry-run"],
        ["--host", "--base-url", "http://gw.example.com"],
        ["--base-url"],
    ],
)
def test_run_benchmarks_rejects_a_flag_in_place_of_a_value(flow, args):
    proc = flow.run_benchmarks(*args)

    assert proc.returncode == 1
    assert f"ERROR: {args[0]} requires a value" in proc.stdout
    assert flow.argv("vllm") == []


def test_run_benchmarks_rejects_skip_bench_cells_in_spec_bench_mode(flow):
    proc = flow.run_benchmarks(
        "--dry-run", "--skip-bench-cells", config=_SPEC_BENCH_CONFIG
    )

    assert proc.returncode == 1
    assert (
        "ERROR: --skip-bench-cells is not supported in spec_bench mode" in proc.stdout
    )
    assert "Spec-Bench Cell" not in proc.stdout


def test_run_benchmarks_with_model_uri_falls_back_to_model_for_tokenizer(flow):
    # The fixture's empty `vllm` package has no runai_utils, so the probe for
    # the pulled tokenizer directory fails, as on a host without that module.
    config = flow.write_config(
        "model-uri",
        _FIXTURE_CONFIG_BODY + 'MODEL_URI="gs://fixture-bucket/fixture-model"\n',
    )

    proc = flow.run_benchmarks("--host", "gw.example.com", config=config)

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert flow.option("vllm", "--model") == {_CONFIG_MODEL}
    assert flow.option("vllm", "--tokenizer") == set()
    assert f"bench client will resolve {_CONFIG_MODEL} on the hub" in proc.stderr


# --- run_eval_flow.sh endpoint, auth, and served-model tests ---


def test_base_url_path_prefix_and_served_model_reach_every_client(flow, make_gateway):
    gateway = make_gateway("/gw", ["router-served-name"])

    flow.run(
        "--base-url",
        gateway.url,
        "--served-model-name",
        "router-served-name",
        "--eval-suites",
        "mmlu_pro,mmmu_pro",
        "--perf-suites",
        "bench_serve",
    )

    chat_url = f"http://127.0.0.1:{gateway.port}/gw/v1/chat/completions"
    assert flow.option("lm_eval", "--model_args") == {
        f"model=router-served-name,base_url={chat_url},num_concurrent=128"
    }
    assert flow.option("evalscope", "--api-url") == {chat_url}
    assert flow.option("evalscope", "--api-key") == {"EMPTY"}
    assert flow.option("evalscope", "--model") == {"router-served-name"}
    assert flow.option("vllm", "--base-url") == {f"http://127.0.0.1:{gateway.port}/gw"}
    assert flow.option("vllm", "--served-model-name") == {"router-served-name"}
    assert flow.option("vllm", "--model") == {_CONFIG_MODEL}
    assert flow.option("vllm", "--host") == set()
    assert flow.option("vllm", "--port") == set()
    assert flow.argv("cleanup_server") == []


def test_openai_api_key_reaches_models_lookup_and_evalscope(flow, make_gateway):
    gateway = make_gateway("/gw", [_CONFIG_MODEL], required_api_key="gw-key-123")

    flow.run(
        "--base-url",
        gateway.url,
        "--eval-suites",
        "mmmu_pro",
        "--perf-suites",
        "none",
        env={"OPENAI_API_KEY": "gw-key-123"},
    )

    assert gateway.seen_auth_headers == ["Bearer gw-key-123"]
    assert flow.option("evalscope", "--model") == {_CONFIG_MODEL}
    assert flow.option("evalscope", "--api-key") == {"gw-key-123"}


def test_explicit_served_model_among_several_and_no_env_fallback(flow, make_gateway):
    # SERVED_MODEL_NAME in the environment is ignored.
    gateway = make_gateway("/prefix", ["other-model", "my-served"])

    flow.run(
        "--base-url",
        f"{gateway.url}/v1/",
        "--served-model-name",
        "my-served",
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
        env={"SERVED_MODEL_NAME": "from-env"},
    )

    assert flow.option("lm_eval", "--model_args") == {
        f"model=my-served,base_url={gateway.url}/v1/chat/completions,num_concurrent=128"
    }


def test_served_model_name_env_is_ignored_without_cli_flag(flow, make_gateway):
    gateway = make_gateway("", [_CONFIG_MODEL, "ignored-env-name"])

    flow.run(
        "--base-url",
        gateway.url,
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
        env={"SERVED_MODEL_NAME": "ignored-env-name"},
    )

    assert flow.option("lm_eval", "--model_args") == {
        f"model={_CONFIG_MODEL},"
        f"base_url={gateway.url}/v1/chat/completions,"
        "num_concurrent=128"
    }


def test_explicit_served_model_beats_the_config_model_when_both_are_listed(
    flow, make_gateway
):
    gateway = make_gateway("", ["my-served", _CONFIG_MODEL])

    flow.run(
        "--base-url",
        gateway.url,
        "--served-model-name",
        "my-served",
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
    )

    assert flow.option("lm_eval", "--model_args") == {
        f"model=my-served,base_url={gateway.url}/v1/chat/completions,num_concurrent=128"
    }


def test_base_url_keeps_config_model_when_it_is_among_several_listed(
    flow, make_gateway
):
    gateway = make_gateway("", ["model-a", _CONFIG_MODEL])

    proc = flow.run(
        "--base-url",
        gateway.url,
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
    )

    assert flow.option("lm_eval", "--model_args") == {
        f"model={_CONFIG_MODEL},"
        f"base_url=http://127.0.0.1:{gateway.port}/v1/chat/completions,"
        "num_concurrent=128"
    }
    assert (
        f"Sending requests for the config's model {_CONFIG_MODEL}, "
        f"which {gateway.url}/v1/models lists" in proc.stdout
    )


@pytest.mark.parametrize(
    "models_reply",
    [
        pytest.param(None, id="nothing_listening"),
        pytest.param((503, b"{}"), id="http_error"),
        pytest.param((200, b"not json"), id="malformed_json"),
    ],
)
def test_base_url_stops_when_the_models_lookup_fails(flow, make_gateway, models_reply):
    gateway = make_gateway("", ["unused"], models_reply=models_reply)
    if models_reply is None:
        gateway.close()

    proc = flow.run_unchecked(
        "--base-url",
        gateway.url,
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
    )

    assert proc.returncode == 1
    assert (
        f"ERROR: Could not list the served models at {gateway.url}/v1/models"
        in proc.stderr
    )
    assert "The run sends no request before it has checked" in proc.stderr
    assert "Running benchmarks" not in proc.stdout
    assert flow.argv("lm_eval") == []


# Every request for a name the endpoint does not list would fail, and
# `vllm bench serve` would still exit 0, so the run stops before any client.
@pytest.mark.parametrize(
    ("endpoint_flag", "model_ids", "extra_args", "message"),
    [
        pytest.param(
            "--base-url",
            [],
            [],
            f"the config's MODEL '{_CONFIG_MODEL}' is not a model the endpoint "
            "serves (it lists: no models)",
            id="base_url_lists_no_models",
        ),
        pytest.param(
            "--base-url",
            ["router-served-name"],
            [],
            f"the config's MODEL '{_CONFIG_MODEL}' is not a model the endpoint "
            "serves (it lists: router-served-name)",
            id="base_url_lists_single_other_model",
        ),
        pytest.param(
            "--base-url",
            ["model-a", "model-b"],
            [],
            f"the config's MODEL '{_CONFIG_MODEL}' is not a model the endpoint "
            "serves (it lists: model-a, model-b)",
            id="base_url_lists_several_without_config_model",
        ),
        pytest.param(
            "--base-url",
            ["router-served-name", _CONFIG_MODEL],
            ["--served-model-name", "my-served"],
            "--served-model-name 'my-served' is not a model the endpoint serves "
            f"(it lists: router-served-name, {_CONFIG_MODEL})",
            id="base_url_explicit_name_not_listed",
        ),
        pytest.param(
            "--host",
            ["router-served-name"],
            [],
            f"the config's MODEL '{_CONFIG_MODEL}' is not a model the endpoint "
            "serves (it lists: router-served-name)",
            id="host_serves_another_name",
        ),
        pytest.param(
            "--host",
            [_CONFIG_MODEL],
            ["--served-model-name", "my-served"],
            "--served-model-name 'my-served' is not a model the endpoint serves "
            f"(it lists: {_CONFIG_MODEL})",
            id="host_explicit_name_not_listed",
        ),
    ],
)
def test_run_stops_when_the_endpoint_does_not_list_the_model_to_send(
    flow, make_gateway, endpoint_flag, model_ids, extra_args, message
):
    gateway = make_gateway("", model_ids)
    endpoint_args = (
        ["--base-url", gateway.url]
        if endpoint_flag == "--base-url"
        else ["--host", "127.0.0.1", "--port", str(gateway.port)]
    )

    proc = flow.run_unchecked(*endpoint_args, *extra_args, "--eval-suites", "mmlu_pro")

    assert proc.returncode == 1
    assert f"ERROR: {gateway.url}/v1/models: {message}." in proc.stderr
    assert "Pass --served-model-name with a name the endpoint serves" in proc.stderr
    assert "Running benchmarks" not in proc.stdout
    assert flow.argv("vllm") == []
    assert flow.argv("lm_eval") == []


# The lookup checks the MODEL run_eval_flow.sh reads from the config, and the
# clients send the one run_benchmarks.sh reads after setting more defaults.
def test_run_stops_when_the_clients_would_send_a_model_the_lookup_did_not_check(
    flow, make_gateway
):
    config = flow.write_config(
        "model-from-a-default",
        _FIXTURE_CONFIG_BODY + 'MODEL="$MODEL-${ENABLE_EP:-no-default}"\n',
    )
    gateway = make_gateway("", [f"{_CONFIG_MODEL}-no-default"])

    proc = flow.run_unchecked(
        "--host",
        "127.0.0.1",
        "--port",
        str(gateway.port),
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
        config=config,
    )

    assert proc.returncode == 1
    assert (
        f"ERROR: model-from-a-default sets MODEL to '{_CONFIG_MODEL}-no-default' "
        f"when run_eval_flow.sh reads it and to '{_CONFIG_MODEL}-false' when "
        f"run_benchmarks.sh does. {gateway.url}/v1/models was checked for the "
        "first name and the clients send the second." in proc.stderr
    )
    assert flow.argv("lm_eval") == []


def test_skip_benchmark_without_host_checks_the_model_on_localhost(flow, make_gateway):
    gateway = make_gateway("", ["another-model"])

    proc = flow.run_unchecked(
        "--skip-benchmark", "--run-lm-eval", "--port", str(gateway.port)
    )

    assert proc.returncode == 1
    assert (
        f"ERROR: http://localhost:{gateway.port}/v1/models: the config's MODEL "
        f"'{_CONFIG_MODEL}' is not a model the endpoint serves" in proc.stderr
    )
    assert flow.argv("lm_eval") == []


def test_skip_benchmark_sends_served_model_name_to_the_server_on_localhost(
    flow, make_gateway
):
    gateway = make_gateway("", ["my-served"])

    flow.run(
        "--skip-benchmark",
        "--run-lm-eval",
        "--port",
        str(gateway.port),
        "--served-model-name",
        "my-served",
    )

    assert flow.option("lm_eval", "--model_args") == {
        "model=my-served,"
        f"base_url=http://localhost:{gateway.port}/v1/chat/completions,"
        "num_concurrent=128"
    }
    assert flow.argv("cleanup_server") == []
    assert flow.argv("vllm") == []


def test_host_and_port_keep_config_model_and_host_port_flags(flow, make_gateway):
    gateway = make_gateway("", [_CONFIG_MODEL])

    flow.run(
        "--host",
        "127.0.0.1",
        "--port",
        str(gateway.port),
        "--eval-suites",
        "mmlu_pro,mmmu_pro",
        "--perf-suites",
        "bench_serve",
    )

    chat_url = f"http://127.0.0.1:{gateway.port}/v1/chat/completions"
    assert flow.option("lm_eval", "--model_args") == {
        f"model={_CONFIG_MODEL},base_url={chat_url},num_concurrent=128"
    }
    assert flow.option("evalscope", "--api-url") == {chat_url}
    assert flow.option("evalscope", "--model") == {_CONFIG_MODEL}
    assert flow.option("vllm", "--host") == {"127.0.0.1"}
    assert flow.option("vllm", "--port") == {str(gateway.port)}
    assert flow.option("vllm", "--model") == {_CONFIG_MODEL}
    assert flow.option("vllm", "--base-url") == set()
    assert flow.option("vllm", "--served-model-name") == set()


def test_served_model_name_flag_applies_with_host(flow, make_gateway):
    gateway = make_gateway("", ["my-served"])

    flow.run(
        "--host",
        "127.0.0.1",
        "--port",
        str(gateway.port),
        "--served-model-name",
        "my-served",
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
    )

    assert flow.option("lm_eval", "--model_args") == {
        f"model=my-served,base_url={gateway.url}/v1/chat/completions,num_concurrent=128"
    }


_SERVED_MODEL_NAME_NEEDS_A_RUNNING_SERVER = (
    "ERROR: --served-model-name needs a running server (--base-url, --host and "
    "--port, or --skip-benchmark for the one already on localhost:8000)"
)


@pytest.mark.parametrize(
    ("args", "expected_stream", "message"),
    [
        pytest.param(
            ["--base-url", ""],
            "stdout",
            "ERROR: --base-url cannot be empty",
            id="empty_base_url",
        ),
        pytest.param(
            ["--host", "gw.example.com", "--served-model-name", ""],
            "stdout",
            "ERROR: --served-model-name cannot be empty",
            id="empty_served_model_name",
        ),
        pytest.param(
            ["--host", "gw.example.com", "--eval-suites", ""],
            "stdout",
            "ERROR: --eval-suites cannot be empty",
            id="empty_eval_suites",
        ),
        pytest.param(
            ["--host", "gw.example.com", "--perf-suites", ""],
            "stdout",
            "ERROR: --perf-suites cannot be empty",
            id="empty_perf_suites",
        ),
        pytest.param(
            ["--host", "gw.example.com", "--eval-suites", ","],
            "stdout",
            "ERROR: Empty item in --eval-suites",
            id="comma_only_eval_suites",
        ),
        pytest.param(
            ["--base-url", "http://gw.example.com/v1/chat/completions"],
            "stderr",
            "Invalid --base-url",
            id="route_in_base_url",
        ),
        pytest.param(
            ["--base-url", "http://gw.example.com", "--host", "gw.example.com"],
            "stdout",
            "ERROR: --base-url cannot be combined with --host or --port",
            id="base_url_with_host",
        ),
        pytest.param(
            ["--base-url", "http://gw.example.com", "--port", "9000"],
            "stdout",
            "ERROR: --base-url cannot be combined with --host or --port",
            id="base_url_with_port",
        ),
        pytest.param(
            ["--served-model-name", "my-served"],
            "stdout",
            _SERVED_MODEL_NAME_NEEDS_A_RUNNING_SERVER,
            id="served_model_name_with_self_started_server",
        ),
        pytest.param(
            [
                "--served-model-name",
                "my-served",
                "--skip-benchmark",
                "--perf-suites",
                "bench_serve",
            ],
            "stdout",
            _SERVED_MODEL_NAME_NEEDS_A_RUNNING_SERVER,
            id="served_model_name_with_skip_benchmark_that_still_boots",
        ),
        pytest.param(
            ["--base-url", "--eval-suites", "mmlu_pro"],
            "stdout",
            "ERROR: --base-url requires a value",
            id="flag_in_place_of_a_value",
        ),
        pytest.param(
            ["--base-url", "http://user:s3cret@gw.example.com"],
            "stderr",
            "Invalid --base-url",
            id="credentials_in_base_url",
        ),
        pytest.param(
            ["--eval-suites"],
            "stdout",
            "ERROR: --eval-suites requires a value",
            id="missing_last_value",
        ),
    ],
)
def test_invalid_or_conflicting_flags_fail_without_running_cleanup(
    flow, args, expected_stream, message
):
    proc = flow.run_unchecked(*args)

    assert proc.returncode == 1
    output = proc.stderr if expected_stream == "stderr" else proc.stdout
    assert message in output
    assert "s3cret" not in proc.stdout + proc.stderr
    assert "Running benchmarks" not in proc.stdout
    assert flow.argv("cleanup_server") == []


# --- Suite selection, single-table `all`, and precedence tests ---


def test_eval_suites_run_in_the_order_given(flow):
    flow.run(*flow.host_args, "--eval-suites", "gsm8k, mmlu_pro")

    assert flow.values("lm_eval", "--tasks") == ["gsm8k", "mmlu_pro"]
    assert flow.option("vllm", "--host") == {"127.0.0.1"}


def test_eval_suites_all_covers_text_suites_and_only_adds_mmmu_for_multimodal(flow):
    flow.run(
        *flow.host_args,
        "--eval-suites",
        "all",
        "--perf-suites",
        "none",
        config=_FIXTURE_CONFIG,
    )

    assert flow.values("lm_eval", "--tasks") == [
        "mmlu_llama",
        "mmlu_pro",
        "gsm8k",
        "humaneval_plus_tpu",
        "mbpp_plus_tpu",
    ]
    assert flow.argv("evalscope") == []


def test_eval_suites_all_includes_mmmu_pro_for_multimodal_config(flow):
    flow.run(
        *flow.host_args,
        "--eval-suites",
        "all",
        "--perf-suites",
        "none",
        config=_MULTIMODAL_CONFIG,
    )

    assert flow.values("lm_eval", "--tasks") == [
        "mmlu_llama",
        "mmlu_pro",
        "gsm8k",
        "humaneval_plus_tpu",
        "mbpp_plus_tpu",
    ]
    assert flow.values("evalscope", "--datasets") == ["mmmu_pro"]


def test_eval_suites_all_follows_a_config_that_narrows_lm_eval_tasks(flow):
    config = flow.write_config(
        "mmlu-pro-only",
        _FIXTURE_CONFIG_BODY + 'LM_EVAL_TASKS="mmlu_pro mmlu_llama_custom"\n',
    )

    flow.run(
        *flow.host_args, "--eval-suites", "all", "--perf-suites", "none", config=config
    )

    assert flow.values("lm_eval", "--tasks") == [
        "mmlu_pro",
        "gsm8k",
        "humaneval_plus_tpu",
        "mbpp_plus_tpu",
    ]


def test_run_lm_eval_flag_runs_config_task_list_including_custom_tasks(flow):
    config = flow.write_config(
        "custom-lm-eval",
        _FIXTURE_CONFIG_BODY + 'LM_EVAL_TASKS="mmlu_pro arc_easy"\n',
    )

    flow.run(
        *flow.host_args,
        "--run-lm-eval",
        "--perf-suites",
        "none",
        config=config,
    )

    assert flow.values("lm_eval", "--tasks") == ["mmlu_pro", "arc_easy"]
    assert flow.argv("vllm") == []


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["--eval-suites", "mmlu_pro,nope"],
            "ERROR: Unknown --eval-suites item 'nope'",
        ),
        (
            ["--eval-suites", "gpqa_diamond"],
            "ERROR: Unknown --eval-suites item 'gpqa_diamond'",
        ),
        (
            ["--eval-suites", "aime2026"],
            "ERROR: Unknown --eval-suites item 'aime2026'",
        ),
        (
            ["--eval-suites", "bfcl"],
            "ERROR: Unknown --eval-suites item 'bfcl'",
        ),
        (
            ["--eval-suites", "ruler"],
            "ERROR: Unknown --eval-suites item 'ruler'",
        ),
        (
            ["--perf-suites", "nope"],
            "ERROR: Unknown --perf-suites item 'nope' "
            "(expected bench_serve, all, or none)",
        ),
    ],
)
def test_unknown_suite_fails_before_any_client_or_cleanup_runs(flow, args, message):
    proc = flow.run_unchecked(*args)

    assert proc.returncode == 1
    assert message in proc.stdout
    assert "Running benchmarks" not in proc.stdout
    assert flow.argv("cleanup_server") == []


def test_config_suite_defaults_apply_and_env_does_not_leak(flow):
    config = flow.write_config(
        "config-defaults",
        _FIXTURE_CONFIG_BODY + 'EVAL_SUITES="gsm8k"\nPERF_SUITES="none"\n',
    )

    flow.run(
        *flow.host_args,
        config=config,
        env={"EVAL_SUITES": "mmlu_pro", "PERF_SUITES": "bench_serve"},
    )

    assert flow.values("lm_eval", "--tasks") == ["gsm8k"]
    assert flow.argv("vllm") == []


def test_env_suite_vars_are_ignored_without_config_suites(flow):
    flow.run(
        *flow.host_args,
        env={"EVAL_SUITES": "gsm8k", "PERF_SUITES": "none"},
    )

    assert flow.argv("lm_eval") == []
    assert flow.option("vllm", "--host") == {"127.0.0.1"}


def test_skip_benchmark_removes_bench_serve_from_config_perf_suites(flow):
    config = flow.write_config(
        "perf-default-bench",
        _FIXTURE_CONFIG_BODY + 'PERF_SUITES="bench_serve"\n',
    )

    flow.run(*flow.host_args, "--skip-benchmark", config=config)

    assert flow.argv("vllm") == []


def test_explicit_perf_suites_cli_overrides_skip_benchmark_and_config(flow):
    config = flow.write_config(
        "perf-default-none",
        _FIXTURE_CONFIG_BODY + 'PERF_SUITES="none"\n',
    )

    flow.run(
        *flow.host_args,
        "--skip-benchmark",
        "--perf-suites",
        "bench_serve",
        config=config,
    )

    assert flow.option("vllm", "--host") == {"127.0.0.1"}


def test_legacy_eval_flag_overrides_config_eval_suites(flow):
    config = flow.write_config(
        "eval-default-gsm8k",
        _FIXTURE_CONFIG_BODY + 'EVAL_SUITES="gsm8k"\nLM_EVAL_TASKS="mmlu_pro"\n',
    )

    flow.run(
        *flow.host_args,
        "--run-lm-eval",
        "--perf-suites",
        "none",
        config=config,
    )

    assert flow.values("lm_eval", "--tasks") == ["mmlu_pro"]


def test_explicit_eval_suites_cli_overrides_legacy_flag_and_config(flow):
    config = flow.write_config(
        "eval-override-all",
        _FIXTURE_CONFIG_BODY + 'EVAL_SUITES="gsm8k"\nLM_EVAL_TASKS="mmlu_llama"\n',
    )

    flow.run(
        *flow.host_args,
        "--run-lm-eval",
        "--eval-suites",
        "mmlu_pro",
        "--perf-suites",
        "none",
        config=config,
    )

    assert flow.values("lm_eval", "--tasks") == ["mmlu_pro"]


def test_config_echoing_stdout_does_not_break_default_reading(flow):
    config = flow.write_config(
        "chatty-config",
        'echo "loading fixture config"\n'
        + _FIXTURE_CONFIG_BODY
        + 'EVAL_SUITES="gsm8k"\n',
    )

    flow.run(*flow.host_args, "--perf-suites", "none", config=config)

    assert flow.values("lm_eval", "--tasks") == ["gsm8k"]


def test_failed_config_source_exits_with_error_and_no_cleanup(flow):
    config = flow.write_config("broken-config", "false\n")

    proc = flow.run_unchecked("--perf-suites", "none", config=config)

    assert proc.returncode == 1
    assert "Failed to read config defaults" in proc.stderr
    assert "Running benchmarks" not in proc.stdout
    assert flow.argv("cleanup_server") == []


# --- Server boot, cleanup, and --skip-bench-cells lifecycle tests ---


def test_skip_benchmark_without_host_does_not_kill_running_server(flow):
    proc = flow.run(
        "--skip-benchmark", "--run-lm-eval", "--port", str(flow.server.port)
    )

    assert "[DRY RUN] Skipping server launch" in proc.stdout
    assert flow.argv("cleanup_server") == []
    assert flow.argv("vllm") == []
    assert flow.option("lm_eval", "--model_args") == {
        f"model={_CONFIG_MODEL},"
        f"base_url=http://localhost:{flow.server.port}/v1/chat/completions,"
        "num_concurrent=128"
    }


# --skip-benchmark decides that no server boots even next to --perf-suites
# none, which on its own boots one (the eval-only local boot test below).
def test_skip_benchmark_with_perf_suites_none_uses_the_running_server(flow):
    proc = flow.run(
        "--skip-benchmark",
        "--perf-suites",
        "none",
        "--eval-suites",
        "mmlu_pro",
        "--port",
        str(flow.server.port),
    )

    assert "[DRY RUN] Skipping server launch" in proc.stdout
    assert flow.argv("cleanup_server") == []
    assert flow.argv("vllm") == []
    assert flow.option("lm_eval", "--model_args") == {
        f"model={_CONFIG_MODEL},"
        f"base_url=http://localhost:{flow.server.port}/v1/chat/completions,"
        "num_concurrent=128"
    }


# The other half of that rule: --perf-suites bench_serve boots a server even
# next to --skip-benchmark. The boot is the one every run_eval_flow.sh call in
# .buildkite/pipeline_perf.yml makes: cleanup, a server kept alive, the bench
# cells against it, then the evals.
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--run-lm-eval"], id="run_lm_eval"),
        pytest.param(
            ["--skip-benchmark", "--perf-suites", "bench_serve", "--run-lm-eval"],
            id="skip_benchmark_with_perf_suites_bench_serve",
        ),
    ],
)
def test_local_boot_keeps_the_server_alive_for_bench_cells_and_evals(flow, args):
    port = str(flow.server.port)

    proc = flow.run(*args, "--port", port)

    assert "Keeping vLLM server alive in background (--keep-alive)." in proc.stdout
    assert flow.argv("vllm")[:2] == ["serve", _CONFIG_MODEL]
    assert flow.values("vllm", "--port") == [port, port]
    assert flow.option("vllm", "--host") == {"localhost"}
    assert flow.values("vllm", "--result-filename") == [
        str(flow.results_dir / "isl128_osl64_c1.json")
    ]
    assert flow.values("lm_eval", "--tasks") == ["mmlu_llama", "mmlu_pro"]
    assert flow.option("lm_eval", "--model_args") == {
        f"model={_CONFIG_MODEL},"
        f"base_url=http://localhost:{port}/v1/chat/completions,"
        "num_concurrent=128"
    }
    # Initial cleanup before booting + EXIT trap cleanup on finish.
    assert flow.argv("cleanup_server") == ["cleanup", "cleanup"]


def test_no_suites_selected_runs_dry_run_without_server_or_cleanup(flow):
    proc = flow.run("--perf-suites", "none", "--eval-suites", "none")

    assert "[DRY RUN] Skipping server launch" in proc.stdout
    assert flow.argv("cleanup_server") == []
    assert flow.argv("vllm") == []
    assert flow.argv("lm_eval") == []
    assert flow.argv("evalscope") == []


# A run that sends run_benchmarks.sh no request only needs its config.json, so
# it must pass on a spec_bench config, which rejects an external endpoint.
@pytest.mark.parametrize(
    ("server", "args", "expected_tasks"),
    [
        pytest.param(
            "localhost",
            ["--skip-benchmark", "--run-lm-eval"],
            ["mmlu_llama", "mmlu_pro"],
            id="skip_benchmark_run_lm_eval",
        ),
        pytest.param(
            None,
            ["--perf-suites", "none", "--eval-suites", "none"],
            [],
            id="no_suites",
        ),
        pytest.param(
            "host",
            ["--perf-suites", "none", "--eval-suites", "mmlu_pro"],
            ["mmlu_pro"],
            id="host_eval_only",
        ),
    ],
)
def test_spec_bench_config_runs_without_bench_serve(flow, server, args, expected_tasks):
    server_args = {
        None: (),
        "localhost": ("--port", str(flow.server.port)),
        "host": flow.host_args,
    }[server]

    flow.run(*server_args, *args, config=_SPEC_BENCH_CONFIG)

    config = json.loads((flow.results_dir / "config.json").read_text())
    assert config["benchmark_mode"] == "spec_bench"
    assert flow.values("lm_eval", "--tasks") == expected_tasks
    assert flow.argv("vllm") == []
    assert flow.argv("cleanup_server") == []


def test_spec_bench_config_base_url_eval_only_uses_served_model(flow, make_gateway):
    gateway = make_gateway("/gw", ["router-served-name"])

    flow.run(
        "--base-url",
        gateway.url,
        "--served-model-name",
        "router-served-name",
        "--perf-suites",
        "none",
        "--eval-suites",
        "mmlu_pro",
        config=_SPEC_BENCH_CONFIG,
    )

    assert flow.option("lm_eval", "--model_args") == {
        "model=router-served-name,"
        f"base_url={gateway.url}/v1/chat/completions,"
        "num_concurrent=128"
    }
    assert flow.argv("vllm") == []


def test_spec_bench_config_rejects_bench_serve_on_an_external_server(flow):
    proc = flow.run_unchecked(
        *flow.host_args, "--perf-suites", "bench_serve", config=_SPEC_BENCH_CONFIG
    )

    assert proc.returncode == 1
    assert (
        "ERROR: --host and --base-url are not supported in spec_bench mode"
        in proc.stdout
    )
    assert flow.argv("vllm") == []


def test_spec_bench_config_rejects_eval_only_boot_before_cleanup(flow):
    proc = flow.run_unchecked(
        "--perf-suites", "none", "--eval-suites", "mmlu_pro", config=_SPEC_BENCH_CONFIG
    )

    assert proc.returncode == 1
    assert (
        f"ERROR: {_SPEC_BENCH_CONFIG} is a spec_bench config and cannot run eval "
        "suites on a server this script starts." in proc.stdout
    )
    assert "Running benchmarks" not in proc.stdout
    assert flow.argv("cleanup_server") == []
    assert flow.argv("vllm") == []
    assert flow.argv("lm_eval") == []


# --- Perf regression check and dashboard publish gates ---

_PUBLISH_ENV = {
    "UPLOAD_TO_VLLM_CI": "1",
    "SHAPE": "fixture-machine/2x2",
    "TPU_ACCELERATOR_TYPE": "tpu7x",
    "WORKLOAD_IMAGE": "fixture-registry/image:tag",
}


def _run_with_stubbed_check_and_publish(flow, *args: str) -> str:
    """Runs the flow with its upload and perf check on; returns the baseline."""
    for name in ("check_regression", "upload_results", "publish_perf_dashboard"):
        flow.stub_python_script(name)
    baseline = flow.write_perf_baseline()
    flow.run(
        *flow.host_args,
        *args,
        env=_PUBLISH_ENV,
        skip_upload_and_perf_check=False,
    )
    assert flow.argv("upload_results") == [
        "--results-dir",
        str(flow.results_dir),
        "--skip-spanner",
    ]
    return baseline


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--perf-suites", "none"], id="perf_suites_none"),
        pytest.param(["--skip-benchmark"], id="skip_benchmark"),
    ],
)
def test_run_without_bench_serve_skips_perf_check_and_dashboard_publish(flow, args):
    _run_with_stubbed_check_and_publish(flow, *args)

    assert flow.argv("vllm") == []
    assert flow.argv("check_regression") == []
    assert flow.argv("publish_perf_dashboard") == []


def test_perf_suites_bench_serve_beats_skip_benchmark_for_check_and_publish(flow):
    baseline = _run_with_stubbed_check_and_publish(
        flow, "--skip-benchmark", "--perf-suites", "bench_serve"
    )

    assert flow.option("vllm", "--host") == {"127.0.0.1"}
    assert flow.argv("check_regression") == [
        "--mode",
        "perf",
        "--tolerance",
        "0.05",
        "--results-dir",
        str(flow.results_dir),
        "--baseline",
        baseline,
    ]
    assert flow.argv("publish_perf_dashboard") == [
        str(flow.results_dir),
        "--device",
        "tpu7x",
        "--chips",
        "4",
        "--image",
        "fixture-registry/image:tag",
    ]


def test_perf_baselines_are_filed_under_a_chip():
    # run_eval_flow.sh reads baselines/perf/<chip>/ alone, so a baseline filed
    # anywhere else gates nothing.
    perf_baselines = _BENCHMARKING_SRC / "baselines" / "perf"
    assert not list(perf_baselines.glob("*.baseline.json"))
    chips = {"v" + chip.value.removeprefix("v") for chip in pltpu.ChipVersion}
    assert {path.name for path in perf_baselines.iterdir() if path.is_dir()} <= chips


def _run_with_perf_check(
    flow, accelerator_type: str, *args: str
) -> subprocess.CompletedProcess[str]:
    """Runs the flow on an ``accelerator_type`` chip with its perf check on."""
    flow.stub_python_script("check_regression")
    flow.stub_python_script("upload_results")
    return flow.run_unchecked(
        "--skip-db-upload",
        *args,
        env={"TPU_ACCELERATOR_TYPE": accelerator_type},
        skip_upload_and_perf_check=False,
    )


def test_chip_without_baseline_reports_without_perf_gate(flow):
    flow.write_perf_baseline()

    proc = _run_with_perf_check(flow, "v6e-8", *flow.host_args)

    assert proc.returncode == 0, proc.stderr
    missing = (
        f"scripts/vllm/benchmarking/baselines/perf/v6e/{_FIXTURE_CONFIG}.baseline.json"
    )
    # A ::warning:: line, so the run is not mistaken for a gated one.
    expected = (
        f"::warning::No perf baseline for v6e at {missing}; "
        "reporting without the perf gate."
    )
    assert any(line.startswith(expected) for line in proc.stdout.splitlines())
    assert flow.argv("check_regression") == []


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--skip-perf-check"], id="skip_perf_check"),
        pytest.param(["--perf-suites", "none"], id="perf_suites_none"),
    ],
)
def test_run_without_perf_gate_needs_no_chip(flow, args):
    proc = _run_with_perf_check(flow, "notachip-8", *flow.host_args, *args)

    assert proc.returncode == 0, proc.stderr


def test_unknown_chip_stops_before_cleanup_and_benchmark(flow):
    proc = _run_with_perf_check(flow, "notachip-8")

    assert proc.returncode == 1
    assert "Unrecognized TPU accelerator type 'notachip-8'" in proc.stderr
    assert "ERROR: could not read the TPU chip" in proc.stderr
    assert flow.argv("cleanup_server") == []
    assert flow.argv("vllm") == []


def test_eval_only_local_boot_uses_skip_bench_cells_and_runs_cleanup(flow):
    proc = flow.run("--perf-suites", "none", "--eval-suites", "mmlu_pro")

    assert "Skipping vllm bench serve cells (--skip-bench-cells)." in proc.stdout
    assert "Warning: results upload failed" not in proc.stdout
    assert "Warning: results upload failed" not in proc.stderr
    vllm_argv = flow.argv("vllm")
    assert vllm_argv[:2] == ["serve", _CONFIG_MODEL]
    assert "bench" not in vllm_argv
    assert flow.values("lm_eval", "--tasks") == ["mmlu_pro"]
    # Initial cleanup before booting + EXIT trap cleanup on finish.
    assert flow.argv("cleanup_server") == ["cleanup", "cleanup"]


def test_upload_results_runs_cleanly_in_flow_sandbox(flow):
    proc = flow.run(
        "--perf-suites",
        "none",
        "--eval-suites",
        "mmmu_pro",
        env={"BUILDKITE_COMMIT": "deadbeef"},
    )

    assert "Warning: results upload failed" not in proc.stdout
    assert "Warning: results upload failed" not in proc.stderr
    assert "SQL for BigQuery (accuracy):" in proc.stdout
    assert "=== Skipping BigQuery upload ===" in proc.stdout


def test_gsm8k_uses_plain_chat_gen_kwargs_without_continue_final_message(flow):
    flow.run(
        *flow.host_args,
        "--eval-suites",
        "gsm8k,mmlu_llama",
        "--perf-suites",
        "none",
    )

    gen_kwargs = flow.values("lm_eval", "--gen_kwargs")
    assert gen_kwargs == [
        '{"chat_template_kwargs": {"enable_thinking": false}}',
        '{"continue_final_message": true, "add_generation_prompt": false, '
        '"chat_template_kwargs": {"enable_thinking": false}}',
    ]
    assert flow.values("lm_eval", "--fewshot_as_multiturn") == ["true"]


# --- json_schema suite ---

_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def _write_answer_task_config(tmp_path: pathlib.Path, prompts: list[str]) -> str:
    """Writes a one-case task config; a valid answer is ``{"answer": <int>}``."""
    case = {
        "name": "answer",
        "max_tokens": 64,
        "schema": _ANSWER_SCHEMA,
        "prompts": prompts,
    }
    path = tmp_path / "answer_task.yaml"
    path.write_text(json.dumps({"cases": [case]}))
    return str(path)


def _run_json_schema(
    flow, gateway, *extra_args: str, **kwargs
) -> subprocess.CompletedProcess[str]:
    return flow.run_unchecked(
        "--base-url",
        gateway.url,
        "--eval-suites",
        "json_schema",
        "--perf-suites",
        "none",
        *extra_args,
        **kwargs,
    )


def _json_schema_results(flow) -> dict[str, Any]:
    return json.loads((flow.results_dir / "results_json_schema.json").read_text())


def test_json_schema_suite_passes_when_every_response_is_valid(flow, make_gateway):
    gateway = make_gateway("/gw", ["router-served-name"])

    proc = _run_json_schema(flow, gateway, "--served-model-name", "router-served-name")

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert _json_schema_results(flow) == {
        "results": {"json_schema": {"acc,none": 1.0, "acc_stderr,none": 0.0}},
        "meta": {
            "model": "router-served-name",
            "total_trials": 24,
            "successful_trials": 24,
            "failed_trials": [],
        },
    }
    assert (
        "| `json_schema` | acc,none | 1.0000 | 1.0000 | 0.0000 | 0.0000 | +0.0000 "
        "| PASS |" in (flow.results_dir / "eval_check_json_schema.md").read_text()
    )
    assert {request["model"] for request in gateway.chat_requests} == {
        "router-served-name"
    }


def test_json_schema_suite_fails_and_reports_each_invalid_response(
    flow, make_gateway, tmp_path
):
    replies = {
        "valid": chat_completion('{"answer": 42}'),
        "wrong type": chat_completion('{"answer": "forty-two"}'),
        "truncated": chat_completion('{"answer": 42}', finish_reason="length"),
        "not json": chat_completion("The answer is 42."),
        "refused": (400, {"error": "schema not supported"}),
    }
    task_config = _write_answer_task_config(tmp_path, list(replies))
    config = flow.write_config(
        "answer-task",
        _FIXTURE_CONFIG_BODY + f'JSON_SCHEMA_TASK_CONFIG="{task_config}"\n',
    )
    gateway = make_gateway(
        "",
        [_CONFIG_MODEL],
        chat_reply=lambda payload: replies[payload["messages"][0]["content"]],
    )

    proc = _run_json_schema(flow, gateway, config=config)

    assert proc.returncode == 1
    assert _json_schema_results(flow) == {
        "results": {"json_schema": {"acc,none": 0.2, "acc_stderr,none": 0.0}},
        "meta": {
            "model": _CONFIG_MODEL,
            "total_trials": 5,
            "successful_trials": 1,
            "failed_trials": [
                {
                    "case_name": "answer",
                    "sample_id": "1",
                    "finish_reason": "stop",
                    "error": "Property 'answer': Expected JSON type integer, got str",
                },
                {
                    "case_name": "answer",
                    "sample_id": "2",
                    "finish_reason": "length",
                    "error": "Completion hit max_tokens (finish_reason=length)",
                },
                {
                    "case_name": "answer",
                    "sample_id": "3",
                    "finish_reason": "stop",
                    "error": "JSONDecodeError: Expecting value: line 1 column 1 "
                    "(char 0)",
                },
                {
                    "case_name": "answer",
                    "sample_id": "4",
                    "finish_reason": None,
                    "error": 'HTTP 400: {"error": "schema not supported"}',
                },
            ],
        },
    }
    assert "| `json_schema` | acc,none | 0.2000 | 1.0000 |" in proc.stdout
    assert "::error::Eval regression check failed for json_schema!" in proc.stdout


@pytest.mark.parametrize(
    ("reply", "error_parts"),
    [
        pytest.param(
            (401, {"error": "unauthorized"}),
            ("ERROR: HTTP 401 for case ", '{"error": "unauthorized"}'),
            id="http_401",
        ),
        pytest.param(
            (403, {"error": "forbidden"}),
            ("ERROR: HTTP 403 for case ", '{"error": "forbidden"}'),
            id="http_403",
        ),
        pytest.param(
            (404, {"error": "not found"}),
            ("ERROR: HTTP 404 for case ", '{"error": "not found"}'),
            id="http_404",
        ),
        pytest.param(
            (429, {"error": "rate limited"}),
            ("ERROR: HTTP 429 for case ", '{"error": "rate limited"}'),
            id="http_429",
        ),
        pytest.param(
            (503, {"error": "overloaded"}),
            ("ERROR: HTTP 503 for case ", '{"error": "overloaded"}'),
            id="http_503",
        ),
        pytest.param(
            (200, {"object": "error"}),
            ("ERROR: Request for case ", "KeyError('choices')"),
            id="not_a_chat_completion",
        ),
    ],
)
def test_json_schema_suite_has_no_result_when_the_endpoint_cannot_be_evaluated(
    flow, make_gateway, reply, error_parts
):
    flow.results_dir.mkdir(parents=True, exist_ok=True)
    stale_results = flow.results_dir / "results_json_schema.json"
    stale_results.write_text('{"results": {"json_schema": {"acc,none": 1.0}}}\n')
    gateway = make_gateway("", [_CONFIG_MODEL], chat_reply=lambda payload: reply)

    proc = _run_json_schema(flow, gateway)

    assert proc.returncode == 1
    for part in error_parts:
        assert part in proc.stderr
    assert "::error::eval_json_schema.py could not evaluate json_schema." in proc.stdout
    assert not stale_results.exists()
    assert not (flow.results_dir / "eval_check_json_schema.md").exists()


def test_openai_api_key_reaches_the_json_schema_client(flow, make_gateway):
    gateway = make_gateway("", [_CONFIG_MODEL], required_api_key="gw-key-123")

    proc = _run_json_schema(flow, gateway, env={"OPENAI_API_KEY": "gw-key-123"})

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    meta = _json_schema_results(flow)["meta"]
    assert (meta["total_trials"], meta["successful_trials"]) == (24, 24)


def test_config_names_the_json_schema_task_config(flow, make_gateway, tmp_path):
    task_config = _write_answer_task_config(tmp_path, ["What is 6 times 7?"])
    config = flow.write_config(
        "answer-task",
        _FIXTURE_CONFIG_BODY + f'JSON_SCHEMA_TASK_CONFIG="{task_config}"\n',
    )
    gateway = make_gateway(
        "",
        [_CONFIG_MODEL],
        chat_reply=lambda payload: chat_completion('{"answer": 42}'),
    )

    proc = _run_json_schema(flow, gateway, config=config)

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert gateway.chat_requests == [
        {
            "model": _CONFIG_MODEL,
            "messages": [{"role": "user", "content": "What is 6 times 7?"}],
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": _ANSWER_SCHEMA,
                },
            },
        }
    ]


def test_json_schema_task_config_in_the_environment_is_ignored(
    flow, make_gateway, tmp_path
):
    task_config = _write_answer_task_config(tmp_path, ["What is 6 times 7?"])
    gateway = make_gateway("", [_CONFIG_MODEL])

    proc = _run_json_schema(flow, gateway, env={"JSON_SCHEMA_TASK_CONFIG": task_config})

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert _json_schema_results(flow)["meta"]["total_trials"] == 24


def test_missing_json_schema_task_config_fails_before_cleanup(flow):
    config = flow.write_config(
        "missing-task",
        _FIXTURE_CONFIG_BODY + 'JSON_SCHEMA_TASK_CONFIG="/nonexistent/task.yaml"\n',
    )

    # No endpoint flag: this run would boot a server for the suite.
    proc = flow.run_unchecked(
        "--eval-suites", "mmlu_pro,json_schema", "--perf-suites", "none", config=config
    )

    assert proc.returncode == 1
    assert (
        "ERROR: JSON_SCHEMA_TASK_CONFIG of missing-task is not a file: "
        "/nonexistent/task.yaml" in proc.stdout
    )
    assert "Running benchmarks" not in proc.stdout
    assert flow.argv("cleanup_server") == []
    assert flow.argv("vllm") == []
    assert flow.argv("lm_eval") == []


def test_eval_suites_all_runs_json_schema_after_the_other_suites(flow):
    proc = flow.run(*flow.host_args, "--eval-suites", "all", "--perf-suites", "none")

    assert _json_schema_results(flow)["meta"]["total_trials"] == 24
    assert len(flow.server.chat_requests) == 24
    assert proc.stdout.index("Running lm_eval for task: mbpp_plus_tpu") < (
        proc.stdout.index("Running eval_json_schema.py for task: json_schema")
    )


def test_shipped_flat_json_config_gates_the_default_task_config(flow, make_gateway):
    name = "qwen3-0.6b-structured-flat-json"
    config = flow.write_config(
        name, (_BENCHMARKING_SRC / "configs" / f"{name}.sh").read_text()
    )
    gateway = make_gateway("", ["Qwen/Qwen3-0.6B"])

    # No --eval-suites: the config's EVAL_SUITES selects json_schema.
    flow.run("--base-url", gateway.url, "--perf-suites", "none", config=config)

    meta = _json_schema_results(flow)["meta"]
    assert (meta["total_trials"], meta["successful_trials"]) == (24, 24)
    assert {
        request["response_format"]["json_schema"]["name"]
        for request in gateway.chat_requests
    } == {"flat_json", "character_schema", "tool_call_arguments"}


@pytest.mark.parametrize(
    ("max_num_seqs_line", "expected_concurrency"),
    [
        pytest.param("MAX_NUM_SEQS=8\n", "8", id="below_cap"),
        pytest.param("MAX_NUM_SEQS=16\n", "16", id="at_cap"),
        pytest.param("MAX_NUM_SEQS=128\n", "16", id="above_cap"),
        pytest.param("", "16", id="default_512"),
    ],
)
def test_json_schema_concurrency_is_capped_by_config_max_num_seqs(
    flow, make_gateway, max_num_seqs_line, expected_concurrency
):
    flow.stub_python_script("eval_json_schema")
    flow.stub_python_script("check_regression")
    config = flow.write_config("low-max-seqs", _FIXTURE_CONFIG_BODY + max_num_seqs_line)
    gateway = make_gateway("", [_CONFIG_MODEL])

    proc = _run_json_schema(flow, gateway, config=config)

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert flow.values("eval_json_schema", "--concurrency") == [expected_concurrency]


def test_pipeline_perf_schedules_nightly_single_chip_structured_flat_json():
    pipeline = yaml.safe_load(
        (_REPO_ROOT / ".buildkite" / "pipeline_perf.yml").read_text(encoding="utf-8")
    )
    steps = [
        step
        for group in pipeline["steps"]
        for step in group.get("steps", [group])
        if isinstance(step, dict)
    ]
    matching = [
        step
        for step in steps
        if any(
            "--config qwen3-0.6b-structured-flat-json" in cmd
            for cmd in step.get("commands", [])
        )
    ]
    assert len(matching) == 1
    step = matching[0]
    assert step["if"] == 'build.env("HEAVY_PERF") == "1"'
    assert step["env"]["SHAPE"] == "${KUBE_SHAPE_SINGLE:-tpu7x-standard-1t/1x1x1}"
    assert step["env"]["TPU_ACCELERATOR_TYPE"] == "${TPU_ACCELERATOR_TYPE:-tpu7x}"
    command = " ".join(step["commands"])
    assert "run_eval_flow.sh --config qwen3-0.6b-structured-flat-json" in command
    assert "--run-lm-eval" not in command


# --- Advisory roofline wiring in run_eval_flow.sh ---

_ROOFLINE_CELL = "isl128_osl64_c1"


def _sample_roofline_targets(config_name: str = _FIXTURE_CONFIG) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "targets": {
            config_name: {
                "num_chips": 4,
                "cells": {
                    _ROOFLINE_CELL: {
                        "output_token_throughput_per_chip": 1000.0,
                        "status": "ok",
                    }
                },
            }
        },
        "not_modeled": {
            "fixture-not-modeled": {
                "reason": "speculative_decoding_not_modeled",
                "detail": "Fixture speculative decoding config.",
            }
        },
    }


def _sample_perf_baseline(output_throughput: float = 400.0) -> dict[str, Any]:
    return {
        _ROOFLINE_CELL: {
            "output_throughput": output_throughput,
        }
    }


def test_advisory_roofline_emits_table_with_baseline_and_never_gates_ratio(flow):
    """Modeled config prints advisory roofline table at low ratio and exits 0."""
    flow.stub_python_script("upload_results")
    flow.write_perf_baseline(payload=_sample_perf_baseline(output_throughput=400.0))
    flow.write_roofline_targets(_sample_roofline_targets())
    flow.write_perf_result(_ROOFLINE_CELL, {"output_throughput": 400.0})

    proc = flow.run_unchecked(
        "--skip-db-upload",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
        skip_upload_and_perf_check=False,
    )

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    expected_header = (
        f"## Roofline speed check (`{_FIXTURE_CONFIG}`, 4 physical chips, advisory)"
    )
    expected_row = (
        f"| `{_ROOFLINE_CELL}` | output_token_throughput_per_chip "
        "| 100.00 | 1000.00 | 10.00% | ADVISORY |"
    )
    assert expected_header in proc.stdout
    assert expected_row in proc.stdout
    perf_log = (flow.results_dir / "regression_check.md").read_text()
    assert "PASS: all gated metrics within tolerance." in perf_log
    assert expected_header not in perf_log
    roofline_log = (flow.results_dir / "roofline_check.md").read_text()
    assert expected_header in roofline_log
    assert expected_row in roofline_log


def test_advisory_roofline_runs_without_perf_baseline(flow):
    """Chip with roofline_targets.json emits advisory table even without a baseline."""
    flow.stub_python_script("upload_results")
    flow.write_roofline_targets(_sample_roofline_targets())
    flow.write_perf_result(_ROOFLINE_CELL, {"output_throughput": 400.0})

    proc = flow.run_unchecked(
        "--skip-db-upload",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
        skip_upload_and_perf_check=False,
    )

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "::warning::No perf baseline for v7x" in proc.stdout
    assert "=== Checking Advisory Roofline ===" in proc.stdout
    expected_header = (
        f"## Roofline speed check (`{_FIXTURE_CONFIG}`, 4 physical chips, advisory)"
    )
    assert expected_header in proc.stdout
    assert "10.00% | ADVISORY |" in proc.stdout
    assert not (flow.results_dir / "regression_check.md").exists()
    roofline_log = (flow.results_dir / "roofline_check.md").read_text()
    assert expected_header in roofline_log
    assert "10.00% | ADVISORY |" in roofline_log


def test_roofline_flags_use_config_name_and_stay_advisory(flow):
    """Runs baseline and advisory roofline as separate check_regression.py calls."""
    flow.write_config("fixture-variant", _FIXTURE_CONFIG_BODY)
    baseline = flow.write_perf_baseline(config=_FIXTURE_CONFIG)
    targets = flow.write_roofline_targets(_sample_roofline_targets())

    proc = _run_with_perf_check(
        flow,
        "tpu7x",
        *flow.host_args,
        "--baseline-config",
        _FIXTURE_CONFIG,
    )
    assert proc.returncode == 0, proc.stderr
    assert flow.argv("check_regression") == [
        "--mode",
        "perf",
        "--tolerance",
        "0.05",
        "--results-dir",
        str(flow.results_dir),
        "--baseline",
        baseline,
        "--mode",
        "perf",
        "--results-dir",
        str(flow.results_dir),
        "--roofline-targets",
        targets,
        "--config-name",
        _FIXTURE_CONFIG,
    ]

    # Verify --config-name follows --config rather than --baseline-config.
    flow.clear_argv("check_regression")
    proc2 = flow.run_unchecked(
        "--skip-db-upload",
        *flow.host_args,
        "--baseline-config",
        _FIXTURE_CONFIG,
        config="fixture-variant",
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
        skip_upload_and_perf_check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert flow.values("check_regression", "--config-name") == ["fixture-variant"]
    assert flow.values("check_regression", "--baseline") == [baseline]


def test_perf_baseline_regression_still_fails_with_advisory_roofline(flow):
    """Baseline regressions exit 1 while still printing the advisory roofline table."""
    flow.stub_python_script("upload_results")
    flow.write_perf_baseline(payload=_sample_perf_baseline(output_throughput=400.0))
    flow.write_roofline_targets(_sample_roofline_targets())
    flow.write_perf_result(_ROOFLINE_CELL, {"output_throughput": 200.0})

    proc = flow.run_unchecked(
        "--skip-db-upload",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
        skip_upload_and_perf_check=False,
    )

    assert proc.returncode == 1, proc.stdout
    assert "::error::Perf regression check failed!" in proc.stdout
    assert "5.00% | ADVISORY |" in proc.stdout
    perf_log = (flow.results_dir / "regression_check.md").read_text()
    assert "FAILED: 1 metric(s) regressed" in perf_log
    assert "5.00% | ADVISORY |" not in perf_log
    assert "PASS: advisory roofline check complete." not in perf_log
    roofline_log = (flow.results_dir / "roofline_check.md").read_text()
    assert "5.00% | ADVISORY |" in roofline_log


_BROKEN_ROOFLINE_TARGETS = [
    pytest.param(
        {
            "schema_version": 1,
            "targets": {
                _FIXTURE_CONFIG: {
                    "cells": {
                        _ROOFLINE_CELL: {
                            "output_token_throughput_per_chip": 1000.0,
                            "status": "ok",
                        }
                    }
                }
            },
        },
        id="missing_num_chips",
    ),
    pytest.param(
        {"schema_version": 1, "targets": "not-an-object"},
        id="schema_error",
    ),
]


@pytest.mark.parametrize("broken_targets", _BROKEN_ROOFLINE_TARGETS)
def test_broken_roofline_targets_does_not_skip_or_fail_passing_baseline(
    flow, broken_targets
):
    """A broken roofline_targets.json warns without failing a passing baseline gate."""
    flow.stub_python_script("upload_results")
    flow.write_perf_baseline(payload=_sample_perf_baseline(output_throughput=400.0))
    flow.write_roofline_targets(broken_targets)
    flow.write_perf_result(_ROOFLINE_CELL, {"output_throughput": 400.0})

    proc = flow.run_unchecked(
        "--skip-db-upload",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
        skip_upload_and_perf_check=False,
    )

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PASS: all gated metrics within tolerance." in proc.stdout
    assert "::warning::Advisory roofline check exited non-zero" in proc.stdout
    assert "::error::" not in proc.stdout
    perf_log = (flow.results_dir / "regression_check.md").read_text()
    assert "PASS: all gated metrics within tolerance." in perf_log


@pytest.mark.parametrize("broken_targets", _BROKEN_ROOFLINE_TARGETS)
def test_broken_roofline_targets_preserves_failing_baseline_gate(flow, broken_targets):
    """A broken roofline_targets.json still fails exit 1 when the baseline regresses."""
    flow.stub_python_script("upload_results")
    flow.write_perf_baseline(payload=_sample_perf_baseline(output_throughput=400.0))
    flow.write_roofline_targets(broken_targets)
    flow.write_perf_result(_ROOFLINE_CELL, {"output_throughput": 200.0})

    proc = flow.run_unchecked(
        "--skip-db-upload",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
        skip_upload_and_perf_check=False,
    )

    assert proc.returncode == 1, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "::error::Perf regression check failed!" in proc.stdout
    assert "::warning::Advisory roofline check exited non-zero" in proc.stdout


def test_advisory_roofline_without_baseline_warns_when_results_missing(flow):
    """Missing bench_serve results under advisory-only roofline warn and exit 0."""
    flow.stub_python_script("upload_results")
    flow.write_roofline_targets(_sample_roofline_targets())

    proc = flow.run_unchecked(
        "--skip-db-upload",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
        skip_upload_and_perf_check=False,
    )

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "::warning::No perf baseline for v7x" in proc.stdout
    assert "::warning::Advisory roofline check exited non-zero" in proc.stdout
    assert "::error::" not in proc.stdout


def _seed_eval_manifest_fixture(
    flow: _Flow,
    *,
    config_name: str = "fixture-eval",
    perf_throughput: float = 5100.0,
    eval_score: float = 0.765,
    accelerator: str | None = "v7x",
    include_perf: bool = True,
    perf_gate: str = "required",
    eval_gate: str = "required",
    mmlu_limit: int = 100,
    mmlu_num_concurrent: int = 128,
    mmlu_seed: str = "0,1234,None,1234",
    seed_results: bool = True,
    seed_perf_result: bool | None = None,
) -> str:
    """Create a matching config, loads, goldens, manifest, and optional results."""
    flow.write_config(
        config_name,
        f'MODEL="{_CONFIG_MODEL}"\n'
        "TENSOR_PARALLELISM=1\n"
        "DATA_PARALLELISM=1\n"
        'ISL_OSL_CONFIGS="1024:1024"\n'
        'CONCURRENCY_OPTIONS="64"\n'
        "NUM_PROMPTS=320\n"
        "RANDOM_RANGE_RATIO=0.8\n"
        "BENCHMARK_TEMPERATURE=0\n"
        "EVAL_TOLERANCE=0.02\n",
    )
    (flow._bench_dir / "loads" / "mmlu_pro.yaml").write_text(
        "schema_version: 1\n"
        "id: mmlu_pro\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_pro\n"
        "params:\n"
        "  task: mmlu_pro\n"
        f"  limit: {mmlu_limit}\n"
        f"  num_concurrent: {mmlu_num_concurrent}\n"
        f'  seed: "{mmlu_seed}"\n'
    )
    eval_baseline = (
        flow._bench_dir / "baselines" / "eval" / f"{config_name}.mmlu_pro.baseline.json"
    )
    eval_baseline.write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": config_name,
                    "load": "mmlu_pro",
                    "accelerator": accelerator or "v7x",
                    "params": {
                        "task": "mmlu_pro",
                        "limit": mmlu_limit,
                        "num_concurrent": mmlu_num_concurrent,
                        "seed": mmlu_seed,
                    },
                },
                "mmlu_pro": {
                    "exact_match,custom-extract": 0.76,
                    "exact_match_stderr,custom-extract": 0.01,
                },
            }
        )
    )
    flow.write_perf_baseline(
        config=config_name,
        payload={
            "_meta": {
                "schema_version": 1,
                "engine": config_name,
                "load": "bench_serve_1k1k_c64",
                "accelerator": accelerator or "v7x",
                "params": {
                    "isl_osl": ["1024:1024"],
                    "concurrency": [64],
                    "random_range_ratio": 0.8,
                    "temperature": 0,
                    "warmup_runs": 1,
                },
            },
            "isl1024_osl1024_c64": {
                "completed": 320,
                "num_prompts": 320,
                "output_token_throughput": 5000.0,
                "total_token_throughput": 10000.0,
                "median_ttft_ms": 60.0,
                "median_tpot_ms": 10.0,
            },
        },
        chip=accelerator or "v7x",
    )
    eval_golden = (
        f"scripts/vllm/benchmarking/baselines/eval/{config_name}.mmlu_pro.baseline.json"
    )
    perf_golden = (
        f"scripts/vllm/benchmarking/baselines/perf/"
        f"{accelerator or 'v7x'}/{config_name}.baseline.json"
    )
    lines = [
        "schema_version: 1",
        f"id: {config_name}",
        f"engine: {config_name}",
    ]
    if accelerator is not None:
        lines.append(f"accelerator: {accelerator}")
    lines.extend(
        [
            "checks:",
            "  - load: mmlu_pro",
            f"    golden: {eval_golden}",
            f"    gate: {eval_gate}",
            "    tolerance: 0.02",
        ]
    )
    if include_perf:
        lines.extend(
            [
                "  - load: bench_serve_1k1k_c64",
                f"    golden: {perf_golden if perf_gate != 'off' else 'null'}",
                f"    gate: {perf_gate}",
                "    tolerance: 0.05",
            ]
        )
    (flow._evals_dir / f"{config_name}.yaml").write_text("\n".join(lines) + "\n")
    flow.results_dir.mkdir(parents=True, exist_ok=True)
    fixture_dir = flow._tmp_path / "fixture_outputs"
    fixture_dir.mkdir(exist_ok=True)
    eval_fixture = fixture_dir / "results_mmlu_pro.json"
    perf_fixture = fixture_dir / "perf_cell.json"
    eval_fixture.unlink(missing_ok=True)
    perf_fixture.unlink(missing_ok=True)

    if seed_results:
        seed_parts = [p.strip() for p in mmlu_seed.split(",")]
        if len(seed_parts) == 1:
            seed_parts = seed_parts * 4
        seed_vals = [None if p == "None" else int(p) for p in seed_parts]
        eval_fixture.write_text(
            json.dumps(
                {
                    "config": {
                        "limit": float(mmlu_limit),
                        "model_args": (
                            f"model={_CONFIG_MODEL},num_concurrent={mmlu_num_concurrent}"
                        ),
                        "random_seed": seed_vals[0],
                        "numpy_seed": seed_vals[1],
                        "torch_seed": seed_vals[2],
                        "fewshot_seed": seed_vals[3],
                    },
                    "results": {
                        "mmlu_pro": {
                            "exact_match,custom-extract": eval_score,
                            "exact_match_stderr,custom-extract": 0.01,
                        }
                    },
                }
            )
        )
    should_seed_perf = (
        seed_perf_result
        if seed_perf_result is not None
        else (seed_results and include_perf and perf_gate != "off")
    )
    if should_seed_perf:
        perf_fixture.write_text(
            json.dumps(
                {
                    "completed": 320,
                    "num_prompts": 320,
                    "output_throughput": perf_throughput,
                    "total_token_throughput": perf_throughput * 2.0,
                    "median_ttft_ms": 59.0,
                    "median_tpot_ms": 9.8,
                }
            )
        )

    lm_eval_stub = flow._bin / "lm_eval"
    lm_eval_stub.write_text(
        _RECORD_ARGV
        + f"""
out_dir=""
while [ $# -gt 0 ]; do
    if [ "$1" = "--output_path" ]; then out_dir="$2"; fi
    shift
done
if [ -n "$out_dir" ] && [ -f "{eval_fixture}" ]; then
    cp "{eval_fixture}" "$out_dir/results_mmlu_pro.json"
fi
"""
    )
    lm_eval_stub.chmod(lm_eval_stub.stat().st_mode | stat.S_IXUSR)

    vllm_stub = flow._bin / "vllm"
    vllm_stub.write_text(
        _VLLM_STUB
        + f"""
if [ "${{1:-}}" = "bench" ]; then
    res_file=""
    while [ $# -gt 0 ]; do
        if [ "$1" = "--result-filename" ]; then res_file="$2"; fi
        shift
    done
    if [ -n "$res_file" ] && [ -f "{perf_fixture}" ]; then
        cp "{perf_fixture}" "$res_file"
    fi
fi
"""
    )
    vllm_stub.chmod(vllm_stub.stat().st_mode | stat.S_IXUSR)
    return config_name


def _no_tpu_env(
    flow: _Flow,
    extra: dict[str, str] | None = None,
    *,
    broken_import: bool = False,
) -> dict[str, str]:
    """Build an env whose vllm_torchtpu.tpu_info stub stays hermetic on TPU hosts."""
    stub_site = flow._tmp_path / ("site_broken_tpu" if broken_import else "site_no_tpu")
    pkg_dir = stub_site / "vllm_torchtpu"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("")
    if broken_import:
        (pkg_dir / "tpu_info.py").write_text(
            "raise ImportError('simulated broken tpu_info install')\n"
        )
    else:
        (pkg_dir / "tpu_info.py").write_text("def get_tpu_type():\n    return None\n")
    env = {
        "PYTHONPATH": (
            f"{stub_site}{os.pathsep}{flow._site}{os.pathsep}{_REPO_ROOT / 'src'}"
        ),
        **(extra or {}),
    }
    return env


def _run_eval_manifest(
    flow: _Flow,
    eval_id: str,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            "--eval",
            eval_id,
            "--results-dir",
            str(flow.results_dir),
            "--skip-db-upload",
            *args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env(env),
        capture_output=True,
        text=True,
    )


def test_eval_manifest_flag_resolves_suites_and_writes_gate_result_json(flow):
    """--eval resolves engine/suites from YAML, enforces params, emits gate_result."""
    flow.stub_python_script("upload_results")
    eval_id = _seed_eval_manifest_fixture(
        flow, mmlu_limit=250, mmlu_num_concurrent=32, mmlu_seed="7,8,None,9"
    )

    proc = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert flow.option("lm_eval", "--tasks") == {"mmlu_pro"}
    assert flow.option("lm_eval", "--limit") == {"250"}
    assert flow.option("lm_eval", "--seed") == {"7,8,None,9"}
    assert any(
        "num_concurrent=32" in arg for arg in flow.values("lm_eval", "--model_args")
    )
    gate_json = flow.results_dir / "gate_result.json"
    assert gate_json.is_file()
    assert stat.S_IMODE(gate_json.stat().st_mode) == 0o644
    payload = json.loads(gate_json.read_text())
    assert payload["verdict"] == "PASS"
    assert payload["accelerator"] == "v7x"
    assert [c["status"] for c in payload["checks"]] == ["PASS", "PASS"]
    perf_metrics = {m["metric"]: m for m in payload["checks"][1]["metrics"]}
    assert perf_metrics["output_token_throughput"]["allowed_drop"] == 0.05


def test_eval_manifest_rejects_combining_with_config_or_skip_perf_check(flow):
    proc = flow.run_unchecked("--eval", _FIXTURE_CONFIG)
    assert proc.returncode == 2
    assert "ERROR: --eval cannot be combined with --config" in proc.stdout

    eval_id = _seed_eval_manifest_fixture(flow)
    proc_skip = _run_eval_manifest(
        flow,
        eval_id,
        "--skip-perf-check",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
    )
    assert proc_skip.returncode == 2
    assert "ERROR: --skip-perf-check cannot be combined with --eval" in proc_skip.stdout

    proc_missing = _run_eval_manifest(
        flow,
        "does-not-exist",
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
    )
    assert proc_missing.returncode == 2


def test_eval_manifest_crash_replaces_stale_pass_and_cleans_up_booted_server(flow):
    """Crashing client under BOOT_SERVER=1 cleans up server and writes ERROR JSON."""
    flow.stub_python_script("upload_results")
    eval_id = _seed_eval_manifest_fixture(flow)
    # Seed a stale PASS gate_result.json that must be deleted at startup.
    stale_gate = flow.results_dir / "gate_result.json"
    stale_gate.write_text(json.dumps({"verdict": "PASS"}))
    # Force lm_eval to crash with exit code 3.
    lm_eval_stub = flow._bin / "lm_eval"
    lm_eval_stub.write_text("#!/bin/bash\nexit 3\n")
    lm_eval_stub.chmod(lm_eval_stub.stat().st_mode | stat.S_IXUSR)

    # Omit flow.host_args so run_eval_flow.sh boots and owns the local server.
    proc = _run_eval_manifest(flow, eval_id, env={"TPU_ACCELERATOR_TYPE": "tpu7x"})
    assert proc.returncode == 2, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    # Initial cleanup before boot + combined EXIT trap cleanup on crash.
    assert flow.argv("cleanup_server") == ["cleanup", "cleanup"]
    payload = json.loads(stale_gate.read_text())
    assert payload["verdict"] == "ERROR"
    assert payload["accelerator"] == "v7x"
    assert payload["eval_id"] == eval_id
    assert "exit code 3" in payload["message"]


def test_eval_manifest_soft_fail_only_softens_accuracy_regressions(flow):
    flow.stub_python_script("upload_results")

    # 1. Accuracy regression only + EVAL_SOFT_FAIL=1 -> softened (exit 0).
    eval_id = _seed_eval_manifest_fixture(
        flow, config_name="soft-acc", eval_score=0.50, perf_throughput=5100.0
    )
    proc_acc = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x", "EVAL_SOFT_FAIL": "1"},
    )
    assert proc_acc.returncode == 0, proc_acc.stderr
    assert "::warning::Manifest accuracy gate failed" in proc_acc.stdout
    assert (
        json.loads((flow.results_dir / "gate_result.json").read_text())["verdict"]
        == "FAIL"
    )

    # 2. Perf regression + EVAL_SOFT_FAIL=1 -> NOT softened (exit 1).
    eval_id = _seed_eval_manifest_fixture(
        flow, config_name="soft-perf", eval_score=0.765, perf_throughput=3800.0
    )
    proc_perf = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x", "EVAL_SOFT_FAIL": "1"},
    )
    assert proc_perf.returncode == 1
    assert "::error::Manifest gate failed" in proc_perf.stdout

    # 3. Missing accuracy result + EVAL_SOFT_FAIL=1 -> NOT softened (exit 1).
    eval_id = _seed_eval_manifest_fixture(
        flow, config_name="soft-missing", seed_results=False, seed_perf_result=True
    )
    proc_missing = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x", "EVAL_SOFT_FAIL": "1"},
    )
    assert proc_missing.returncode == 1

    # 4. Config/load mismatch (exit 2) + EVAL_SOFT_FAIL=1 -> NOT softened (exit 2).
    eval_id = _seed_eval_manifest_fixture(flow, config_name="soft-err")
    (flow._bench_dir / "loads" / "bench_serve_1k1k_c64.yaml").write_text(
        "schema_version: 1\n"
        "id: bench_serve_1k1k_c64\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['2048:2048']\n"
        "  concurrency: [128]\n"
        "  random_range_ratio: 0.8\n"
        "  temperature: 0\n"
    )
    proc_err = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x", "EVAL_SOFT_FAIL": "1"},
    )
    assert proc_err.returncode == 2
    err_payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert err_payload["verdict"] == "ERROR"
    assert "isl_osl" in err_payload["message"]

    # 5. Malformed golden JSON (exit 2, no JSON from comparator) + EVAL_SOFT_FAIL=1
    #    -> NOT softened (exit 2) and EXIT trap writes ERROR gate_result.json.
    eval_id = _seed_eval_manifest_fixture(flow, config_name="soft-broken-golden")
    (flow._bench_dir / "loads" / "bench_serve_1k1k_c64.yaml").write_text(
        "schema_version: 1\n"
        "id: bench_serve_1k1k_c64\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['1024:1024']\n"
        "  concurrency: [64]\n"
        "  random_range_ratio: 0.8\n"
        "  temperature: 0\n"
    )
    (
        flow._bench_dir / "baselines" / "eval" / f"{eval_id}.mmlu_pro.baseline.json"
    ).write_text("{broken json")
    proc_broken = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x", "EVAL_SOFT_FAIL": "1"},
    )
    assert proc_broken.returncode == 2
    broken_payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert broken_payload["verdict"] == "ERROR"
    assert broken_payload["accelerator"] == "v7x"


def test_eval_manifest_hardware_mismatch_and_unreadable_chip_fail_closed(flow):
    flow.stub_python_script("upload_results")
    eval_id = _seed_eval_manifest_fixture(flow)

    # 1. Wrong chip (v6e-8 vs v7x) -> exit 2, ERROR JSON with actual chip, no boot.
    proc_wrong = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "v6e-8", "EVAL_SOFT_FAIL": "1"},
    )
    assert proc_wrong.returncode == 2
    assert flow.argv("vllm") == []
    assert flow.argv("lm_eval") == []
    wrong_payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert wrong_payload["verdict"] == "ERROR"
    assert wrong_payload["accelerator"] == "v6e"
    assert "mismatch" in wrong_payload["message"]

    # 2. Unreadable chip on active perf manifest -> exit 2, ERROR JSON with null.
    proc_none = _run_eval_manifest(
        flow, eval_id, *flow.host_args, env=_no_tpu_env(flow)
    )
    assert proc_none.returncode == 2
    assert "ERROR: could not read the TPU chip" in proc_none.stderr
    none_payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert none_payload["verdict"] == "ERROR"
    assert none_payload["accelerator"] is None
    assert none_payload["message"] == "could not detect TPU accelerator"


def test_eval_manifest_accuracy_only_without_chip_skips_perf_and_records_null(flow):
    flow.stub_python_script("upload_results")
    eval_id = _seed_eval_manifest_fixture(
        flow,
        config_name="acc-only",
        accelerator="v7x",
        include_perf=True,
        perf_gate="off",
    )
    proc = _run_eval_manifest(flow, eval_id, *flow.host_args, env=_no_tpu_env(flow))
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    # gate: off perf check must not invoke vllm bench serve.
    assert "bench" not in flow.argv("vllm")
    payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert payload["verdict"] == "PASS"
    assert payload["accelerator"] is None
    assert [c["status"] for c in payload["checks"]] == ["PASS", "SKIP"]

    # Broken tpu_info import must fail closed with exit 2 and ERROR JSON even on
    # an accuracy-only manifest (never silently treated as "no chip").
    proc_broken = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env=_no_tpu_env(flow, broken_import=True),
    )
    assert proc_broken.returncode == 2
    broken_payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert broken_payload["verdict"] == "ERROR"
    assert broken_payload["accelerator"] is None


def test_eval_manifest_clears_stale_results_and_writes_error_on_suite_failure(flow):
    """Stale suite JSONs are purged and suite failure emits ERROR instead of PASS."""
    flow.stub_python_script("upload_results")
    config_name = "stale-mm"
    flow.write_config(config_name, _FIXTURE_CONFIG_BODY)
    (flow._bench_dir / "loads" / "mmmu_pro.yaml").write_text(
        "schema_version: 1\n"
        "id: mmmu_pro\n"
        "kind: accuracy\n"
        "runner: evalscope\n"
        "suite: mmmu_pro\n"
        "params:\n"
        "  limit: 4\n"
        "  num_concurrent: 16\n"
    )
    mm_baseline = (
        flow._bench_dir / "baselines" / "eval" / f"{config_name}.mmmu_pro.baseline.json"
    )
    mm_baseline.write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": config_name,
                    "load": "mmmu_pro",
                    "accelerator": "v7x",
                    "params": {"limit": 4, "num_concurrent": 16},
                },
                "mmmu_pro": {"acc,none": 0.5},
            }
        )
    )
    (flow._evals_dir / f"{config_name}.yaml").write_text(
        "schema_version: 1\n"
        f"id: {config_name}\n"
        f"engine: {config_name}\n"
        "checks:\n"
        "  - load: mmmu_pro\n"
        f"    golden: scripts/vllm/benchmarking/baselines/eval/"
        f"{config_name}.mmmu_pro.baseline.json\n"
        "    gate: required\n"
    )
    # Seed stale PASS files from an earlier run.
    flow.results_dir.mkdir(parents=True, exist_ok=True)
    stale_mm = flow.results_dir / "results_mmmu_pro.json"
    stale_mm.write_text(json.dumps({"results": {"mmmu_pro": {"acc,none": 0.99}}}))
    stale_perf = flow.results_dir / "isl1024_osl1024_c64.json"
    stale_perf.write_text(json.dumps({"output_throughput": 9999.0}))
    (flow.results_dir / "gate_result.json").write_text(json.dumps({"verdict": "PASS"}))

    # evalscope creates work-dir but writes no report -> run_mm_eval sets fail=1
    # and returns to step 4b, which must write ERROR instead of running the gate.
    evalscope_stub = flow._bin / "evalscope"
    evalscope_stub.write_text(
        _RECORD_ARGV
        + """
while [ $# -gt 0 ]; do
    if [ "$1" = "--work-dir" ]; then mkdir -p "$2"; fi
    shift
done
"""
    )
    evalscope_stub.chmod(evalscope_stub.stat().st_mode | stat.S_IXUSR)

    proc = _run_eval_manifest(
        flow, config_name, *flow.host_args, env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc.returncode == 2, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert not stale_mm.exists()
    assert not stale_perf.exists()
    payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert payload["verdict"] == "ERROR"
    assert "failed before manifest gating" in payload["message"]


def test_eval_manifest_passes_evalscope_and_json_schema_params(flow):
    """Manifest params forward to evalscope and json_schema runners."""
    flow.stub_python_script("upload_results")
    config_name = "mm-and-js"
    flow.write_config(config_name, _FIXTURE_CONFIG_BODY)
    custom_task_cfg_rel = "scripts/vllm/benchmarking/task_configs/custom_js.yaml"
    (flow._repo / custom_task_cfg_rel).write_text("tasks: []\n")

    (flow._bench_dir / "loads" / "mmmu_pro.yaml").write_text(
        "schema_version: 1\n"
        "id: mmmu_pro\n"
        "kind: accuracy\n"
        "runner: evalscope\n"
        "suite: mmmu_pro\n"
        "params:\n"
        "  limit: 7\n"
        "  num_concurrent: 16\n"
    )
    (flow._bench_dir / "loads" / "json_schema.yaml").write_text(
        "schema_version: 1\n"
        "id: json_schema\n"
        "kind: accuracy\n"
        "runner: json_schema\n"
        "suite: json_schema\n"
        "params:\n"
        f"  task_config: {custom_task_cfg_rel}\n"
        "  num_concurrent: 6\n"
    )
    mm_baseline_rel = (
        f"scripts/vllm/benchmarking/baselines/eval/{config_name}.mmmu_pro.baseline.json"
    )
    (flow._repo / mm_baseline_rel).write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": config_name,
                    "load": "mmmu_pro",
                    "accelerator": "v7x",
                    "params": {"limit": 7, "num_concurrent": 16},
                },
                "mmmu_pro": {"acc,none": 0.5},
            }
        )
    )
    (flow._evals_dir / f"{config_name}.yaml").write_text(
        "schema_version: 1\n"
        f"id: {config_name}\n"
        f"engine: {config_name}\n"
        "checks:\n"
        "  - load: mmmu_pro\n"
        f"    golden: {mm_baseline_rel}\n"
        "    gate: required\n"
        "  - load: json_schema\n"
        f"    golden: scripts/vllm/benchmarking/{_JSON_SCHEMA_PASS_RULE}\n"
        "    gate: required\n"
    )
    (flow._bench_dir / "eval_json_schema.py").write_text(
        _PYTHON_RECORD_ARGV
        + """
    if "--output-json" in sys.argv:
        out_path = pathlib.Path(sys.argv[sys.argv.index("--output-json") + 1])
        out_path.write_text('{"results": {"json_schema": {"acc,none": 1.0}}}')
"""
    )

    proc = _run_eval_manifest(
        flow, config_name, *flow.host_args, env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert flow.option("evalscope", "--limit") == {"7"}
    assert flow.option("evalscope", "--eval-batch-size") == {"16"}
    assert flow.option("eval_json_schema", "--task-config") == {custom_task_cfg_rel}
    assert flow.option("eval_json_schema", "--concurrency") == {"6"}
    payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert payload["verdict"] == "PASS"
    assert [c["status"] for c in payload["checks"]] == ["PASS", "PASS"]


def test_eval_manifest_resolve_failure_clears_stale_pass(flow):
    """Resolve failure deletes stale PASS; writes ERROR only when manifest parses."""
    eval_id = _seed_eval_manifest_fixture(flow, config_name="missing-engine")
    stale_gate = flow.results_dir / "gate_result.json"
    stale_gate.write_text(json.dumps({"verdict": "PASS"}))
    # Delete the referenced engine config so resolve fails while manifest is valid.
    (flow._configs_dir / f"{eval_id}.sh").unlink()

    proc_missing_eng = _run_eval_manifest(
        flow, eval_id, *flow.host_args, env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc_missing_eng.returncode == 2
    payload = json.loads(stale_gate.read_text())
    assert payload["verdict"] == "ERROR"
    assert payload["eval_id"] == eval_id
    assert payload["engine"] == eval_id

    # Unparseable manifest: stale PASS is deleted and no file is written.
    stale_gate.write_text(json.dumps({"verdict": "PASS"}))
    (flow._evals_dir / f"{eval_id}.yaml").write_text(":::not valid yaml\n")
    proc_broken = _run_eval_manifest(
        flow, eval_id, *flow.host_args, env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc_broken.returncode == 2
    assert not stale_gate.exists()


@pytest.mark.parametrize(
    ("extra_flags", "expected_error"),
    [
        (["--eval-suites", "none"], "--eval-suites cannot be combined with --eval"),
        (["--perf-suites", "none"], "--perf-suites cannot be combined with --eval"),
        (["--run-lm-eval"], "--run-*-eval flags cannot be combined with --eval"),
        (["--run-code-eval"], "--run-*-eval flags cannot be combined with --eval"),
        (["--run-mm-eval"], "--run-*-eval flags cannot be combined with --eval"),
        (["--skip-benchmark"], "--skip-benchmark cannot be combined with --eval"),
        (
            ["--baseline-config", "other"],
            "--baseline-config cannot be combined with --eval",
        ),
    ],
)
def test_eval_manifest_rejects_suite_and_baseline_override_flags(
    flow, extra_flags, expected_error
):
    eval_id = _seed_eval_manifest_fixture(flow, config_name="override-reject")
    stale_gate = flow.results_dir / "gate_result.json"
    stale_gate.write_text(json.dumps({"verdict": "PASS"}))

    proc = _run_eval_manifest(
        flow,
        eval_id,
        *extra_flags,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
    )
    assert proc.returncode == 2
    assert f"ERROR: {expected_error}" in proc.stdout
    assert flow.argv("vllm") == []
    assert flow.argv("lm_eval") == []
    payload = json.loads(stale_gate.read_text())
    assert payload["verdict"] == "ERROR"
    assert payload["eval_id"] == eval_id


def test_eval_manifest_trap_exits_2_on_error_and_preserves_term_signal(flow):
    """Mid-flow failure exits 2 with ERROR gate; SIGTERM preserves exit 143."""
    import signal
    import time

    flow.stub_python_script("upload_results")
    eval_id = _seed_eval_manifest_fixture(flow, config_name="trap-exit")

    # 1. Crash with exit 3 -> trap writes ERROR gate and exits 2.
    lm_eval_stub = flow._bin / "lm_eval"
    lm_eval_stub.write_text("#!/bin/bash\nexit 3\n")
    lm_eval_stub.chmod(lm_eval_stub.stat().st_mode | stat.S_IXUSR)
    proc = _run_eval_manifest(
        flow, eval_id, *flow.host_args, env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc.returncode == 2, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert payload["verdict"] == "ERROR"
    assert "exit code 3" in payload["message"]

    # 2. SIGTERM mid-flow -> trap writes ERROR gate and preserves exit 143.
    marker = flow._tmp_path / "lm_eval_started"
    lm_eval_stub.write_text(f'#!/bin/bash\ntouch "{marker}"\nsleep 30\n')
    lm_eval_stub.chmod(lm_eval_stub.stat().st_mode | stat.S_IXUSR)
    child = subprocess.Popen(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            "--eval",
            eval_id,
            "--results-dir",
            str(flow.results_dir),
            "--skip-db-upload",
            *flow.host_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env({"TPU_ACCELERATOR_TYPE": "tpu7x"}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "lm_eval stub did not start in time"
        os.killpg(child.pid, signal.SIGTERM)
        out, err = child.communicate(timeout=60)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        if child.poll() is None:
            child.wait(timeout=5)
    assert child.returncode == 143, f"STDOUT:\n{out}\nSTDERR:\n{err}"
    term_payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert term_payload["verdict"] == "ERROR"


def test_eval_manifest_clears_stale_gate_on_early_errors_and_default_dir(flow):
    """Under --eval only, stale gate_result.json is cleared immediately."""
    eval_id = _seed_eval_manifest_fixture(flow, config_name="early-stale")

    # 1. Explicit --results-dir with early --base-url "" error writes ERROR gate.
    stale_explicit = flow.results_dir / "gate_result.json"
    stale_explicit.write_text(json.dumps({"verdict": "PASS"}))
    proc_url = _run_eval_manifest(
        flow, eval_id, "--base-url", "", env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc_url.returncode == 2
    assert stale_explicit.exists()
    explicit_payload = json.loads(stale_explicit.read_text())
    assert explicit_payload["verdict"] == "ERROR"
    assert "--base-url cannot be empty" in explicit_payload["message"]

    # 1b. Invalid --base-url scheme under --eval writes ERROR gate and exits 2.
    stale_explicit.write_text(json.dumps({"verdict": "PASS"}))
    proc_bad_url = _run_eval_manifest(
        flow,
        eval_id,
        "--base-url",
        "ftp://gw.example.com",
        env={"TPU_ACCELERATOR_TYPE": "tpu7x"},
    )
    assert proc_bad_url.returncode == 2
    assert stale_explicit.exists()
    bad_url_payload = json.loads(stale_explicit.read_text())
    assert bad_url_payload["verdict"] == "ERROR"
    assert "invalid --base-url" in bad_url_payload["message"]

    # 1c. Missing --eval value and unknown flags in any order exit 2 and clear
    # any stale gate_result.json in --results-dir.
    for bad_args in (
        ["--eval"],
        ["--bogus", "--eval", eval_id],
        ["--results-dir", "--eval", eval_id],
        ["--results-dir", str(flow.results_dir), "--eval", eval_id, "--bogus"],
        ["--bogus", "--results-dir", str(flow.results_dir), "--eval", eval_id],
        ["--results-dir", str(flow.results_dir), "--eval", ""],
    ):
        stale_explicit.write_text(json.dumps({"verdict": "PASS"}))
        proc_parse = subprocess.run(
            ["bash", str(flow._bench_dir / "run_eval_flow.sh"), *bad_args],
            cwd=str(flow._repo),
            env=flow._base_env({"TPU_ACCELERATOR_TYPE": "tpu7x"}),
            capture_output=True,
            text=True,
        )
        assert proc_parse.returncode == 2, (
            bad_args,
            proc_parse.stdout,
            proc_parse.stderr,
        )
        if str(flow.results_dir) in bad_args:
            assert not stale_explicit.exists(), bad_args

    # 2. Default results dir via ARTIFACTS_DIR (no --results-dir flag) + resolve fail.
    artifacts_dir = flow._tmp_path / "artifacts"
    default_dir = artifacts_dir / eval_id
    default_dir.mkdir(parents=True)
    stale_default = default_dir / "gate_result.json"
    stale_default.write_text(json.dumps({"verdict": "PASS"}))
    (flow._configs_dir / f"{eval_id}.sh").unlink()

    proc_default = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            "--eval",
            eval_id,
            "--skip-db-upload",
            *flow.host_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env(
            {"ARTIFACTS_DIR": str(artifacts_dir), "TPU_ACCELERATOR_TYPE": "tpu7x"}
        ),
        capture_output=True,
        text=True,
    )
    assert proc_default.returncode == 2
    assert stale_default.exists()
    default_payload = json.loads(stale_default.read_text())
    assert default_payload["verdict"] == "ERROR"
    assert "failed to resolve evaluation manifest" in default_payload["message"]

    # 2b. Invalid YAML manifest in default results dir deletes stale gate without
    # writing a new file (since the manifest cannot be parsed).
    bad_eval_id = "early-stale-invalid"
    (flow._evals_dir / f"{bad_eval_id}.yaml").write_text(":\n  - [bad\n")
    bad_default_dir = artifacts_dir / bad_eval_id
    bad_default_dir.mkdir(parents=True)
    stale_bad = bad_default_dir / "gate_result.json"
    stale_bad.write_text(json.dumps({"verdict": "PASS"}))
    proc_bad = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            "--eval",
            bad_eval_id,
            "--skip-db-upload",
            *flow.host_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env(
            {"ARTIFACTS_DIR": str(artifacts_dir), "TPU_ACCELERATOR_TYPE": "tpu7x"}
        ),
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode == 2
    assert not stale_bad.exists()

    # 2c. Evaluation whose id differs from its engine clears $ARTIFACTS_DIR/<eval_id>.
    split_id = _split_eval(flow, "accuracy")
    split_default_dir = artifacts_dir / split_id
    split_default_dir.mkdir(parents=True)
    stale_split = split_default_dir / "gate_result.json"
    stale_split.write_text(json.dumps({"verdict": "PASS"}))
    proc_split = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            "--eval",
            split_id,
            "--base-url",
            "",
            "--skip-db-upload",
        ],
        cwd=str(flow._repo),
        env=flow._base_env(
            {"ARTIFACTS_DIR": str(artifacts_dir), "TPU_ACCELERATOR_TYPE": "tpu7x"}
        ),
        capture_output=True,
        text=True,
    )
    assert proc_split.returncode == 2
    assert stale_split.exists()
    split_payload = json.loads(stale_split.read_text())
    assert split_payload["verdict"] == "ERROR"
    assert "--base-url cannot be empty" in split_payload["message"]

    # 3. Legacy --config run leaves any existing gate_result.json alone on error.
    legacy_dir = flow._tmp_path / "legacy_results"
    legacy_dir.mkdir()
    legacy_gate = legacy_dir / "gate_result.json"
    legacy_gate.write_text(json.dumps({"verdict": "PASS"}))
    proc_legacy = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            "--config",
            _FIXTURE_CONFIG,
            "--results-dir",
            str(legacy_dir),
            "--base-url",
            "",
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc_legacy.returncode == 1
    assert json.loads(legacy_gate.read_text())["verdict"] == "PASS"


def test_eval_manifest_unsets_caller_bench_env_vars_including_warmup(flow):
    """Under --eval, ambient protocol env vars (including warmup) cannot hijack."""
    flow.stub_python_script("upload_results")
    eval_id = _seed_eval_manifest_fixture(flow, config_name="env-isolation")
    # Use a fallback assignment for BENCHMARK_TEMPERATURE so an ambient value
    # would leak if run_eval_flow.sh failed to unset it.
    flow.write_config(
        "env-isolation",
        f'MODEL="{_CONFIG_MODEL}"\n'
        "TENSOR_PARALLELISM=1\n"
        "DATA_PARALLELISM=1\n"
        'ISL_OSL_CONFIGS="1024:1024"\n'
        'CONCURRENCY_OPTIONS="64"\n'
        "NUM_PROMPTS=320\n"
        "RANDOM_RANGE_RATIO=0.8\n"
        'BENCHMARK_TEMPERATURE="${BENCHMARK_TEMPERATURE:-0}"\n'
        "EVAL_TOLERANCE=0.02\n",
    )
    # Include an evalscope load with omitted limit/num_concurrent so ambient
    # MM_EVAL_LIMIT / MM_EVAL_BATCH_SIZE would leak if not unset.
    (flow._bench_dir / "loads" / "mmmu_pro_defaults.yaml").write_text(
        "schema_version: 1\n"
        "id: mmmu_pro_defaults\n"
        "kind: accuracy\n"
        "runner: evalscope\n"
        "suite: mmmu_pro\n"
        "params: {}\n"
    )
    mm_baseline = (
        flow._bench_dir / "baselines" / "eval" / "env-isolation.mmmu_pro.baseline.json"
    )
    mm_baseline.write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": "env-isolation",
                    "load": "mmmu_pro_defaults",
                    "accelerator": "v7x",
                    "params": {},
                },
                "mmmu_pro": {"acc,none": 0.5},
            }
        )
    )
    (flow._evals_dir / f"{eval_id}.yaml").write_text(
        "schema_version: 1\n"
        f"id: {eval_id}\n"
        "engine: env-isolation\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        "    golden: scripts/vllm/benchmarking/baselines/eval/"
        "env-isolation.mmlu_pro.baseline.json\n"
        "    gate: required\n"
        "  - load: mmmu_pro_defaults\n"
        "    golden: scripts/vllm/benchmarking/baselines/eval/"
        "env-isolation.mmmu_pro.baseline.json\n"
        "    gate: required\n"
        "  - load: bench_serve_1k1k_c64\n"
        "    golden: scripts/vllm/benchmarking/baselines/perf/v7x/"
        "env-isolation.baseline.json\n"
        "    gate: required\n"
    )

    proc = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={
            "TPU_ACCELERATOR_TYPE": "tpu7x",
            "DATASET_NAME": "sharegpt",
            "DATASET_PATH": "/tmp/should-not-leak.json",
            "BENCHMARK_TEMPERATURE": "0.9",
            "EXTRA_BENCH_ARGS": "--num-prompts 3",
            "BENCHMARK_EXTRA_BODY": '{"leaked": true}',
            "EXTRA_LM_EVAL_MODEL_ARGS": "num_concurrent=7",
            "LM_EVAL_GEN_KWARGS": "max_gen_toks=5",
            "BENCHMARK_MODE": "spec_bench",
            "MM_EVAL_LIMIT": "99",
            "MM_EVAL_BATCH_SIZE": "11",
            "BENCHMARK_WARMUP_RUNS": "5",
        },
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cfg = json.loads((flow.results_dir / "config.json").read_text())
    assert cfg["dataset_name"] == "random"
    assert cfg["benchmark_temperature"] == 0
    assert cfg["benchmark_extra_body"] is None
    assert cfg["benchmark_warmup_runs"] == 1
    bench_argv = flow.argv("vllm")
    assert "bench" in bench_argv
    assert "sharegpt" not in bench_argv
    assert "/tmp/should-not-leak.json" not in bench_argv
    assert '{"leaked": true}' not in bench_argv
    assert "3" not in bench_argv
    lm_argv = flow.argv("lm_eval")
    assert all("num_concurrent=7" not in arg for arg in lm_argv)
    assert all("max_gen_toks=5" not in arg for arg in lm_argv)
    assert flow.values("evalscope", "--limit") == ["4"]
    assert flow.values("evalscope", "--eval-batch-size") == ["128"]

    # When a bench_serve load omits warmup_runs, ambient BENCHMARK_WARMUP_RUNS
    # must still be cleared so the run falls back to 0 rather than inheriting 5.
    (flow._bench_dir / "loads" / "bench_serve_no_warmup.yaml").write_text(
        "schema_version: 1\n"
        "id: bench_serve_no_warmup\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['1024:1024']\n"
        "  concurrency: [64]\n"
        "  random_range_ratio: 0.8\n"
        "  temperature: 0\n"
    )
    flow.write_perf_baseline(
        config="env-isolation",
        payload={
            "_meta": {
                "schema_version": 1,
                "engine": "env-isolation",
                "load": "bench_serve_no_warmup",
                "accelerator": "v7x",
                "params": {
                    "isl_osl": ["1024:1024"],
                    "concurrency": [64],
                    "random_range_ratio": 0.8,
                    "temperature": 0,
                },
            },
            "isl1024_osl1024_c64": {
                "completed": 320,
                "num_prompts": 320,
                "output_token_throughput": 5000.0,
                "total_token_throughput": 10000.0,
                "median_ttft_ms": 60.0,
                "median_tpot_ms": 10.0,
            },
        },
        chip="v7x",
    )
    (flow._evals_dir / f"{eval_id}.yaml").write_text(
        "schema_version: 1\n"
        f"id: {eval_id}\n"
        "engine: env-isolation\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: bench_serve_no_warmup\n"
        "    golden: scripts/vllm/benchmarking/baselines/perf/v7x/"
        "env-isolation.baseline.json\n"
        "    gate: required\n"
    )
    proc_no_warmup = _run_eval_manifest(
        flow,
        eval_id,
        *flow.host_args,
        env={"TPU_ACCELERATOR_TYPE": "tpu7x", "BENCHMARK_WARMUP_RUNS": "5"},
    )
    assert proc_no_warmup.returncode == 0, (
        f"STDOUT:\n{proc_no_warmup.stdout}\nSTDERR:\n{proc_no_warmup.stderr}"
    )
    cfg_no_warmup = json.loads((flow.results_dir / "config.json").read_text())
    assert cfg_no_warmup["benchmark_warmup_runs"] == 0


def test_eval_manifest_fails_before_server_boot_on_sh_config_drift(flow):
    """Legacy configs/<engine>.sh drifting from bench_serve load fails pre-boot."""
    flow.stub_python_script("upload_results")
    eval_id = _seed_eval_manifest_fixture(flow, config_name="drift-preboot")
    # Drift CONCURRENCY_OPTIONS and BENCHMARK_WARMUP_RUNS inside legacy .sh.
    flow.write_config(
        "drift-preboot",
        f'MODEL="{_CONFIG_MODEL}"\n'
        "TENSOR_PARALLELISM=1\n"
        "DATA_PARALLELISM=1\n"
        'ISL_OSL_CONFIGS="1024:1024"\n'
        'CONCURRENCY_OPTIONS="32"\n'
        "NUM_PROMPTS=320\n"
        "RANDOM_RANGE_RATIO=0.8\n"
        "BENCHMARK_TEMPERATURE=0\n"
        "BENCHMARK_WARMUP_RUNS=0\n"
        "EVAL_TOLERANCE=0.02\n",
    )

    proc = _run_eval_manifest(flow, eval_id, env={"TPU_ACCELERATOR_TYPE": "tpu7x"})
    assert proc.returncode == 2, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads((flow.results_dir / "gate_result.json").read_text())
    assert payload["verdict"] == "ERROR"
    assert "before server boot" in payload["message"]
    assert "concurrency" in payload["message"]
    assert "warmup_runs" in payload["message"]
    assert not (flow.results_dir / "config.json").exists()
    assert flow.argv("vllm") == []
    assert flow.argv("lm_eval") == []


_YAML_ENGINE = "qwen3.5-35b-fp8-tp4-ep"


def _stub_passing_check_regression(flow: _Flow) -> None:
    """Stub check_regression.py so --eval tests without seeded metrics write PASS."""
    (flow._bench_dir / "check_regression.py").write_text(
        _PYTHON_RECORD_ARGV
        + """
    if "--output-json" in sys.argv:
        out_path = pathlib.Path(sys.argv[sys.argv.index("--output-json") + 1])
        out_path.write_text('{"verdict": "PASS"}\\n')
"""
    )


@pytest.mark.parametrize("use_eval_flag", [False, True])
def test_yaml_engine_starts_server_with_engine_and_load_settings(flow, use_eval_flag):
    """--config and --eval both serve and benchmark what the YAML layers declare."""
    flow.stub_python_script("upload_results")
    _stub_passing_check_regression(flow)
    selector = "--eval" if use_eval_flag else "--config"
    perf_args = [] if use_eval_flag else ["--skip-perf-check"]
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            selector,
            _YAML_ENGINE,
            "--results-dir",
            str(flow.results_dir),
            "--skip-db-upload",
            *perf_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env({"TPU_ACCELERATOR_TYPE": "tpu7x"}),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    argv = flow.argv("vllm")
    assert argv[:2] == ["serve", "Qwen/Qwen3.5-35B-A3B-FP8"]
    assert "--tensor-parallel-size=4" in argv
    assert "--max-num-seqs=128" in argv
    assert flow.option("vllm", "--block-size") == {"256"}
    assert flow.option("vllm", "--limit-mm-per-prompt") == {'{"image":0,"video":0}'}
    assert flow.option("vllm", "--random-input-len") == {"1024"}
    assert flow.option("vllm", "--max-concurrency") == {"64"}
    assert flow.option("vllm", "--random-range-ratio") == {"0.8"}
    assert flow.option("vllm", "--temperature") == {"0"}
    config = json.loads((flow.results_dir / "config.json").read_text())
    assert config["eval_tolerance"] == 0.02
    assert config["mmlu_pro_disable_multiturn_args"] is True


def test_yaml_engine_with_a_leftover_shell_config_is_rejected(flow):
    flow.write_config(_YAML_ENGINE, _FIXTURE_CONFIG_BODY)
    proc = flow.run_unchecked(config=_YAML_ENGINE)
    assert proc.returncode == 1
    assert "is defined by both" in proc.stderr
    assert flow.argv("vllm") == []


def test_run_benchmarks_eval_flag_needs_a_yaml_engine(flow):
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            _FIXTURE_CONFIG,
            "--eval",
            _YAML_ENGINE,
            "--dry-run",
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "ERROR: --eval needs a YAML engine" in proc.stdout


def test_subfolder_legacy_config_loads_in_flow_and_benchmarks(flow):
    """Configs under `configs/<subdir>/<name>.sh` keep loading in both entry points."""
    flow.stub_python_script("upload_results")
    subdir = flow._configs_dir / "nested-model"
    subdir.mkdir(parents=True, exist_ok=True)
    (subdir / "p1-c1.sh").write_text(_FIXTURE_CONFIG_BODY)

    proc_flow = flow.run(
        "--skip-perf-check",
        *flow.host_args,
        config="nested-model/p1-c1",
    )
    assert proc_flow.returncode == 0, proc_flow.stderr
    assert "bench" in flow.argv("vllm")

    proc_bench = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            "nested-model/p1-c1",
            "--dry-run",
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc_bench.returncode == 0, proc_bench.stderr
    assert _CONFIG_MODEL in proc_bench.stdout

    # Subfolder legacy config still rejects --eval and path traversal.
    proc_eval = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            "nested-model/p1-c1",
            "--eval",
            _YAML_ENGINE,
            "--dry-run",
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc_eval.returncode == 1
    assert "ERROR: --eval needs a YAML engine" in proc_eval.stdout

    proc_escape = flow.run_unchecked(
        "--skip-perf-check", config=f"../configs/{_FIXTURE_CONFIG}"
    )
    assert proc_escape.returncode == 1
    assert "ERROR: Config file not found:" in proc_escape.stdout

    proc_bench_escape = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            f"../configs/{_FIXTURE_CONFIG}",
            "--dry-run",
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc_bench_escape.returncode == 1
    assert "ERROR: Config file not found:" in proc_bench_escape.stdout


def _split_eval(flow: _Flow, kind: str) -> str:
    """Write an evaluation holding only one of the pilot's two checks."""
    evals = flow._qwen_evals_dir
    manifest = yaml.safe_load((evals / f"{_YAML_ENGINE}.yaml").read_text())
    load = {"accuracy": "mmlu_pro", "speed": "bench_serve_1k1k_c64"}[kind]
    manifest["id"] = f"{_YAML_ENGINE}.{kind}"
    manifest["checks"] = [c for c in manifest["checks"] if c["load"] == load]
    (evals / f"{_YAML_ENGINE}.{kind}.yaml").write_text(yaml.safe_dump(manifest))
    return f"{_YAML_ENGINE}.{kind}"


@pytest.mark.parametrize("kind", ["accuracy", "speed"])
def test_one_engine_runs_accuracy_and_speed_evals_separately(flow, kind):
    flow.stub_python_script("upload_results")
    _stub_passing_check_regression(flow)
    proc = _run_eval_manifest(
        flow, _split_eval(flow, kind), env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "--tensor-parallel-size=4" in flow.argv("vllm")
    assert ("bench" in flow.argv("vllm")) == (kind == "speed")
    assert flow.option("lm_eval", "--tasks") == (
        {"mmlu_pro"} if kind == "accuracy" else set()
    )


def test_evals_of_one_engine_keep_separate_default_results_dirs(flow):
    """--eval deletes earlier results, so the second eval must not reuse the dir."""
    flow.stub_python_script("upload_results")
    _stub_passing_check_regression(flow)
    artifacts = flow._tmp_path / "artifacts"
    for kind in ("accuracy", "speed"):
        proc = subprocess.run(
            [
                "bash",
                str(flow._bench_dir / "run_eval_flow.sh"),
                "--eval",
                _split_eval(flow, kind),
                "--skip-db-upload",
            ],
            cwd=str(flow._repo),
            env=flow._base_env(
                {"TPU_ACCELERATOR_TYPE": "tpu7x", "ARTIFACTS_DIR": str(artifacts)}
            ),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert sorted(path.name for path in artifacts.iterdir()) == [
        f"{_YAML_ENGINE}.accuracy",
        f"{_YAML_ENGINE}.speed",
    ]


def test_benchmark_run_of_an_accuracy_only_eval_is_an_error(flow):
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            _YAML_ENGINE,
            "--eval",
            _split_eval(flow, "accuracy"),
            "--results-dir",
            str(flow.results_dir),
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "has no benchmark traffic to run" in proc.stdout
    assert flow.argv("vllm") == []


def test_run_benchmarks_serve_only_boots_yaml_engine_without_default_eval(flow):
    """--serve-only renders engine settings alone without reading default eval YAML."""
    (flow._qwen_evals_dir / f"{_YAML_ENGINE}.yaml").unlink()
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            _YAML_ENGINE,
            "--serve-only",
            "--dry-run",
            "--results-dir",
            str(flow.results_dir),
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "vllm serve Qwen/Qwen3.5-35B-A3B-FP8" in proc.stdout
    # --serve-only must stay in serving mode rather than switching to spec_bench.
    assert "SPEC_K_LIST" not in proc.stdout


def test_run_benchmarks_rejects_serve_only_with_eval(flow):
    """Combining --serve-only with --eval fails instead of dropping --eval."""
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            _YAML_ENGINE,
            "--serve-only",
            "--eval",
            "no-such-eval",
            "--results-dir",
            str(flow.results_dir),
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "--serve-only cannot be combined with --eval" in proc.stdout
    assert flow.argv("vllm") == []


def test_run_benchmarks_eval_unsets_ambient_bench_env_vars(flow):
    """Direct run_benchmarks.sh --eval ignores ambient caller bench overrides."""
    load_path = flow._bench_dir / "loads" / "bench_serve_8k1k_c16.yaml"
    load_path.write_text(
        "schema_version: 1\n"
        "id: bench_serve_8k1k_c16\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['8192:1024']\n"
        "  concurrency: [16]\n"
        "  random_range_ratio: 0.8\n"
        "  warmup_runs: 1\n"
    )
    eval_path = flow._qwen_evals_dir / f"{_YAML_ENGINE}.8k1k.yaml"
    eval_path.write_text(
        "schema_version: 1\n"
        f"id: {_YAML_ENGINE}.8k1k\n"
        f"engine: {_YAML_ENGINE}\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: bench_serve_8k1k_c16\n"
        "    golden: scripts/vllm/benchmarking/baselines/perf/v7x/"
        f"{_YAML_ENGINE}.bench_serve_8k1k_c16.baseline.json\n"
        "    gate: required\n"
    )
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            _YAML_ENGINE,
            "--eval",
            f"{_YAML_ENGINE}.8k1k",
            "--results-dir",
            str(flow.results_dir),
            *flow.host_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env(
            {
                "BENCHMARK_MODE": "spec_bench",
                "BENCHMARK_TEMPERATURE": "0.9",
                "EXTRA_BENCH_ARGS": "--num-prompts 3",
                "DATASET_NAME": "sharegpt",
                "DATASET_PATH": "/tmp/leaked.json",
                "BENCHMARK_EXTRA_BODY": '{"leaked": true}',
                "BENCHMARK_WARMUP_RUNS": "5",
            }
        ),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cfg = json.loads((flow.results_dir / "config.json").read_text())
    assert cfg["dataset_name"] == "random"
    assert cfg["benchmark_temperature"] is None
    assert cfg["num_prompts"] == 320
    assert cfg["benchmark_extra_body"] is None
    assert cfg["benchmark_warmup_runs"] == 1
    vllm_argv = flow.argv("vllm")
    assert "bench" in vllm_argv
    assert flow.option("vllm", "--num-prompts") == {"320"}
    assert "3" not in flow.option("vllm", "--num-prompts")
    assert "/tmp/leaked.json" not in vllm_argv

    # Omitting warmup_runs in the load still clears ambient BENCHMARK_WARMUP_RUNS.
    load_path.write_text(
        "schema_version: 1\n"
        "id: bench_serve_8k1k_c16\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['8192:1024']\n"
        "  concurrency: [16]\n"
        "  random_range_ratio: 0.8\n"
    )
    proc_no_warmup = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            _YAML_ENGINE,
            "--eval",
            f"{_YAML_ENGINE}.8k1k",
            "--results-dir",
            str(flow.results_dir),
            *flow.host_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env({"BENCHMARK_WARMUP_RUNS": "5"}),
        capture_output=True,
        text=True,
    )
    assert proc_no_warmup.returncode == 0, (
        f"STDOUT:\n{proc_no_warmup.stdout}\nSTDERR:\n{proc_no_warmup.stderr}"
    )
    cfg_no_warmup = json.loads((flow.results_dir / "config.json").read_text())
    assert cfg_no_warmup["benchmark_warmup_runs"] == 0


def test_run_eval_flow_forwards_secondary_eval_traffic_to_run_benchmarks(flow):
    """run_eval_flow.sh --eval forwards secondary eval ID so 8k1k traffic runs."""
    flow.stub_python_script("upload_results")
    _stub_passing_check_regression(flow)
    load_path = flow._bench_dir / "loads" / "bench_serve_8k1k_c16.yaml"
    load_path.write_text(
        "schema_version: 1\n"
        "id: bench_serve_8k1k_c16\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['8192:1024']\n"
        "  concurrency: [16]\n"
        "  random_range_ratio: 0.8\n"
    )
    eval_path = flow._qwen_evals_dir / f"{_YAML_ENGINE}.8k1k.yaml"
    eval_path.write_text(
        "schema_version: 1\n"
        f"id: {_YAML_ENGINE}.8k1k\n"
        f"engine: {_YAML_ENGINE}\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: bench_serve_8k1k_c16\n"
        "    golden: scripts/vllm/benchmarking/baselines/perf/v7x/"
        f"{_YAML_ENGINE}.bench_serve_8k1k_c16.baseline.json\n"
        "    gate: required\n"
    )
    proc = _run_eval_manifest(
        flow, f"{_YAML_ENGINE}.8k1k", env={"TPU_ACCELERATOR_TYPE": "tpu7x"}
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert flow.option("vllm", "--random-input-len") == {"8192"}
    assert flow.option("vllm", "--max-concurrency") == {"16"}


def test_config_on_yaml_engine_keeps_legacy_suites_and_uses_default_eval_load_params(
    flow,
):
    """--config keeps legacy suites (mmlu_llama) and uses default eval load params."""
    flow.stub_python_script("upload_results")
    flow.stub_python_script("check_regression")
    mmlu_load = flow._bench_dir / "loads" / "mmlu_pro.yaml"
    mmlu_load.write_text(
        "schema_version: 1\n"
        "id: mmlu_pro\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_pro\n"
        "params:\n"
        "  task: mmlu_pro\n"
        "  limit: 250\n"
        "  num_concurrent: 32\n"
        '  seed: "7,8,None,9"\n'
    )
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_eval_flow.sh"),
            "--config",
            _YAML_ENGINE,
            "--run-lm-eval",
            "--skip-perf-check",
            "--skip-db-upload",
            "--results-dir",
            str(flow.results_dir),
            "--served-model-name",
            "FixtureOrg/Fixture-Model",
            *flow.host_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env({"TPU_ACCELERATOR_TYPE": "tpu7x"}),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    # Legacy --run-lm-eval suite selection still runs both mmlu_llama and mmlu_pro.
    tasks = flow.values("lm_eval", "--tasks")
    assert tasks == ["mmlu_llama", "mmlu_pro"]
    limits = dict(zip(tasks, flow.values("lm_eval", "--limit"), strict=True))
    seeds = dict(zip(tasks, flow.values("lm_eval", "--seed"), strict=True))
    model_args = dict(zip(tasks, flow.values("lm_eval", "--model_args"), strict=True))
    # mmlu_pro takes its params from the default eval's load; mmlu_llama keeps defaults.
    assert limits == {"mmlu_llama": "100", "mmlu_pro": "250"}
    assert seeds["mmlu_pro"] == "7,8,None,9"
    assert seeds["mmlu_llama"] == "0,1234,None,1234"
    assert "num_concurrent=32" in model_args["mmlu_pro"]
    assert "num_concurrent=128" in model_args["mmlu_llama"]


@pytest.mark.parametrize("bad_eval", ["", "   "])
def test_run_benchmarks_rejects_empty_eval_arg(flow, bad_eval):
    """run_benchmarks.sh fails closed on empty or whitespace-only --eval."""
    proc = subprocess.run(
        [
            "bash",
            str(flow._bench_dir / "run_benchmarks.sh"),
            "--config",
            _YAML_ENGINE,
            "--eval",
            bad_eval,
            "--results-dir",
            str(flow.results_dir),
            *flow.host_args,
        ],
        cwd=str(flow._repo),
        env=flow._base_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "--eval cannot be empty" in (proc.stdout + proc.stderr)
    assert not flow.argv("vllm")
