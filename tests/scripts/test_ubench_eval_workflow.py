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
"""Contract tests for `.github/workflows/ubench-eval.yml`."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess

import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "ubench-eval.yml"

_EXPECTED_RUN_NAME_TEMPLATE = (
    "uBench Eval | config=${{ inputs.config_id }} "
    "| ref_type=${{ inputs.ref_type }} "
    "| target_ref=${{ inputs.target_ref }}"
)
_RUN_NAME_WIRE_PATTERN = re.compile(
    r"^uBench Eval \| config=(?P<config_id>[A-Za-z0-9_.-]+) "
    r"\| ref_type=(?P<ref_type>main|nightly) "
    r"\| target_ref=(?P<target_ref>[A-Za-z0-9]+)$"
)


def _load_step_script(step_name: str) -> str:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    step = next(
        item
        for item in workflow["jobs"]["ubench-eval"]["steps"]
        if item.get("name") == step_name
    )
    return str(step["run"])


def test_ubench_eval_workflow_security_contract() -> None:
    workflow_text = _WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)

    # PyYAML 1.1 parses bare `on:` as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}

    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"config_id", "ref_type", "target_ref"}
    assert inputs["config_id"]["type"] == "choice"
    assert set(inputs["config_id"]["options"]) == {
        "qwen3_5_35b_a3b_fp8_eval",
    }
    assert inputs["ref_type"]["type"] == "choice"
    assert set(inputs["ref_type"]["options"]) == {"main", "nightly"}
    assert inputs["target_ref"]["type"] == "string"

    assert workflow["permissions"] == {}
    assert "secrets." not in workflow_text
    assert "UBENCH_EVAL_STATUS_BASE_URL" not in workflow_text
    assert "format_ubench_eval_summary" not in workflow_text

    job = workflow["jobs"]["ubench-eval"]
    assert job["name"] == "Record uBench Eval Request"
    assert job["timeout-minutes"] == 5
    assert "github.repository == 'vllm-project/vllm-torchtpu'" in job["if"]
    assert "vars.UBENCH_EVAL_LIVE == 'true'" in job["if"]

    # No third-party actions, no actions/checkout, and no direct input interpolation.
    for step in job["steps"]:
        assert "uses" not in step
        run_block = step.get("run", "")
        assert "${{ inputs." not in run_block


def test_ubench_eval_workflow_run_name_wire_protocol() -> None:
    workflow = yaml.safe_load(_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert "run-name" in workflow
    run_name = workflow["run-name"]
    assert run_name == _EXPECTED_RUN_NAME_TEMPLATE

    for config_id, ref_type, target_ref in (
        ("qwen3_5_35b_a3b_fp8_eval", "main", "61fafa7"),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa7d90ce8383854f16c5b4ca84f61395b160",
        ),
        ("qwen3_5_35b_a3b_fp8_eval", "nightly", "20261210"),
    ):
        rendered = (
            run_name.replace("${{ inputs.config_id }}", config_id)
            .replace("${{ inputs.ref_type }}", ref_type)
            .replace("${{ inputs.target_ref }}", target_ref)
        )
        match = _RUN_NAME_WIRE_PATTERN.match(rendered)
        assert match is not None
        assert match.groupdict() == {
            "config_id": config_id,
            "ref_type": ref_type,
            "target_ref": target_ref,
        }


@pytest.mark.parametrize(
    ("config_id", "ref_type", "target_ref", "expected_rc"),
    [
        ("qwen3_5_35b_a3b_fp8_eval", "main", "61fafa7", 0),
        (
            "qwen3_5_35b_a3b_fp8_eval",
            "main",
            "61fafa7d90ce8383854f16c5b4ca84f61395b160",
            0,
        ),
        ("qwen3_5_35b_a3b_fp8_eval", "nightly", "20261210", 0),
        ("qwen3_5_397b_a17b_fp8_disagg_eval", "main", "61fafa7", 1),
        ("not_allowlisted_config", "main", "61fafa7", 1),
        ("qwen3_5_35b_a3b_fp8_eval", "main", "61fafa", 1),
        ("qwen3_5_35b_a3b_fp8_eval", "main", "not-a-hex-sha", 1),
        ("qwen3_5_35b_a3b_fp8_eval", "nightly", "20260230", 1),
        ("qwen3_5_35b_a3b_fp8_eval", "nightly", "2026121", 1),
        ("qwen3_5_35b_a3b_fp8_eval", "pr", "61fafa7", 1),
    ],
)
def test_ubench_eval_workflow_input_validation_script(
    config_id: str,
    ref_type: str,
    target_ref: str,
    expected_rc: int,
) -> None:
    env = {
        **os.environ,
        "CONFIG_ID": config_id,
        "REF_TYPE": ref_type,
        "TARGET_REF": target_ref,
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "2",
    }
    result = subprocess.run(
        ["bash", "-c", _load_step_script("Validate inputs")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_rc


@pytest.mark.parametrize("bad_run_id", ["", "abc", "12a", "-1"])
def test_ubench_eval_workflow_rejects_invalid_run_id(bad_run_id: str) -> None:
    env = {
        **os.environ,
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "REF_TYPE": "main",
        "TARGET_REF": "61fafa7",
        "RUN_ID": bad_run_id,
        "RUN_ATTEMPT": "1",
    }
    result = subprocess.run(
        ["bash", "-c", _load_step_script("Validate inputs")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Invalid GitHub run_id." in result.stderr


@pytest.mark.parametrize("bad_attempt", ["", "abc", "1a", "-1"])
def test_ubench_eval_workflow_rejects_invalid_run_attempt(bad_attempt: str) -> None:
    env = {
        **os.environ,
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "REF_TYPE": "main",
        "TARGET_REF": "61fafa7",
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": bad_attempt,
    }
    result = subprocess.run(
        ["bash", "-c", _load_step_script("Validate inputs")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Invalid GitHub run_attempt." in result.stderr


def test_ubench_eval_workflow_input_validation_ignores_cwd_calendar_dir(
    tmp_path: pathlib.Path,
) -> None:
    calendar_dir = tmp_path / "calendar"
    calendar_dir.mkdir()
    (calendar_dir / "__init__.py").write_text("", encoding="utf-8")
    script = _load_step_script("Validate inputs")
    base_env = {
        **os.environ,
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "REF_TYPE": "nightly",
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "1",
    }

    valid = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={**base_env, "TARGET_REF": "20261210"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert valid.returncode == 0, valid.stderr
    assert "Validated uBench eval request: request_id=gh-run-19482710421-1" in (
        valid.stdout
    )

    invalid = subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={**base_env, "TARGET_REF": "20260230"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 1
    assert "must be a valid YYYYMMDD calendar date" in invalid.stderr
    assert "Traceback" not in invalid.stderr


def test_ubench_eval_workflow_writes_request_recorded_summary(
    tmp_path: pathlib.Path,
) -> None:
    step_summary = tmp_path / "step_summary.md"
    env = {
        **os.environ,
        "CONFIG_ID": "qwen3_5_35b_a3b_fp8_eval",
        "REF_TYPE": "nightly",
        "TARGET_REF": "20261211",
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "2",
        "GITHUB_STEP_SUMMARY": str(step_summary),
    }
    result = subprocess.run(
        ["bash", "-c", _load_step_script("Write request summary")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    written = step_summary.read_text(encoding="utf-8")
    assert "## uBench Eval Request Recorded" in written
    assert "| Request ID | `gh-run-19482710421-2` |" in written
    assert "| Config | `qwen3_5_35b_a3b_fp8_eval` |" in written
    assert "| Ref Type | `nightly` |" in written
    assert "| Target Ref | `20261211` |" in written

    internal_check = subprocess.run(
        [
            "python3",
            str(_REPO_ROOT / "tools" / "check_internal_refs.py"),
            str(step_summary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert internal_check.returncode == 0, internal_check.stdout
