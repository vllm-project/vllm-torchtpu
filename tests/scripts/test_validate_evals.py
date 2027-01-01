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
"""Unit tests for validate_evals.py and check_regression.py --eval mode."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BENCH_DIR = _REPO_ROOT / "scripts" / "vllm" / "benchmarking"


def _load_module(name: str, path: pathlib.Path):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


validate_evals = _load_module("validate_evals", _BENCH_DIR / "validate_evals.py")
check_regression = _load_module("check_regression", _BENCH_DIR / "check_regression.py")


_DEMO_EVAL_REL = "src/vllm_torchtpu/models/demo_model/validation/evals/demo-model.yaml"
_DEMO_EVAL_GOLDEN = (
    "scripts/vllm/benchmarking/baselines/eval/demo-model.mmlu_pro.baseline.json"
)
_DEMO_PERF_GOLDEN = (
    "scripts/vllm/benchmarking/baselines/perf/v7x/demo-model.baseline.json"
)


def _make_mini_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a mini repo with schemas, one engine, loads, and goldens."""
    repo = tmp_path / "repo"
    bench = repo / "scripts" / "vllm" / "benchmarking"
    for sub in (
        "loads",
        "configs",
        "baselines/eval",
        "baselines/perf/v7x",
    ):
        (bench / sub).mkdir(parents=True)
    (repo / _DEMO_EVAL_REL).parent.mkdir(parents=True)
    shutil.copytree(_BENCH_DIR / "schema", bench / "schema")

    (bench / "configs" / "demo-model.sh").write_text('MODEL="DemoOrg/Demo-Model"\n')
    (bench / "loads" / "mmlu_pro.yaml").write_text(
        "schema_version: 1\n"
        "id: mmlu_pro\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_pro\n"
        "params:\n"
        "  task: mmlu_pro\n"
        "  limit: 100\n"
    )
    (bench / "loads" / "bench_serve.yaml").write_text(
        "schema_version: 1\n"
        "id: bench_serve\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['1024:1024']\n"
        "  concurrency: [64]\n"
        "  random_range_ratio: 0.8\n"
    )
    (bench / "baselines" / "eval" / "demo-model.mmlu_pro.baseline.json").write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": "demo-model",
                    "load": "mmlu_pro",
                    "accelerator": "v7x",
                    "params": {"task": "mmlu_pro", "limit": 100},
                },
                "mmlu_pro": {
                    "exact_match,custom-extract": 0.76,
                    "exact_match_stderr,custom-extract": 0.01,
                },
            },
            indent=2,
        )
    )
    (bench / "baselines" / "perf" / "v7x" / "demo-model.baseline.json").write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": "demo-model",
                    "load": "bench_serve",
                    "accelerator": "v7x",
                    "params": {
                        "isl_osl": ["1024:1024"],
                        "concurrency": [64],
                        "random_range_ratio": 0.8,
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
            indent=2,
        )
    )
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        "    tolerance: 0.02\n"
        "  - load: bench_serve\n"
        f"    golden: {_DEMO_PERF_GOLDEN}\n"
        "    gate: required\n"
        "    tolerance: 0.05\n"
    )
    return repo


def _write_passing_results(results_dir: pathlib.Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
            }
        )
    )
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {"limit": 100.0},
                "results": {
                    "mmlu_pro": {
                        "exact_match,custom-extract": 0.765,
                        "exact_match_stderr,custom-extract": 0.01,
                    }
                },
            }
        )
    )
    (results_dir / "isl1024_osl1024_c64.json").write_text(
        json.dumps(
            {
                "completed": 320,
                "num_prompts": 320,
                "max_concurrency": 64,
                "output_throughput": 5100.0,
                "total_token_throughput": 10200.0,
                "median_ttft_ms": 59.0,
                "median_tpot_ms": 9.8,
            }
        )
    )


def test_shipped_repo_manifests_are_valid():
    errors = validate_evals.validate_repo(_REPO_ROOT)
    assert errors == []


def test_resolve_shipped_qwen35_pilot_manifest():
    resolved = validate_evals.resolve_eval_manifest(
        "qwen3.5-35b-fp8-tp4-ep",
        repo_root=_REPO_ROOT,
    )
    assert resolved == {
        "accelerator": "v7x",
        "engine": "qwen3.5-35b-fp8-tp4-ep",
        "eval_id": "qwen3.5-35b-fp8-tp4-ep",
        "eval_suites": "mmlu_llama,mmlu_pro",
        "has_active_perf_check": True,
        "load_params": {
            "bench_serve": {
                "concurrency": [64],
                "isl_osl": ["1024:1024"],
                "random_range_ratio": 0.8,
                "temperature": 0,
                "warmup_runs": 1,
            },
            "mmlu_llama": {
                "limit": 100,
                "num_concurrent": 128,
                "seed": "0,1234,None,1234",
                "task": "mmlu_llama",
            },
            "mmlu_pro": {
                "limit": 100,
                "num_concurrent": 128,
                "seed": "0,1234,None,1234",
                "task": "mmlu_pro",
            },
        },
        "manifest_path": (
            "src/vllm_torchtpu/models/qwen3_5/validation/evals/"
            "qwen3.5-35b-fp8-tp4-ep.yaml"
        ),
        "perf_suites": "bench_serve",
    }


def test_git_blob_sha1_matches_git_hash_object(tmp_path):
    hello = tmp_path / "hello.txt"
    hello.write_bytes(b"hello")
    assert validate_evals.git_blob_sha1(hello) == (
        "b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0"
    )
    target = (
        _BENCH_DIR
        / "baselines"
        / "eval"
        / "qwen3.5-35b-fp8-tp4-ep.mmlu_pro.baseline.json"
    )
    expected = (
        subprocess.check_output(
            ["git", "hash-object", "--stdin"],
            input=target.read_bytes(),
            cwd=str(tmp_path),
        )
        .decode()
        .strip()
    )
    assert validate_evals.git_blob_sha1(target) == expected


def test_validate_rejects_yaml_anchors_and_aliases(tmp_path):
    repo = _make_mini_repo(tmp_path)
    eval_file = repo / _DEMO_EVAL_REL
    eval_file.write_text(
        "schema_version: 1\n"
        "id: &id_anchor demo-model\n"
        "engine: *id_anchor\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "anchors" in errors[0] or "aliases" in errors[0]


def test_validate_rejects_oversized_yaml(tmp_path):
    repo = _make_mini_repo(tmp_path)
    eval_file = repo / _DEMO_EVAL_REL
    eval_file.write_text("# " + ("x" * (validate_evals.MAX_YAML_BYTES + 10)) + "\n")
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "exceeds" in errors[0]


@pytest.mark.parametrize(
    "bad_literal",
    [
        "gs://example-bucket/weights",
        "us-central1-docker.pkg.dev/example/image",
        "gcr.io/example/image",
    ],
)
def test_validate_rejects_forbidden_internal_or_registry_literals(
    tmp_path, bad_literal
):
    repo = _make_mini_repo(tmp_path)
    eval_file = repo / _DEMO_EVAL_REL
    eval_file.write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        f"description: {bad_literal}\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "forbidden" in errors[0]


def test_validate_requires_jsonschema_and_rejects_schema_types_and_booleans(
    tmp_path, monkeypatch
):
    """JSON Schema is the single schema owner; missing jsonschema fails closed."""
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"

    # Invalid param types/bounds are rejected by both validate_repo and resolve.
    for bad_param_yaml in ("limit: 0", 'num_concurrent: "lots"'):
        (bench / "loads" / "mmlu_pro.yaml").write_text(
            "schema_version: 1\n"
            "id: mmlu_pro\n"
            "kind: accuracy\n"
            "runner: lm_eval\n"
            "suite: mmlu_pro\n"
            "params:\n"
            "  task: mmlu_pro\n"
            f"  {bad_param_yaml}\n"
        )
        errors = validate_evals.validate_repo(repo)
        assert any("schema violation" in err for err in errors), errors
        with pytest.raises(ValueError, match="schema violation"):
            validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)

    # Non-finite YAML numbers (.nan / .inf) are rejected up front.
    repo_nan = _make_mini_repo(tmp_path / "nan")
    (repo_nan / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        "    tolerance: .nan\n"
    )
    nan_errors = validate_evals.validate_repo(repo_nan)
    assert any("non-finite" in err for err in nan_errors), nan_errors

    # Boolean schema_version: true is rejected on load, eval, gate_result, and _meta.
    repo_bool = _make_mini_repo(tmp_path / "bool")
    bench_bool = repo_bool / "scripts" / "vllm" / "benchmarking"
    (bench_bool / "loads" / "mmlu_pro.yaml").write_text(
        "schema_version: true\n"
        "id: mmlu_pro\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_pro\n"
        "params:\n"
        "  task: mmlu_pro\n"
        "  limit: 100\n"
    )
    assert any(
        "schema violation" in err for err in validate_evals.validate_repo(repo_bool)
    )

    repo_bool_eval = _make_mini_repo(tmp_path / "bool_eval")
    (repo_bool_eval / _DEMO_EVAL_REL).write_text(
        (repo_bool_eval / _DEMO_EVAL_REL)
        .read_text()
        .replace("schema_version: 1", "schema_version: true", 1)
    )
    assert any(
        "schema violation" in err
        for err in validate_evals.validate_repo(repo_bool_eval)
    )

    repo_bool_meta = _make_mini_repo(tmp_path / "bool_meta")
    meta_golden = repo_bool_meta / _DEMO_EVAL_GOLDEN
    meta_data = json.loads(meta_golden.read_text())
    meta_data["_meta"]["schema_version"] = True
    meta_golden.write_text(json.dumps(meta_data))
    assert any(
        "_meta.schema_version must be 1" in err
        for err in validate_evals.validate_repo(repo_bool_meta)
    )

    with pytest.raises(ValueError, match="schema violation"):
        validate_evals.validate_gate_result(
            {
                "schema_version": True,
                "eval_id": "demo-model",
                "engine": "demo-model",
                "accelerator": None,
                "verdict": "ERROR",
                "message": "boom",
                "checks": [],
            }
        )

    # Missing jsonschema fails closed everywhere instead of falling back.
    clean_repo = _make_mini_repo(tmp_path / "no_jsonschema")
    monkeypatch.setattr(validate_evals, "jsonschema", None)
    missing_errors = validate_evals.validate_repo(clean_repo)
    assert any("jsonschema package is required" in err for err in missing_errors)
    with pytest.raises(ValueError, match="jsonschema package is required"):
        validate_evals.resolve_eval_manifest("demo-model", repo_root=clean_repo)
    with pytest.raises(ValueError, match="jsonschema package is required"):
        validate_evals.validate_gate_result(
            {
                "schema_version": 1,
                "eval_id": "demo-model",
                "engine": "demo-model",
                "accelerator": None,
                "verdict": "ERROR",
                "message": "boom",
                "checks": [],
            }
        )


def test_detect_accelerator_delegates_to_tpu_info_and_fails_closed(monkeypatch, capsys):
    """detect_accelerator delegates to tpu_info and never hides errors as no chip."""
    import types

    fake_pkg = types.ModuleType("vllm_torchtpu")
    fake_tpu_info = types.ModuleType("vllm_torchtpu.tpu_info")
    fake_tpu_info.get_tpu_type = lambda: "tpu7x-8"  # type: ignore[attr-defined]
    fake_tpu_info.parse_chip_version = (  # type: ignore[attr-defined]
        lambda raw: types.SimpleNamespace(value="7x")
    )
    fake_pkg.tpu_info = fake_tpu_info  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_torchtpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.tpu_info", fake_tpu_info)
    assert validate_evals.detect_accelerator() == "v7x"

    # Absent chip metadata returns None cleanly.
    fake_tpu_info.get_tpu_type = lambda: None  # type: ignore[attr-defined]
    assert validate_evals.detect_accelerator() is None

    # Probe failures must propagate rather than silently returning None.
    def _boom() -> str | None:
        raise OSError("sysfs read error")

    fake_tpu_info.get_tpu_type = _boom  # type: ignore[attr-defined]
    with pytest.raises(OSError, match="sysfs read error"):
        validate_evals.detect_accelerator()

    # Broken/missing vllm_torchtpu.tpu_info raises RuntimeError and exits 2 in CLI.
    monkeypatch.setitem(sys.modules, "vllm_torchtpu", None)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.tpu_info", None)
    with pytest.raises(RuntimeError, match="failed to import vllm_torchtpu.tpu_info"):
        validate_evals.detect_accelerator()
    assert validate_evals.main(["detect-chip"]) == 2
    assert "failed to import vllm_torchtpu.tpu_info" in capsys.readouterr().err


def test_validate_rejects_golden_meta_mismatch_and_unknown_runner(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    golden = bench / "baselines" / "eval" / "demo-model.mmlu_pro.baseline.json"
    data = json.loads(golden.read_text())
    data["_meta"]["engine"] = "other-model"
    golden.write_text(json.dumps(data))

    bad_load = bench / "loads" / "bad_load.yaml"
    bad_load.write_text(
        "schema_version: 1\n"
        "id: bad_load\n"
        "kind: accuracy\n"
        "runner: arbitrary_shell\n"
        "suite: bad_load\n"
        "params: {}\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("_meta.engine" in err for err in errors)
    assert any("runner" in err for err in errors)


@pytest.mark.parametrize(
    ("golden_rel", "change", "expected_error"),
    [
        (_DEMO_EVAL_GOLDEN, lambda d: d.pop("_meta"), "_meta must be a JSON object"),
        (
            _DEMO_EVAL_GOLDEN,
            lambda d: d["_meta"].pop("params"),
            "_meta.params=None does not match",
        ),
        (
            _DEMO_PERF_GOLDEN,
            lambda d: d["_meta"]["params"].update(concurrency=[32]),
            "_meta.params=",
        ),
        (
            _DEMO_EVAL_GOLDEN,
            lambda d: d["_meta"].update(runs=0),
            "_meta.runs must be a positive integer",
        ),
        (
            _DEMO_PERF_GOLDEN,
            lambda d: d["_meta"].pop("accelerator"),
            "_meta.accelerator=None does not match",
        ),
    ],
)
def test_validate_rejects_golden_without_matching_meta(
    tmp_path, golden_rel, change, expected_error
):
    repo = _make_mini_repo(tmp_path)
    data = json.loads((repo / golden_rel).read_text())
    change(data)
    (repo / golden_rel).write_text(json.dumps(data))
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert expected_error in errors[0]


def test_validate_rejects_stale_golden_after_a_load_edit(tmp_path):
    repo = _make_mini_repo(tmp_path)
    load = repo / "scripts/vllm/benchmarking/loads/bench_serve.yaml"
    load.write_text(load.read_text().replace("[64]", "[128]"))
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "calibrate the golden again" in errors[0]


def test_validate_reports_a_check_whose_load_does_not_exist(tmp_path):
    repo = _make_mini_repo(tmp_path)
    manifest = repo / _DEMO_EVAL_REL
    manifest.write_text(
        manifest.read_text().replace("load: bench_serve", "load: no_such_load")
    )
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "load 'no_such_load' not found under" in errors[0]


def test_validate_requires_the_suffix_the_freeze_check_looks_for(tmp_path):
    repo = _make_mini_repo(tmp_path)
    renamed = _DEMO_PERF_GOLDEN.replace(".baseline.json", ".json")
    (repo / _DEMO_PERF_GOLDEN).rename(repo / renamed)
    manifest = repo / _DEMO_EVAL_REL
    manifest.write_text(manifest.read_text().replace(_DEMO_PERF_GOLDEN, renamed))
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "must end in .baseline.json" in errors[0]


@pytest.mark.parametrize("golden_rel", [_DEMO_EVAL_GOLDEN, _DEMO_PERF_GOLDEN])
def test_default_eval_must_name_the_goldens_that_config_finds(tmp_path, golden_rel):
    repo = _make_mini_repo(tmp_path)
    other_rel = golden_rel.replace(".baseline.json", ".other.baseline.json")
    (repo / golden_rel).rename(repo / other_rel)
    evals = (repo / _DEMO_EVAL_REL).parent
    text = (evals / "demo-model.yaml").read_text().replace(golden_rel, other_rel)
    (evals / "demo-model.yaml").write_text(text)
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "the default evaluation must name golden" in errors[0]

    # Only the default evaluation stands in for --config.
    (evals / "demo-model.yaml").unlink()
    (evals / "demo-model.other.yaml").write_text(
        text.replace("id: demo-model\n", "id: demo-model.other\n")
    )
    assert validate_evals.validate_repo(repo) == []


def test_default_eval_rejects_model_local_golden_shadowing_legacy_baseline(tmp_path):
    """Default eval cannot shadow an existing legacy baseline with a local golden."""
    repo = _make_mini_repo(tmp_path)
    local_rel = (
        "src/vllm_torchtpu/models/demo_model/validation/baselines/"
        "demo-model.mmlu_pro.baseline.json"
    )
    local_path = repo / local_rel
    local_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / _DEMO_EVAL_GOLDEN, local_path)
    manifest = repo / _DEMO_EVAL_REL
    manifest.write_text(manifest.read_text().replace(_DEMO_EVAL_GOLDEN, local_rel))
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "legacy baseline exists" in errors[0]


def test_evals_on_two_chips_share_an_accuracy_golden_but_not_a_speed_golden(tmp_path):
    repo = _make_mini_repo(tmp_path)
    evals = (repo / _DEMO_EVAL_REL).parent
    text = (evals / "demo-model.yaml").read_text().replace("v7x\n", "v6e\n", 1)
    (evals / "demo-model.v6e.yaml").write_text(
        text.replace("id: demo-model\n", "id: demo-model.v6e\n")
    )
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "perf/v7x/demo-model.baseline.json" in errors[0]
    assert "manifest accelerator 'v6e'" in errors[0]


def test_check_regression_eval_manifest_pass_and_json_schema(tmp_path, monkeypatch):
    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    out_json = tmp_path / "gate_result.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "tpu7x",
            "--output-json",
            str(out_json),
        ],
    )
    assert check_regression.main() == 0
    assert stat.S_IMODE(out_json.stat().st_mode) == 0o644

    payload = json.loads(out_json.read_text())
    validate_evals.validate_gate_result(
        payload,
        schemas_dir=repo / "scripts" / "vllm" / "benchmarking" / "schema",
    )
    assert payload["verdict"] == "PASS"
    assert payload["eval_id"] == "demo-model"
    assert payload["accelerator"] == "v7x"
    assert [c["load"] for c in payload["checks"]] == ["mmlu_pro", "bench_serve"]
    assert all(c["status"] == "PASS" for c in payload["checks"])
    assert all(len(c["golden_blob_sha"]) == 40 for c in payload["checks"])

    perf_metrics = {m["metric"]: m for m in payload["checks"][1]["metrics"]}
    assert perf_metrics["output_token_throughput"]["actual"] == 5100.0
    assert perf_metrics["output_token_throughput"]["golden"] == 5000.0
    assert perf_metrics["output_token_throughput"]["allowed_drop"] == 0.05
    assert perf_metrics["median_ttft_ms"]["actual"] == 59.0
    assert perf_metrics["median_ttft_ms"]["allowed_drop"] == 0.05
    assert perf_metrics["median_tpot_ms"]["actual"] == 9.8
    assert perf_metrics["median_tpot_ms"]["allowed_drop"] == 0.05


def test_check_regression_eval_manifest_required_vs_off_and_rejects_advisory(
    tmp_path, monkeypatch
):
    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    # Regress perf throughput by 20% (> 5% tolerance).
    (results_dir / "isl1024_osl1024_c64.json").write_text(
        json.dumps(
            {
                "completed": 320,
                "num_prompts": 320,
                "output_throughput": 4000.0,
                "total_token_throughput": 8000.0,
                "median_ttft_ms": 59.0,
                "median_tpot_ms": 9.8,
            }
        )
    )

    out_fail = tmp_path / "fail.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v7x",
            "--output-json",
            str(out_fail),
        ],
    )
    assert check_regression.main() == 1
    assert json.loads(out_fail.read_text())["verdict"] == "FAIL"

    # Switching bench_serve to off skips perf while required mmlu_pro passes.
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        "    tolerance: 0.02\n"
        "  - load: bench_serve\n"
        "    golden: null\n"
        "    gate: off\n"
        "    tolerance: 0.05\n"
    )
    out_off = tmp_path / "off.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v7x",
            "--output-json",
            str(out_off),
        ],
    )
    assert check_regression.main() == 0
    off_payload = json.loads(out_off.read_text())
    assert off_payload["verdict"] == "PASS"
    assert off_payload["checks"][1]["status"] == "SKIP"

    # Removed gate: advisory is rejected by validator and comparator alike.
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        "    tolerance: 0.02\n"
        "  - load: bench_serve\n"
        f"    golden: {_DEMO_PERF_GOLDEN}\n"
        "    gate: advisory\n"
        "    tolerance: 0.05\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("schema violation" in err and "advisory" in err for err in errors), (
        errors
    )
    with pytest.raises(ValueError, match="schema violation"):
        check_regression.evaluate_eval_manifest(
            "demo-model", results_dir, repo_root=repo, accelerator="v7x"
        )


def test_check_regression_eval_manifest_missing_result_and_missing_golden(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    empty_results = tmp_path / "empty_results"
    empty_results.mkdir()
    (empty_results / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
            }
        )
    )

    # Delete the perf golden file to test MISSING_GOLDEN alongside MISSING_RESULT.
    (bench / "baselines" / "perf" / "v7x" / "demo-model.baseline.json").unlink()
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", empty_results, repo_root=repo, accelerator="v7x"
    )
    assert payload["verdict"] == "FAIL"
    assert payload["checks"][0]["status"] == "MISSING_RESULT"
    assert payload["checks"][1]["status"] == "MISSING_GOLDEN"
    for check in payload["checks"]:
        msg = check.get("message") or ""
        assert str(tmp_path) not in msg
        assert str(empty_results) not in msg


def test_check_regression_eval_manifest_rejects_zero_required_checks_and_neutral(
    tmp_path, monkeypatch
):
    repo = _make_mini_repo(tmp_path)
    schemas_dir = repo / "scripts" / "vllm" / "benchmarking" / "schema"
    # All-off manifest is rejected by both builtin validation and eval.schema.json.
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        "    golden: null\n"
        "    gate: off\n"
        "  - load: bench_serve\n"
        "    golden: null\n"
        "    gate: off\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("schema violation" in err for err in errors), errors
    raw_all_off = validate_evals.load_yaml_mapping(repo / _DEMO_EVAL_REL)
    with pytest.raises(ValueError, match="schema violation"):
        validate_evals._validate_with_jsonschema(
            raw_all_off,
            schemas_dir / "eval.schema.json",
            label="all-off",
        )

    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    out_json = tmp_path / "all_off.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--output-json",
            str(out_json),
        ],
    )
    assert check_regression.main() == 2
    assert not out_json.exists()

    # Defense in depth: even if a manifest object had 0 required checks,
    # evaluate_eval_manifest emits ERROR (exit 2), never NEUTRAL or PASS.
    synthetic_all_off = validate_evals.EvalManifest(
        eval_id="demo-model",
        engine="demo-model",
        accelerator="v7x",
        checks=(
            validate_evals.EvalCheckSpec(
                load="mmlu_pro", golden=None, gate="off", tolerance=None
            ),
        ),
        path=repo / _DEMO_EVAL_REL,
    )
    monkeypatch.setattr(
        validate_evals,
        "load_eval_manifest",
        lambda *_args, **_kwargs: synthetic_all_off,
    )
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo
    )
    assert payload["verdict"] == "ERROR"
    assert "no required checks" in payload["message"]

    # gate_result schema rejects NEUTRAL, advisory, and non-ERROR without required.
    base_off_check = {
        "load": "mmlu_pro",
        "kind": "accuracy",
        "runner": "lm_eval",
        "gate": "off",
        "status": "SKIP",
        "golden_path": None,
        "golden_blob_sha": None,
        "tolerance": 0.015,
        "message": "off",
        "metrics": [],
    }
    for bad_payload in (
        {
            "schema_version": 1,
            "eval_id": "demo-model",
            "engine": "demo-model",
            "accelerator": "v7x",
            "verdict": "NEUTRAL",
            "checks": [base_off_check],
        },
        {
            "schema_version": 1,
            "eval_id": "demo-model",
            "engine": "demo-model",
            "accelerator": "v7x",
            "verdict": "PASS",
            "checks": [],
        },
        {
            "schema_version": 1,
            "eval_id": "demo-model",
            "engine": "demo-model",
            "accelerator": "v7x",
            "verdict": "PASS",
            "checks": [base_off_check],
        },
        {
            "schema_version": 1,
            "eval_id": "demo-model",
            "engine": "demo-model",
            "accelerator": "v7x",
            "verdict": "FAIL",
            "checks": [base_off_check],
        },
    ):
        with pytest.raises(ValueError, match="schema violation"):
            validate_evals.validate_gate_result(bad_payload, schemas_dir=schemas_dir)

    # ERROR verdict permits empty checks [].
    validate_evals.validate_gate_result(
        {
            "schema_version": 1,
            "eval_id": "demo-model",
            "engine": "demo-model",
            "accelerator": None,
            "verdict": "ERROR",
            "message": "boom",
            "checks": [],
        },
        schemas_dir=schemas_dir,
    )


def test_check_regression_eval_flag_validation(monkeypatch, capsys):
    for argv in (
        ["--eval", "demo", "--mode", "eval", "--results-dir", "r"],
        [
            "--mode",
            "eval",
            "--results-dir",
            "r",
            "--baseline",
            "b",
            "--output-json",
            "o.json",
        ],
        ["--eval", "demo"],
    ):
        monkeypatch.setattr(sys, "argv", ["check_regression.py", *argv])
        with pytest.raises(SystemExit) as exc_info:
            check_regression.main()
        assert exc_info.value.code == 2
        capsys.readouterr()


def test_validate_rejects_duplicate_yaml_keys(tmp_path):
    repo = _make_mini_repo(tmp_path)
    eval_file = repo / _DEMO_EVAL_REL
    eval_file.write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        "    gate: off\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert "duplicate YAML key" in errors[0]


@pytest.mark.parametrize(
    ("kind", "runner", "suite", "params_yaml", "match"),
    [
        ("accuracy", "bench_serve", "bench_serve", "{}", "schema violation"),
        ("perf", "lm_eval", "mmlu_pro", "{}", "schema violation"),
        ("accuracy", "json_schema", "mmlu_pro", "{}", "schema violation"),
        ("accuracy", "lm_eval", "json_schema", "{}", "requires runner 'json_schema'"),
        ("perf", "bench_serve", "mmlu_pro", "{}", "schema violation"),
        ("perf", "agentx", "agentx", "{}", "schema violation"),
        ("accuracy", "lm_eval", "mmmu_pro", "{}", "requires runner 'evalscope'"),
        ("accuracy", "lm_eval", "mmlu_pro", "{task: gsm8k}", "must match suite"),
    ],
)
def test_validate_rejects_kind_runner_and_suite_mismatches(
    tmp_path, kind, runner, suite, params_yaml, match
):
    repo = _make_mini_repo(tmp_path)
    bad_load = repo / "scripts" / "vllm" / "benchmarking" / "loads" / "bad_combo.yaml"
    bad_load.write_text(
        "schema_version: 1\n"
        "id: bad_combo\n"
        f"kind: {kind}\n"
        f"runner: {runner}\n"
        f"suite: {suite}\n"
        f"params: {params_yaml}\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any(match in err for err in errors), errors


def test_resolve_rejects_missing_engine_and_unsupported_runner(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    # Removing legacy .sh engine fails both validate_repo and resolve.
    (bench / "configs" / "demo-model.sh").unlink()
    errors = validate_evals.validate_repo(repo)
    assert any("engine 'demo-model' not found" in err for err in errors)
    with pytest.raises(ValueError, match="engine 'demo-model' not found"):
        validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)

    # Restore legacy .sh and confirm dropped agentx runner fails schema validation.
    (bench / "configs" / "demo-model.sh").write_text('MODEL="DemoOrg/Demo-Model"\n')
    (bench / "loads" / "agentx.yaml").write_text(
        "schema_version: 1\n"
        "id: agentx\n"
        "kind: perf\n"
        "runner: agentx\n"
        "suite: agentx\n"
        "params: {}\n"
    )
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: agentx\n"
        f"    golden: {_DEMO_PERF_GOLDEN}\n"
        "    gate: required\n"
    )
    with pytest.raises(ValueError, match="schema violation"):
        validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)


def test_resolve_skips_gate_off_checks(tmp_path):
    repo = _make_mini_repo(tmp_path)
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        "  - load: bench_serve\n"
        "    golden: null\n"
        "    gate: off\n"
    )
    resolved = validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)
    assert resolved["eval_suites"] == "mmlu_pro"
    assert resolved["perf_suites"] == "none"
    assert resolved["has_active_perf_check"] is False
    assert list(resolved["load_params"]) == ["mmlu_pro"]


def test_validate_rejects_empty_golden(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    golden = bench / "baselines" / "eval" / "demo-model.mmlu_pro.baseline.json"
    golden.write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": "demo-model",
                    "load": "mmlu_pro",
                    "accelerator": "v7x",
                }
            }
        )
    )
    errors = validate_evals.validate_repo(repo)
    assert any("no gated entries" in err for err in errors)


def test_check_regression_eval_fails_on_zero_compared_metrics_and_missing_perf_metrics(
    tmp_path,
):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)

    # 1. Empty accuracy golden (only valid _meta) -> FAIL, never PASS.
    valid_meta = {
        "schema_version": 1,
        "engine": "demo-model",
        "load": "mmlu_pro",
        "accelerator": "v7x",
        "params": {"task": "mmlu_pro", "limit": 100},
    }
    eval_golden = bench / "baselines" / "eval" / "demo-model.mmlu_pro.baseline.json"
    eval_golden.write_text(json.dumps({"_meta": valid_meta}))
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert payload["verdict"] == "FAIL"
    assert payload["checks"][0]["status"] == "FAIL"
    assert payload["checks"][0]["message"] == "no gated metrics were compared"

    # 2. Unknown accuracy metric key -> FAIL, never PASS.
    eval_golden.write_text(
        json.dumps({"_meta": valid_meta, "mmlu_pro": {"unknown_metric,none": 0.76}})
    )
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert payload["verdict"] == "FAIL"
    assert payload["checks"][0]["status"] == "FAIL"
    assert payload["checks"][0]["message"] == "no gated metrics were compared"

    # Restore valid accuracy golden.
    eval_golden.write_text(
        json.dumps(
            {
                "_meta": valid_meta,
                "mmlu_pro": {"exact_match,custom-extract": 0.76},
            }
        )
    )

    # 3. Perf result with only median_ttft_ms against 4-metric golden -> FAIL.
    (results_dir / "isl1024_osl1024_c64.json").write_text(
        json.dumps({"median_ttft_ms": 59.0})
    )
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert payload["verdict"] == "FAIL"
    perf_check = payload["checks"][1]
    assert perf_check["status"] == "FAIL"
    by_metric = {m["metric"]: m for m in perf_check["metrics"]}
    assert by_metric["median_ttft_ms"]["status"] == "PASS"
    assert by_metric["median_tpot_ms"]["status"] == "FAIL"
    assert by_metric["output_token_throughput"]["status"] == "FAIL"
    assert by_metric["total_token_throughput"]["status"] == "FAIL"
    assert by_metric["completed"]["status"] == "FAIL"
    assert by_metric["completed"]["allowed_drop"] == 0.05


def test_perf_completed_allowed_drop_uses_fixed_floor_regardless_of_tolerance(tmp_path):
    repo = _make_mini_repo(tmp_path)
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: bench_serve\n"
        f"    golden: {_DEMO_PERF_GOLDEN}\n"
        "    gate: required\n"
        "    tolerance: 0.10\n"
    )
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    (results_dir / "isl1024_osl1024_c64.json").write_text(
        json.dumps(
            {
                "completed": 200,
                "num_prompts": 320,
                "output_throughput": 5100.0,
                "total_token_throughput": 10200.0,
                "median_ttft_ms": 59.0,
                "median_tpot_ms": 9.8,
            }
        )
    )
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert payload["verdict"] == "FAIL"
    by_metric = {m["metric"]: m for m in payload["checks"][0]["metrics"]}
    assert by_metric["completed"]["status"] == "FAIL"
    assert by_metric["completed"]["allowed_drop"] == 0.05
    assert by_metric["output_token_throughput"]["allowed_drop"] == 0.10


def test_check_regression_eval_hardware_mismatch_and_accuracy_only_accelerator(
    tmp_path, monkeypatch
):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    out_json = tmp_path / "mismatch.json"

    # Hardware mismatch returns exit code 2 and ERROR verdict with actual chip.
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v6e-8",
            "--output-json",
            str(out_json),
        ],
    )
    assert check_regression.main() == 2
    payload = json.loads(out_json.read_text())
    validate_evals.validate_gate_result(payload, schemas_dir=bench / "schema")
    assert payload["verdict"] == "ERROR"
    assert payload["accelerator"] == "v6e"
    assert "mismatch" in payload["message"]

    # Missing accelerator for active perf check returns exit code 2 and ERROR.
    out_missing = tmp_path / "missing_accel.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--output-json",
            str(out_missing),
        ],
    )
    assert check_regression.main() == 2
    missing_payload = json.loads(out_missing.read_text())
    assert missing_payload["verdict"] == "ERROR"
    assert missing_payload["accelerator"] is None

    # Accuracy-only eval never copies manifest.accelerator when undetected.
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
    )
    acc_payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator=None
    )
    assert acc_payload["verdict"] == "PASS"
    assert acc_payload["accelerator"] is None


def test_check_regression_eval_fails_on_load_param_mismatches(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    (bench / "loads" / "mmlu_pro.yaml").write_text(
        "schema_version: 1\n"
        "id: mmlu_pro\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_pro\n"
        "params:\n"
        "  task: mmlu_pro\n"
        "  limit: 100\n"
        "  num_concurrent: 128\n"
        '  seed: "0,1234,None,1234"\n'
    )
    eval_golden = bench / "baselines" / "eval" / "demo-model.mmlu_pro.baseline.json"
    eval_golden_data = json.loads(eval_golden.read_text())
    eval_golden_data["_meta"]["params"] = {
        "task": "mmlu_pro",
        "limit": 100,
        "num_concurrent": 128,
        "seed": "0,1234,None,1234",
    }
    eval_golden.write_text(json.dumps(eval_golden_data))
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    # Matching config.json and matching lm_eval string model_args + seeds pass.
    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
                "benchmark_temperature": 0,
            }
        )
    )
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {
                    "limit": 100.0,
                    "model_args": (
                        "model=DemoOrg/Demo-Model,num_concurrent=64,num_concurrent=128"
                    ),
                    "random_seed": 0,
                    "numpy_seed": 1234,
                    "torch_seed": None,
                    "fewshot_seed": 1234,
                },
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    ok_payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert ok_payload["verdict"] == "PASS"

    # Mismatched concurrency / isl_osl in config.json returns ERROR.
    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "2048:2048",
                "concurrency_options": "128",
                "random_range_ratio": 0.8,
                "benchmark_temperature": 0,
            }
        )
    )
    bad_perf = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert bad_perf["verdict"] == "ERROR"
    assert "isl_osl" in bad_perf["message"]
    assert "concurrency" in bad_perf["message"]

    # Restore config.json and fail closed when lm_eval results lack a config block.
    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
            }
        )
    )
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    missing_cfg = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert missing_cfg["verdict"] == "ERROR"
    assert "missing config block" in missing_cfg["message"]

    # Empty config block also fails closed for declared load params.
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {},
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    empty_cfg = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert empty_cfg["verdict"] == "ERROR"
    assert "limit" in empty_cfg["message"]
    assert "num_concurrent expected 128, got None" in empty_cfg["message"]
    assert "missing seed fields" in empty_cfg["message"]

    # Matching limit but missing model_args and seed keys still fails closed.
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {"limit": 100.0},
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    partial_cfg = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert partial_cfg["verdict"] == "ERROR"
    assert "num_concurrent expected 128, got None" in partial_cfg["message"]
    assert "missing seed fields" in partial_cfg["message"]

    # Mismatch lm_eval result config limit.
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {"limit": 50.0, "model_args": {"num_concurrent": 128}},
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    bad_eval = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert bad_eval["verdict"] == "ERROR"
    assert "limit" in bad_eval["message"]

    # Mismatched string model_args num_concurrent returns ERROR.
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {
                    "limit": 100.0,
                    "model_args": "model=DemoOrg/Demo-Model,num_concurrent=32",
                    "random_seed": 0,
                    "numpy_seed": 1234,
                    "torch_seed": None,
                    "fewshot_seed": 1234,
                },
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    bad_nc = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert bad_nc["verdict"] == "ERROR"
    assert "num_concurrent" in bad_nc["message"]

    # Mismatched 4-tuple seed returns ERROR.
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {
                    "limit": 100.0,
                    "model_args": "model=DemoOrg/Demo-Model,num_concurrent=128",
                    "random_seed": 0,
                    "numpy_seed": 1234,
                    "torch_seed": 999,
                    "fewshot_seed": 1234,
                },
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    bad_seed = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert bad_seed["verdict"] == "ERROR"
    assert "seed" in bad_seed["message"]

    # Single-integer seed expands to all four lm_eval seed keys.
    (bench / "loads" / "mmlu_pro.yaml").write_text(
        "schema_version: 1\n"
        "id: mmlu_pro\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_pro\n"
        "params:\n"
        "  task: mmlu_pro\n"
        "  limit: 100\n"
        "  num_concurrent: 128\n"
        '  seed: "42"\n'
    )
    eval_golden_data["_meta"]["params"]["seed"] = "42"
    eval_golden.write_text(json.dumps(eval_golden_data))
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {
                    "limit": 100.0,
                    "model_args": "model=DemoOrg/Demo-Model,num_concurrent=128",
                    "random_seed": 42,
                    "numpy_seed": 42,
                    "torch_seed": 42,
                    "fewshot_seed": 42,
                },
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    ok_single_seed = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert ok_single_seed["verdict"] == "PASS"

    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {
                    "limit": 100.0,
                    "model_args": "model=DemoOrg/Demo-Model,num_concurrent=128",
                    "random_seed": 42,
                    "numpy_seed": 42,
                    "torch_seed": 42,
                    "fewshot_seed": 43,
                },
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    bad_single_seed = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert bad_single_seed["verdict"] == "ERROR"
    assert "seed" in bad_single_seed["message"]

    # Malformed seed specs fail up front in load validation, resolve, and --eval.
    for malformed_seed in ("0,1234", "0,1234,None", "abc", ""):
        (bench / "loads" / "mmlu_pro.yaml").write_text(
            "schema_version: 1\n"
            "id: mmlu_pro\n"
            "kind: accuracy\n"
            "runner: lm_eval\n"
            "suite: mmlu_pro\n"
            "params:\n"
            "  task: mmlu_pro\n"
            "  limit: 100\n"
            "  num_concurrent: 128\n"
            f'  seed: "{malformed_seed}"\n'
        )
        eval_golden_data["_meta"]["params"]["seed"] = malformed_seed
        eval_golden.write_text(json.dumps(eval_golden_data))
        errors = validate_evals.validate_repo(repo)
        assert any("schema violation" in err or "seed" in err for err in errors), errors
        with pytest.raises(ValueError, match="schema violation|seed"):
            validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)
        with pytest.raises(ValueError, match="schema violation|seed"):
            check_regression.evaluate_eval_manifest(
                "demo-model", results_dir, repo_root=repo, accelerator="v7x"
            )

    # Restore valid mmlu_pro load and test bench_serve warmup_runs param check.
    (bench / "loads" / "mmlu_pro.yaml").write_text(
        "schema_version: 1\n"
        "id: mmlu_pro\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_pro\n"
        "params:\n"
        "  task: mmlu_pro\n"
        "  limit: 100\n"
        "  num_concurrent: 128\n"
        '  seed: "42"\n'
    )
    eval_golden_data["_meta"]["params"]["seed"] = "42"
    eval_golden.write_text(json.dumps(eval_golden_data))
    (bench / "loads" / "bench_serve.yaml").write_text(
        "schema_version: 1\n"
        "id: bench_serve\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['1024:1024']\n"
        "  concurrency: [64]\n"
        "  random_range_ratio: 0.8\n"
        "  warmup_runs: 1\n"
    )
    perf_golden = repo / _DEMO_PERF_GOLDEN
    perf_golden_data = json.loads(perf_golden.read_text())
    perf_golden_data["_meta"]["params"]["warmup_runs"] = 1
    perf_golden.write_text(json.dumps(perf_golden_data))
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {
                    "limit": 100.0,
                    "model_args": "model=DemoOrg/Demo-Model,num_concurrent=128",
                    "random_seed": 42,
                    "numpy_seed": 42,
                    "torch_seed": 42,
                    "fewshot_seed": 42,
                },
                "results": {"mmlu_pro": {"exact_match,custom-extract": 0.765}},
            }
        )
    )
    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
                "benchmark_warmup_runs": 0,
            }
        )
    )
    bad_warmup = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert bad_warmup["verdict"] == "ERROR"
    assert "warmup_runs expected 1, got 0" in bad_warmup["message"]

    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
                "benchmark_warmup_runs": 1,
            }
        )
    )
    ok_warmup = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert ok_warmup["verdict"] == "PASS"


def test_json_schema_tolerance_defaults_to_zero_and_rejects_nonzero(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    (bench / "loads" / "json_schema.yaml").write_text(
        "schema_version: 1\n"
        "id: json_schema\n"
        "kind: accuracy\n"
        "runner: json_schema\n"
        "suite: json_schema\n"
        "params: {}\n"
    )
    js_golden_rel = (
        "scripts/vllm/benchmarking/baselines/eval/json_schema.pass_rule.baseline.json"
    )
    (repo / js_golden_rel).write_text(json.dumps({"json_schema": {"acc,none": 1.0}}))

    # Non-zero tolerance is rejected by validate_repo.
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: json_schema\n"
        f"    golden: {js_golden_rel}\n"
        "    gate: required\n"
        "    tolerance: 0.015\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("requires tolerance 0.0" in err for err in errors)

    # Omitted tolerance defaults to 0.0 so 0.99 FAILS and 1.0 PASSES.
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: json_schema\n"
        f"    golden: {js_golden_rel}\n"
        "    gate: required\n"
    )
    assert validate_evals.validate_repo(repo) == []
    results_dir = tmp_path / "js_results"
    results_dir.mkdir()
    (results_dir / "results_json_schema.json").write_text(
        json.dumps({"results": {"json_schema": {"acc,none": 0.99}}})
    )
    fail_payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo
    )
    assert fail_payload["verdict"] == "FAIL"
    assert fail_payload["checks"][0]["tolerance"] == 0.0

    (results_dir / "results_json_schema.json").write_text(
        json.dumps({"results": {"json_schema": {"acc,none": 1.0}}})
    )
    pass_payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo
    )
    assert pass_payload["verdict"] == "PASS"


def test_atomic_write_json_rejects_nan_and_eval_rejects_nan_metric(tmp_path):
    out = tmp_path / "nan.json"
    with pytest.raises(ValueError, match="Out of range float values"):
        check_regression._atomic_write_json(out, {"bad": float("nan")})
    assert not out.exists()

    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "nan_results"
    _write_passing_results(results_dir)
    (results_dir / "isl1024_osl1024_c64.json").write_text(
        '{"completed": 320, "output_throughput": NaN, '
        '"total_token_throughput": 10200.0, "median_ttft_ms": 59.0, '
        '"median_tpot_ms": 9.8}'
    )
    with pytest.raises(ValueError, match="non-finite"):
        check_regression.evaluate_eval_manifest(
            "demo-model", results_dir, repo_root=repo, accelerator="v7x"
        )


def test_check_regression_update_mode_works_without_pyyaml(tmp_path):
    baseline = tmp_path / "demo.baseline.json"
    baseline.write_text(json.dumps({"mmlu_pro": {"exact_match,none": 0.8}}))
    script = _BENCH_DIR / "check_regression.py"
    code = (
        "import runpy, sys\n"
        "sys.modules['yaml'] = None\n"
        f"sys.argv = [{str(script)!r}, '--mode', 'update', "
        f"'--baseline', {str(baseline)!r}]\n"
        f"runpy.run_path({str(script)!r}, run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PASS: baseline update follows its freeze policy." in proc.stdout


@pytest.mark.parametrize(
    ("field", "bad_json_val", "expected_legacy_rc"),
    [
        ("output_throughput", "NaN", 1),
        ("median_ttft_ms", "Infinity", 1),
        ("completed", "NaN", 0),
        ("output_throughput", '"5100.0"', 0),
    ],
)
def test_legacy_mode_perf_and_eval_fail_closed_on_non_finite_metrics(
    tmp_path, monkeypatch, field, bad_json_val, expected_legacy_rc
):
    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    cell_text = (
        '{"completed": 320, "num_prompts": 320, "output_throughput": 5100.0, '
        '"total_token_throughput": 10200.0, "median_ttft_ms": 59.0, '
        '"median_tpot_ms": 9.8}'
    )
    if field == "output_throughput":
        cell_text = cell_text.replace("5100.0", bad_json_val)
    elif field == "completed":
        cell_text = cell_text.replace(
            '"completed": 320', f'"completed": {bad_json_val}'
        )
    else:
        cell_text = cell_text.replace("59.0", bad_json_val)
    (results_dir / "isl1024_osl1024_c64.json").write_text(cell_text)

    # Legacy --mode perf preserves existing behavior on main.
    baseline = repo / _DEMO_PERF_GOLDEN
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--mode",
            "perf",
            "--results-dir",
            str(results_dir),
            "--baseline",
            str(baseline),
        ],
    )
    assert check_regression.main() == expected_legacy_rc

    # Unified --eval mode rejects non-finite or non-numeric values with exit 2.
    out_json = tmp_path / f"eval_{field}.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v7x",
            "--output-json",
            str(out_json),
        ],
    )
    assert check_regression.main() == 2
    assert not out_json.exists()


def test_perf_manifest_without_accelerator_rejected_by_validator_and_gate(
    tmp_path, monkeypatch
):
    repo = _make_mini_repo(tmp_path)
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: bench_serve\n"
        f"    golden: {_DEMO_PERF_GOLDEN}\n"
        "    gate: required\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("must specify 'accelerator'" in err for err in errors)
    with pytest.raises(ValueError, match="must specify 'accelerator'"):
        validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)

    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    out_json = tmp_path / "no_accel.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v6e",
            "--output-json",
            str(out_json),
        ],
    )
    assert check_regression.main() == 2
    payload = json.loads(out_json.read_text())
    assert payload["verdict"] == "ERROR"
    assert payload["accelerator"] == "v6e"
    assert "must declare 'accelerator'" in payload["message"]


@pytest.mark.parametrize(
    ("kind", "runner", "suite", "params_yaml", "bad_param"),
    [
        ("accuracy", "lm_eval", "mmlu_pro", "{temperature: 0}", "temperature"),
        ("accuracy", "lm_eval", "mmlu_pro", "{concurrency: [64]}", "concurrency"),
        (
            "perf",
            "bench_serve",
            "bench_serve",
            (
                '{isl_osl: ["1024:1024"], concurrency: [64], '
                'random_range_ratio: 0.8, seed: "0,1234,None,1234"}'
            ),
            "seed",
        ),
        (
            "perf",
            "bench_serve",
            "bench_serve",
            (
                '{isl_osl: ["1024:1024"], concurrency: [64], '
                "random_range_ratio: 0.8, limit: 100}"
            ),
            "limit",
        ),
        ("accuracy", "evalscope", "mmmu_pro", '{seed: "42"}', "seed"),
        ("accuracy", "json_schema", "json_schema", "{limit: 10}", "limit"),
    ],
)
def test_validate_rejects_unsupported_runner_params(
    tmp_path, kind, runner, suite, params_yaml, bad_param
):
    repo = _make_mini_repo(tmp_path)
    bad_load = repo / "scripts" / "vllm" / "benchmarking" / "loads" / "bad_params.yaml"
    bad_load.write_text(
        "schema_version: 1\n"
        "id: bad_params\n"
        f"kind: {kind}\n"
        f"runner: {runner}\n"
        f"suite: {suite}\n"
        f"params: {params_yaml}\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("schema violation" in err and bad_param in err for err in errors), errors

    data = validate_evals.load_yaml_mapping(bad_load)
    with pytest.raises(ValueError, match="schema violation"):
        validate_evals._validate_with_jsonschema(
            data,
            repo / "scripts" / "vllm" / "benchmarking" / "schema" / "load.schema.json",
            label=str(bad_load),
        )


def _write_calibration_run(
    repo: pathlib.Path,
    run_dir: pathlib.Path,
    *,
    throughput: float = 5000.0,
    score: float = 0.76,
) -> pathlib.Path:
    """Write what `run_eval_flow.sh --eval demo-model` leaves in `run_dir`."""
    _write_passing_results(run_dir)
    (run_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {"limit": 100.0},
                "results": {
                    "mmlu_pro": {
                        "exact_match,custom-extract": score,
                        "exact_match_stderr,custom-extract": 0.01,
                    },
                    "mmlu_pro_law": {"exact_match,custom-extract": 0.5},
                },
            }
        )
    )
    _edit_json(
        run_dir / "isl1024_osl1024_c64.json",
        lambda d: d.update(output_throughput=throughput),
    )
    gate = check_regression.evaluate_eval_manifest(
        "demo-model", run_dir, repo_root=repo, accelerator="v7x"
    )
    (run_dir / "gate_result.json").write_text(json.dumps(gate))
    return run_dir


def _edit_json(path: pathlib.Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def _goldens(repo: pathlib.Path) -> list[str | None]:
    paths = [repo / _DEMO_EVAL_GOLDEN, repo / _DEMO_PERF_GOLDEN]
    return [path.read_text() if path.exists() else None for path in paths]


def _calibrate(repo: pathlib.Path, runs: list[pathlib.Path], **kwargs):
    return check_regression.calibrate_eval_manifest(
        "demo-model", runs, repo_root=repo, **kwargs
    )


def test_calibrate_eval_prints_json_keyed_by_load_and_writes_zero_files(
    tmp_path, monkeypatch, capsys
):
    repo = _make_mini_repo(tmp_path)
    policy = {"state": "development", "owner": "someone"}

    def before(golden):
        golden["isl1024_osl1024_c64"].pop("median_ttft_ms")
        golden.update(_policy=policy, _source={"url": "https://example.com/old"})

    _edit_json(repo / _DEMO_PERF_GOLDEN, before)
    goldens_before = _goldens(repo)
    runs = [
        _write_calibration_run(repo, tmp_path / f"r{i}", throughput=t, score=s)
        for i, (t, s) in enumerate([(5200.0, 0.78), (5100.0, 0.77), (5150.0, 0.75)])
    ]
    argv = ["check_regression.py", "--calibrate", "--eval", "demo-model"]
    argv += ["--repo-root", str(repo)]
    for run in runs:
        argv += ["--results-dir", str(run)]
    monkeypatch.setattr(sys, "argv", argv)
    capsys.readouterr()  # Drain setup output from _write_calibration_run.
    assert check_regression.main() == 0
    captured = capsys.readouterr()
    # Stdout is strictly one JSON object keyed by load_id; tables go to stderr.
    emitted = json.loads(captured.out)
    assert sorted(emitted) == ["bench_serve", "mmlu_pro"]
    assert captured.err != ""
    # Zero files modified on disk.
    assert _goldens(repo) == goldens_before

    meta = {
        "schema_version": 1,
        "engine": "demo-model",
        "accelerator": "v7x",
        "runs": 3,
    }
    assert emitted["bench_serve"] == {
        "_meta": {
            **meta,
            "load": "bench_serve",
            "params": {
                "isl_osl": ["1024:1024"],
                "concurrency": [64],
                "random_range_ratio": 0.8,
            },
        },
        "_policy": policy,
        "isl1024_osl1024_c64": {
            "completed": 320,
            "num_prompts": 320,
            "output_token_throughput": 5150.0,
            "total_token_throughput": 10200.0,
            "median_tpot_ms": 9.8,
        },
    }
    assert emitted["mmlu_pro"] == {
        "_meta": {
            **meta,
            "load": "mmlu_pro",
            "params": {"task": "mmlu_pro", "limit": 100},
        },
        "mmlu_pro": {
            "exact_match,custom-extract": 0.77,
            "exact_match_stderr,custom-extract": 0.01,
        },
    }

    # Copying the printed JSON into the golden files produces a valid repo.
    (repo / _DEMO_PERF_GOLDEN).write_text(json.dumps(emitted["bench_serve"]))
    (repo / _DEMO_EVAL_GOLDEN).write_text(json.dumps(emitted["mmlu_pro"]))
    assert validate_evals.validate_repo(repo) == []


def test_calibrate_eval_computes_first_goldens_without_writing_files(tmp_path):
    repo = _make_mini_repo(tmp_path)
    (repo / _DEMO_EVAL_GOLDEN).unlink()
    (repo / _DEMO_PERF_GOLDEN).unlink()
    runs = [_write_calibration_run(repo, tmp_path / f"r{i}") for i in range(2)]

    with pytest.raises(ValueError, match="need --gate-ttft-max-concurrency"):
        _calibrate(repo, runs)
    assert _goldens(repo) == [None, None]

    calibrated = _calibrate(repo, runs, gate_ttft_max_concurrency=32)
    # Zero files created on disk.
    assert _goldens(repo) == [None, None]
    accuracy, perf = calibrated["mmlu_pro"], calibrated["bench_serve"]
    # New accuracy goldens gate the suite plus any DEFAULT_TASK_FILTER subtasks
    # starting with `<suite>_` (none for mmlu_pro).
    assert sorted(accuracy) == ["_meta", "mmlu_pro"]
    assert "median_ttft_ms" not in perf["isl1024_osl1024_c64"]

    calibrated_with_ttft = _calibrate(repo, runs, gate_ttft_max_concurrency=64)
    assert _goldens(repo) == [None, None]
    assert (
        calibrated_with_ttft["bench_serve"]["isl1024_osl1024_c64"]["median_ttft_ms"]
        == 59.0
    )

    # For mmlu_llama, DEFAULT_TASK_FILTER subtasks (`mmlu_llama_*`) are gated,
    # while non-default subtasks are excluded.
    bench = repo / "scripts/vllm/benchmarking"
    evals_dir = (repo / _DEMO_EVAL_REL).parent
    llama_golden = (
        "scripts/vllm/benchmarking/baselines/eval/demo-model.mmlu_llama.baseline.json"
    )
    (bench / "loads" / "mmlu_llama.yaml").write_text(
        "schema_version: 1\n"
        "id: mmlu_llama\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: mmlu_llama\n"
        "params:\n"
        "  task: mmlu_llama\n"
        "  limit: 100\n"
    )
    (evals_dir / "demo-model.llama.yaml").write_text(
        "schema_version: 1\n"
        "id: demo-model.llama\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_llama\n"
        f"    golden: {llama_golden}\n"
        "    gate: required\n"
        "    tolerance: 0.02\n"
    )
    llama_runs = []
    for i in range(2):
        run_dir = tmp_path / f"llama_{i}"
        run_dir.mkdir()
        (run_dir / "results_mmlu_llama.json").write_text(
            json.dumps(
                {
                    "config": {"limit": 100.0},
                    "results": {
                        "mmlu_llama": {"exact_match,strict_match": 0.80},
                        "mmlu_llama_stem": {"exact_match,strict_match": 0.75},
                        "mmlu_llama_extra": {"exact_match,strict_match": 0.50},
                    },
                }
            )
        )
        gate = check_regression.evaluate_eval_manifest(
            "demo-model.llama", run_dir, repo_root=repo, accelerator="v7x"
        )
        (run_dir / "gate_result.json").write_text(json.dumps(gate))
        llama_runs.append(run_dir)
    llama_calibrated = check_regression.calibrate_eval_manifest(
        "demo-model.llama", llama_runs, repo_root=repo
    )
    assert not (repo / llama_golden).exists()
    assert sorted(llama_calibrated["mmlu_llama"]) == [
        "_meta",
        "mmlu_llama",
        "mmlu_llama_stem",
    ]


def _drop(key):
    return lambda d: d.pop(key)


_CELL = "isl1024_osl1024_c64.json"
_ACC = "results_mmlu_pro.json"


@pytest.mark.parametrize(
    ("filename", "change", "expected_error"),
    [
        ("gate_result.json", None, "cannot read"),
        ("gate_result.json", lambda d: d.update(verdict="ERROR"), "ended in ERROR"),
        ("gate_result.json", lambda d: d.update(engine="x"), "run used engine 'x'"),
        ("gate_result.json", lambda d: d.update(accelerator="v6e"), "chip 'v6e'"),
        (
            "gate_result.json",
            lambda d: d.update(accelerator=None),
            "did not record an accelerator chip",
        ),
        ("gate_result.json", lambda d: d["checks"].pop(), "no check 'bench_serve'"),
        ("config.json", None, "cannot read"),
        ("config.json", lambda d: d.update(concurrency_options="8"), "concurrency"),
        ("config.json", _drop("isl_osl_configs"), "isl_osl expected"),
        (_ACC, _drop("config"), "missing config block"),
        (_ACC, lambda d: d["config"].update(limit=50.0), "limit expected 100"),
        (_ACC, lambda d: d["results"].pop("mmlu_pro"), "no recorded config"),
        (
            _ACC,
            lambda d: d["results"]["mmlu_pro"].update(
                {"exact_match,custom-extract": float("nan")}
            ),
            "is not finite",
        ),
        (
            _ACC,
            lambda d: d["results"]["mmlu_pro"].update(
                {"exact_match_stderr,custom-extract": float("nan")}
            ),
            "is not finite",
        ),
        (
            _ACC,
            lambda d: d["results"]["mmlu_pro"].update(
                {"exact_match,custom-extract": None}
            ),
            "no usable accuracy result",
        ),
        (
            _ACC,
            lambda d: d["results"]["mmlu_pro"].clear(),
            "no usable accuracy result",
        ),
        (_CELL, None, "no result for cell isl1024_osl1024_c64"),
        (_CELL, _drop("median_tpot_ms"), "median_tpot_ms must be a positive finite"),
        (_CELL, _drop("completed"), "completed must be a positive finite"),
        (_CELL, lambda d: d.update(output_throughput=float("nan")), "positive finite"),
        (_CELL, lambda d: d.update(num_prompts=640), "num_prompts 640, expected 320"),
        # One run far from the median, so the gate would fail that run.
        (_CELL, lambda d: d.update(output_throughput=4000.0), "does not pass"),
        (
            _ACC,
            lambda d: d["results"]["mmlu_pro"].update(
                {"exact_match,custom-extract": 0.60}
            ),
            "does not pass",
        ),
    ],
)
def test_calibrate_eval_writes_nothing_and_prints_no_stdout_on_failure(
    tmp_path, monkeypatch, capsys, filename, change, expected_error
):
    repo = _make_mini_repo(tmp_path)
    before = _goldens(repo)
    runs = [
        _write_calibration_run(repo, tmp_path / f"r{i}", throughput=5100.0)
        for i in range(3)
    ]
    if change is None:
        (runs[2] / filename).unlink()
    else:
        _edit_json(runs[2] / filename, change)
    argv = [
        "check_regression.py",
        "--calibrate",
        "--eval",
        "demo-model",
        "--repo-root",
        str(repo),
    ]
    for run in runs:
        argv += ["--results-dir", str(run)]
    monkeypatch.setattr(sys, "argv", argv)
    capsys.readouterr()  # Drain setup output from _write_calibration_run.
    assert check_regression.main() == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_error in captured.err
    assert "--task-filter" not in captured.err
    assert _goldens(repo) == before


def test_calibrate_eval_rejects_one_directory_given_twice(tmp_path):
    repo = _make_mini_repo(tmp_path)
    run = _write_calibration_run(repo, tmp_path / "r")
    with pytest.raises(ValueError, match="same directory more than once"):
        _calibrate(repo, [run, tmp_path / "other" / ".." / "r"])


def test_calibrate_eval_keeps_every_accuracy_row(tmp_path):
    repo = _make_mini_repo(tmp_path)
    run = _write_calibration_run(repo, tmp_path / "r")
    old_row = {"exact_match,custom-extract": 0.42}
    _edit_json(repo / _DEMO_EVAL_GOLDEN, lambda d: d.update(mmlu_pro_law=old_row))
    before = _goldens(repo)
    calibrated = _calibrate(repo, [run], load_id="mmlu_pro")
    assert _goldens(repo) == before
    assert calibrated["mmlu_pro"]["mmlu_pro_law"] == {"exact_match,custom-extract": 0.5}

    _edit_json(repo / _DEMO_EVAL_GOLDEN, lambda d: d.update(mmlu_pro_math=old_row))
    with pytest.raises(ValueError, match="no run has a result for: mmlu_pro_math"):
        _calibrate(repo, [run], load_id="mmlu_pro")


def test_calibrate_eval_selects_checks(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts/vllm/benchmarking"
    run = _write_calibration_run(repo, tmp_path / "r", throughput=5100.0, score=0.77)
    before = _goldens(repo)

    # Existing cell gates TTFT (60.0), so gate_ttft_max_concurrency=0 must keep it.
    calibrated = _calibrate(
        repo, [run], load_id="bench_serve", gate_ttft_max_concurrency=0
    )
    assert _goldens(repo) == before
    assert list(calibrated) == ["bench_serve"]
    assert calibrated["bench_serve"]["isl1024_osl1024_c64"]["median_ttft_ms"] == 59.0

    for load, runner, suite in (
        ("mmmu_pro", "evalscope", "mmmu_pro"),
        ("json_schema", "json_schema", "json_schema"),
    ):
        (bench / "loads" / f"{load}.yaml").write_text(
            f"schema_version: 1\nid: {load}\nkind: accuracy\nrunner: {runner}\n"
            f"suite: {suite}\nparams: {{}}\n"
        )
    manifest = repo / _DEMO_EVAL_REL
    head = manifest.read_text().split("checks:")[0]
    golden = "scripts/vllm/benchmarking/baselines/x.baseline.json"
    for checks, expected_error in (
        ([("mmmu_pro", "required")], "cannot be calibrated"),
        ([("json_schema", "required"), ("mmlu_pro", "off")], "no check to calibrate"),
    ):
        manifest.write_text(
            head
            + "checks:\n"
            + "".join(
                f"  - load: {load}\n    golden: {golden}\n    gate: {gate}\n"
                for load, gate in checks
            )
        )
        with pytest.raises(ValueError, match=expected_error):
            _calibrate(repo, [run])


def test_calibrate_eval_ignores_stray_perf_cell_with_null_metrics(tmp_path):
    """Calibration reads only declared load cells and ignores stray null cells."""
    repo = _make_mini_repo(tmp_path)
    runs = [
        _write_calibration_run(repo, tmp_path / f"r{i}", throughput=5100.0)
        for i in range(2)
    ]
    (runs[0] / "isl2048_osl2048_c16.json").write_text(
        json.dumps(
            {
                "output_throughput": None,
                "total_token_throughput": None,
                "median_ttft_ms": None,
                "median_tpot_ms": None,
                "num_prompts": None,
                "completed": None,
            }
        )
    )
    calibrated = _calibrate(repo, runs, load_id="bench_serve")
    assert sorted(calibrated["bench_serve"]) == ["_meta", "isl1024_osl1024_c64"]


def test_calibrate_eval_warns_on_single_results_dir(tmp_path, capsys):
    """Single-run calibration emits a stderr warning; 2+ runs do not."""
    repo = _make_mini_repo(tmp_path)
    runs = [
        _write_calibration_run(repo, tmp_path / f"r{i}", throughput=5100.0)
        for i in range(2)
    ]
    capsys.readouterr()

    _calibrate(repo, [runs[0]], load_id="bench_serve")
    single_err = capsys.readouterr().err
    assert "Warning: calibrating from a single --results-dir" in single_err

    _calibrate(repo, runs, load_id="bench_serve")
    multi_err = capsys.readouterr().err
    assert "Warning: calibrating from a single --results-dir" not in multi_err


def test_calibrate_eval_allows_accuracy_golden_shared_across_chips(tmp_path):
    """Evals on different chips may share an accuracy golden."""
    repo = _make_mini_repo(tmp_path)
    run = _write_calibration_run(repo, tmp_path / "r")
    (repo / _DEMO_EVAL_GOLDEN).unlink()
    evals = (repo / _DEMO_EVAL_REL).parent
    text = (evals / "demo-model.yaml").read_text()
    (evals / "demo-model.v6e.yaml").write_text(
        text.replace("id: demo-model\n", "id: demo-model.v6e\n").replace(
            "accelerator: v7x\n", "accelerator: v6e\n"
        )
    )
    calibrated = _calibrate(repo, [run], load_id="mmlu_pro")
    assert "mmlu_pro" in calibrated
    assert not (repo / _DEMO_EVAL_GOLDEN).exists()


def test_calibrate_eval_preserves_frozen_policy_without_writing_files(
    tmp_path, monkeypatch, capsys
):
    """Print-only calibration preserves existing frozen _policy and writes nothing."""
    repo = _make_mini_repo(tmp_path)
    run = _write_calibration_run(repo, tmp_path / "r", throughput=5100.0)
    golden_path = repo / _DEMO_PERF_GOLDEN
    policy = {"state": "frozen", "owner": "owner"}
    _edit_json(golden_path, lambda d: d.update(_policy=policy))
    before_text = golden_path.read_text()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--calibrate",
            "--eval",
            "demo-model",
            "--load",
            "bench_serve",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(run),
        ],
    )
    capsys.readouterr()  # Drain setup output from _write_calibration_run.
    assert check_regression.main() == 0
    captured = capsys.readouterr()
    emitted = json.loads(captured.out)
    assert emitted["bench_serve"]["_policy"] == policy
    assert (
        emitted["bench_serve"]["isl1024_osl1024_c64"]["output_token_throughput"]
        == 5100.0
    )
    assert golden_path.read_text() == before_text


@pytest.mark.parametrize("missing", ["model_args", "torch_seed"])
def test_lm_eval_parameters_that_a_run_did_not_record(tmp_path, missing):
    """Both --eval and calibration fail closed on unrecorded declared lm_eval params."""
    params = {"num_concurrent": 128, "seed": "0,1234,None,1234"}
    config = {
        "model_args": "model=Demo,num_concurrent=128",
        "random_seed": 0,
        "numpy_seed": 1234,
        "torch_seed": None,
        "fewshot_seed": 1234,
    }
    path = tmp_path / "results_x.json"
    results = {"mmlu_pro": {"acc,none": 0.5}}
    path.write_text(json.dumps({"config": config, "results": results}))

    def mismatches(require_recorded):
        return check_regression._validate_lm_eval_params(
            params, tmp_path, "mmlu_pro", require_recorded=require_recorded
        )

    assert mismatches(require_recorded=True) == []
    assert mismatches(require_recorded=False) == []
    _edit_json(path, lambda d: d["config"].pop(missing))
    assert len(mismatches(require_recorded=True)) == 1
    assert len(mismatches(require_recorded=False)) == 1


@pytest.mark.parametrize(
    ("argv", "expected_error"),
    [
        (["--calibrate", "--accelerator", "v7x"], "--accelerator: not valid with"),
        (["--calibrate"], "--results-dir is required"),
        (["--load", "mmlu_pro"], "--load: not valid with --eval"),
    ],
)
def test_calibrate_eval_flag_validation(monkeypatch, capsys, argv, expected_error):
    monkeypatch.setattr(
        sys, "argv", ["check_regression.py", "--eval", "demo-model", *argv]
    )
    with pytest.raises(SystemExit) as exc:
        check_regression.main()
    assert exc.value.code == 2
    assert expected_error in capsys.readouterr().err


def test_calibrate_eval_rejects_low_completion_ratio(tmp_path):
    """Per-run completion below 95% of effective num_prompts is rejected."""
    repo = _make_mini_repo(tmp_path)
    # 1. Load omits num_prompts -> effective default 320; 100/320 fails even
    #    when all runs agree.
    runs = [
        _write_calibration_run(repo, tmp_path / f"r{i}", throughput=5100.0)
        for i in range(3)
    ]
    for run in runs:
        _edit_json(
            run / _CELL,
            lambda d: d.update(completed=100, num_prompts=320, max_concurrency=64),
        )
    with pytest.raises(ValueError, match="completed=100/320"):
        _calibrate(repo, runs, load_id="bench_serve")

    # 2. Load sets explicit num_prompts: 64 -> 1/64 fails even across all 3 runs.
    bench = repo / "scripts" / "vllm" / "benchmarking"
    (bench / "loads" / "bench_serve.yaml").write_text(
        "schema_version: 1\n"
        "id: bench_serve\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        "params:\n"
        "  isl_osl: ['1024:1024']\n"
        "  concurrency: [64]\n"
        "  num_prompts: 64\n"
        "  random_range_ratio: 0.8\n"
    )
    (repo / _DEMO_PERF_GOLDEN).unlink()
    runs64 = []
    for i in range(3):
        run = _write_calibration_run(repo, tmp_path / f"r64_{i}", throughput=5100.0)
        _edit_json(run / "config.json", lambda d: d.update(num_prompts=64))
        _edit_json(
            run / _CELL,
            lambda d: d.update(completed=1, num_prompts=64, max_concurrency=64),
        )
        gate = check_regression.evaluate_eval_manifest(
            "demo-model", run, repo_root=repo, accelerator="v7x"
        )
        (run / "gate_result.json").write_text(json.dumps(gate))
        runs64.append(run)
    with pytest.raises(ValueError, match="completed=1/64"):
        _calibrate(repo, runs64, load_id="bench_serve", gate_ttft_max_concurrency=0)
    assert not (repo / _DEMO_PERF_GOLDEN).exists()


def test_calibrate_eval_requires_raw_num_prompts_and_max_concurrency_to_match_load(
    tmp_path,
):
    repo = _make_mini_repo(tmp_path)
    run = _write_calibration_run(repo, tmp_path / "r", throughput=5100.0)

    # Mismatched max_concurrency (16 vs load's 64) -> rejected.
    _edit_json(run / _CELL, lambda d: d.update(max_concurrency=16))
    with pytest.raises(ValueError, match="max_concurrency"):
        _calibrate(repo, [run], load_id="bench_serve")

    # Missing max_concurrency -> rejected.
    _edit_json(run / _CELL, lambda d: d.pop("max_concurrency"))
    with pytest.raises(ValueError, match="max_concurrency"):
        _calibrate(repo, [run], load_id="bench_serve")

    # Restore max_concurrency, mismatch raw num_prompts vs effective config (320).
    _edit_json(
        run / _CELL,
        lambda d: d.update(max_concurrency=64, num_prompts=160, completed=160),
    )
    with pytest.raises(ValueError, match="num_prompts"):
        _calibrate(repo, [run], load_id="bench_serve")

    # When config.json explicitly records num_prompts: 64 (load omits it),
    # raw cell num_prompts=64 with completed=62 passes, while 60 fails.
    _edit_json(run / "config.json", lambda d: d.update(num_prompts=64))
    _edit_json(run / _CELL, lambda d: d.update(num_prompts=64, completed=60))
    with pytest.raises(ValueError, match="completed=60/64"):
        _calibrate(repo, [run], load_id="bench_serve")
    _edit_json(run / _CELL, lambda d: d.update(num_prompts=64, completed=62))
    before = _goldens(repo)
    calibrated = _calibrate(repo, [run], load_id="bench_serve")
    assert _goldens(repo) == before
    assert calibrated["bench_serve"]["isl1024_osl1024_c64"]["num_prompts"] == 64
    assert calibrated["bench_serve"]["isl1024_osl1024_c64"]["completed"] == 62

    # When the load omits num_prompts, two runs recording different num_prompts
    # in both config.json and the cell JSON are rejected.
    run_320 = _write_calibration_run(repo, tmp_path / "r_320", throughput=5100.0)
    _edit_json(run_320 / "config.json", lambda d: d.update(num_prompts=320))
    _edit_json(run_320 / _CELL, lambda d: d.update(num_prompts=320, completed=320))
    with pytest.raises(ValueError, match="another run has"):
        _calibrate(repo, [run, run_320], load_id="bench_serve")


def test_calibrate_eval_rejects_skip_check_status(tmp_path):
    repo = _make_mini_repo(tmp_path)
    run = _write_calibration_run(repo, tmp_path / "r", throughput=5100.0)
    _edit_json(
        run / "gate_result.json",
        lambda d: d["checks"][1].update(status="SKIP"),
    )
    with pytest.raises(ValueError, match="SKIP"):
        _calibrate(repo, [run], load_id="bench_serve")


def test_calibrate_eval_missing_chip_error_omits_expected_chip_hint(tmp_path):
    repo = _make_mini_repo(tmp_path)
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
    )
    run = _write_calibration_run(repo, tmp_path / "r")
    _edit_json(run / "gate_result.json", lambda d: d.update(accelerator=None))
    with pytest.raises(ValueError, match="did not record an accelerator chip") as exc:
        _calibrate(repo, [run], load_id="mmlu_pro")
    assert "expected" not in str(exc.value)
    assert str(exc.value).endswith("did not record an accelerator chip")


def test_supported_flow_suites_matches_shell_table():
    """Python and shell flow suite tables stay in lockstep."""
    shell_text = (_BENCH_DIR / "run_eval_flow.sh").read_text(encoding="utf-8")
    in_table = False
    shell_accuracy_suites: set[str] = set()
    for line in shell_text.splitlines():
        stripped = line.strip()
        if stripped == "EVAL_SUITE_TABLE=(":
            in_table = True
            continue
        if in_table:
            if stripped == ")":
                break
            entry = stripped.strip('"')
            shell_accuracy_suites.add(entry.split(":", 1)[0])
    assert shell_accuracy_suites
    expected = shell_accuracy_suites | {"bench_serve"}
    assert set(validate_evals.SUPPORTED_FLOW_SUITES) == expected
    assert "none" not in validate_evals.SUPPORTED_FLOW_SUITES
    assert "all" not in validate_evals.SUPPORTED_FLOW_SUITES
    assert "agentx" not in validate_evals.SUPPORTED_FLOW_SUITES


@pytest.mark.parametrize(
    ("kind", "runner", "suite", "params_yaml"),
    [
        ("accuracy", "lm_eval", "arc_easy", "{task: arc_easy, limit: 50}"),
        ("accuracy", "lm_eval", "none", "{task: none}"),
        ("accuracy", "lm_eval", "all", "{task: all}"),
    ],
)
def test_validate_and_resolve_reject_unsupported_active_suites(
    tmp_path, kind, runner, suite, params_yaml
):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    (bench / "loads" / "unsupported.yaml").write_text(
        "schema_version: 1\n"
        "id: unsupported\n"
        f"kind: {kind}\n"
        f"runner: {runner}\n"
        f"suite: {suite}\n"
        f"params: {params_yaml}\n"
    )
    golden_rel = (
        "scripts/vllm/benchmarking/baselines/eval/demo-model.unsupported.baseline.json"
    )
    acc_params: dict[str, object] = {"task": suite}
    if suite == "arc_easy":
        acc_params["limit"] = 50
    (repo / golden_rel).write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": "demo-model",
                    "load": "unsupported",
                    "accelerator": "v7x",
                    "params": acc_params,
                },
                suite: {"acc,none": 0.5},
            }
        )
    )

    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: unsupported\n"
        f"    golden: {golden_rel}\n"
        "    gate: required\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("does not support" in err for err in errors), errors
    with pytest.raises(ValueError, match="does not support"):
        validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)

    # Offline check_regression.py --eval uses the same validate_active_flow_check
    # rule and keeps host paths out of gate_result.json.
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    offline_payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert offline_payload["verdict"] == "ERROR"
    assert suite in offline_payload["message"]
    assert "does not support" in offline_payload["message"]
    assert str(tmp_path) not in offline_payload["message"]

    # Inactive (gate: off) checks are skipped by the flow and remain allowed.
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        "  - load: unsupported\n"
        "    golden: null\n"
        "    gate: off\n"
    )
    assert validate_evals.validate_repo(repo) == []
    resolved = validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)
    assert resolved["eval_suites"] == "mmlu_pro"
    assert resolved["perf_suites"] == "none"


@pytest.mark.parametrize(
    ("task_config", "expected_error"),
    [
        ("../outside.yaml", "traverse parents"),
        ("/etc/passwd", "POSIX relative path"),
        ("scripts/vllm/benchmarking/task_configs/missing.yaml", "not found"),
    ],
)
def test_validate_and_resolve_check_json_schema_task_config_path(
    tmp_path, task_config, expected_error
):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"
    js_golden = (
        "scripts/vllm/benchmarking/baselines/eval/json_schema.pass_rule.baseline.json"
    )
    (repo / js_golden).write_text(json.dumps({"json_schema": {"acc,none": 1.0}}))
    (bench / "loads" / "json_schema.yaml").write_text(
        "schema_version: 1\n"
        "id: json_schema\n"
        "kind: accuracy\n"
        "runner: json_schema\n"
        "suite: json_schema\n"
        "params:\n"
        f"  task_config: {task_config}\n"
    )
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: json_schema\n"
        f"    golden: {js_golden}\n"
        "    gate: required\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any(expected_error in err for err in errors), errors
    with pytest.raises(ValueError, match=expected_error):
        validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)


def test_check_regression_eval_rejects_missing_config_json_for_active_bench_serve(
    tmp_path, monkeypatch
):
    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "results_no_cfg"
    _write_passing_results(results_dir)
    (results_dir / "config.json").unlink(missing_ok=True)
    out_json = tmp_path / "missing_cfg.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v7x",
            "--output-json",
            str(out_json),
        ],
    )
    assert check_regression.main() == 2
    payload = json.loads(out_json.read_text())
    assert payload["verdict"] == "ERROR"
    assert "config.json" in payload["message"]
    assert str(tmp_path) not in payload["message"]


@pytest.mark.parametrize(
    ("golden_rel", "change", "expected_verdict", "expected_status", "match"),
    [
        (
            _DEMO_EVAL_GOLDEN,
            lambda d: d.pop("_meta"),
            "ERROR",
            None,
            "_meta must be a JSON object",
        ),
        (
            _DEMO_EVAL_GOLDEN,
            lambda d: d["_meta"].update(engine="other-model"),
            "ERROR",
            None,
            "_meta.engine",
        ),
        (
            _DEMO_EVAL_GOLDEN,
            lambda d: d["_meta"].update(load="other_load"),
            "ERROR",
            None,
            "_meta.load",
        ),
        (
            _DEMO_PERF_GOLDEN,
            lambda d: d["_meta"].update(accelerator="v6e"),
            "ERROR",
            None,
            "_meta.accelerator",
        ),
        (
            _DEMO_PERF_GOLDEN,
            lambda d: d["_meta"]["params"].update(concurrency=[32]),
            "FAIL",
            "MISSING_GOLDEN",
            "_meta.params",
        ),
    ],
)
def test_check_regression_eval_validates_golden_meta_at_runtime(
    tmp_path, golden_rel, change, expected_verdict, expected_status, match
):
    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
            }
        )
    )
    golden_path = repo / golden_rel
    data = json.loads(golden_path.read_text())
    change(data)
    golden_path.write_text(json.dumps(data))

    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert payload["verdict"] == expected_verdict
    if expected_verdict == "ERROR":
        assert match in payload["message"]
        assert str(tmp_path) not in payload["message"]
    else:
        perf_check = payload["checks"][1]
        assert perf_check["status"] == expected_status
        assert match in perf_check["message"]
        assert str(tmp_path) not in perf_check["message"]


@pytest.mark.parametrize(
    ("bad_golden", "create_file", "expected_match"),
    [
        ("../../escape.baseline.json", False, "must not traverse"),
        ("/etc/passwd", False, "POSIX relative path"),
        (_DEMO_EVAL_REL, False, "must live under one of"),
        (
            "src/vllm_torchtpu/models/demo_model/validation/evals/escape.baseline.json",
            True,
            "must live under one of",
        ),
        (
            "src/vllm_torchtpu/models/other_model/validation/baselines/"
            "demo-model.mmlu_pro.baseline.json",
            True,
            "must live under one of",
        ),
    ],
)
def test_check_regression_eval_rejects_golden_outside_baselines_dir(
    tmp_path, bad_golden, create_file, expected_match
):
    repo = _make_mini_repo(tmp_path)
    if create_file:
        escaped = repo / bad_golden
        escaped.parent.mkdir(parents=True, exist_ok=True)
        escaped.write_text(
            json.dumps(
                {
                    "_meta": {
                        "schema_version": 1,
                        "engine": "demo-model",
                        "load": "mmlu_pro",
                        "accelerator": "v7x",
                        "params": {"task": "mmlu_pro", "limit": 100},
                    },
                    "mmlu_pro": {"exact_match,custom-extract": 0.765},
                }
            )
        )
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {bad_golden}\n"
        "    gate: required\n"
    )
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo
    )
    assert payload["verdict"] == "ERROR"
    assert expected_match in payload["message"]
    assert str(tmp_path) not in payload["message"]


def test_check_regression_eval_rejects_corrupt_results_and_nulls_missing_golden(
    tmp_path, monkeypatch
):
    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "results"
    _write_passing_results(results_dir)

    # 1. Missing metric key produces (no result) with golden=None (not 0.0).
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {"limit": 100.0},
                "results": {"mmlu_pro": {"acc,none": 0.765}},
            }
        )
    )
    missing_payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert missing_payload["verdict"] == "FAIL"
    eval_check = missing_payload["checks"][0]
    assert eval_check["status"] == "MISSING_RESULT"
    assert len(eval_check["metrics"]) == 1
    assert eval_check["metrics"][0]["metric"] == "(no result)"
    assert eval_check["metrics"][0]["actual"] is None
    assert eval_check["metrics"][0]["golden"] is None
    assert eval_check["metrics"][0]["delta"] is None

    # 2. Truncated, non-object, or non-object-results JSON exits 2 (even when an
    # older valid results_*.json exists) under both --eval and --mode eval.
    for bad_name, bad_content in (
        ("results_corrupt.json", "{truncated"),
        ("results_list.json", "[]"),
        ("results_bad_shape.json", '{"results": []}'),
    ):
        bad_dir = tmp_path / bad_name.removesuffix(".json")
        _write_passing_results(bad_dir)
        # Keep an older valid file alongside the newer corrupt file.
        older = bad_dir / "results_mmlu_pro.json"
        os.utime(older, (1_000_000, 1_000_000))
        bad_file = bad_dir / bad_name
        bad_file.write_text(bad_content)
        os.utime(bad_file, (2_000_000, 2_000_000))

        with pytest.raises(ValueError, match="cannot read"):
            check_regression.evaluate_eval_manifest(
                "demo-model", bad_dir, repo_root=repo, accelerator="v7x"
            )

        out_json = tmp_path / f"{bad_name}.gate.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_regression.py",
                "--eval",
                "demo-model",
                "--repo-root",
                str(repo),
                "--results-dir",
                str(bad_dir),
                "--accelerator",
                "v7x",
                "--output-json",
                str(out_json),
            ],
        )
        assert check_regression.main() == 2
        assert not out_json.exists()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_regression.py",
                "--mode",
                "eval",
                "--results-dir",
                str(bad_dir),
                "--baseline",
                str(repo / _DEMO_EVAL_GOLDEN),
            ],
        )
        assert check_regression.main() == 2


def test_load_eval_results_rejects_booleans_and_preserves_nan_rejection(
    tmp_path, monkeypatch
):
    repo = _make_mini_repo(tmp_path)
    results_dir = tmp_path / "bool_results"
    _write_passing_results(results_dir)
    (results_dir / "config.json").write_text(
        json.dumps(
            {
                "isl_osl_configs": "1024:1024",
                "concurrency_options": "64",
                "random_range_ratio": 0.8,
            }
        )
    )
    # Boolean accuracy value must never be coerced to 1.0.
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {"limit": 100.0},
                "results": {"mmlu_pro": {"exact_match,custom-extract": True}},
            }
        )
    )
    assert check_regression.load_eval_results(results_dir) == {}
    payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert payload["verdict"] == "FAIL"
    assert payload["checks"][0]["status"] == "MISSING_RESULT"

    # Boolean stderr is ignored while finite accuracy is kept.
    bool_stderr_entry = {
        "exact_match,custom-extract": 0.765,
        "exact_match_stderr,custom-extract": True,
    }
    assert check_regression.primary_stderr(bool_stderr_entry) is None
    (results_dir / "results_mmlu_pro.json").write_text(
        json.dumps(
            {
                "config": {"limit": 100.0},
                "results": {"mmlu_pro": bool_stderr_entry},
            }
        )
    )
    assert check_regression.load_eval_results(results_dir) == {
        "mmlu_pro": {"exact_match,custom-extract": 0.765}
    }

    # Ungated subtask with NaN accuracy/stderr does not break load_eval_results
    # or --eval when gated baseline tasks are finite.
    (results_dir / "results_mmlu_pro.json").write_text(
        '{"config": {"limit": 100.0}, '
        '"results": {"mmlu_pro": {"exact_match,custom-extract": 0.765, '
        '"exact_match_stderr,custom-extract": 0.005}, '
        '"mmlu_pro_ungated_subtask": {"exact_match,custom-extract": NaN, '
        '"exact_match_stderr,custom-extract": NaN}}}'
    )
    assert check_regression.load_eval_results(results_dir) == {
        "mmlu_pro": {
            "exact_match,custom-extract": 0.765,
            "exact_match_stderr,custom-extract": 0.005,
        }
    }
    ungated_payload = check_regression.evaluate_eval_manifest(
        "demo-model", results_dir, repo_root=repo, accelerator="v7x"
    )
    assert ungated_payload["verdict"] == "PASS"

    # Legacy --mode eval handles NaN stderr on a gated task without crashing.
    (results_dir / "results_mmlu_pro.json").write_text(
        '{"config": {"limit": 100.0}, '
        '"results": {"mmlu_pro": {"exact_match,custom-extract": 0.765, '
        '"exact_match_stderr,custom-extract": NaN}}}'
    )
    assert check_regression.load_eval_results(results_dir) == {
        "mmlu_pro": {"exact_match,custom-extract": 0.765}
    }
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--mode",
            "eval",
            "--results-dir",
            str(results_dir),
            "--baseline",
            str(repo / _DEMO_EVAL_GOLDEN),
        ],
    )
    assert check_regression.main() == 0

    # Under --eval, non-finite stderr on a gated baseline task raises ValueError
    # and exits 2 without writing invalid JSON.
    with pytest.raises(ValueError, match="accuracy stderr"):
        check_regression.evaluate_eval_manifest(
            "demo-model", results_dir, repo_root=repo, accelerator="v7x"
        )
    out_stderr_json = tmp_path / "nan_stderr_eval.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v7x",
            "--output-json",
            str(out_stderr_json),
        ],
    )
    assert check_regression.main() == 2
    assert not out_stderr_json.exists()

    # Under --eval, NaN accuracy value on a gated task raises ValueError and
    # exits 2, while load_eval_results drops it without crashing legacy callers.
    (results_dir / "results_mmlu_pro.json").write_text(
        '{"config": {"limit": 100.0}, '
        '"results": {"mmlu_pro": {"exact_match,custom-extract": NaN}}}'
    )
    assert check_regression.load_eval_results(results_dir) == {}
    with pytest.raises(ValueError, match="accuracy metric"):
        check_regression.evaluate_eval_manifest(
            "demo-model", results_dir, repo_root=repo, accelerator="v7x"
        )
    out_json = tmp_path / "nan_eval.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--eval",
            "demo-model",
            "--repo-root",
            str(repo),
            "--results-dir",
            str(results_dir),
            "--accelerator",
            "v7x",
            "--output-json",
            str(out_json),
        ],
    )
    assert check_regression.main() == 2
    assert not out_json.exists()


@pytest.mark.parametrize("omitted", ["isl_osl", "concurrency", "random_range_ratio"])
def test_load_schema_requires_bench_serve_traffic_params(tmp_path, omitted):
    repo = _make_mini_repo(tmp_path)
    params = {
        "isl_osl": ["1024:1024"],
        "concurrency": [64],
        "random_range_ratio": 0.8,
    }
    params.pop(omitted)
    bad_load = repo / "scripts" / "vllm" / "benchmarking" / "loads" / "incomplete.yaml"
    bad_load.write_text(
        "schema_version: 1\n"
        "id: incomplete\n"
        "kind: perf\n"
        "runner: bench_serve\n"
        "suite: bench_serve\n"
        f"params: {json.dumps(params)}\n"
    )
    errors = validate_evals.validate_repo(repo)
    assert any("schema violation" in err and omitted in err for err in errors), errors

    data = validate_evals.load_yaml_mapping(bad_load)
    with pytest.raises(ValueError, match="schema violation"):
        validate_evals._validate_with_jsonschema(
            data,
            repo / "scripts" / "vllm" / "benchmarking" / "schema" / "load.schema.json",
            label=str(bad_load),
        )


@pytest.mark.parametrize(
    ("acc_tol", "perf_tol", "expected_error"),
    [
        (0.03, 0.20, None),
        (0.031, 0.05, "accuracy tolerance 0.031 exceeds maximum 0.03"),
        (1.0, 0.05, "accuracy tolerance 1.0 exceeds maximum 0.03"),
        (0.02, 0.201, "perf tolerance 0.201 exceeds maximum 0.2"),
        (0.02, 1.0, "perf tolerance 1.0 exceeds maximum 0.2"),
    ],
)
def test_validate_and_resolve_enforce_tolerance_caps(
    tmp_path, acc_tol, perf_tol, expected_error
):
    repo = _make_mini_repo(tmp_path)
    (repo / _DEMO_EVAL_REL).write_text(
        "schema_version: 1\n"
        "id: demo-model\n"
        "engine: demo-model\n"
        "accelerator: v7x\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {_DEMO_EVAL_GOLDEN}\n"
        "    gate: required\n"
        f"    tolerance: {acc_tol}\n"
        "  - load: bench_serve\n"
        f"    golden: {_DEMO_PERF_GOLDEN}\n"
        "    gate: required\n"
        f"    tolerance: {perf_tol}\n"
    )
    errors = validate_evals.validate_repo(repo)
    if expected_error is None:
        assert errors == []
        resolved = validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)
        assert resolved["eval_id"] == "demo-model"
    else:
        assert any(expected_error in err for err in errors), errors
        with pytest.raises(ValueError, match=expected_error):
            validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)


def test_required_check_rejects_missing_or_null_golden(tmp_path):
    repo = _make_mini_repo(tmp_path)
    schemas_dir = repo / "scripts" / "vllm" / "benchmarking" / "schema"
    for golden_line in ("    golden: null\n", ""):
        (repo / _DEMO_EVAL_REL).write_text(
            "schema_version: 1\n"
            "id: demo-model\n"
            "engine: demo-model\n"
            "checks:\n"
            "  - load: mmlu_pro\n"
            f"{golden_line}"
            "    gate: required\n"
        )
        errors = validate_evals.validate_repo(repo)
        assert any("schema violation" in err for err in errors), errors
        raw = validate_evals.load_yaml_mapping(repo / _DEMO_EVAL_REL)
        with pytest.raises(ValueError, match="schema violation"):
            validate_evals._validate_with_jsonschema(
                raw,
                schemas_dir / "eval.schema.json",
                label="null-golden",
            )


def test_multi_root_index_resolves_vllm_and_upstream_and_model_local_goldens(tmp_path):
    repo = _make_mini_repo(tmp_path)
    bench = repo / "scripts" / "vllm" / "benchmarking"

    # 1. Model under models/vllm/<model>/validation/ with model-local golden.
    (bench / "configs" / "dsv4-demo.sh").write_text('MODEL="DS/v4"\n')
    dsv4_val = (
        repo
        / "src"
        / "vllm_torchtpu"
        / "models"
        / "vllm"
        / "deepseek_v4"
        / "validation"
    )
    (dsv4_val / "evals").mkdir(parents=True)
    (dsv4_val / "baselines").mkdir(parents=True)
    dsv4_golden_rel = (
        "src/vllm_torchtpu/models/vllm/deepseek_v4/validation/baselines/"
        "dsv4-demo.mmlu_pro.baseline.json"
    )
    (repo / dsv4_golden_rel).write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": "dsv4-demo",
                    "load": "mmlu_pro",
                    "accelerator": "v7x",
                    "params": {"task": "mmlu_pro", "limit": 100},
                },
                "mmlu_pro": {"exact_match,custom-extract": 0.8},
            }
        )
    )
    (dsv4_val / "evals" / "dsv4-demo.yaml").write_text(
        "schema_version: 1\n"
        "id: dsv4-demo\n"
        "engine: dsv4-demo\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {dsv4_golden_rel}\n"
        "    gate: required\n"
    )

    # 2. Upstream-only model under upstream/<family>/validation/.
    (bench / "configs" / "llama-3-8b.sh").write_text('MODEL="Meta/Llama-3-8B"\n')
    llama_val = bench / "upstream" / "llama-3" / "validation"
    (llama_val / "evals").mkdir(parents=True)
    (llama_val / "baselines").mkdir(parents=True)
    llama_golden_rel = (
        "scripts/vllm/benchmarking/upstream/llama-3/validation/baselines/"
        "llama-3-8b.mmlu_pro.baseline.json"
    )
    (repo / llama_golden_rel).write_text(
        json.dumps(
            {
                "_meta": {
                    "schema_version": 1,
                    "engine": "llama-3-8b",
                    "load": "mmlu_pro",
                    "accelerator": "v7x",
                    "params": {"task": "mmlu_pro", "limit": 100},
                },
                "mmlu_pro": {"exact_match,custom-extract": 0.7},
            }
        )
    )
    (llama_val / "evals" / "llama-3-8b.yaml").write_text(
        "schema_version: 1\n"
        "id: llama-3-8b\n"
        "engine: llama-3-8b\n"
        "checks:\n"
        "  - load: mmlu_pro\n"
        f"    golden: {llama_golden_rel}\n"
        "    gate: required\n"
    )

    # Non-managed file under experimental/validation/ must not trigger stray error.
    exp_val = (
        repo
        / "src"
        / "vllm_torchtpu"
        / "models"
        / "qwen4_exp"
        / "experimental"
        / "validation"
    )
    exp_val.mkdir(parents=True)
    (exp_val / "plan_snapshot.json").write_text("{}\n")

    assert validate_evals.validate_repo(repo) == []
    assert (
        validate_evals.resolve_eval_manifest("dsv4-demo", repo_root=repo)[
            "manifest_path"
        ]
        == "src/vllm_torchtpu/models/vllm/deepseek_v4/validation/evals/dsv4-demo.yaml"
    )
    assert (
        validate_evals.resolve_eval_manifest("llama-3-8b", repo_root=repo)[
            "manifest_path"
        ]
        == "scripts/vllm/benchmarking/upstream/llama-3/validation/evals/llama-3-8b.yaml"
    )

    # Duplicate eval ID across roots fails validate_repo and resolve_eval_manifest.
    dup = llama_val / "evals" / "demo-model.yaml"
    dup.write_text((repo / _DEMO_EVAL_REL).read_text())
    errors = validate_evals.validate_repo(repo)
    assert any("duplicate eval id 'demo-model'" in err for err in errors), errors
    with pytest.raises(ValueError, match="duplicate eval id 'demo-model'"):
        validate_evals.resolve_eval_manifest("demo-model", repo_root=repo)


@pytest.mark.parametrize(
    ("stray_rel", "expected_match"),
    [
        (
            "src/vllm_torchtpu/models/vllm/validation/evals/stray.yaml",
            "outside declared model_roots and upstream_root",
        ),
        (
            "src/vllm_torchtpu/models/demo_model/experimental/validation/evals/stray.yaml",
            "outside declared model_roots and upstream_root",
        ),
        (
            "scripts/vllm/benchmarking/upstream/validation/baselines/stray.baseline.json",
            "outside declared model_roots and upstream_root",
        ),
        (
            "other/pkg/validation/engines/stray.yaml",
            "outside declared model_roots and upstream_root",
        ),
        (
            "src/vllm_torchtpu/models/demo_model/validation/evals/extra.yml",
            "must be direct '*.yaml' files",
        ),
        (
            "src/vllm_torchtpu/models/demo_model/validation/evals/sub/x.yaml",
            "must be direct '*.yaml' files",
        ),
        (
            "src/vllm_torchtpu/models/demo_model/validation/engines/extra.yml",
            "must be direct '*.yaml' files",
        ),
        (
            "src/vllm_torchtpu/models/demo_model/validation/engines/sub/x.yaml",
            "must be direct '*.yaml' files",
        ),
    ],
)
def test_validate_rejects_undeclared_validation_files(
    tmp_path, stray_rel, expected_match
):
    repo = _make_mini_repo(tmp_path)
    stray = repo / stray_rel
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_text("schema_version: 1\n")
    errors = validate_evals.validate_repo(repo)
    assert any(expected_match in err for err in errors), errors


def test_wheel_excludes_validation_files(tmp_path):
    """Building a wheel from pyproject.toml includes zero /validation/ members."""
    import zipfile

    pkg_repo = tmp_path / "pkg"
    pkg_repo.mkdir()
    shutil.copy2(_REPO_ROOT / "pyproject.toml", pkg_repo / "pyproject.toml")
    shutil.copy2(_REPO_ROOT / "README.md", pkg_repo / "README.md")
    # Force package-data discovery (mirroring setuptools_scm in release builds).
    (pkg_repo / "MANIFEST.in").write_text("recursive-include src *.yaml *.json *.md\n")

    # Seed minimal package layout plus real pilot manifest & nested validation files.
    for rel in (
        "src/sitecustomize.py",
        "src/vllm_torchtpu/__init__.py",
        "src/vllm_torchtpu/models/__init__.py",
        "src/vllm_torchtpu/models/vllm/__init__.py",
        "src/vllm_torchtpu/models/vllm/deepseek_v4/__init__.py",
        "src/vllm_torchtpu/models/minimax_m3/__init__.py",
    ):
        target = pkg_repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# test module\n")

    for pilot_rel in (
        "src/vllm_torchtpu/models/qwen3_5/validation/evals/qwen3.5-35b-fp8-tp4-ep.yaml",
        "src/vllm_torchtpu/models/qwen3_5/validation/engines/"
        "qwen3.5-35b-fp8-tp4-ep.yaml",
    ):
        (pkg_repo / pilot_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_REPO_ROOT / pilot_rel, pkg_repo / pilot_rel)

    for val_rel in (
        "src/vllm_torchtpu/models/qwen3_5/validation/__init__.py",
        "src/vllm_torchtpu/models/minimax_m3/validation/evals/sample.yaml",
        "src/vllm_torchtpu/models/minimax_m3/validation/baselines/sample.baseline.json",
        "src/vllm_torchtpu/models/vllm/deepseek_v4/validation/__init__.py",
        "src/vllm_torchtpu/models/vllm/deepseek_v4/validation/evals/sample.yaml",
    ):
        target = pkg_repo / val_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x\n")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    build_env = {**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from setuptools import build_meta; "
                "print(build_meta.build_wheel(sys.argv[1]))"
            ),
            str(dist_dir),
        ],
        cwd=str(pkg_repo),
        env=build_env,
        capture_output=True,
        text=True,
        check=True,
    )
    wheel_name = proc.stdout.strip().splitlines()[-1]

    with zipfile.ZipFile(dist_dir / wheel_name) as zf:
        members = zf.namelist()

    assert "vllm_torchtpu/models/__init__.py" in members
    assert "vllm_torchtpu/models/vllm/deepseek_v4/__init__.py" in members
    validation_members = [
        name
        for name in members
        if "/validation/" in name or name.startswith("validation/")
    ]
    assert validation_members == []


def test_resolve_eval_manifest_path_form(tmp_path, monkeypatch):
    """Path-form --eval prefers repo-root, rejects undeclared dirs, and checks dups."""
    repo = _make_mini_repo(tmp_path / "repo")

    # Even when CWD has a colliding relative file, repo-root-relative path wins.
    other_cwd = tmp_path / "cwd"
    colliding = other_cwd / _DEMO_EVAL_REL
    colliding.parent.mkdir(parents=True, exist_ok=True)
    colliding.write_text("schema_version: 999\n")
    monkeypatch.chdir(other_cwd)

    resolved_rel = validate_evals.resolve_eval_manifest(_DEMO_EVAL_REL, repo_root=repo)
    assert resolved_rel["eval_id"] == "demo-model"

    resolved_abs = validate_evals.resolve_eval_manifest(
        str(repo / _DEMO_EVAL_REL), repo_root=repo
    )
    assert resolved_abs["eval_id"] == "demo-model"

    outside = repo / "other/evals/demo-model.yaml"
    outside.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / _DEMO_EVAL_REL, outside)
    with pytest.raises(ValueError, match="must live under a declared"):
        validate_evals.resolve_eval_manifest(
            "other/evals/demo-model.yaml", repo_root=repo
        )

    dup = (
        repo
        / "scripts/vllm/benchmarking/upstream/demo/validation/evals/demo-model.yaml"
    )
    dup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / _DEMO_EVAL_REL, dup)
    with pytest.raises(ValueError, match="duplicate eval id 'demo-model'"):
        validate_evals.resolve_eval_manifest(_DEMO_EVAL_REL, repo_root=repo)


def test_validate_rejects_bare_baseline_suffix_golden(tmp_path):
    """resolve_golden_path shares is_baseline_path and rejects bare '.baseline.json'."""
    repo = _make_mini_repo(tmp_path)
    bare_rel = "scripts/vllm/benchmarking/baselines/eval/.baseline.json"
    shutil.copy2(repo / _DEMO_EVAL_GOLDEN, repo / bare_rel)
    manifest = repo / _DEMO_EVAL_REL
    manifest.write_text(manifest.read_text().replace(_DEMO_EVAL_GOLDEN, bare_rel))
    errors = validate_evals.validate_repo(repo)
    assert any("must end in .baseline.json" in err for err in errors), errors
