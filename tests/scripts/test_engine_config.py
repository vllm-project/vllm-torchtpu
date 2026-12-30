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
"""Unit tests for engine_config.py and validate_evals.py render-engine."""

from __future__ import annotations

import datetime
import pathlib
import shutil
import subprocess
import sys

import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BENCH_REL = pathlib.Path("scripts/vllm/benchmarking")
_BENCH_DIR = _REPO_ROOT / _BENCH_REL
_QWEN_VAL_REL = pathlib.Path("src/vllm_torchtpu/models/qwen3_5/validation")
sys.path.insert(0, str(_BENCH_DIR))

import validate_evals  # noqa: E402

_PILOT = "qwen3.5-35b-fp8-tp4-ep"


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A copy of the shipped manifest layers that a test can edit."""
    root = tmp_path / "repo"
    for name in ("schema", "loads", "baselines"):
        shutil.copytree(_BENCH_DIR / name, root / _BENCH_REL / name)
    shutil.copytree(_REPO_ROOT / _QWEN_VAL_REL, root / _QWEN_VAL_REL)
    (root / _BENCH_REL / "configs").mkdir()
    shutil.copy2(_REPO_ROOT / ".eval-contract.yaml", root / ".eval-contract.yaml")
    return root


def _edit(path: pathlib.Path, change) -> None:
    data = yaml.safe_load(path.read_text())
    change(data)
    path.write_text(yaml.safe_dump(data))


def _engine(repo: pathlib.Path) -> pathlib.Path:
    return repo / _QWEN_VAL_REL / "engines" / f"{_PILOT}.yaml"


def _evals(repo: pathlib.Path) -> pathlib.Path:
    return repo / _QWEN_VAL_REL / "evals"


def _shell_values(rendered: str, names: list[str], env: dict[str, str]) -> list[str]:
    """The values bash gives `names` after it evaluates `rendered`."""
    script = 'eval "$1"; shift; for name in "$@"; do printf "%s\\n" "${!name}"; done'
    out = subprocess.run(
        ["bash", "-c", script, "_", rendered, *names],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.splitlines()


def _child_env_values(
    rendered: str, names: list[str], env: dict[str, str]
) -> list[str]:
    """The values a child process (`printenv`) sees after bash evaluates `rendered`."""
    script = 'eval "$1"; shift; for name in "$@"; do printenv "$name"; done'
    out = subprocess.run(
        ["bash", "-c", script, "_", rendered, *names],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.splitlines()


def test_pilot_engine_renders_the_settings_of_its_former_shell_config():
    expected = {
        "MODEL": "Qwen/Qwen3.5-35B-A3B-FP8",
        "TENSOR_PARALLELISM": "4",
        "DATA_PARALLELISM": "1",
        "ENABLE_EP": "true",
        "QUANTIZATION": "fp8",
        "ISL_OSL_CONFIGS": "1024:1024",
        "CONCURRENCY_OPTIONS": "64",
        "MAX_NUM_SEQS": "128",
        "RANDOM_RANGE_RATIO": "0.8",
        "GPU_MEMORY_UTILIZATION": "0.9",
        "BENCHMARK_TEMPERATURE": "0",
        "USE_MOE_SPARSE_CORE": "1",
        "EXTRA_SERVE_ARGS": (
            '--caller-flag --block-size 256 --limit-mm-per-prompt {"image":0,"video":0}'
            ' --default-chat-template-kwargs {"enable_thinking":false}'
        ),
        "MMLU_PRO_DISABLE_MULTITURN_ARGS": "true",
        "EVAL_TOLERANCE": "0.02",
    }
    rendered = validate_evals.render_engine(_PILOT, repo_root=_REPO_ROOT)
    values = _shell_values(
        rendered, list(expected), {"EXTRA_SERVE_ARGS": "--caller-flag"}
    )
    assert dict(zip(expected, values, strict=True)) == expected
    assert _child_env_values(rendered, ["USE_MOE_SPARSE_CORE"], {}) == ["1"]


def test_env_value_is_data_not_shell_code(repo):
    hostile = "$(echo ran) `echo ran` '; echo ran"
    _edit(
        _engine(repo),
        lambda d: d.update(env=[{"name": "SOME_FLAG", "value": hostile}]),
    )
    rendered = validate_evals.render_engine(_PILOT, repo_root=repo)
    assert _child_env_values(rendered, ["SOME_FLAG"], {}) == [hostile]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d.update(extends="other"), "Disallowed additional property"),
        (lambda d: d.pop("topology"), "topology"),
        (lambda d: d["topology"].update(tensor_parallel_size=0), "minimum"),
        (lambda d: d["topology"].update(enable_expert_parallel="yes"), "boolean"),
        (lambda d: d["serving"].update(args=["--flag value"]), "pattern"),
        (lambda d: d["serving"].update(args=["*"]), "pattern"),
        (lambda d: d.update(id="other-engine"), "must match filename stem"),
        (
            lambda d: d.update(env=[{"name": "A", "value": v} for v in "12"]),
            "more than once",
        ),
        (
            lambda d: d.update(env=[{"name": "MODEL", "value": "Other/Model"}]),
            "rendered setting",
        ),
        (
            lambda d: d.update(description=datetime.date(2026, 12, 27)),
            "JSON serializable",
        ),
    ],
)
def test_invalid_engine_is_rejected(repo, change, match):
    _edit(_engine(repo), change)
    errors = validate_evals.validate_repo(repo)
    assert len(errors) == 1
    assert match in errors[0]


def test_render_engine_reports_legacy_shell_config(repo):
    legacy = repo / _BENCH_REL / "configs" / "legacy-only.sh"
    legacy.write_text('MODEL="Org/Legacy"\n')
    with pytest.raises(ValueError, match="uses legacy shell config"):
        validate_evals.render_engine("legacy-only", repo_root=repo)


def test_engine_defined_twice_or_not_at_all_is_rejected(repo):
    legacy = repo / _BENCH_REL / "configs" / f"{_PILOT}.sh"
    legacy.write_text('MODEL="Org/Model"\n')
    assert any("is defined by both" in e for e in validate_evals.validate_repo(repo))
    with pytest.raises(ValueError, match="is defined by both"):
        validate_evals.resolve_eval_manifest(_PILOT, repo_root=repo)

    legacy.unlink()
    _engine(repo).unlink()
    with pytest.raises(ValueError, match="not found"):
        validate_evals.resolve_eval_manifest(_PILOT, repo_root=repo)


def test_eval_selects_the_workload(repo):
    """A second evaluation of the engine brings its own load and tolerances."""
    bench = repo / _BENCH_REL
    evals = _evals(repo)
    load = yaml.safe_load((bench / "loads" / "bench_serve_1k1k_c64.yaml").read_text())
    load["id"] = "bench_long"
    load["params"].update(isl_osl=["8192:1024", "1024:8192"], concurrency=[8, 16])
    load["params"]["num_prompts"] = 40
    (bench / "loads" / "bench_long.yaml").write_text(yaml.safe_dump(load))
    manifest = yaml.safe_load((evals / f"{_PILOT}.yaml").read_text())
    manifest["id"] = "long-context"
    manifest["checks"][1].update(load="bench_long", tolerance=0.1)
    (evals / "long-context.yaml").write_text(yaml.safe_dump(manifest))

    names = ["ISL_OSL_CONFIGS", "CONCURRENCY_OPTIONS", "NUM_PROMPTS", "PERF_TOLERANCE"]
    rendered = validate_evals.render_engine(
        _PILOT, eval_ref="long-context", repo_root=repo
    )
    assert _shell_values(rendered, names, {}) == [
        "8192:1024 1024:8192",
        "8 16",
        "40",
        "0.1",
    ]


def test_manifest_that_the_shell_scripts_cannot_express_is_rejected(repo):
    path = _evals(repo) / f"{_PILOT}.yaml"
    original = path.read_text()

    second = repo / _BENCH_REL / "loads" / "bench_two.yaml"
    load = yaml.safe_load((second.parent / "bench_serve_1k1k_c64.yaml").read_text())
    second.write_text(yaml.safe_dump({**load, "id": "bench_two"}))
    _edit(path, lambda d: d["checks"].append({**d["checks"][1], "load": "bench_two"}))
    with pytest.raises(ValueError, match="run one bench_serve check, got 2"):
        validate_evals.render_engine(_PILOT, repo_root=repo)

    path.write_text(original)
    _edit(path, lambda d: d.update(engine="other-engine"))
    with pytest.raises(ValueError, match="engine is 'other-engine'"):
        validate_evals.render_engine(_PILOT, repo_root=repo)


def test_render_engine_cli_reports_an_unknown_engine(capsys):
    assert validate_evals.main(["render-engine", "--engine", "no-such-engine"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "engine 'no-such-engine' not found" in captured.err


def _add_gsm8k_load_and_golden(repo: pathlib.Path) -> str:
    bench = repo / _BENCH_REL
    (bench / "loads" / "gsm8k.yaml").write_text(
        "schema_version: 1\n"
        "id: gsm8k\n"
        "kind: accuracy\n"
        "runner: lm_eval\n"
        "suite: gsm8k\n"
        "params:\n"
        "  task: gsm8k\n"
        "  limit: 100\n"
    )
    golden_rel = (
        f"scripts/vllm/benchmarking/baselines/eval/{_PILOT}.gsm8k.baseline.json"
    )
    (repo / golden_rel).write_text(
        '{"_meta": {"schema_version": 1, "engine": "'
        + _PILOT
        + '", "load": "gsm8k", "accelerator": "v7x", '
        '"params": {"task": "gsm8k", "limit": 100}}, '
        '"gsm8k": {"exact_match,strict_match": 0.9}}\n'
    )
    return golden_rel


def test_gate_off_checks_ignored_by_workload_settings_and_accuracy_tolerance(repo):
    bench = repo / _BENCH_REL
    _add_gsm8k_load_and_golden(repo)
    second_bench = bench / "loads" / "bench_off.yaml"
    load = yaml.safe_load((bench / "loads" / "bench_serve_1k1k_c64.yaml").read_text())
    second_bench.write_text(yaml.safe_dump({**load, "id": "bench_off"}))

    eval_path = _evals(repo) / f"{_PILOT}.yaml"
    _edit(
        eval_path,
        lambda d: d["checks"].extend(
            [
                {"load": "gsm8k", "gate": "off", "tolerance": 0.03},
                {"load": "bench_off", "gate": "off", "tolerance": 0.1},
            ]
        ),
    )

    rendered_cfg = validate_evals.render_engine(_PILOT, repo_root=repo)
    assert _shell_values(
        rendered_cfg, ["EVAL_TOLERANCE", "CONCURRENCY_OPTIONS"], {}
    ) == [
        "0.02",
        "64",
    ]
    rendered_eval = validate_evals.render_engine(
        _PILOT, eval_ref=_PILOT, repo_root=repo
    )
    assert _shell_values(
        rendered_eval, ["EVAL_TOLERANCE", "CONCURRENCY_OPTIONS"], {}
    ) == [
        "0.02",
        "64",
    ]
    assert validate_evals.validate_repo(repo, require_jsonschema=True) == []


def test_one_tolerance_rule_applies_only_to_config_not_eval_or_serve_only(repo):
    gsm8k_golden = _add_gsm8k_load_and_golden(repo)
    eval_path = _evals(repo) / f"{_PILOT}.yaml"
    _edit(
        eval_path,
        lambda d: d["checks"].append(
            {
                "load": "gsm8k",
                "golden": gsm8k_golden,
                "gate": "required",
                "tolerance": 0.03,
            }
        ),
    )
    with pytest.raises(ValueError, match="different tolerances"):
        validate_evals.render_engine(_PILOT, repo_root=repo)

    rendered_eval = validate_evals.render_engine(
        _PILOT, eval_ref=_PILOT, repo_root=repo
    )
    assert _shell_values(rendered_eval, ["MODEL", "CONCURRENCY_OPTIONS"], {}) == [
        "Qwen/Qwen3.5-35B-A3B-FP8",
        "64",
    ]
    rendered_serve = validate_evals.render_engine(
        _PILOT, serve_only=True, repo_root=repo
    )
    assert _shell_values(rendered_serve, ["MODEL", "TENSOR_PARALLELISM"], {}) == [
        "Qwen/Qwen3.5-35B-A3B-FP8",
        "4",
    ]


def test_serve_only_renders_engine_without_default_eval(repo, capsys):
    (_evals(repo) / f"{_PILOT}.yaml").unlink()
    rc = validate_evals.main(
        [
            "render-engine",
            "--engine",
            _PILOT,
            "--serve-only",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0
    rendered = capsys.readouterr().out
    assert _shell_values(
        rendered,
        ["MODEL", "TENSOR_PARALLELISM", "USE_MOE_SPARSE_CORE"],
        {},
    ) == ["Qwen/Qwen3.5-35B-A3B-FP8", "4", "1"]


def test_validate_repo_renders_variant_evals_on_yaml_engine(repo):
    bench = repo / _BENCH_REL
    evals = _evals(repo)
    gsm8k_golden = _add_gsm8k_load_and_golden(repo)
    # Variant eval with two active accuracy checks with different tolerances is valid.
    default_manifest = yaml.safe_load((evals / f"{_PILOT}.yaml").read_text())
    variant_ok = {
        **default_manifest,
        "id": f"{_PILOT}.acc2",
        "checks": [
            default_manifest["checks"][0],
            {
                "load": "gsm8k",
                "golden": gsm8k_golden,
                "gate": "required",
                "tolerance": 0.03,
            },
        ],
    }
    (evals / f"{_PILOT}.acc2.yaml").write_text(yaml.safe_dump(variant_ok))
    assert validate_evals.validate_repo(repo, require_jsonschema=True) == []

    # Variant eval with two active bench_serve checks is caught by validate_repo.
    second_bench = bench / "loads" / "bench_two.yaml"
    load = yaml.safe_load((bench / "loads" / "bench_serve_1k1k_c64.yaml").read_text())
    second_bench.write_text(yaml.safe_dump({**load, "id": "bench_two"}))
    variant_bad = {
        **default_manifest,
        "id": f"{_PILOT}.bad_perf",
        "checks": [
            default_manifest["checks"][1],
            {**default_manifest["checks"][1], "load": "bench_two"},
        ],
    }
    (evals / f"{_PILOT}.bad_perf.yaml").write_text(yaml.safe_dump(variant_bad))
    errors = validate_evals.validate_repo(repo, require_jsonschema=True)
    assert any("run one bench_serve check, got 2" in err for err in errors), errors


def test_duplicate_engine_across_roots_and_cross_model_engine_ref_rejected(
    repo, capsys
):
    # 1. Duplicate YAML engine across declared roots fails validate, render, and lookup.
    dup_engine = (
        repo
        / _BENCH_REL
        / "upstream"
        / "qwen-dup"
        / "validation"
        / "engines"
        / f"{_PILOT}.yaml"
    )
    dup_engine.parent.mkdir(parents=True)
    shutil.copy2(_engine(repo), dup_engine)
    errors = validate_evals.validate_repo(repo, require_jsonschema=True)
    assert any(f"duplicate engine id {_PILOT!r}" in err for err in errors), errors
    with pytest.raises(ValueError, match=f"duplicate engine id {_PILOT!r}"):
        validate_evals.render_engine(_PILOT, repo_root=repo)
    assert (
        validate_evals.main(
            ["lookup-engine", "--engine", _PILOT, "--repo-root", str(repo)]
        )
        == 2
    )
    assert f"duplicate engine id {_PILOT!r}" in capsys.readouterr().err
    dup_engine.unlink()

    # 2. Cross-model eval referencing another model's YAML engine is rejected.
    other_evals = (
        repo
        / "src"
        / "vllm_torchtpu"
        / "models"
        / "minimax_m3"
        / "validation"
        / "evals"
    )
    other_evals.mkdir(parents=True)
    default_manifest = yaml.safe_load((_evals(repo) / f"{_PILOT}.yaml").read_text())
    cross_manifest = {**default_manifest, "id": "cross-model-eval"}
    (other_evals / "cross-model-eval.yaml").write_text(yaml.safe_dump(cross_manifest))
    errors = validate_evals.validate_repo(repo, require_jsonschema=True)
    assert any("not model-local" in err for err in errors), errors
    with pytest.raises(ValueError, match="not model-local"):
        validate_evals.resolve_eval_manifest("cross-model-eval", repo_root=repo)
    with pytest.raises(ValueError, match="not model-local"):
        validate_evals.render_engine(
            _PILOT, eval_ref="cross-model-eval", repo_root=repo
        )


def test_lookup_engine_and_list_engines_cli_and_legacy_engines_dir_rejected(
    repo, capsys
):
    legacy = repo / _BENCH_REL / "configs" / "legacy-demo.sh"
    legacy.write_text('MODEL="Org/Legacy"\n')

    assert (
        validate_evals.main(
            ["lookup-engine", "--engine", _PILOT, "--repo-root", str(repo)]
        )
        == 0
    )
    assert (
        capsys.readouterr().out.strip()
        == f"yaml\tsrc/vllm_torchtpu/models/qwen3_5/validation/engines/{_PILOT}.yaml"
    )

    assert (
        validate_evals.main(
            ["lookup-engine", "--engine", "legacy-demo", "--repo-root", str(repo)]
        )
        == 0
    )
    assert (
        capsys.readouterr().out.strip()
        == "legacy\tscripts/vllm/benchmarking/configs/legacy-demo.sh"
    )

    assert (
        validate_evals.main(
            ["lookup-engine", "--engine", "missing-engine", "--repo-root", str(repo)]
        )
        == 1
    )
    capsys.readouterr()

    assert validate_evals.main(["list-engines", "--repo-root", str(repo)]) == 0
    assert capsys.readouterr().out.splitlines() == sorted(["legacy-demo", _PILOT])

    # Legacy central scripts/vllm/benchmarking/engines/ is rejected.
    legacy_central = repo / _BENCH_REL / "engines" / "stray.yaml"
    legacy_central.parent.mkdir(parents=True)
    legacy_central.write_text("schema_version: 1\n")
    errors = validate_evals.validate_repo(repo, require_jsonschema=True)
    assert any("legacy central engines directory is removed" in e for e in errors)


def test_render_engine_excludes_json_schema_from_accuracy_tolerance(repo):
    """Combining mmlu_pro (0.02) and json_schema (0.0) keeps EVAL_TOLERANCE=0.02."""
    (repo / _BENCH_REL / "loads" / "json_schema.yaml").write_text(
        "schema_version: 1\n"
        "id: json_schema\n"
        "kind: accuracy\n"
        "runner: json_schema\n"
        "suite: json_schema\n"
        "params: {}\n"
    )
    _edit(
        _evals(repo) / f"{_PILOT}.yaml",
        lambda d: d["checks"].append(
            {
                "load": "json_schema",
                "golden": (
                    "scripts/vllm/benchmarking/baselines/eval/"
                    "json_schema.pass_rule.baseline.json"
                ),
                "gate": "required",
                "tolerance": 0.0,
            }
        ),
    )
    assert validate_evals.validate_repo(repo, require_jsonschema=True) == []
    rendered = validate_evals.render_engine(_PILOT, repo_root=repo)
    assert _shell_values(rendered, ["EVAL_TOLERANCE"], {}) == ["0.02"]
