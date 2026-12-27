#!/usr/bin/env python3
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
"""Validate and resolve repository evaluation manifests.

Enforces the evaluation contract declared in `.eval-contract.yaml`:
- Loads YAML safely with a 64 KiB cap and rejects anchors and aliases.
- Validates `engines/*.yaml`, `loads/*.yaml`, `evals/*.yaml`, and
  `gate_result.json` against the JSON Schemas under `schema/`.
- Enforces a single source of truth: every referenced engine exists as either
  `engines/<id>.yaml` or legacy `configs/<id>.sh` (never both), every
  referenced load and golden file exists, and every golden's `_meta` block
  matches the manifest and the load's parameters.
- Rejects cloud-storage and internal-only URI literals inside public manifests.

Usage:
    validate_evals.py [--repo-root <dir>] [--require-jsonschema]
    validate_evals.py resolve --eval <eval_id_or_path> [--repo-root <dir>]
    validate_evals.py render-engine --engine <id>
        [--eval <eval_id_or_path> | --serve-only] [--repo-root <dir>]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import baseline_policy  # noqa: E402
import engine_config  # noqa: E402
from check_baseline_updates import BASELINE_SUFFIX  # noqa: E402

try:
    import jsonschema  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional on minimal host Python
    jsonschema = None

MAX_YAML_BYTES = 64 * 1024
SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
ACCELERATOR_RE = re.compile(r"^v[0-9]+[a-z0-9]*$")
_DEFAULT_LOAD_SCHEMA_PATH = (
    Path(__file__).resolve().parent / "schema" / "load.schema.json"
)


def _load_runner_rules_from_schema(
    schema_path: Path,
) -> tuple[
    frozenset[str],
    frozenset[str],
    dict[str, frozenset[str]],
    dict[str, frozenset[str]],
    dict[str, frozenset[str]],
    dict[str, str],
]:
    """Derive load kinds, runners, fixed suites, and param rules from schema."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    props = schema["properties"]
    valid_kinds = frozenset(props["kind"]["enum"])
    valid_runners = frozenset(props["runner"]["enum"])
    kind_to_runners_mut: dict[str, set[str]] = {kind: set() for kind in valid_kinds}
    runner_allowed_params: dict[str, frozenset[str]] = {}
    runner_required_params: dict[str, frozenset[str]] = {}
    runner_fixed_suite: dict[str, str] = {}

    for clause in schema.get("allOf", []):
        runner = clause["if"]["properties"]["runner"]["const"]
        then_props = clause["then"]["properties"]
        kind = then_props["kind"]["const"]
        kind_to_runners_mut.setdefault(kind, set()).add(runner)
        params_schema = then_props["params"]
        runner_allowed_params[runner] = frozenset(
            params_schema["propertyNames"]["enum"]
        )
        runner_required_params[runner] = frozenset(params_schema.get("required", ()))
        suite_spec = then_props.get("suite")
        if isinstance(suite_spec, dict) and "const" in suite_spec:
            runner_fixed_suite[runner] = suite_spec["const"]

    if set(runner_allowed_params) != set(valid_runners):
        raise ValueError(
            f"{schema_path}: allOf runner rules {sorted(runner_allowed_params)} "
            f"do not match runner enum {sorted(valid_runners)}"
        )
    kind_to_runners = {
        kind: frozenset(runners) for kind, runners in kind_to_runners_mut.items()
    }
    return (
        valid_kinds,
        valid_runners,
        kind_to_runners,
        runner_allowed_params,
        runner_required_params,
        runner_fixed_suite,
    )


(
    VALID_LOAD_KINDS,
    VALID_RUNNERS,
    KIND_TO_RUNNERS,
    RUNNER_ALLOWED_PARAMS,
    RUNNER_REQUIRED_PARAMS,
    RUNNER_FIXED_SUITE,
) = _load_runner_rules_from_schema(_DEFAULT_LOAD_SCHEMA_PATH)
ACCURACY_RUNNERS = KIND_TO_RUNNERS["accuracy"]
PERF_RUNNERS = KIND_TO_RUNNERS["perf"]
SUPPORTED_FLOW_SUITES: dict[str, str] = {
    "mmlu_llama": "lm_eval",
    "mmlu_pro": "lm_eval",
    "gsm8k": "lm_eval",
    "humaneval_plus_tpu": "lm_eval",
    "mbpp_plus_tpu": "lm_eval",
    "mmmu_pro": "evalscope",
    "json_schema": "json_schema",
    "bench_serve": "bench_serve",
}
SUPPORTED_FLOW_RUNNERS = frozenset(SUPPORTED_FLOW_SUITES.values())
KNOWN_SUITE_RUNNERS: dict[str, str] = {
    **SUPPORTED_FLOW_SUITES,
    "agentx": "agentx",
}
VALID_GATES = frozenset({"required", "advisory", "off"})
VALID_VERDICTS = frozenset({"PASS", "FAIL", "NEUTRAL", "ERROR"})
VALID_CHECK_STATUSES = frozenset(
    {"PASS", "FAIL", "SKIP", "MISSING_RESULT", "MISSING_GOLDEN"}
)
VALID_METRIC_STATUSES = frozenset({"PASS", "FAIL", "SKIP"})
VALID_DIRECTIONS = frozenset({"higher_is_better", "lower_is_better"})

# Substrings forbidden inside public engine, eval, and load manifests so repository
# manifests stay free of bucket URIs, container registries, and internal
# hostnames.
FORBIDDEN_MANIFEST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"gs://", re.IGNORECASE),
    re.compile(r"\.corp\.", re.IGNORECASE),
    re.compile(r"\bpkg\.dev\b", re.IGNORECASE),
    re.compile(r"\bgcr\.io\b", re.IGNORECASE),
)


class _NoAliasSafeLoader(yaml.SafeLoader):
    """SafeLoader blocking anchors, aliases, duplicate keys, and YAML 1.1 bools."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        token = self.peek_event()
        if isinstance(token, yaml.AliasEvent):
            raise ValueError("YAML aliases are not allowed in evaluation manifests")
        if getattr(token, "anchor", None) is not None:
            raise ValueError("YAML anchors are not allowed in evaluation manifests")
        return super().compose_node(parent, index)

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise yaml.constructor.ConstructorError(
                None,
                None,
                f"expected a mapping node, but found {node.id}",
                node.start_mark,
            )
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                already_present = key in mapping
            except TypeError as exc:
                raise ValueError(f"unhashable YAML mapping key {key!r}") from exc
            if already_present:
                raise ValueError(f"duplicate YAML key {key!r}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


# Restrict implicit boolean resolution to YAML 1.2 true/false so values such as
# `gate: off` remain strings instead of becoming False.
_NoAliasSafeLoader.yaml_implicit_resolvers = {
    key: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:bool"]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_NoAliasSafeLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


@dataclasses.dataclass(frozen=True)
class ContractPaths:
    """Resolved repository directories from `.eval-contract.yaml`."""

    repo_root: Path
    manifest_root: Path
    evals_dir: Path
    loads_dir: Path
    engines_dir: Path
    legacy_configs_dir: Path
    baselines_dir: Path
    schemas_dir: Path
    entry_point: Path
    comparator: Path
    validator: Path
    gate_result_file: str


@dataclasses.dataclass(frozen=True)
class LoadSpec:
    """Parsed load layer specification (`loads/<id>.yaml`)."""

    load_id: str
    kind: str
    runner: str
    suite: str
    params: dict[str, Any]
    path: Path


@dataclasses.dataclass(frozen=True)
class EvalCheckSpec:
    """One check binding inside an evaluation manifest."""

    load: str
    golden: str | None
    gate: str
    tolerance: float | None


@dataclasses.dataclass(frozen=True)
class EvalManifest:
    """Parsed composition manifest (`evals/<id>.yaml`)."""

    eval_id: str
    engine: str
    accelerator: str | None
    checks: tuple[EvalCheckSpec, ...]
    path: Path


def find_repo_root(start: Path | None = None) -> Path:
    """Return the repository root containing `.eval-contract.yaml` or `.git`."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".eval-contract.yaml").is_file():
            return candidate
        if (candidate / ".git").exists():
            return candidate
    return Path(__file__).resolve().parents[3]


def git_blob_sha1(path: Path) -> str:
    """Compute the Git blob SHA-1 hash for `path` without calling `git`."""
    raw = path.read_bytes()
    header = f"blob {len(raw)}\0".encode()
    return hashlib.sha1(header + raw).hexdigest()


def normalize_accelerator(accelerator_type: str) -> str:
    """Normalize a TPU accelerator string (e.g. 'tpu7x-8', 'v6e-8') to chip id."""
    try:
        from vllm_torchtpu import tpu_info
    except ImportError as exc:
        raise RuntimeError(
            f"failed to import vllm_torchtpu.tpu_info to parse accelerator "
            f"{accelerator_type!r}: {exc}"
        ) from exc
    chip_val = tpu_info.parse_chip_version(accelerator_type).value
    return f"v{chip_val.removeprefix('v')}"


def detect_accelerator() -> str | None:
    """Detect the host TPU chip via `vllm_torchtpu.tpu_info`.

    Returns a normalized chip family (e.g. 'v7x', 'v6e'), or None when no TPU
    chip metadata is present. Raises RuntimeError if `vllm_torchtpu.tpu_info`
    cannot be imported, or ValueError when the detected accelerator type cannot
    be recognized.
    """
    try:
        from vllm_torchtpu import tpu_info
    except ImportError as exc:
        raise RuntimeError(
            f"failed to import vllm_torchtpu.tpu_info to detect TPU chip: {exc}"
        ) from exc
    tpu_type = tpu_info.get_tpu_type()
    if not tpu_type:
        return None
    chip_val = tpu_info.parse_chip_version(tpu_type).value
    return f"v{chip_val.removeprefix('v')}"


def _check_forbidden_literals(text: str, path: Path) -> None:
    for pattern in FORBIDDEN_MANIFEST_PATTERNS:
        if pattern.search(text):
            raise ValueError(
                f"{path}: contains forbidden internal or registry reference "
                f"matching {pattern.pattern!r}"
            )


def load_yaml_mapping(path: Path, *, check_forbidden: bool = True) -> dict[str, Any]:
    """Read a bounded YAML mapping with anchors/aliases disabled."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if len(raw) > MAX_YAML_BYTES:
        raise ValueError(
            f"{path}: size {len(raw)} bytes exceeds {MAX_YAML_BYTES}-byte limit"
        )
    text = raw.decode("utf-8")
    if check_forbidden:
        _check_forbidden_literals(text, path)
    try:
        data = yaml.load(text, Loader=_NoAliasSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML document must be a mapping")
    return data


def _safe_rel_path(repo_root: Path, rel: str, *, label: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"{label} must be a non-empty relative path string")
    if rel.startswith("/") or "\\" in rel:
        raise ValueError(f"{label} must be a POSIX relative path, got {rel!r}")
    parts = Path(rel).parts
    if ".." in parts:
        raise ValueError(f"{label} must not traverse parents ('..'), got {rel!r}")
    resolved = (repo_root / rel).resolve()
    root_resolved = repo_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} escapes repository root: {rel!r}") from exc
    return resolved


def load_contract(repo_root: Path | None = None) -> ContractPaths:
    """Load `.eval-contract.yaml` or fall back to canonical benchmarking paths."""
    root = (repo_root or find_repo_root()).resolve()
    contract_file = root / ".eval-contract.yaml"
    defaults = {
        "schema_version": 1,
        "manifest_root": "scripts/vllm/benchmarking",
        "evals_dir": "scripts/vllm/benchmarking/evals",
        "loads_dir": "scripts/vllm/benchmarking/loads",
        "engines_dir": "scripts/vllm/benchmarking/engines",
        "legacy_configs_dir": "scripts/vllm/benchmarking/configs",
        "baselines_dir": "scripts/vllm/benchmarking/baselines",
        "schemas_dir": "scripts/vllm/benchmarking/schema",
        "entry_point": "scripts/vllm/benchmarking/run_eval_flow.sh",
        "comparator": "scripts/vllm/benchmarking/check_regression.py",
        "validator": "scripts/vllm/benchmarking/validate_evals.py",
        "gate_result_file": "gate_result.json",
    }
    if contract_file.is_file():
        data = load_yaml_mapping(contract_file)
        if data.get("schema_version") != 1:
            raise ValueError(
                f"{contract_file}: schema_version must be 1, "
                f"got {data.get('schema_version')!r}"
            )
        unknown = sorted(set(data) - set(defaults))
        if unknown:
            raise ValueError(f"{contract_file}: unknown field(s): {', '.join(unknown)}")
        merged = {**defaults, **data}
    else:
        merged = defaults

    gate_file = merged["gate_result_file"]
    if not isinstance(gate_file, str) or not gate_file or "/" in gate_file:
        raise ValueError(
            f"gate_result_file must be a plain filename, got {gate_file!r}"
        )

    return ContractPaths(
        repo_root=root,
        manifest_root=_safe_rel_path(
            root, str(merged["manifest_root"]), label="manifest_root"
        ),
        evals_dir=_safe_rel_path(root, str(merged["evals_dir"]), label="evals_dir"),
        loads_dir=_safe_rel_path(root, str(merged["loads_dir"]), label="loads_dir"),
        engines_dir=_safe_rel_path(
            root, str(merged["engines_dir"]), label="engines_dir"
        ),
        legacy_configs_dir=_safe_rel_path(
            root, str(merged["legacy_configs_dir"]), label="legacy_configs_dir"
        ),
        baselines_dir=_safe_rel_path(
            root, str(merged["baselines_dir"]), label="baselines_dir"
        ),
        schemas_dir=_safe_rel_path(
            root, str(merged["schemas_dir"]), label="schemas_dir"
        ),
        entry_point=_safe_rel_path(
            root, str(merged["entry_point"]), label="entry_point"
        ),
        comparator=_safe_rel_path(root, str(merged["comparator"]), label="comparator"),
        validator=_safe_rel_path(root, str(merged["validator"]), label="validator"),
        gate_result_file=gate_file,
    )


def _validate_with_jsonschema(
    instance: dict[str, Any],
    schema_path: Path,
    *,
    label: str,
    require_jsonschema: bool = False,
) -> None:
    if jsonschema is None:
        if require_jsonschema:
            raise ValueError(
                "jsonschema package is required (--require-jsonschema) "
                "but not installed"
            )
        return
    if not schema_path.is_file():
        raise ValueError(f"schema file missing: {schema_path}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda err: list(err.path))
    if errors:
        first = errors[0]
        where = ".".join(str(part) for part in first.path) or "<root>"
        raise ValueError(f"{label}: schema violation at {where}: {first.message}")


def _validate_load_builtin(data: dict[str, Any], path: Path) -> None:
    allowed = {
        "schema_version",
        "id",
        "kind",
        "runner",
        "suite",
        "description",
        "params",
    }
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown load field(s): {', '.join(unknown)}")
    if data.get("schema_version") != 1:
        raise ValueError(f"{path}: schema_version must be 1")
    load_id = data.get("id")
    if not isinstance(load_id, str) or not SAFE_ID_RE.match(load_id):
        raise ValueError(f"{path}: invalid id {load_id!r}")
    kind = data.get("kind")
    if kind not in VALID_LOAD_KINDS:
        raise ValueError(f"{path}: kind must be one of {sorted(VALID_LOAD_KINDS)}")
    runner = data.get("runner")
    if runner not in VALID_RUNNERS:
        raise ValueError(f"{path}: runner must be one of {sorted(VALID_RUNNERS)}")
    if runner not in KIND_TO_RUNNERS[kind]:
        raise ValueError(
            f"{path}: runner {runner!r} is incompatible with kind {kind!r} "
            f"(expected one of {sorted(KIND_TO_RUNNERS[kind])})"
        )
    suite = data.get("suite")
    if not isinstance(suite, str) or not SAFE_ID_RE.match(suite):
        raise ValueError(f"{path}: invalid suite {suite!r}")
    fixed_suite = RUNNER_FIXED_SUITE.get(runner)
    if fixed_suite is not None and suite != fixed_suite:
        raise ValueError(
            f"{path}: runner {runner!r} requires suite {fixed_suite!r}, got {suite!r}"
        )
    expected_runner = KNOWN_SUITE_RUNNERS.get(suite)
    if expected_runner is not None and expected_runner != runner:
        raise ValueError(
            f"{path}: suite {suite!r} requires runner {expected_runner!r}, "
            f"got {runner!r}"
        )
    params = data.get("params")
    if not isinstance(params, dict):
        raise ValueError(f"{path}: params must be a mapping")
    allowed_params = RUNNER_ALLOWED_PARAMS[runner]
    unsupported_params = sorted(set(params) - allowed_params)
    if unsupported_params:
        raise ValueError(
            f"{path}: param(s) {', '.join(unsupported_params)} not supported for "
            f"runner {runner!r} (allowed: {', '.join(sorted(allowed_params))})"
        )
    missing_params = sorted(RUNNER_REQUIRED_PARAMS[runner] - set(params))
    if missing_params:
        raise ValueError(
            f"{path}: runner {runner!r} requires param(s) {', '.join(missing_params)}"
        )
    if runner == "lm_eval" and "task" in params and params["task"] != suite:
        raise ValueError(
            f"{path}: params.task {params['task']!r} must match suite {suite!r}"
        )


def validate_check_tolerance(
    load_spec: LoadSpec, check: EvalCheckSpec, *, label: str
) -> None:
    """Enforce runner-specific tolerance constraints on one manifest check."""
    if (
        load_spec.runner == "json_schema"
        and check.tolerance is not None
        and check.tolerance != 0.0
    ):
        raise ValueError(
            f"{label}: check {check.load!r} uses runner 'json_schema' and "
            f"requires tolerance 0.0, got {check.tolerance}"
        )


def validate_active_flow_check(
    load_spec: LoadSpec, check: EvalCheckSpec, *, label: str
) -> None:
    """Reject active checks that `run_eval_flow.sh --eval` cannot execute."""
    if check.gate == "off":
        return
    if load_spec.runner not in SUPPORTED_FLOW_RUNNERS:
        raise ValueError(
            f"{label}: check {check.load!r} uses runner "
            f"{load_spec.runner!r}, which run_eval_flow.sh --eval does not "
            "execute yet"
        )
    if SUPPORTED_FLOW_SUITES.get(load_spec.suite) != load_spec.runner:
        raise ValueError(
            f"{label}: check {check.load!r} uses suite {load_spec.suite!r}, "
            "which run_eval_flow.sh --eval does not support "
            f"(supported suites: {', '.join(sorted(SUPPORTED_FLOW_SUITES))})"
        )


def validate_load_files(load_spec: LoadSpec, contract: ContractPaths) -> None:
    """Validate repo-relative file references inside load params."""
    if load_spec.runner != "json_schema":
        return
    task_config = load_spec.params.get("task_config")
    if task_config is None:
        return
    resolved = _safe_rel_path(
        contract.repo_root,
        str(task_config),
        label=f"{load_spec.path}: params.task_config",
    )
    if not resolved.is_file():
        raise ValueError(
            f"{load_spec.path}: params.task_config not found: {task_config!r}"
        )


class StaleGoldenParamsError(ValueError):
    """Raised when a golden's `_meta.params` no longer matches its load."""


def _validate_eval_builtin(data: dict[str, Any], path: Path) -> None:
    allowed = {"schema_version", "id", "engine", "accelerator", "description", "checks"}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown eval field(s): {', '.join(unknown)}")
    if data.get("schema_version") != 1:
        raise ValueError(f"{path}: schema_version must be 1")
    for field in ("id", "engine"):
        val = data.get(field)
        if not isinstance(val, str) or not SAFE_ID_RE.match(val):
            raise ValueError(f"{path}: invalid {field} {val!r}")
    accel = data.get("accelerator")
    if accel is not None and (
        not isinstance(accel, str) or not ACCELERATOR_RE.match(accel)
    ):
        raise ValueError(f"{path}: invalid accelerator {accel!r}")
    checks = data.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError(f"{path}: checks must be a non-empty list")
    check_allowed = {"load", "golden", "gate", "tolerance"}
    for idx, check in enumerate(checks):
        if not isinstance(check, dict):
            raise ValueError(f"{path}: checks[{idx}] must be a mapping")
        extra = sorted(set(check) - check_allowed)
        if extra:
            raise ValueError(
                f"{path}: checks[{idx}] unknown field(s): {', '.join(extra)}"
            )
        load_id = check.get("load")
        if not isinstance(load_id, str) or not SAFE_ID_RE.match(load_id):
            raise ValueError(f"{path}: checks[{idx}].load is invalid: {load_id!r}")
        gate = check.get("gate")
        if gate not in VALID_GATES:
            raise ValueError(
                f"{path}: checks[{idx}].gate must be one of {sorted(VALID_GATES)}"
            )
        golden = check.get("golden")
        if golden is not None and not isinstance(golden, str):
            raise ValueError(f"{path}: checks[{idx}].golden must be a string or null")
        tol = check.get("tolerance")
        if tol is not None:
            if isinstance(tol, bool) or not isinstance(tol, (int, float)):
                raise ValueError(f"{path}: checks[{idx}].tolerance must be a number")
            if tol < 0.0 or tol > 1.0:
                raise ValueError(
                    f"{path}: checks[{idx}].tolerance must be in [0.0, 1.0]"
                )


def load_load_spec(
    path: Path,
    *,
    schemas_dir: Path | None = None,
    require_jsonschema: bool = False,
) -> LoadSpec:
    """Load and validate one `loads/<id>.yaml` file."""
    data = load_yaml_mapping(path)
    _validate_load_builtin(data, path)
    if schemas_dir is not None:
        _validate_with_jsonschema(
            data,
            schemas_dir / "load.schema.json",
            label=str(path),
            require_jsonschema=require_jsonschema,
        )
    if data["id"] != path.stem:
        raise ValueError(
            f"{path}: load id {data['id']!r} must match filename stem {path.stem!r}"
        )
    return LoadSpec(
        load_id=data["id"],
        kind=data["kind"],
        runner=data["runner"],
        suite=data["suite"],
        params=dict(data["params"]),
        path=path,
    )


def load_eval_manifest(
    path: Path,
    *,
    schemas_dir: Path | None = None,
    require_jsonschema: bool = False,
) -> EvalManifest:
    """Load and validate one `evals/<id>.yaml` file."""
    data = load_yaml_mapping(path)
    _validate_eval_builtin(data, path)
    if schemas_dir is not None:
        _validate_with_jsonschema(
            data,
            schemas_dir / "eval.schema.json",
            label=str(path),
            require_jsonschema=require_jsonschema,
        )
    if data["id"] != path.stem:
        raise ValueError(
            f"{path}: eval id {data['id']!r} must match filename stem {path.stem!r}"
        )
    checks: list[EvalCheckSpec] = []
    seen_loads: set[str] = set()
    for check in data["checks"]:
        load_id = check["load"]
        if load_id in seen_loads:
            raise ValueError(f"{path}: duplicate check load {load_id!r}")
        seen_loads.add(load_id)
        raw_tol = check.get("tolerance")
        checks.append(
            EvalCheckSpec(
                load=load_id,
                golden=check.get("golden"),
                gate=check["gate"],
                tolerance=float(raw_tol) if raw_tol is not None else None,
            )
        )
    return EvalManifest(
        eval_id=data["id"],
        engine=data["engine"],
        accelerator=data.get("accelerator"),
        checks=tuple(checks),
        path=path,
    )


def validate_gate_result(
    payload: dict[str, Any],
    *,
    schemas_dir: Path | None = None,
    require_jsonschema: bool = False,
) -> None:
    """Validate a `gate_result.json` payload against the contract schema."""
    if payload.get("schema_version") != 1:
        raise ValueError("gate_result.schema_version must be 1")
    if payload.get("verdict") not in VALID_VERDICTS:
        raise ValueError(f"invalid gate_result verdict: {payload.get('verdict')!r}")
    top_msg = payload.get("message")
    if top_msg is not None and not isinstance(top_msg, str):
        raise ValueError("gate_result.message must be a string or null")
    checks = payload.get("checks")
    if not isinstance(checks, list):
        raise ValueError("gate_result.checks must be a list")
    for idx, check in enumerate(checks):
        if check.get("status") not in VALID_CHECK_STATUSES:
            raise ValueError(
                f"gate_result.checks[{idx}].status invalid: {check.get('status')!r}"
            )
        if check.get("kind") not in VALID_LOAD_KINDS:
            raise ValueError(
                f"gate_result.checks[{idx}].kind invalid: {check.get('kind')!r}"
            )
        if check.get("runner") not in VALID_RUNNERS:
            raise ValueError(
                f"gate_result.checks[{idx}].runner invalid: {check.get('runner')!r}"
            )
        if check.get("gate") not in VALID_GATES:
            raise ValueError(
                f"gate_result.checks[{idx}].gate invalid: {check.get('gate')!r}"
            )
        for m_idx, metric in enumerate(check.get("metrics", [])):
            if metric.get("status") not in VALID_METRIC_STATUSES:
                raise ValueError(
                    f"gate_result.checks[{idx}].metrics[{m_idx}].status invalid"
                )
            if metric.get("direction") not in VALID_DIRECTIONS:
                raise ValueError(
                    f"gate_result.checks[{idx}].metrics[{m_idx}].direction invalid"
                )
    if schemas_dir is not None:
        _validate_with_jsonschema(
            payload,
            schemas_dir / "gate_result.schema.json",
            label="gate_result.json",
            require_jsonschema=require_jsonschema,
        )


def resolve_eval_path(eval_ref: str, contract: ContractPaths) -> Path:
    """Resolve an eval ID (`qwen3.5-35b-fp8-tp4-ep`) or path to its YAML file."""
    candidate = Path(eval_ref)
    if candidate.is_file():
        return candidate.resolve()
    rel_candidate = contract.repo_root / eval_ref
    if rel_candidate.is_file():
        return rel_candidate.resolve()
    if SAFE_ID_RE.match(eval_ref):
        by_id = contract.evals_dir / f"{eval_ref}.yaml"
        if by_id.is_file():
            return by_id.resolve()
    raise ValueError(
        f"evaluation manifest {eval_ref!r} not found under {contract.evals_dir}"
    )


def _require_engine(contract: ContractPaths, engine: str, *, label: str) -> None:
    """Raise unless `engine` has exactly one definition, YAML or legacy shell."""
    yaml_path = contract.engines_dir / f"{engine}.yaml"
    legacy_path = contract.legacy_configs_dir / f"{engine}.sh"
    if yaml_path.is_file() and legacy_path.is_file():
        raise ValueError(
            f"{label}: engine {engine!r} is defined by both {yaml_path} and "
            f"{legacy_path}; delete the .sh file"
        )
    if not yaml_path.is_file() and not legacy_path.is_file():
        raise ValueError(
            f"{label}: engine {engine!r} not found in {contract.engines_dir} or "
            f"{contract.legacy_configs_dir}"
        )


def render_engine(
    engine_id: str,
    *,
    eval_ref: str | None = None,
    serve_only: bool = False,
    repo_root: Path | None = None,
) -> str:
    """Render a YAML engine as the assignments a `configs/<id>.sh` makes.

    When `serve_only` is True, renders only the engine's serving settings
    without reading any evaluation manifest. Otherwise, the workload comes from
    `eval_ref` (`for_eval=True`), or by default from the evaluation named after
    the engine (`for_eval=False`, for `--config`).
    """
    if serve_only and eval_ref is not None:
        raise ValueError("render-engine: --serve-only cannot be combined with --eval")
    contract = load_contract(repo_root)
    engine_path = contract.engines_dir / f"{engine_id}.yaml"
    _require_engine(contract, engine_id, label=str(engine_path))
    if not engine_path.is_file():
        legacy_path = contract.legacy_configs_dir / f"{engine_id}.sh"
        raise ValueError(
            f"{engine_path}: engine {engine_id!r} uses legacy shell config "
            f"{legacy_path}, not a YAML engine"
        )
    engine = engine_config.parse_engine(
        load_yaml_mapping(engine_path),
        engine_path,
        contract.schemas_dir / "engine.schema.json",
    )
    if serve_only:
        return engine_config.render_shell(engine)
    manifest = load_eval_manifest(
        resolve_eval_path(eval_ref or engine_id, contract),
        schemas_dir=contract.schemas_dir,
    )
    checks = [
        (
            check,
            load_load_spec(
                contract.loads_dir / f"{check.load}.yaml",
                schemas_dir=contract.schemas_dir,
            ),
        )
        for check in manifest.checks
        if check.gate != "off"
    ]
    return engine_config.render_shell(
        engine, manifest, checks, for_eval=eval_ref is not None
    )


def resolve_eval_manifest(
    eval_ref: str,
    *,
    repo_root: Path | None = None,
    require_jsonschema: bool = False,
) -> dict[str, Any]:
    """Resolve one eval manifest into concrete engine and suite selections."""
    contract = load_contract(repo_root)
    manifest_path = resolve_eval_path(eval_ref, contract)
    manifest = load_eval_manifest(
        manifest_path,
        schemas_dir=contract.schemas_dir,
        require_jsonschema=require_jsonschema,
    )
    _require_engine(contract, manifest.engine, label=str(manifest_path))

    eval_suites: list[str] = []
    perf_suites: list[str] = []
    load_params: dict[str, dict[str, Any]] = {}
    for check in manifest.checks:
        load_path = contract.loads_dir / f"{check.load}.yaml"
        if not load_path.is_file():
            raise ValueError(
                f"{manifest_path}: referenced load {check.load!r} "
                f"missing at {load_path}"
            )
        load_spec = load_load_spec(
            load_path,
            schemas_dir=contract.schemas_dir,
            require_jsonschema=require_jsonschema,
        )
        validate_load_files(load_spec, contract)
        validate_check_tolerance(load_spec, check, label=str(manifest_path))
        if check.gate == "off":
            continue
        validate_active_flow_check(load_spec, check, label=str(manifest_path))
        if load_spec.suite in load_params:
            raise ValueError(
                f"{manifest_path}: multiple active checks target suite "
                f"{load_spec.suite!r}"
            )
        load_params[load_spec.suite] = dict(load_spec.params)
        if load_spec.kind == "accuracy":
            eval_suites.append(load_spec.suite)
        else:
            perf_suites.append(load_spec.suite)

    if perf_suites and manifest.accelerator is None:
        raise ValueError(
            f"{manifest_path}: manifest with active perf check(s) must specify "
            "'accelerator'"
        )

    return {
        "eval_id": manifest.eval_id,
        "manifest_path": str(manifest_path.relative_to(contract.repo_root)),
        "engine": manifest.engine,
        "accelerator": manifest.accelerator,
        "eval_suites": ",".join(eval_suites) if eval_suites else "none",
        "perf_suites": ",".join(perf_suites) if perf_suites else "none",
        "has_active_perf_check": bool(perf_suites),
        "load_params": load_params,
    }


def _golden_name_for_config(manifest: EvalManifest, load_spec: LoadSpec) -> str | None:
    """The golden `--config` compares this load with, under `baselines_dir`."""
    if load_spec.runner == "json_schema":
        return "eval/json_schema.pass_rule.baseline.json"
    if load_spec.kind == "accuracy":
        return f"eval/{manifest.engine}.{load_spec.suite}{BASELINE_SUFFIX}"
    if load_spec.runner == "bench_serve" and manifest.accelerator is not None:
        return f"perf/{manifest.accelerator}/{manifest.engine}{BASELINE_SUFFIX}"
    return None


def _display_rel_path(path: Path, repo_root: Path) -> str:
    """Format `path` relative to `repo_root` so host paths never leak."""
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return path.name


def resolve_golden_path(
    contract: ContractPaths, manifest: EvalManifest, load_spec: LoadSpec, golden: str
) -> Path:
    """Resolve a manifest's golden path, which the freeze check must also see."""
    manifest_label = _display_rel_path(manifest.path, contract.repo_root)
    golden_path = _safe_rel_path(
        contract.repo_root, golden, label=f"{manifest_label}: golden"
    )
    if not golden_path.is_relative_to(contract.baselines_dir):
        raise ValueError(
            f"{manifest_label}: golden {golden!r} must live under "
            f"{contract.baselines_dir.relative_to(contract.repo_root)}"
        )
    if not golden_path.name.endswith(BASELINE_SUFFIX):
        raise ValueError(
            f"{manifest_label}: golden {golden!r} must end in {BASELINE_SUFFIX}"
        )
    # `--config <engine>` runs the default evaluation but finds its goldens by
    # name, so another name would gate the two entry points differently.
    if manifest.eval_id == manifest.engine:
        expected = _golden_name_for_config(manifest, load_spec)
        if expected and golden_path != contract.baselines_dir / expected:
            raise ValueError(
                f"{manifest_label}: the default evaluation must name golden "
                f"{expected!r}, which --config uses, got {golden!r}"
            )
    return golden_path


def validate_golden_meta(
    data: dict[str, Any],
    *,
    label: str,
    manifest: EvalManifest,
    load_spec: LoadSpec,
    repo_root: Path | None = None,
) -> None:
    """Validate a golden JSON object's `_meta` block against manifest and load."""
    meta = data.get("_meta")
    if meta is None and load_spec.runner == "json_schema":
        return  # One fixed pass rule, shared by every engine.
    if not isinstance(meta, dict):
        raise ValueError(f"{label}: _meta must be a JSON object")
    if meta.get("schema_version") != 1:
        raise ValueError(f"{label}: _meta.schema_version must be 1")
    if meta.get("engine") != manifest.engine:
        raise ValueError(
            f"{label}: _meta.engine={meta.get('engine')!r} does not match "
            f"manifest engine {manifest.engine!r}"
        )
    if meta.get("load") != load_spec.load_id:
        raise ValueError(
            f"{label}: _meta.load={meta.get('load')!r} does not match "
            f"manifest check load {load_spec.load_id!r}"
        )
    runs = meta.get("runs", 1)
    if type(runs) is not int or runs < 1:
        raise ValueError(f"{label}: _meta.runs must be a positive integer")
    # Accuracy does not depend on the chip, so evaluations on different chips
    # may share one accuracy golden.
    if (
        load_spec.kind == "perf"
        and manifest.accelerator is not None
        and meta.get("accelerator") != manifest.accelerator
    ):
        raise ValueError(
            f"{label}: _meta.accelerator={meta.get('accelerator')!r} "
            f"does not match manifest accelerator {manifest.accelerator!r}"
        )
    if not baseline_policy._json_equal(meta.get("params"), load_spec.params):
        load_ref = (
            _display_rel_path(load_spec.path, repo_root)
            if repo_root is not None
            else f"load {load_spec.load_id!r}"
        )
        raise StaleGoldenParamsError(
            f"{label}: _meta.params={meta.get('params')!r} does not match "
            f"params {load_spec.params!r} of {load_ref}; calibrate the golden "
            "again after a load changes"
        )


def _validate_golden_meta(
    golden_path: Path, manifest: EvalManifest, load_spec: LoadSpec
) -> None:
    data = baseline_policy.load_json_object(golden_path, label="golden")
    if not baseline_policy.gated_entries(data):
        raise ValueError(f"{golden_path}: golden baseline has no gated entries")
    validate_golden_meta(
        data, label=str(golden_path), manifest=manifest, load_spec=load_spec
    )


def validate_repo(
    repo_root: Path | None = None, *, require_jsonschema: bool = False
) -> list[str]:
    """Validate all manifests under `repo_root`; return list of error strings."""
    errors: list[str] = []
    try:
        contract = load_contract(repo_root)
    except ValueError as exc:
        return [str(exc)]

    loads: dict[str, LoadSpec] = {}
    if contract.loads_dir.is_dir():
        for path in sorted(contract.loads_dir.glob("*.yaml")):
            try:
                spec = load_load_spec(
                    path,
                    schemas_dir=contract.schemas_dir,
                    require_jsonschema=require_jsonschema,
                )
                validate_load_files(spec, contract)
                loads[spec.load_id] = spec
            except ValueError as exc:
                errors.append(str(exc))

    # Rendering checks the engine, its default evaluation, and that no legacy
    # configs/<id>.sh remains, which is what `--config <id>` needs at run time.
    for path in sorted(contract.engines_dir.glob("*.yaml")):
        try:
            render_engine(path.stem, repo_root=contract.repo_root)
        except ValueError as exc:
            errors.append(str(exc))

    if contract.evals_dir.is_dir():
        for path in sorted(contract.evals_dir.glob("*.yaml")):
            try:
                manifest = load_eval_manifest(
                    path,
                    schemas_dir=contract.schemas_dir,
                    require_jsonschema=require_jsonschema,
                )
            except ValueError as exc:
                errors.append(str(exc))
                continue

            try:
                _require_engine(contract, manifest.engine, label=str(path))
            except ValueError as exc:
                errors.append(str(exc))

            active_suites: set[str] = set()
            has_active_perf = False
            for check in manifest.checks:
                if check.load not in loads:
                    errors.append(
                        f"{path}: load {check.load!r} not found under "
                        f"{contract.loads_dir}"
                    )
                    continue
                else:
                    try:
                        validate_check_tolerance(
                            loads[check.load], check, label=str(path)
                        )
                        validate_active_flow_check(
                            loads[check.load], check, label=str(path)
                        )
                    except ValueError as exc:
                        errors.append(str(exc))
                    if check.gate != "off":
                        if loads[check.load].kind == "perf":
                            has_active_perf = True
                        suite_name = loads[check.load].suite
                        if suite_name in active_suites:
                            errors.append(
                                f"{path}: multiple active checks target suite "
                                f"{suite_name!r}"
                            )
                        active_suites.add(suite_name)
                if check.gate in ("required", "advisory") and not check.golden:
                    errors.append(
                        f"{path}: check {check.load!r} with gate={check.gate!r} "
                        "must specify a golden baseline path"
                    )
                if check.golden is not None:
                    try:
                        golden_path = resolve_golden_path(
                            contract, manifest, loads[check.load], check.golden
                        )
                        if not golden_path.is_file():
                            raise ValueError(
                                f"{path}: golden file not found: {check.golden}"
                            )
                        _validate_golden_meta(golden_path, manifest, loads[check.load])
                    except ValueError as exc:
                        errors.append(str(exc))

            if has_active_perf and manifest.accelerator is None:
                errors.append(
                    f"{path}: manifest with active perf check(s) must specify "
                    "'accelerator'"
                )

            if (
                manifest.eval_id != manifest.engine
                and (contract.engines_dir / f"{manifest.engine}.yaml").is_file()
                and not (
                    contract.legacy_configs_dir / f"{manifest.engine}.sh"
                ).is_file()
                and all(
                    check.load in loads
                    for check in manifest.checks
                    if check.gate != "off"
                )
            ):
                try:
                    render_engine(
                        manifest.engine,
                        eval_ref=manifest.eval_id,
                        repo_root=contract.repo_root,
                    )
                except ValueError as exc:
                    errors.append(str(exc))

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    validate_p = subparsers.add_parser("validate", help="Validate all repo manifests.")
    validate_p.add_argument("--repo-root", type=Path, default=None)
    validate_p.add_argument("--require-jsonschema", action="store_true")

    resolve_p = subparsers.add_parser(
        "resolve", help="Resolve one eval manifest for run_eval_flow.sh."
    )
    resolve_p.add_argument("--eval", dest="eval_ref", required=True)
    resolve_p.add_argument("--repo-root", type=Path, default=None)
    resolve_p.add_argument("--require-jsonschema", action="store_true")

    render_p = subparsers.add_parser(
        "render-engine", help="Print a YAML engine as shell assignments."
    )
    render_p.add_argument("--engine", required=True)
    render_p.add_argument("--eval", dest="eval_ref", default=None)
    render_p.add_argument(
        "--serve-only",
        action="store_true",
        help="Render only engine serving settings without reading an eval manifest.",
    )
    render_p.add_argument("--repo-root", type=Path, default=None)

    subparsers.add_parser(
        "detect-chip",
        help="Detect normalized host TPU chip (prints TPU_CHIP=<chip> if found).",
    )

    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--require-jsonschema", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "detect-chip":
        try:
            chip = detect_accelerator()
        except (ValueError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if chip is not None:
            print(f"TPU_CHIP={chip}")
        return 0
    if args.command == "render-engine":
        try:
            rendered = render_engine(
                args.engine,
                eval_ref=args.eval_ref,
                serve_only=args.serve_only,
                repo_root=args.repo_root,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(rendered, end="")
        return 0
    if args.command == "resolve":
        try:
            resolved = resolve_eval_manifest(
                args.eval_ref,
                repo_root=args.repo_root,
                require_jsonschema=args.require_jsonschema,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(resolved, sort_keys=True))
        return 0

    errors = validate_repo(args.repo_root, require_jsonschema=args.require_jsonschema)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("PASS: all evaluation manifests, schemas, and golden references are valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
