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
- Validates `loads/*.yaml`, co-located
  `<root>/<model>/validation/{engines,evals}/*.yaml` and
  `upstream/<family>/validation/{engines,evals}/*.yaml`, and `gate_result.json`
  against the JSON Schemas under `schema/`.
- Enforces a single source of truth: every referenced engine exists as either a
  model-local YAML engine (`<model>/validation/engines/<id>.yaml`) or legacy
  `configs/<id>.sh` (never both, and never duplicated across roots), every
  referenced load and golden file exists, every golden's `_meta` block matches
  the manifest and the load's parameters, and no stray
  `validation/{evals,engines,baselines}/` files exist outside declared roots.
- Rejects cloud-storage and internal-only URI literals inside public manifests.

Usage:
    validate_evals.py [--repo-root <dir>] [--require-jsonschema]
    validate_evals.py resolve --eval <eval_id_or_path> [--repo-root <dir>]
    validate_evals.py lookup-engine --engine <id> [--repo-root <dir>]
    validate_evals.py list-engines [--repo-root <dir>]
    validate_evals.py render-engine --engine <id>
        [--eval <eval_id_or_path> | --serve-only] [--repo-root <dir>]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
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
from check_baseline_updates import (  # noqa: E402
    BASELINE_SUFFIX,
    is_baseline_path,
)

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
VALID_GATES = frozenset({"required", "off"})
VALID_VERDICTS = frozenset({"PASS", "FAIL", "ERROR"})
MAX_ACCURACY_TOLERANCE = 0.03
MAX_PERF_TOLERANCE = 0.20
VALIDATION_MANAGED_SUBDIRS = frozenset({"evals", "engines", "baselines"})
_WALK_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "benchmark_runs",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)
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
    model_roots: tuple[Path, ...]
    model_validation_subdir: str
    upstream_root: Path
    loads_dir: Path
    legacy_configs_dir: Path
    baselines_dir: Path
    schemas_dir: Path
    entry_point: Path
    comparator: Path
    validator: Path
    gate_result_file: str


@dataclasses.dataclass(frozen=True)
class ValidationIndex:
    """Multi-root index of declared validation dirs, evals, and engines."""

    validation_dirs: tuple[Path, ...]
    eval_paths: dict[str, Path]
    engine_paths: dict[str, Path]
    legacy_engine_paths: dict[str, Path]
    duplicate_eval_errors: tuple[str, ...]
    duplicate_engine_errors: tuple[str, ...]


class _EngineNotFoundError(ValueError):
    """Raised when an engine ID does not exist in YAML roots or legacy configs."""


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
    defaults: dict[str, Any] = {
        "schema_version": 1,
        "manifest_root": "scripts/vllm/benchmarking",
        "model_roots": [
            "src/vllm_torchtpu/models",
            "src/vllm_torchtpu/models/vllm",
        ],
        "model_validation_subdir": "validation",
        "upstream_root": "scripts/vllm/benchmarking/upstream",
        "loads_dir": "scripts/vllm/benchmarking/loads",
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

    raw_model_roots = merged["model_roots"]
    if (
        not isinstance(raw_model_roots, list)
        or not raw_model_roots
        or not all(isinstance(item, str) for item in raw_model_roots)
    ):
        raise ValueError("model_roots must be a non-empty list of POSIX relative paths")
    resolved_model_roots: list[Path] = []
    seen_model_roots: set[Path] = set()
    for item in raw_model_roots:
        resolved = _safe_rel_path(root, item, label="model_roots")
        if resolved in seen_model_roots:
            raise ValueError(f"duplicate entry in model_roots: {item!r}")
        seen_model_roots.add(resolved)
        resolved_model_roots.append(resolved)

    val_subdir = merged["model_validation_subdir"]
    if (
        not isinstance(val_subdir, str)
        or not val_subdir
        or "/" in val_subdir
        or "\\" in val_subdir
        or val_subdir in (".", "..")
        or not SAFE_ID_RE.match(val_subdir)
    ):
        raise ValueError(
            f"model_validation_subdir must be a plain directory name, "
            f"got {val_subdir!r}"
        )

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
        model_roots=tuple(resolved_model_roots),
        model_validation_subdir=val_subdir,
        upstream_root=_safe_rel_path(
            root, str(merged["upstream_root"]), label="upstream_root"
        ),
        loads_dir=_safe_rel_path(root, str(merged["loads_dir"]), label="loads_dir"),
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


def is_declared_validation_dir(vdir: Path, contract: ContractPaths) -> bool:
    """Return True iff `vdir` is a declared model or upstream validation dir."""
    resolved = vdir.resolve()
    if resolved.name != contract.model_validation_subdir:
        return False
    scope_dir = resolved.parent
    model_root_set = frozenset(r.resolve() for r in contract.model_roots)
    upstream_resolved = contract.upstream_root.resolve()
    if scope_dir in model_root_set or scope_dir == upstream_resolved:
        return False
    parent = scope_dir.parent
    return parent in model_root_set or parent == upstream_resolved


def iter_declared_validation_dirs(contract: ContractPaths) -> tuple[Path, ...]:
    """Discover all declared model and upstream validation directories."""
    model_root_set = frozenset(r.resolve() for r in contract.model_roots)
    upstream_resolved = contract.upstream_root.resolve()
    found: list[Path] = []
    seen: set[Path] = set()

    for root in (*contract.model_roots, upstream_resolved):
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name in _WALK_SKIP_DIRS:
                continue
            child_resolved = child.resolve()
            if child_resolved in model_root_set or child_resolved == upstream_resolved:
                continue
            vdir = (child_resolved / contract.model_validation_subdir).resolve()
            if (
                vdir.is_dir()
                and vdir not in seen
                and is_declared_validation_dir(vdir, contract)
            ):
                seen.add(vdir)
                found.append(vdir)
    return tuple(found)


def manifest_validation_dir(
    manifest_path: Path, contract: ContractPaths
) -> Path | None:
    """Return the declared validation directory containing `manifest_path`, or None."""
    resolved = manifest_path.resolve()
    if resolved.parent.name != "evals":
        return None
    vdir = resolved.parent.parent
    if is_declared_validation_dir(vdir, contract):
        return vdir
    return None


def engine_validation_dir(engine_path: Path, contract: ContractPaths) -> Path | None:
    """Return the declared validation directory containing `engine_path`, or None."""
    resolved = engine_path.resolve()
    if resolved.parent.name != "engines":
        return None
    vdir = resolved.parent.parent
    if is_declared_validation_dir(vdir, contract):
        return vdir
    return None


def build_validation_index(contract: ContractPaths) -> ValidationIndex:
    """Build the multi-root bare-ID index of declared evals and engines."""
    vdirs = iter_declared_validation_dirs(contract)
    eval_sources: dict[str, list[Path]] = {}
    engine_sources: dict[str, list[Path]] = {}
    for vdir in vdirs:
        evals_dir = vdir / "evals"
        if evals_dir.is_dir():
            for path in sorted(evals_dir.glob("*.yaml")):
                if path.is_file():
                    eval_sources.setdefault(path.stem, []).append(path.resolve())
        engines_dir = vdir / "engines"
        if engines_dir.is_dir():
            for path in sorted(engines_dir.glob("*.yaml")):
                if path.is_file():
                    engine_sources.setdefault(path.stem, []).append(path.resolve())

    legacy_engine_paths: dict[str, Path] = {}
    if contract.legacy_configs_dir.is_dir():
        for path in sorted(contract.legacy_configs_dir.glob("*.sh")):
            if path.is_file():
                legacy_engine_paths[path.stem] = path.resolve()

    eval_paths: dict[str, Path] = {}
    dup_eval_errors: list[str] = []
    for eval_id, paths in sorted(eval_sources.items()):
        if len(paths) > 1:
            rels = ", ".join(
                _display_rel_path(path, contract.repo_root) for path in paths
            )
            dup_eval_errors.append(
                f"duplicate eval id {eval_id!r} found across roots: {rels}"
            )
        else:
            eval_paths[eval_id] = paths[0]

    engine_paths: dict[str, Path] = {}
    dup_engine_errors: list[str] = []
    for engine_id, paths in sorted(engine_sources.items()):
        if len(paths) > 1:
            rels = ", ".join(
                _display_rel_path(path, contract.repo_root) for path in paths
            )
            dup_engine_errors.append(
                f"duplicate engine id {engine_id!r} found across roots: {rels}"
            )
        else:
            engine_paths[engine_id] = paths[0]
        if engine_id in legacy_engine_paths:
            yaml_rel = _display_rel_path(paths[0], contract.repo_root)
            legacy_rel = _display_rel_path(
                legacy_engine_paths[engine_id], contract.repo_root
            )
            dup_engine_errors.append(
                f"engine {engine_id!r} is defined by both {yaml_rel} and "
                f"{legacy_rel}; delete the .sh file"
            )

    return ValidationIndex(
        validation_dirs=vdirs,
        eval_paths=eval_paths,
        engine_paths=engine_paths,
        legacy_engine_paths=legacy_engine_paths,
        duplicate_eval_errors=tuple(dup_eval_errors),
        duplicate_engine_errors=tuple(dup_engine_errors),
    )


def find_undeclared_validation_files(contract: ContractPaths) -> list[str]:
    """Return errors for validation/{evals,engines,baselines}/ outside roots."""
    errors: list[str] = []
    repo_root = contract.repo_root.resolve()
    val_name = contract.model_validation_subdir

    for legacy_sub in ("evals", "engines"):
        legacy_dir = (contract.manifest_root / legacy_sub).resolve()
        if legacy_dir.is_dir():
            for path in sorted(legacy_dir.rglob("*")):
                if path.is_file():
                    errors.append(
                        f"{_display_rel_path(path, repo_root)}: legacy central "
                        f"{legacy_sub} directory is removed; move under a declared "
                        f"<root>/<model>/{val_name}/{legacy_sub}/ directory"
                    )

    for dirpath_str, dirnames, _filenames in os.walk(repo_root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _WALK_SKIP_DIRS and not d.endswith(".egg-info")
        )
        dirpath = Path(dirpath_str)
        if dirpath.name != val_name:
            continue
        declared = is_declared_validation_dir(dirpath, contract)
        for sub in sorted(VALIDATION_MANAGED_SUBDIRS):
            sub_dir = dirpath / sub
            if not sub_dir.is_dir():
                continue
            if not declared:
                for path in sorted(sub_dir.rglob("*")):
                    if path.is_file():
                        errors.append(
                            f"{_display_rel_path(path, repo_root)}: file under "
                            f"'{val_name}/{sub}/' is outside declared "
                            "model_roots and upstream_root"
                        )
            elif sub in ("evals", "engines"):
                for path in sorted(sub_dir.rglob("*")):
                    if not path.is_file():
                        continue
                    if path.parent != sub_dir or path.suffix != ".yaml":
                        errors.append(
                            f"{_display_rel_path(path, repo_root)}: files "
                            f"under '{val_name}/{sub}/' must be direct '*.yaml' files"
                        )
    return errors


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
    """Enforce runner- and kind-specific tolerance caps on one manifest check."""
    if check.tolerance is None:
        return
    if not math.isfinite(check.tolerance) or check.tolerance < 0.0:
        raise ValueError(
            f"{label}: check {check.load!r} has invalid tolerance {check.tolerance!r}"
        )
    if load_spec.runner == "json_schema":
        if check.tolerance != 0.0:
            raise ValueError(
                f"{label}: check {check.load!r} uses runner 'json_schema' and "
                f"requires tolerance 0.0, got {check.tolerance}"
            )
        return
    if load_spec.kind == "accuracy" and check.tolerance > MAX_ACCURACY_TOLERANCE:
        raise ValueError(
            f"{label}: check {check.load!r} accuracy tolerance "
            f"{check.tolerance} exceeds maximum {MAX_ACCURACY_TOLERANCE}"
        )
    if load_spec.kind == "perf" and check.tolerance > MAX_PERF_TOLERANCE:
        raise ValueError(
            f"{label}: check {check.load!r} perf tolerance "
            f"{check.tolerance} exceeds maximum {MAX_PERF_TOLERANCE}"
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
    has_required = False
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
        if gate == "required":
            has_required = True
            if not isinstance(golden, str) or not golden.strip():
                raise ValueError(
                    f"{path}: checks[{idx}] with gate='required' must specify "
                    "a non-empty golden baseline path"
                )
        tol = check.get("tolerance")
        if tol is not None:
            if (
                isinstance(tol, bool)
                or not isinstance(tol, (int, float))
                or not math.isfinite(tol)
            ):
                raise ValueError(f"{path}: checks[{idx}].tolerance must be a number")
            if tol < 0.0 or tol > 1.0:
                raise ValueError(
                    f"{path}: checks[{idx}].tolerance must be in [0.0, 1.0]"
                )
    if not has_required:
        raise ValueError(
            f"{path}: checks must include at least one check with gate='required'"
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
    if payload.get("verdict") != "ERROR" and not any(
        isinstance(check, dict) and check.get("gate") == "required" for check in checks
    ):
        raise ValueError(
            "gate_result with non-ERROR verdict must include at least one "
            "required check"
        )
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
    index = build_validation_index(contract)
    candidate = Path(eval_ref)
    matched: Path | None = None
    if candidate.is_absolute() and candidate.is_file():
        matched = candidate.resolve()
    else:
        rel_candidate = contract.repo_root / eval_ref
        if rel_candidate.is_file():
            matched = rel_candidate.resolve()
        elif candidate.is_file():
            matched = candidate.resolve()

    if matched is not None:
        if manifest_validation_dir(matched, contract) is None:
            raise ValueError(
                f"evaluation manifest "
                f"{_display_rel_path(matched, contract.repo_root)!r} must live "
                f"under a declared <root>/<model>/"
                f"{contract.model_validation_subdir}/evals/ directory"
            )
        for err in index.duplicate_eval_errors:
            if f"duplicate eval id {matched.stem!r}" in err:
                raise ValueError(err)
        return matched

    if SAFE_ID_RE.match(eval_ref):
        for err in index.duplicate_eval_errors:
            if f"duplicate eval id {eval_ref!r}" in err:
                raise ValueError(err)
        by_id = index.eval_paths.get(eval_ref)
        if by_id is not None:
            return by_id

    searched = ", ".join(
        _display_rel_path(root, contract.repo_root)
        for root in (*contract.model_roots, contract.upstream_root)
    )
    raise ValueError(
        f"evaluation manifest {eval_ref!r} not found under declared roots ({searched})"
    )


def resolve_engine(
    contract: ContractPaths,
    engine_id: str,
    *,
    label: str,
    manifest_path: Path | None = None,
    index: ValidationIndex | None = None,
) -> tuple[str, Path]:
    """Resolve `engine_id` to `('yaml' | 'legacy', path)` across all roots."""
    if not SAFE_ID_RE.match(engine_id):
        raise _EngineNotFoundError(f"{label}: invalid engine id {engine_id!r}")
    idx = index if index is not None else build_validation_index(contract)
    for err in idx.duplicate_engine_errors:
        if (
            f"engine id {engine_id!r}" in err
            or f"engine {engine_id!r} is defined by both" in err
        ):
            raise ValueError(f"{label}: {err}")
    yaml_path = idx.engine_paths.get(engine_id)
    if yaml_path is not None:
        if manifest_path is not None:
            m_vdir = manifest_validation_dir(manifest_path, contract)
            e_vdir = engine_validation_dir(yaml_path, contract)
            if m_vdir is not None and e_vdir is not None and m_vdir != e_vdir:
                raise ValueError(
                    f"{label}: engine {engine_id!r} lives under "
                    f"{_display_rel_path(e_vdir, contract.repo_root)}, not "
                    f"model-local {_display_rel_path(m_vdir, contract.repo_root)}"
                )
        return ("yaml", yaml_path)
    legacy_path = idx.legacy_engine_paths.get(engine_id)
    if legacy_path is not None:
        return ("legacy", legacy_path)
    searched = ", ".join(
        _display_rel_path(root, contract.repo_root)
        for root in (*contract.model_roots, contract.upstream_root)
    )
    raise _EngineNotFoundError(
        f"{label}: engine {engine_id!r} not found under declared roots "
        f"({searched}) or {contract.legacy_configs_dir}"
    )


def _require_engine(
    contract: ContractPaths,
    engine: str,
    *,
    label: str,
    manifest_path: Path | None = None,
    index: ValidationIndex | None = None,
) -> tuple[str, Path]:
    """Raise unless `engine` has exactly one valid definition."""
    return resolve_engine(
        contract,
        engine,
        label=label,
        manifest_path=manifest_path,
        index=index,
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
    index = build_validation_index(contract)
    kind, engine_path = resolve_engine(
        contract,
        engine_id,
        label=f"engine {engine_id!r}",
        index=index,
    )
    if kind != "yaml":
        raise ValueError(
            f"engine {engine_id!r} uses legacy shell config "
            f"{engine_path}, not a YAML engine"
        )
    engine = engine_config.parse_engine(
        load_yaml_mapping(engine_path),
        engine_path,
        contract.schemas_dir / "engine.schema.json",
    )
    if serve_only:
        return engine_config.render_shell(engine)
    manifest_path = resolve_eval_path(eval_ref or engine_id, contract)
    e_vdir = engine_validation_dir(engine_path, contract)
    m_vdir = manifest_validation_dir(manifest_path, contract)
    if e_vdir is not None and m_vdir is not None and e_vdir != m_vdir:
        raise ValueError(
            f"{manifest_path}: engine {engine_id!r} lives under "
            f"{_display_rel_path(e_vdir, contract.repo_root)}, not "
            f"model-local {_display_rel_path(m_vdir, contract.repo_root)}"
        )
    manifest = load_eval_manifest(
        manifest_path,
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
    _require_engine(
        contract, manifest.engine, label=str(manifest_path), manifest_path=manifest_path
    )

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


def allowed_golden_roots(
    contract: ContractPaths, manifest: EvalManifest
) -> tuple[Path, ...]:
    """Return allowed golden roots for `manifest`: model-local + canonical."""
    roots: list[Path] = [contract.baselines_dir.resolve()]
    vdir = manifest_validation_dir(manifest.path, contract)
    if vdir is not None:
        roots.insert(0, (vdir / "baselines").resolve())
    return tuple(roots)


def resolve_golden_path(
    contract: ContractPaths, manifest: EvalManifest, load_spec: LoadSpec, golden: str
) -> Path:
    """Resolve a manifest's golden path under its model-local or canonical root."""
    manifest_label = _display_rel_path(manifest.path, contract.repo_root)
    golden_path = _safe_rel_path(
        contract.repo_root, golden, label=f"{manifest_label}: golden"
    )
    allowed_roots = allowed_golden_roots(contract, manifest)
    if not any(golden_path.is_relative_to(root) for root in allowed_roots):
        allowed_labels = ", ".join(
            _display_rel_path(root, contract.repo_root) for root in allowed_roots
        )
        raise ValueError(
            f"{manifest_label}: golden {golden!r} must live under one of: "
            f"{allowed_labels}"
        )
    if not is_baseline_path(golden_path.name):
        raise ValueError(
            f"{manifest_label}: golden {golden!r} must end in {BASELINE_SUFFIX} "
            "with a non-empty stem"
        )
    # Legacy `--config <engine>` finds its goldens by canonical name under
    # baselines_dir (co-located validation/baselines/ goldens are gated by
    # `--eval` only). Reject another name in baselines_dir or a co-located
    # golden shadowing an existing legacy baseline so the two entry points
    # cannot silently gate on different files.
    if manifest.eval_id == manifest.engine:
        expected = _golden_name_for_config(manifest, load_spec)
        if expected:
            canonical_expected = contract.baselines_dir / expected
            if golden_path.is_relative_to(contract.baselines_dir):
                if golden_path != canonical_expected:
                    raise ValueError(
                        f"{manifest_label}: the default evaluation must name golden "
                        f"{expected!r}, which --config uses, got {golden!r}"
                    )
            elif canonical_expected.is_file():
                raise ValueError(
                    f"{manifest_label}: the default evaluation must name golden "
                    f"{expected!r}, which --config uses (legacy baseline exists), "
                    f"got {golden!r}"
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

    errors.extend(find_undeclared_validation_files(contract))
    index = build_validation_index(contract)
    errors.extend(index.duplicate_eval_errors)
    errors.extend(index.duplicate_engine_errors)

    # Rendering checks each unique YAML engine, its default evaluation, and that
    # no legacy configs/<id>.sh remains, which is what `--config <id>` needs.
    for engine_id in sorted(index.engine_paths):
        if engine_id in index.legacy_engine_paths:
            continue
        try:
            render_engine(engine_id, repo_root=contract.repo_root)
        except ValueError as exc:
            errors.append(str(exc))

    manifest_files: list[Path] = []
    for vdir in index.validation_dirs:
        evals_dir = vdir / "evals"
        if evals_dir.is_dir():
            manifest_files.extend(
                p for p in sorted(evals_dir.glob("*.yaml")) if p.is_file()
            )

    for path in manifest_files:
        try:
            manifest = load_eval_manifest(
                path,
                schemas_dir=contract.schemas_dir,
                require_jsonschema=require_jsonschema,
            )
        except ValueError as exc:
            errors.append(str(exc))
            continue

        engine_kind: str | None = None
        try:
            engine_kind, _ = _require_engine(
                contract,
                manifest.engine,
                label=str(path),
                manifest_path=path,
                index=index,
            )
        except ValueError as exc:
            errors.append(str(exc))

        active_suites: set[str] = set()
        has_active_perf = False
        for check in manifest.checks:
            if check.load not in loads:
                errors.append(
                    f"{path}: load {check.load!r} not found under {contract.loads_dir}"
                )
                continue
            try:
                validate_check_tolerance(loads[check.load], check, label=str(path))
                validate_active_flow_check(loads[check.load], check, label=str(path))
            except ValueError as exc:
                errors.append(str(exc))
            if check.gate != "off":
                if loads[check.load].kind == "perf":
                    has_active_perf = True
                suite_name = loads[check.load].suite
                if suite_name in active_suites:
                    errors.append(
                        f"{path}: multiple active checks target suite {suite_name!r}"
                    )
                active_suites.add(suite_name)
            if check.gate == "required" and not check.golden:
                errors.append(
                    f"{path}: check {check.load!r} with gate='required' "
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
                f"{path}: manifest with active perf check(s) must specify 'accelerator'"
            )

        if (
            manifest.eval_id != manifest.engine
            and engine_kind == "yaml"
            and all(
                check.load in loads for check in manifest.checks if check.gate != "off"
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

    lookup_p = subparsers.add_parser(
        "lookup-engine",
        help="Look up an engine ID across declared roots and legacy configs.",
    )
    lookup_p.add_argument("--engine", required=True)
    lookup_p.add_argument("--repo-root", type=Path, default=None)

    list_p = subparsers.add_parser(
        "list-engines",
        help="List all declared YAML and legacy engine IDs.",
    )
    list_p.add_argument("--repo-root", type=Path, default=None)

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
    if args.command == "lookup-engine":
        try:
            contract = load_contract(args.repo_root)
            kind, engine_path = resolve_engine(
                contract, args.engine, label=f"engine {args.engine!r}"
            )
        except _EngineNotFoundError:
            return 1
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"{kind}\t{_display_rel_path(engine_path, contract.repo_root)}")
        return 0
    if args.command == "list-engines":
        try:
            contract = load_contract(args.repo_root)
            index = build_validation_index(contract)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        for name in sorted(
            index.engine_paths.keys() | index.legacy_engine_paths.keys()
        ):
            print(name)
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
