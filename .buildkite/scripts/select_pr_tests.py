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
"""Diff-aware PR test selection: which PR TPU steps a change needs.

The rules live in .buildkite/ci_paths.yaml. A caller passes the files a change
touches and gets back the selectable PR TPU steps the change needs (a
`Selection`). The rules read the checked-out tree, so run it from the
checkout of the change.

From the command line, give the changed files, or the base the checked-out
HEAD branched from:

    python3 .buildkite/scripts/select_pr_tests.py FILE...
    python3 .buildkite/scripts/select_pr_tests.py --base origin/main

Add `--json` for one machine-readable JSON object instead of text.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, MutableSequence, Sequence
from dataclasses import dataclass
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ".buildkite/ci_paths.yaml"
_CONFIG_KEYS = frozenset({"selectable_steps", "cpu_only", "integration_scripts"})

# off: select nothing. shadow: record what would be skipped, skip nothing.
# on: skip the steps the change does not need. split: the 50/50 trial, where
# each PR gets on or shadow by its number (split_half).
RESOLVED_MODES = ("off", "shadow", "on")
MODES = (*RESOLVED_MODES, "split")
DEFAULT_MODE = "split"

# Buildkite rejects a pipeline whose skip reason is over 70 characters.
SKIP_REASON = "Diff-aware selection: this PR's changes do not need it"

# Docs and other non-code files. bootstrap.py skips CI for a change made only
# of these (only_docs_changed), and in a code change they need no TPU step.
# .pyrefly-baseline-full.json stays out: the typecheck step reads it.
DOCS_RE = re.compile(
    r"(\.md$|\.ico$|\.png$|^README$|^docs/|^\.github/CODEOWNERS$"
    r"|^LICENSE$|^\.git-blame-ignore-revs$|^\.pyrefly-baseline\.json$)"
)

# The PR unit-test steps that collect test files under tests/ (their
# `test-file-pattern` in pipeline_tests.yml) before `-m` filters the tests.
# Collection imports the file, so its module-level code runs in every step
# whose pattern matches it.
GENERAL_STEP = "unit_tests_general_pr"
LLM_STEP = "unit_tests_llm_pr"
MULTICHIP_STEP = "unit_tests_multichip_pr"
UNIT_TEST_STEPS = frozenset({GENERAL_STEP, MULTICHIP_STEP})
# Shared-engine single-chip E2E tests split out of unit_tests_general_pr into a
# file-split step so unit_tests_general_pr can split by example without booting
# an LLM engine per shard; unit_tests_multichip_pr still collects them.
LLM_TEST_DIRS = ("tests/entrypoints/llm/",)
LLM_TEST_FILES = frozenset(
    {
        "tests/models/qwen4_exp/test_qwen4_exp_mtp_tiny_e2e.py",
        "tests/models/qwen4_exp/test_qwen4_exp_tiny_e2e.py",
    }
)
LLM_TEST_STEPS = frozenset({LLM_STEP, MULTICHIP_STEP})
# Those steps leave this file out; it has steps of its own.
SPEC_DECODE_E2E = "tests/entrypoints/llm/test_speculative_decoding.py"
SPEC_DECODE_STEPS = frozenset(
    {"unit_tests_spec_decode_pr", "unit_tests_spec_decode_multichip_pr"}
)
# They leave the experimental model-folder tests out too (the CPU PR step as
# well): those run in soft_fail steps of their own, which are not selectable.
# bootstrap.py uploads those steps for a change to experimental model-folder
# code (is_experimental_model_file) and no selector skips them, so a changed
# test file there needs no selectable step.
EXPERIMENTAL_MODEL_TESTS = "tests/models/*/experimental/**"
EXPERIMENTAL_MODEL_TEST_FILES = "tests/models/*/experimental/**/{test_*,*_test}.py"
UNIT_TEST_EXCLUDE = f"{{{SPEC_DECODE_E2E},{EXPERIMENTAL_MODEL_TESTS}}}"
GENERAL_TEST_EXCLUDE = (
    "{"
    + ",".join(
        [
            *(f"{d}**" for d in LLM_TEST_DIRS),
            EXPERIMENTAL_MODEL_TESTS,
            *sorted(LLM_TEST_FILES),
        ]
    )
    + "}"
)
LLM_TEST_PATTERN = (
    "{"
    + ",".join(
        [
            *(
                pattern
                for d in LLM_TEST_DIRS
                for pattern in (f"{d}**/test_*.py", f"{d}**/*_test.py")
            ),
            *sorted(LLM_TEST_FILES),
        ]
    )
    + "}"
)
# Experimental model-folder code, source and tests (conftest and helpers too):
# src/vllm_torchtpu/models/<model>/experimental/ and
# tests/models/<model>/experimental/, one segment for <model> as the exclude
# pattern's `*`. Any other experimental/ directory, such as
# tests/kernels/experimental/ or tests/experimental/, holds shared code: the
# unit-test steps collect its tests and a change there selects those steps.
_EXPERIMENTAL_MODEL_RE = re.compile(
    r"^(src/vllm_torchtpu|tests)/models/[^/]+/experimental/"
)
_TEST_FILE_RE = re.compile(r"^(test_.*|.*_test)\.py$")
# Where test files live; ImportIndex reads them all for imports of a test module.
_TEST_DIRS = ("tests",)


class ConfigError(ValueError):
    """ci_paths.yaml is malformed or names an unknown step."""


def is_docs_file(path: str) -> bool:
    """True if `path` is a docs or other non-code file (DOCS_RE)."""
    return bool(DOCS_RE.search(path))


def is_experimental_model_file(path: str) -> bool:
    """True if `path` is experimental model-folder code or a test of it.

    The one rule for both `classify` and bootstrap.py's
    `touches_experimental_models`, which uploads the steps that run those
    tests.
    """
    return bool(_EXPERIMENTAL_MODEL_RE.match(path))


def is_llm_test_file(path: str) -> bool:
    """True if `path` is collected by `LLM_STEP` instead of `GENERAL_STEP`."""
    return (
        path != SPEC_DECODE_E2E
        and not is_experimental_model_file(path)
        and (
            path in LLM_TEST_FILES
            or any(path.startswith(prefix) for prefix in LLM_TEST_DIRS)
        )
    )


# ---------------------------------------------------------------------------
# Config parsing (stdlib only: bootstrap.py runs before any venv exists)
# ---------------------------------------------------------------------------


def _scalar(raw: str, line_no: int) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not value:
        raise ConfigError(f"line {line_no}: empty value")
    return value


def parse_yaml_subset(text: str) -> dict[str, Any]:
    """Parse the YAML subset ci_paths.yaml uses: nested mappings, string lists.

    Raises `ConfigError` on anything else (flow style other than `[]`, list
    items that are mappings, tabs, odd indentation) rather than guess.
    """
    lines: list[tuple[int, int, str]] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if raw.lstrip().startswith("#"):
            continue
        line = raw.split(" #", 1)[0].rstrip()
        if not line.strip():
            continue
        body = line.lstrip(" ")
        if body.startswith("\t"):
            raise ConfigError(f"line {line_no}: tabs are not allowed")
        lines.append((line_no, len(line) - len(body), body))
    if not lines:
        return {}
    value, end = _parse_block(lines, 0, lines[0][1])
    if end != len(lines):
        raise ConfigError(f"line {lines[end][0]}: unexpected indentation")
    if not isinstance(value, dict):
        raise ConfigError("the top level must be a mapping")
    return value


def _parse_block(
    lines: Sequence[tuple[int, int, str]], index: int, indent: int
) -> tuple[dict[str, Any] | list[str], int]:
    if lines[index][2].startswith("- "):
        items: list[str] = []
        while index < len(lines) and lines[index][1] == indent:
            line_no, _, body = lines[index]
            if not body.startswith("- "):
                raise ConfigError(f"line {line_no}: expected a list item")
            item = body[2:]
            if ": " in item or item.rstrip().endswith(":"):
                raise ConfigError(f"line {line_no}: list items must be strings")
            if item.strip()[:1] in ("[", "{", "&", "*", "|", ">"):
                raise ConfigError(f"line {line_no}: unsupported value {item!r}")
            items.append(_scalar(item, line_no))
            index += 1
        return items, index

    mapping: dict[str, Any] = {}
    while index < len(lines) and lines[index][1] == indent:
        line_no, _, body = lines[index]
        key_raw, sep, rest = body.partition(":")
        if not sep or body.startswith("- "):
            raise ConfigError(f"line {line_no}: expected 'key: value'")
        key = _scalar(key_raw, line_no)
        if key in mapping:
            raise ConfigError(f"line {line_no}: duplicate key {key!r}")
        index += 1
        rest = rest.strip()
        if rest == "[]":
            mapping[key] = []
        elif rest:
            if rest[0] in "[{&*|>":
                raise ConfigError(f"line {line_no}: unsupported value {rest!r}")
            mapping[key] = _scalar(rest, line_no)
        elif index < len(lines) and lines[index][1] > indent:
            mapping[key], index = _parse_block(lines, index, lines[index][1])
        else:
            raise ConfigError(f"line {line_no}: {key!r} has no value")
    return mapping, index


@dataclass(frozen=True)
class Config:
    test_steps: tuple[str, ...]
    integration_steps: tuple[str, ...]
    cpu_only: tuple[str, ...]
    integration_scripts: Mapping[str, frozenset[str]]

    @property
    def selectable(self) -> frozenset[str]:
        return frozenset(self.test_steps) | frozenset(self.integration_steps)


def _str_list(data: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where}: {key!r} must be a list of strings")
    return tuple(value)


def load_config(repo_root: pathlib.Path = REPO_ROOT) -> Config:
    """Load .buildkite/ci_paths.yaml."""
    raw = parse_yaml_subset((repo_root / CONFIG_PATH).read_text(encoding="utf-8"))
    if unknown := sorted(set(raw) - _CONFIG_KEYS):
        raise ConfigError(f"{CONFIG_PATH}: unknown keys {unknown}")
    steps = raw.get("selectable_steps")
    if not isinstance(steps, dict):
        raise ConfigError(f"{CONFIG_PATH}: 'selectable_steps' must be a mapping")
    if unknown := sorted(set(steps) - {"tests", "integration"}):
        raise ConfigError(f"{CONFIG_PATH}: unknown selectable_steps keys {unknown}")
    test_steps = _str_list(steps, "tests", CONFIG_PATH)
    integration_steps = _str_list(steps, "integration", CONFIG_PATH)

    scripts_raw = raw.get("integration_scripts", {})
    if not isinstance(scripts_raw, dict):
        raise ConfigError(f"{CONFIG_PATH}: 'integration_scripts' must be a mapping")
    scripts = {
        script: frozenset(_str_list(scripts_raw, script, CONFIG_PATH))
        for script in scripts_raw
    }
    for script, script_steps in scripts.items():
        if bad := sorted(script_steps - frozenset(integration_steps)):
            raise ConfigError(f"{CONFIG_PATH}: {script} names unknown steps {bad}")
    return Config(
        test_steps=test_steps,
        integration_steps=integration_steps,
        cpu_only=_str_list(raw, "cpu_only", CONFIG_PATH),
        integration_scripts=scripts,
    )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def parse_mode(raw: str | None) -> str:
    """Normalize CI_DIFF_AWARE_MODE. Unset or empty means the default (split);
    any other value that is not a mode means off, so a mistyped kill switch
    still stops selection instead of running it."""
    mode = (raw or "").strip().lower()
    if not mode:
        return DEFAULT_MODE
    return mode if mode in MODES else "off"


def split_half(pull_request: str | None) -> str:
    """The half of the 50/50 split a PR is in: `on` for an even PR number,
    `shadow` for an odd one. A build with no PR number gets `shadow`, the safe
    half. A PR's number never changes, so every build of it gets the same half.
    """
    number = (pull_request or "").strip()
    if not (number.isascii() and number.isdigit()):
        return "shadow"
    return "on" if int(number) % 2 == 0 else "shadow"


def matches(path: str, entry: str) -> bool:
    """True if `entry` is `path`, or a folder (trailing `/`) containing it."""
    return path.startswith(entry) if entry.endswith("/") else path == entry


_PY_FILE_RE = re.compile(r"[\w./\-]*\w\.py")


def _imported_names(tree: ast.AST) -> set[str]:
    """Every module or name an import statement in `tree` names, split on dots.

    Reads only import statements (and `importlib.import_module("...")`), so
    a module named in a comment or docstring does not count. A string that is
    just a `.py` path (a test run by filename, such as `pytest test_x.py` in a
    subprocess or `spec_from_file_location`) counts as its file's stem.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.update(node.module.split("."))
            names.update(alias.name for alias in node.names)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _PY_FILE_RE.fullmatch(node.value.strip())
        ):
            names.add(pathlib.PurePath(node.value.strip()).stem)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Attribute, ast.Name))
            and (
                node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            )
            == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.update(node.args[0].value.split("."))
    return names


class ImportIndex:
    """Which test files import a module name.

    Covers every file under `_TEST_DIRS`. One instance serves a whole
    selection: it reads the files once, when first asked, and parses only the
    ones whose text names the module asked about, each at most once.
    """

    def __init__(self, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self._repo_root = repo_root
        self._texts: dict[str, str] | None = None
        self._names: dict[str, set[str]] = {}

    def importers(self, name: str) -> frozenset[str]:
        """The test files that import `name`, as repo-relative paths."""
        if self._texts is None:
            self._texts = self._read()
        found = set()
        for rel, text in self._texts.items():
            # A file that does not contain the name cannot import it.
            if name in text and name in self._imported(rel, text):
                found.add(rel)
        return frozenset(found)

    def _imported(self, rel: str, text: str) -> set[str]:
        if rel not in self._names:
            try:
                self._names[rel] = _imported_names(ast.parse(text))
            except SyntaxError:
                # Unreadable: count every word in it, so it can only widen.
                self._names[rel] = set(re.findall(r"\w+", text))
        return self._names[rel]

    def _read(self) -> dict[str, str]:
        texts: dict[str, str] = {}
        for test_dir in _TEST_DIRS:
            root = self._repo_root / test_dir
            if not root.is_dir():
                continue
            for file in root.rglob("*.py"):
                rel = file.relative_to(self._repo_root).as_posix()
                texts[rel] = file.read_text(encoding="utf-8", errors="replace")
        return texts


def classify(
    path: str,
    config: Config,
    repo_root: pathlib.Path = REPO_ROOT,
    test_imports: ImportIndex | None = None,
) -> tuple[frozenset[str] | None, str]:
    """Return `(steps, rule)` for one changed file.

    `steps` is None when the file needs the full build. Pass one
    `test_imports` for every file of a change so tests/ is scanned once.
    """
    if path in config.integration_scripts:
        return config.integration_scripts[path], "integration script"
    if is_docs_file(path):
        return frozenset(), "docs file"
    if any(matches(path, entry) for entry in config.cpu_only):
        return frozenset(), "CPU-only file"
    if path.startswith("tests/") and _TEST_FILE_RE.match(pathlib.PurePath(path).name):
        imports = test_imports or ImportIndex(repo_root)
        if imports.importers(pathlib.PurePath(path).stem) - {path}:
            return None, "test module other tests import"
        if not (repo_root / path).is_file():  # deleted: nothing collects it
            return frozenset(), "unit test file"
        if path == SPEC_DECODE_E2E:
            return SPEC_DECODE_STEPS, "unit test file"
        if is_experimental_model_file(path):
            return frozenset(), "experimental model test file"
        if is_llm_test_file(path):
            return LLM_TEST_STEPS, "unit test file"
        return UNIT_TEST_STEPS, "unit test file"
    return None, "full build"


@dataclass(frozen=True)
class Selection:
    """What a change needs, and what this build skips in its mode."""

    mode: str
    selectable: frozenset[str]
    files: int
    rules: tuple[str, ...]
    # The first changed file that needs the full build, or "".
    full_build_file: str
    # Selectable steps the change needs; None means all of them.
    needed: frozenset[str] | None
    # Whether `mode` (on or shadow) came from the 50/50 split.
    split: bool = False

    @property
    def would_skip(self) -> tuple[str, ...]:
        """Steps the change does not need: what shadow mode measures."""
        return (
            () if self.needed is None else tuple(sorted(self.selectable - self.needed))
        )

    @property
    def skipped(self) -> tuple[str, ...]:
        """Steps this build actually skips."""
        return self.would_skip if self.mode == "on" else ()

    def record(self) -> dict[str, Any]:
        """The build meta-data entry shadow-mode audits read."""
        return {
            "mode": self.mode,
            "split": self.split,
            "files": self.files,
            "rules": list(self.rules),
            "full_build_file": self.full_build_file,
            "would_skip": list(self.would_skip),
            "skipped": list(self.skipped),
        }

    def summary(self) -> str:
        total = len(self.selectable)
        if self.mode == "off":
            return "Diff-aware test selection is off: every PR TPU step runs."
        where = f"50/50 split, {self.mode} half" if self.split else self.mode
        if self.full_build_file:
            return (
                f"Diff-aware test selection ({where}): every PR TPU step "
                f"runs; `{self.full_build_file}` needs the full build."
            )
        names = ", ".join(f"`{s}`" for s in self.would_skip) or "none"
        if self.mode == "shadow":
            where = "50/50 split, shadow half" if self.split else "shadow mode"
            return (
                f"Diff-aware test selection ({where}, nothing skipped): this "
                f"change would skip {len(self.would_skip)} of {total} PR TPU "
                f"steps: {names}."
            )
        where = " (50/50 split, on half)" if self.split else ""
        return (
            f"Diff-aware test selection{where}: skipped {len(self.skipped)} of "
            f"{total} PR TPU steps: {names}."
        )


def select(
    changed_files: Iterable[str],
    config: Config,
    *,
    mode: str,
    repo_root: pathlib.Path = REPO_ROOT,
    test_imports: ImportIndex | None = None,
    split: bool = False,
) -> Selection:
    """Take the union, over `changed_files`, of the steps each one needs.

    `mode` is off, shadow or on (a caller resolves split with split_half
    first); `split` says it came from the 50/50 split, for the record.
    """
    if mode not in RESOLVED_MODES:
        raise ValueError(f"select() takes one of {RESOLVED_MODES}, not {mode!r}")
    test_imports = test_imports or ImportIndex(repo_root)
    needed: set[str] = set()
    full_build_file = ""
    rules: set[str] = set()
    files = [f for f in (p.strip() for p in changed_files) if f]
    for path in files:
        steps, rule = classify(path, config, repo_root, test_imports)
        rules.add(rule)
        if steps is None:
            full_build_file = full_build_file or path
        else:
            needed |= steps
    if not files:
        full_build_file = "(no changed files)"
    return Selection(
        mode=mode,
        selectable=config.selectable,
        files=len(files),
        rules=tuple(sorted(rules)),
        full_build_file=full_build_file,
        needed=None if full_build_file else frozenset(needed),
        split=split,
    )


def mark_skipped(steps: MutableSequence[Any], reasons: Mapping[str, str]) -> int:
    """Set `skip:` on the steps (in groups too) whose key is in `reasons`.

    Works on the JSON a `pipeline upload --dry-run` prints. A step that
    already carries a `skip:` keeps it. Returns how many steps were marked.
    """
    marked = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        if isinstance(step.get("steps"), list):
            marked += mark_skipped(step["steps"], reasons)
        key = step.get("key")
        if isinstance(key, str) and key in reasons and not step.get("skip"):
            step["skip"] = reasons[key]
            marked += 1
    return marked


def changed_files_between(base: str, repo_root: pathlib.Path = REPO_ROOT) -> list[str]:
    """Files the checked-out HEAD changed since it left `base`.

    Always HEAD: the rules read the working tree (which test files exist, what
    they import), so a diff of any other commit would be judged against the
    wrong tree. `--no-renames` lists a moved file's old path too, so moving a
    file out of shared code still counts as touching shared code.
    """
    diff = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base}...HEAD"],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return [line for line in diff.stdout.splitlines() if line]


def describe(
    files: Sequence[str],
    config: Config,
    *,
    mode: str,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """The selection for `files` as one JSON-ready object, per file too."""
    test_imports = ImportIndex(repo_root)
    selection = select(
        files, config, mode=mode, repo_root=repo_root, test_imports=test_imports
    )
    per_file = []
    for path in files:
        steps, rule = classify(path, config, repo_root, test_imports)
        per_file.append(
            {
                "path": path,
                "rule": rule,
                "steps": None if steps is None else sorted(steps),
            }
        )
    return {
        **selection.record(),
        # Selectable steps the change needs; null means all of them.
        "needed": None if selection.needed is None else sorted(selection.needed),
        "per_file": per_file,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="changed files, repo-relative")
    parser.add_argument("--base", help="diff `BASE...HEAD` instead of FILEs")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args(argv)
    if bool(args.files) == bool(args.base):
        parser.error("give either changed FILEs or --base, not both")
    files = args.files or changed_files_between(args.base)
    result = describe(files, load_config(), mode="on")
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    if not files:
        print("No changed files; CI runs every PR TPU step for an empty diff.")
        return 0
    for entry in result["per_file"]:
        steps = entry["steps"]
        needs = "the full build" if steps is None else (steps or "no TPU steps")
        print(f"{entry['path']}: {entry['rule']}: {needs}")
    needed = result["needed"]
    print(
        "Needs every PR TPU step."
        if needed is None
        else f"Needs {len(needed)} PR TPU step(s): {', '.join(needed) or 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
