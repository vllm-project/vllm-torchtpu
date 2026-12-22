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
"""Unit tests for `.buildkite/scripts/select_pr_tests.py` and its config.

The consistency tests read the real `.buildkite/ci_paths.yaml` and pipeline
files, so a renamed step or script fails here instead of silently changing
what a PR runs.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from typing import Any
from unittest import mock

import yaml  # pyrefly: ignore[missing-import]

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / ".buildkite" / "scripts"

with mock.patch.object(sys, "path", [str(_SCRIPTS_DIR), *sys.path]):
    sp: Any = importlib.import_module("select_pr_tests")
    tpu_generations: Any = importlib.import_module("tpu_generations")

_INTEGRATION_SCRIPT_RE = re.compile(
    r"(?:scripts/vllm/integration|examples/disagg)/[\w.\-]+"
)
_MANIFEST_RE = re.compile(r"--manifest\s+(\S+)")
_UNIT_TEST_PATTERN = "tests/**/{test_*,*_test}.py"


def _pipeline_steps(lane: str, *, groups: bool = False) -> list[dict[str, Any]]:
    """Steps of `.buildkite/pipeline_<lane>.yml`, flattened out of groups.

    With `groups`, the group entries themselves are included too.
    """
    doc = yaml.safe_load(
        (_REPO_ROOT / f".buildkite/pipeline_{lane}.yml").read_text(encoding="utf-8")
    )
    out: list[dict[str, Any]] = []

    def walk(steps: list[Any]) -> None:
        for step in steps:
            if not isinstance(step, dict):
                continue
            if isinstance(step.get("steps"), list):
                if groups:
                    out.append(step)
                walk(step["steps"])
            else:
                out.append(step)

    walk(doc["steps"])
    return out


def _runs_on_prs(step: dict[str, Any]) -> bool:
    return 'NIGHTLY") == "1"' not in str(step.get("if", ""))


def _commands(step: dict[str, Any]) -> str:
    cmds = step.get("commands", step.get("command", []))
    return " ".join([cmds] if isinstance(cmds, str) else cmds)


def _dep_names(step: dict[str, Any]) -> set[str]:
    """The step keys in `depends_on`, in any of its forms."""
    deps = step.get("depends_on") or []
    deps = [deps] if isinstance(deps, (str, dict)) else deps
    return {d if isinstance(d, str) else d.get("step") for d in deps}


def _tests_plugin(step: dict[str, Any]) -> dict[str, Any]:
    """The `tests#...` plugin settings of a pipeline_tests.yml step."""
    for plugin in step.get("plugins") or []:
        if isinstance(plugin, dict):
            for name, settings in plugin.items():
                if name.startswith("tests#"):
                    return settings
    return {}


def _expand_braces(pattern: str) -> list[str]:
    """Expand non-nested `{a,b}` brace groups in a bktec glob pattern."""
    match = re.search(r"\{([^{}]+)\}", pattern)
    if not match:
        return [pattern]
    prefix, suffix = pattern[: match.start()], pattern[match.end() :]
    return [
        expanded
        for part in match.group(1).split(",")
        for expanded in _expand_braces(f"{prefix}{part}{suffix}")
    ]


def _matches_bktec_glob(rel: str, pattern: str | None) -> bool:
    """Match a POSIX repo-relative path against a bktec/doublestar glob."""
    if not pattern:
        return False
    for expanded in _expand_braces(pattern):
        regex = re.escape(expanded)
        regex = regex.replace(r"/\*\*/", r"/(?:.*/)?")
        regex = regex.replace(r"\*\*/", r"(?:.*/)?")
        regex = regex.replace(r"/\*\*", r"/.*")
        regex = regex.replace(r"\*", r"[^/]*")
        regex = regex.replace(r"\?", r"[^/]")
        if re.fullmatch(regex, rel):
            return True
    return False


class _TempRepo:
    """A throwaway repo root holding a ci_paths config and some files."""

    def __init__(self, files: dict[str, str]) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(text), encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()


_TEMP_CONFIG = """\
    selectable_steps:
      tests:
        - unit_tests_general_pr
        - unit_tests_kernels_pr
        - unit_tests_entrypoints_pr
        - unit_tests_multichip_pr
        - unit_tests_spec_decode_pr
        - unit_tests_spec_decode_multichip_pr
      integration:
        - integration_a
        - integration_b
    cpu_only:
      - mkdocs.yml
      - .github/
    integration_scripts:
      scripts/vllm/integration/run_a.sh:
        - integration_a
      scripts/vllm/integration/run_nightly.sh: []
"""


class SelectPrTestsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = _TempRepo(
            {
                ".buildkite/ci_paths.yaml": _TEMP_CONFIG,
                "tests/foo/test_cpu.py": "def test_x():\n    pass\n",
                "tests/foo/test_tpu.py": "@pytest.mark.tpu_test\ndef test_x(): ...\n",
                "tests/kernels/test_op.py": (
                    "@pytest.mark.tpu_test\ndef test_x(): ...\n"
                ),
                "tests/entrypoints/llm/test_serve.py": (
                    "@pytest.mark.tpu_test\ndef test_x(): ...\n"
                ),
                "tests/foo/helpers.py": "X = 1\n",
                sp.SPEC_DECODE_E2E: "def test_spec(): ...\n",
                "tests/models/m/experimental/test_exp.py": "def test_x(): ...\n",
                "tests/models/m/experimental/test_exp_base.py": "TOL = 1e-3\n",
                "tests/models/m/experimental/sub/test_exp_user.py": (
                    "from tests.models.m.experimental.test_exp_base import TOL\n"
                ),
                # Shared tests in other experimental/ directories.
                "tests/kernels/experimental/test_k.py": "def test_x(): ...\n",
                "tests/experimental/test_e.py": "def test_x(): ...\n",
                "tests/models/m/sub/experimental/test_nested.py": (
                    "def test_x(): ...\n"
                ),
                # Test modules other tests import from, in each import form.
                "tests/foo/test_base.py": "TOL = 1e-3\n",
                "tests/foo/test_user.py": "from tests.foo.test_base import TOL\n",
                "tests/foo/test_base2.py": "TOL = 1e-3\n",
                "tests/foo/test_user2.py": (
                    "from tests.foo import (\n    test_base2,\n)\n"
                ),
                "tests/foo/test_base3.py": "TOL = 1e-3\n",
                "tests/foo/test_user3.py": (
                    "import importlib\n"
                    "m = importlib.import_module('tests.foo.test_base3')\n"
                ),
                "tests/foo/test_base4.py": "TOL = 1e-3\n",
                "tests/foo/test_user4.py": "import tests.foo.test_base4 as base\n",
                # A file that does not parse is read word by word instead.
                "tests/foo/test_base6.py": "TOL = 1e-3\n",
                "tests/foo/test_broken.py": "def (:\n    test_base6\n",
                # Run by filename from another test (subprocess pytest).
                "tests/foo/test_base7.py": "def test_x(): ...\n",
                "tests/foo/test_runner7.py": (
                    "import subprocess\n"
                    'MODULE = "test_base7.py"\n'
                    'subprocess.run(["pytest", MODULE, "tests/foo/test_gone.py"])\n'
                ),
                # Named only in prose: not an import.
                "tests/foo/test_named.py": "def test_x(): ...\n",
                "tests/foo/test_prose.py": (
                    '"""Like test_named and test_speculative_decoding."""\n'
                    "# see test_named\n"
                    'NOTE = "see test_named.py for details"\n'
                    "def test_y(): ...\n"
                ),
            }
        )
        self.addCleanup(self.repo.close)
        self.config = sp.load_config(self.repo.root)

    def _select(self, files: list[str], mode: str = "on") -> Any:
        return sp.select(files, self.config, mode=mode, repo_root=self.repo.root)

    def test_parser_matches_pyyaml_and_rejects_the_unsupported(self) -> None:
        text = (_REPO_ROOT / sp.CONFIG_PATH).read_text(encoding="utf-8")
        self.assertEqual(sp.parse_yaml_subset(text), yaml.safe_load(text))
        text = textwrap.dedent(_TEMP_CONFIG)
        self.assertEqual(sp.parse_yaml_subset(text), yaml.safe_load(text))
        for bad in (
            "a:\n  - b: c\n",  # list of mappings
            "a: [b, c]\n",  # flow list
            "a: {b: c}\n",  # flow mapping
            "a: &x b\n",  # anchor
            "a:\n  - [b, c]\n",  # flow list as a list item
            "a:\n  - &x b\n",  # anchor on a list item
            "a:\n",  # no value
            "a: b\na: c\n",  # duplicate key
            "a:\n  - b\n   - c\n",  # odd indentation
            "- a\n",  # top-level list
            "a:\n\t- b\n",  # tab
        ):
            with self.assertRaises(sp.ConfigError, msg=bad):
                sp.parse_yaml_subset(bad)

    def test_load_config_validates(self) -> None:
        self.assertEqual(
            self.config.selectable,
            {
                "unit_tests_general_pr",
                "unit_tests_kernels_pr",
                "unit_tests_entrypoints_pr",
                "unit_tests_multichip_pr",
                "unit_tests_spec_decode_pr",
                "unit_tests_spec_decode_multichip_pr",
                "integration_a",
                "integration_b",
            },
        )
        bad_cases = {
            "unknown step": _TEMP_CONFIG.replace(
                "run_a.sh:\n        - integration_a",
                "run_a.sh:\n        - nope",
            ),
            "script step outside integration": _TEMP_CONFIG.replace(
                "run_a.sh:\n        - integration_a",
                "run_a.sh:\n        - unit_tests_general_pr",
            ),
            "unknown top-level key": _TEMP_CONFIG + "    cpu_onl:\n      - x\n",
            # Misspell tests:, not integration:, so no other check raises.
            "unknown selectable_steps key": _TEMP_CONFIG.replace(
                "      tests:\n", "      testz:\n"
            ),
            "removed folder rules": _TEMP_CONFIG + "    component_configs: []\n",
        }
        for name, text in bad_cases.items():
            repo = _TempRepo({".buildkite/ci_paths.yaml": text})
            self.addCleanup(repo.close)
            with self.assertRaises(sp.ConfigError, msg=name):
                sp.load_config(repo.root)

    def test_classify_each_kind_of_file(self) -> None:
        def steps(path: str) -> Any:
            return sp.classify(path, self.config, self.repo.root)[0]

        self.assertEqual(steps("scripts/vllm/integration/run_a.sh"), {"integration_a"})
        self.assertEqual(steps("scripts/vllm/integration/run_nightly.sh"), frozenset())
        self.assertEqual(steps("mkdocs.yml"), frozenset())
        self.assertEqual(steps(".github/workflows/x.yml"), frozenset())
        # Docs: the same pattern bootstrap's docs-only check uses.
        for path in ("docs/x.md", "README.md", "CONTRIBUTING.md", "docs/img.png"):
            self.assertEqual(steps(path), frozenset(), path)
        # Both PR unit-test steps that match a test file collect it.
        for path in ("tests/foo/test_cpu.py", "tests/foo/test_tpu.py"):
            self.assertEqual(steps(path), sp.UNIT_TEST_STEPS, path)
        self.assertEqual(steps("tests/kernels/test_op.py"), sp.KERNEL_TEST_STEPS)
        self.assertEqual(
            steps("tests/entrypoints/llm/test_serve.py"), sp.ENTRYPOINT_TEST_STEPS
        )
        self.assertEqual(steps("tests/foo/test_deleted.py"), frozenset())
        self.assertEqual(steps(sp.SPEC_DECODE_E2E), sp.SPEC_DECODE_STEPS)
        # Experimental model-folder tests run only in their own steps, which
        # bootstrap.py uploads for any change to experimental code and no
        # selector skips; the unit-test steps do not collect them.
        for path in (
            "tests/models/m/experimental/test_exp.py",
            "tests/models/m/experimental/sub/test_exp_user.py",
        ):
            self.assertEqual(steps(path), frozenset(), path)
        # Only tests/models/<model>/experimental/ is the Experimental tier.
        # Other experimental/ directories hold shared tests, which their
        # corresponding blocking steps still collect.
        self.assertEqual(
            steps("tests/kernels/experimental/test_k.py"), sp.KERNEL_TEST_STEPS
        )
        for path in (
            "tests/experimental/test_e.py",
            "tests/models/m/sub/experimental/test_nested.py",
        ):
            self.assertEqual(steps(path), sp.UNIT_TEST_STEPS, path)
        # A module named only in a docstring or comment is not imported.
        self.assertEqual(steps("tests/foo/test_named.py"), sp.UNIT_TEST_STEPS)
        # Anything else needs the full build: shared source, test helpers,
        # test modules other tests import from, unmapped integration helpers,
        # and the selector's own files.
        for path in (
            "src/vllm_torchtpu/envs.py",
            "tests/foo/helpers.py",
            "tests/foo/test_base.py",
            "tests/foo/test_base2.py",
            "tests/foo/test_base3.py",
            "tests/foo/test_base4.py",
            "tests/foo/test_base6.py",
            "tests/foo/test_base7.py",
            # Imported by another test, which can sit outside experimental/.
            "tests/models/m/experimental/test_exp_base.py",
            "tests/models/m/experimental/conftest.py",
            # Deleted, but another test still runs it by filename.
            "tests/foo/test_gone.py",
            "tests/conftest.py",
            "examples/disagg/launch.sh",
            ".buildkite/ci_paths.yaml",
            ".buildkite/scripts/select_pr_tests.py",
            "mkdocs.yml.bak",
        ):
            self.assertIsNone(steps(path), path)

    def test_docs_pattern_is_the_one_bootstrap_uses(self) -> None:
        for path in ("docs/a.md", "x/y.md", "LICENSE", ".github/CODEOWNERS"):
            self.assertTrue(sp.is_docs_file(path), path)
        for path in ("src/a.py", ".pyrefly-baseline-full.json", "docs.py"):
            self.assertFalse(sp.is_docs_file(path), path)
        # bootstrap.py's docs-only check reads this pattern, not a copy: change
        # it and the check follows.
        had = "bootstrap" in sys.modules
        with mock.patch.object(sys, "path", [str(_SCRIPTS_DIR), *sys.path]):
            bootstrap = importlib.import_module("bootstrap")
        if not had:
            self.addCleanup(sys.modules.pop, "bootstrap", None)
        with mock.patch.object(
            bootstrap.select_pr_tests, "DOCS_RE", re.compile(r"^only-this$")
        ):
            self.assertTrue(bootstrap.only_docs_changed(["only-this"]))
            self.assertFalse(bootstrap.only_docs_changed(["README.md"]))
        self.assertTrue(bootstrap.only_docs_changed(["CONTRIBUTING.md", "docs/a.md"]))
        self.assertFalse(bootstrap.only_docs_changed(["CONTRIBUTING.md", "src/a.py"]))

    def test_tests_dir_is_read_once_and_parsed_only_where_named(self) -> None:
        with mock.patch.object(
            sp.ImportIndex, "_read", autospec=True, return_value={}
        ) as read:
            self._select(["tests/foo/test_cpu.py", "tests/foo/test_tpu.py"])
        self.assertEqual(read.call_count, 1)
        # Only files whose text names the module are parsed, each at most once.
        with mock.patch.object(sp.ast, "parse", wraps=sp.ast.parse) as parse:
            self._select(["tests/foo/test_tpu.py"])  # named in no other file
            self.assertEqual(parse.call_count, 0)
            self._select(["tests/foo/test_base4.py"])
        self.assertEqual(parse.call_count, 1)  # test_user4.py alone

    def test_select_takes_the_union_and_any_full_build_file_wins(self) -> None:
        sel = self._select(["scripts/vllm/integration/run_a.sh", sp.SPEC_DECODE_E2E])
        self.assertEqual(sel.needed, {"integration_a", *sp.SPEC_DECODE_STEPS})
        self.assertEqual(
            set(sel.skipped),
            self.config.selectable - {"integration_a", *sp.SPEC_DECODE_STEPS},
        )
        self.assertEqual(sel.full_build_file, "")

        sel = self._select(["tests/foo/test_tpu.py", "src/vllm_torchtpu/envs.py"])
        self.assertIsNone(sel.needed)
        self.assertEqual(sel.skipped, ())
        self.assertEqual(sel.would_skip, ())
        self.assertEqual(sel.full_build_file, "src/vllm_torchtpu/envs.py")

        # CPU-only and docs changes need no TPU step at all.
        sel = self._select(["mkdocs.yml", ".github/CODEOWNERS", "docs/x.md"])
        self.assertEqual(set(sel.skipped), self.config.selectable)

        # No changed files (or only blank lines) runs every step.
        for files in ([], ["", "  "]):
            sel = self._select(files)
            self.assertIsNone(sel.needed, files)
            self.assertEqual(sel.skipped, (), files)
            self.assertEqual(sel.would_skip, (), files)
            self.assertEqual(sel.full_build_file, "(no changed files)", files)

    def test_modes(self) -> None:
        files = ["scripts/vllm/integration/run_a.sh"]
        shadow = self._select(files, "shadow")
        self.assertEqual(shadow.skipped, ())
        self.assertEqual(
            set(shadow.would_skip), self.config.selectable - {"integration_a"}
        )
        on = self._select(files, "on")
        self.assertEqual(on.skipped, shadow.would_skip)
        self.assertEqual(self._select(files, "off").skipped, ())

        self.assertEqual(sp.parse_mode(None), "split")
        self.assertEqual(sp.parse_mode(""), "split")
        self.assertEqual(sp.parse_mode(" On "), "on")
        self.assertEqual(sp.parse_mode("off"), "off")
        self.assertEqual(sp.parse_mode("shadow"), "shadow")
        self.assertEqual(sp.parse_mode(" Split "), "split")
        # A value that is not a mode, such as a mistyped kill switch, is off.
        for raw in ("phase1", "false", "of"):
            self.assertEqual(sp.parse_mode(raw), "off", raw)

        # The 50/50 split: even PR numbers skip, odd ones (and builds with no
        # PR number) only record.
        for pr, half in (
            ("42", "on"),
            ("43", "shadow"),
            (" 100 ", "on"),
            (None, "shadow"),
            ("", "shadow"),
            ("false", "shadow"),
            ("\u00b2", "shadow"),  # superscript 2: isdigit() but not int()
        ):
            self.assertEqual(sp.split_half(pr), half, pr)
        # select() takes a resolved mode; split must go through split_half.
        with self.assertRaises(ValueError):
            self._select(files, "split")
        self.assertFalse(on.split)
        self.assertFalse(on.record()["split"])
        split_on = sp.select(
            files, self.config, mode="on", repo_root=self.repo.root, split=True
        )
        self.assertTrue(split_on.record()["split"])
        self.assertEqual(split_on.skipped, on.skipped)
        self.assertIn("50/50 split, on half", split_on.summary())
        split_shadow = sp.select(
            files, self.config, mode="shadow", repo_root=self.repo.root, split=True
        )
        self.assertEqual(split_shadow.skipped, ())
        self.assertIn("50/50 split, shadow half", split_shadow.summary())
        split_full = sp.select(
            ["src/x.py"], self.config, mode="on", repo_root=self.repo.root, split=True
        )
        self.assertIn(
            "(50/50 split, on half): every PR TPU step runs", split_full.summary()
        )

    def test_record_summary_and_reasons(self) -> None:
        self.assertLessEqual(len(sp.SKIP_REASON), 70)
        files = ["scripts/vllm/integration/run_a.sh", "mkdocs.yml"]
        sel = self._select(files, "shadow")
        record = sel.record()
        self.assertEqual(record["mode"], "shadow")
        self.assertEqual(record["files"], 2)
        self.assertEqual(record["rules"], ["CPU-only file", "integration script"])
        self.assertEqual(record["skipped"], [])
        self.assertEqual(record["would_skip"], list(sel.would_skip))
        self.assertIn("shadow mode, nothing skipped", sel.summary())
        self.assertIn("would skip 7 of 8", sel.summary())
        on = self._select(files, "on")
        self.assertIn("skipped 7 of 8", on.summary())
        full = self._select(["src/x.py"], "on")
        self.assertIn("`src/x.py` needs the full build", full.summary())
        off = self._select(files, "off")
        self.assertIn("is off", off.summary())

    def test_mark_skipped(self) -> None:
        steps: list[Any] = [
            "wait",
            {"key": "a", "command": "x"},
            {"group": "g", "steps": [{"key": "b"}, {"key": "c", "skip": "kept"}]},
            {"key": "d"},
        ]
        marked = sp.mark_skipped(steps, {"a": "ra", "b": "rb", "c": "rc"})
        self.assertEqual(marked, 2)
        self.assertEqual(steps[1]["skip"], "ra")
        self.assertEqual(steps[2]["steps"][0]["skip"], "rb")
        self.assertEqual(steps[2]["steps"][1]["skip"], "kept")
        self.assertNotIn("skip", steps[3])

    def test_cli(self) -> None:
        def run(argv: list[str]) -> str:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(sp.main(argv), 0)
            return out.getvalue()

        text = run(["mkdocs.yml", "src/vllm_torchtpu/envs.py"])
        self.assertIn("mkdocs.yml: CPU-only file: no TPU steps", text)
        self.assertIn("src/vllm_torchtpu/envs.py: full build", text)
        self.assertIn("Needs every PR TPU step.", text)

        script = "scripts/vllm/integration/run_qwen35_apc_correctness.sh"
        result = json.loads(run(["--json", script, "mkdocs.yml"]))
        self.assertEqual(result["needed"], ["integration_qwen35_apc_correctness"])
        self.assertEqual(result["full_build_file"], "")
        self.assertEqual(
            [(f["path"], f["rule"], f["steps"]) for f in result["per_file"]],
            [
                (script, "integration script", ["integration_qwen35_apc_correctness"]),
                ("mkdocs.yml", "CPU-only file", []),
            ],
        )
        self.assertIsNone(json.loads(run(["--json", "src/x.py"]))["needed"])

        # --base takes the files from `git diff --no-renames base...head`.
        with mock.patch.object(
            sp.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, stdout="mkdocs.yml\n"),
        ) as git:
            result = json.loads(run(["--json", "--base", "origin/main"]))
        self.assertEqual(
            git.call_args.args[0],
            ["git", "diff", "--name-only", "--no-renames", "origin/main...HEAD"],
        )
        self.assertEqual(result["needed"], [])
        # An empty diff runs every step.
        with mock.patch.object(
            sp.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, stdout=""),
        ):
            result = json.loads(run(["--json", "--base", "origin/main"]))
        self.assertIsNone(result["needed"])
        self.assertEqual(result["skipped"], [])
        self.assertEqual(result["full_build_file"], "(no changed files)")
        with (
            self.assertRaises(SystemExit),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            sp.main(["--base", "origin/main", "mkdocs.yml"])

    # -- Consistency with the real config and pipelines ----------------------

    def test_real_config_loads(self) -> None:
        config = sp.load_config(_REPO_ROOT)
        self.assertEqual(
            len(config.selectable),
            len(config.test_steps) + len(config.integration_steps),
        )

    def test_spec_decode_rule_applies_on_the_real_tree(self) -> None:
        config = sp.load_config(_REPO_ROOT)
        steps, rule = sp.classify(sp.SPEC_DECODE_E2E, config, _REPO_ROOT)
        self.assertEqual((steps, rule), (sp.SPEC_DECODE_STEPS, "unit test file"))

    def test_selectable_steps_are_pr_steps_of_their_lane(self) -> None:
        config = sp.load_config(_REPO_ROOT)
        for lane, keys in (
            ("tests", config.test_steps),
            ("integration", config.integration_steps),
        ):
            pr_keys = {s.get("key") for s in _pipeline_steps(lane) if _runs_on_prs(s)}
            for key in keys:
                self.assertIn(key, pr_keys, f"{key} is not a PR step of {lane}")
        # The built-in unit-test rules name steps that must be selectable.
        for key in sp.ALL_UNIT_TEST_STEPS:
            self.assertIn(key, config.test_steps)

    def test_no_kept_step_depends_on_a_selectable_step(self) -> None:
        selectable = sp.load_config(_REPO_ROOT).selectable
        # Other lanes name tests and integration steps by their stamped keys
        # (v7x_..., tpu_generations.stamp_tpu_generation).
        banned = selectable | {
            gen.key_prefix + key
            for gen in tpu_generations.TPU_GENERATIONS_BY_NAME.values()
            for key in selectable
        }
        for lane in (
            "build",
            "build_wheels",
            "cpu",
            "precommit",
            "tests",
            "integration",
            "perf",
            "verify",
        ):
            # Groups too: a group's own depends_on holds back all its steps.
            for step in _pipeline_steps(lane, groups=True):
                if step.get("key") not in selectable:
                    self.assertFalse(_dep_names(step) & banned, step.get("key"))

    def test_integration_scripts_map_to_exactly_their_steps(self) -> None:
        config = sp.load_config(_REPO_ROOT)
        refs: dict[str, set[str]] = {}
        for lane in ("tests", "integration", "verify"):
            for step in _pipeline_steps(lane):
                if not _runs_on_prs(step):
                    continue
                text = _commands(step)
                # A step that submits a JobSet runs the scripts its manifest
                # names (run_multihost.sh --manifest).
                for name in _MANIFEST_RE.findall(text):
                    found = list((_REPO_ROOT / ".buildkite").rglob(name))
                    self.assertTrue(found, f"manifest {name} not found")
                    text += " " + found[0].read_text(encoding="utf-8")
                for script in _INTEGRATION_SCRIPT_RE.findall(text):
                    refs.setdefault(script, set()).add(step.get("key"))
        # A listed script that another script calls (exec, source, bash) also
        # runs in that script's steps; follow the calls until nothing changes.
        changed = True
        while changed:
            changed = False
            for caller, steps in list(refs.items()):
                caller_path = _REPO_ROOT / caller
                if not caller_path.is_file():
                    continue
                text = caller_path.read_text(encoding="utf-8")
                for callee in config.integration_scripts:
                    if callee == caller or pathlib.PurePath(callee).name not in text:
                        continue
                    if not steps <= refs.setdefault(callee, set()):
                        refs[callee] |= steps
                        changed = True
        for script, steps in config.integration_scripts.items():
            self.assertTrue((_REPO_ROOT / script).is_file(), script)
            self.assertEqual(refs.get(script, set()), set(steps), script)

    def test_cpu_only_paths_are_not_read_by_pr_tpu_steps(self) -> None:
        config = sp.load_config(_REPO_ROOT)
        # Comments are left out: they mention files like README.md that no
        # step reads.
        lane_text = "".join(
            re.sub(
                r"(^|\s)#.*",
                "",
                (_REPO_ROOT / f".buildkite/pipeline_{lane}.yml").read_text(
                    encoding="utf-8"
                ),
                flags=re.M,
            )
            for lane in ("build", "tests", "integration", "verify")
        )
        for entry in config.cpu_only:
            # The CI image leaves some of these out (.dockerignore), so check
            # that they exist only in a full checkout.
            if (_REPO_ROOT / ".git").exists():
                self.assertTrue((_REPO_ROOT / entry).exists(), entry)
            self.assertNotIn(entry, lane_text, entry)

    def test_pr_and_perf_steps_do_not_set_diff_aware_record(self) -> None:
        """ci_paths.yaml marks diff_aware/ cpu-only, and perf stays unrecorded."""
        var = "CI_DIFF_AWARE_RECORD"
        for lane in ("build", "cpu", "tests", "integration", "verify", "perf"):
            doc = yaml.safe_load(
                (_REPO_ROOT / f".buildkite/pipeline_{lane}.yml").read_text(
                    encoding="utf-8"
                )
            )
            self.assertNotIn(var, doc.get("env") or {}, lane)
            for step in _pipeline_steps(lane):
                if lane == "perf" or _runs_on_prs(step):
                    key = step.get("key") or step.get("label")
                    self.assertNotIn(var, step.get("env") or {}, (lane, key))
                    self.assertNotIn(var, _commands(step), (lane, key))

    def test_unit_test_rule_matches_the_pipeline(self) -> None:
        all_steps = {s.get("key"): _tests_plugin(s) for s in _pipeline_steps("tests")}
        steps = {
            s.get("key"): _tests_plugin(s)
            for s in _pipeline_steps("tests")
            if _runs_on_prs(s)
        }
        # Single-chip PR steps partition non-experimental tests/ across general,
        # kernels, entrypoints, and spec-decode; multichip collects all
        # non-experimental, non-spec-decode files.
        self.assertEqual(
            steps[sp.GENERAL_STEP].get("test-file-pattern"), _UNIT_TEST_PATTERN
        )
        self.assertEqual(
            steps[sp.GENERAL_STEP].get("test-file-exclude-pattern"),
            sp.GENERAL_EXCLUDE,
        )
        self.assertEqual(
            steps[sp.MULTICHIP_STEP].get("test-file-pattern"), _UNIT_TEST_PATTERN
        )
        self.assertEqual(
            steps[sp.MULTICHIP_STEP].get("test-file-exclude-pattern"),
            sp.MULTICHIP_EXCLUDE,
        )
        self.assertEqual(
            steps[sp.KERNELS_STEP].get("test-file-pattern"), sp.KERNEL_TEST_FILES
        )
        self.assertIsNone(steps[sp.KERNELS_STEP].get("test-file-exclude-pattern"))
        self.assertEqual(
            steps[sp.ENTRYPOINTS_STEP].get("test-file-pattern"),
            sp.ENTRYPOINT_TEST_FILES,
        )
        self.assertEqual(
            steps[sp.ENTRYPOINTS_STEP].get("test-file-exclude-pattern"),
            sp.SPEC_DECODE_E2E,
        )
        for key in sp.SPEC_DECODE_STEPS:
            self.assertEqual(steps[key].get("test-file-pattern"), sp.SPEC_DECODE_E2E)
        # Every PR / Nightly pair in pipeline_tests.yml must collect the exact
        # same file patterns so edits cannot silently drop or double-run files.
        pr_keys = sorted(
            key for key in all_steps if isinstance(key, str) and key.endswith("_pr")
        )
        self.assertTrue(pr_keys)
        for pr_key in pr_keys:
            nightly_key = pr_key.removesuffix("_pr") + "_nightly"
            self.assertIn(nightly_key, all_steps, pr_key)
            self.assertEqual(
                (
                    all_steps[pr_key].get("test-file-pattern"),
                    all_steps[pr_key].get("test-file-exclude-pattern"),
                ),
                (
                    all_steps[nightly_key].get("test-file-pattern"),
                    all_steps[nightly_key].get("test-file-exclude-pattern"),
                ),
                pr_key,
            )
        # Every other selectable tests-lane step collects files outside tests/.
        config = sp.load_config(_REPO_ROOT)
        for key in set(config.test_steps) - sp.ALL_UNIT_TEST_STEPS:
            pattern = steps[key].get("test-file-pattern", "")
            self.assertFalse(pattern.startswith("tests/"), key)

        # Match every non-experimental test file on the real tree against the
        # four single-chip PR steps' actual pipeline globs, and confirm
        # classify() routes each non-imported file to its owning step.
        single_chip_keys = (
            sp.GENERAL_STEP,
            sp.KERNELS_STEP,
            sp.ENTRYPOINTS_STEP,
            "unit_tests_spec_decode_pr",
        )
        test_imports = sp.ImportIndex(_REPO_ROOT)
        seen_buckets: set[frozenset[str]] = set()
        for file_path in (_REPO_ROOT / "tests").rglob("*.py"):
            rel = file_path.relative_to(_REPO_ROOT).as_posix()
            if not sp._TEST_FILE_RE.match(file_path.name):
                continue
            if sp.is_experimental_model_file(rel):
                continue
            owners = [
                key
                for key in single_chip_keys
                if _matches_bktec_glob(rel, steps[key].get("test-file-pattern"))
                and not _matches_bktec_glob(
                    rel, steps[key].get("test-file-exclude-pattern")
                )
            ]
            self.assertEqual(len(owners), 1, (rel, owners))
            classified, _ = sp.classify(rel, config, _REPO_ROOT, test_imports)
            if classified is not None:
                self.assertIn(owners[0], classified, (rel, owners, classified))
                seen_buckets.add(classified)
        self.assertLessEqual(
            {
                sp.UNIT_TEST_STEPS,
                sp.KERNEL_TEST_STEPS,
                sp.ENTRYPOINT_TEST_STEPS,
                sp.SPEC_DECODE_STEPS,
            },
            seen_buckets,
        )

    def test_experimental_model_tests_run_only_in_their_own_steps(self) -> None:
        # classify sends a changed experimental test to no selectable step, so
        # the PR steps that run those tests must not be selectable (bootstrap.py
        # uploads them for any change to experimental code), and every other
        # step that collects tests/, PR or nightly, must leave them out. The
        # steps that run them are soft_fail.
        config = sp.load_config(_REPO_ROOT)
        experimental = {
            "cpu": {
                "unit_tests_experimental_models_cpu_pr",
                "unit_tests_experimental_models_cpu_nightly",
            },
            "tests": {
                "unit_tests_experimental_models_pr",
                "unit_tests_experimental_models_multichip_pr",
                "unit_tests_experimental_models_nightly",
                "unit_tests_experimental_models_multichip_nightly",
            },
        }
        for lane, keys in experimental.items():
            steps = _pipeline_steps(lane)
            for step in steps:
                plugin = _tests_plugin(step)
                pattern = plugin.get("test-file-pattern", "")
                key = step.get("key")
                if key in keys:
                    self.assertEqual(pattern, sp.EXPERIMENTAL_MODEL_TEST_FILES, key)
                    self.assertNotIn(key, config.selectable)
                    self.assertIs(step.get("soft_fail"), True, key)
                    if _runs_on_prs(step):
                        # Created only for a change to experimental code.
                        self.assertIn(
                            '"${CI_EXPERIMENTAL_MODEL_TESTS:-1}" == "1"',
                            step.get("if", ""),
                            key,
                        )
                elif pattern == _UNIT_TEST_PATTERN:
                    self.assertIn(
                        sp.EXPERIMENTAL_MODEL_TESTS,
                        plugin.get("test-file-exclude-pattern", ""),
                        key,
                    )
                    self.assertNotIn("soft_fail", step, key)
            self.assertLessEqual(keys, {s.get("key") for s in steps})

    def test_experimental_model_rule_is_defined_once(self) -> None:
        # classify and bootstrap.py's touches_experimental_models both read
        # is_experimental_model_file: a changed rule moves both together, so a
        # changed experimental test never lands in no step at all.
        with (
            mock.patch.dict(sys.modules),
            mock.patch.object(sys, "path", [str(_SCRIPTS_DIR), *sys.path]),
        ):
            bootstrap = importlib.import_module("bootstrap")
        rules = bootstrap.select_pr_tests

        def steps(path: str) -> Any:
            return rules.classify(path, self.config, self.repo.root)[0]

        exp, shared = "tests/models/m/experimental/test_exp.py", "tests/foo/test_cpu.py"
        self.assertEqual((steps(exp), steps(shared)), (frozenset(), sp.UNIT_TEST_STEPS))
        self.assertTrue(bootstrap.touches_experimental_models([exp]))
        self.assertFalse(bootstrap.touches_experimental_models([shared]))
        with mock.patch.object(
            rules, "_EXPERIMENTAL_MODEL_RE", re.compile("^tests/foo/")
        ):
            self.assertEqual(
                (steps(exp), steps(shared)), (sp.UNIT_TEST_STEPS, frozenset())
            )
            self.assertFalse(bootstrap.touches_experimental_models([exp]))
            self.assertTrue(bootstrap.touches_experimental_models([shared]))

    def test_selectable_steps_besides_unit_tests_run_nothing_under_tests(
        self,
    ) -> None:
        # classify sends a changed file under tests/ only to the unit-test
        # steps, so no other selectable step (integration) may run one: not in
        # its commands or test plugin settings, the manifests they submit, or
        # the scripts they call.
        # Scripts are followed by full path (scripts/vllm/integration/...,
        # examples/...) and by name, as helpers in the same directory are
        # called (${script_dir}/<name>, $HERE/<name>). A test file is caught
        # by path (tests/...) or by module (import tests.foo).
        config = sp.load_config(_REPO_ROOT)
        tests_ref = re.compile(
            r"(?<![\w.-])tests(?:/|\.[A-Za-z_])|\bfrom\s+tests\s+import\b"
        )
        script_ref = re.compile(r"(?:scripts/vllm/integration|examples)/[\w./\-]*\w")

        def code(text: str) -> str:
            return re.sub(r"(^|\s)#.*", "", text, flags=re.M)

        steps = {
            s.get("key"): s
            for lane in ("tests", "integration", "verify")
            for s in _pipeline_steps(lane)
        }
        other_tests = set(config.test_steps) - sp.ALL_UNIT_TEST_STEPS
        for key in [*config.integration_steps, *sorted(other_tests)]:
            sources = {
                "command": code(_commands(steps[key])),
                "test plugin": json.dumps(_tests_plugin(steps[key])),
            }
            for name in _MANIFEST_RE.findall(sources["command"]):
                found = list((_REPO_ROOT / ".buildkite").rglob(name))
                self.assertTrue(found, f"manifest {name} not found")
                sources[name] = code(found[0].read_text(encoding="utf-8"))
            todo = {s for text in sources.values() for s in script_ref.findall(text)}
            while todo:
                script = todo.pop()
                path = _REPO_ROOT / script
                if script in sources or not path.is_file():
                    continue
                body = code(path.read_text(encoding="utf-8"))
                sources[script] = body
                todo |= set(script_ref.findall(body))
                todo |= {
                    str(p.relative_to(_REPO_ROOT))
                    for p in path.parent.iterdir()
                    if p.is_file() and p.name in body
                }
            for source, text in sources.items():
                match = tests_ref.search(text)
                self.assertIsNone(
                    match,
                    f"{key}: {source} names "
                    f"{text[match.start() : match.start() + 80]!r}"
                    if match
                    else key,
                )


if __name__ == "__main__":
    unittest.main()
