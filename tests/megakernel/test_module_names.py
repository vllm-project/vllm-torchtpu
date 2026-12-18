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
"""Guard against pytest prepend-mode import-file-mismatch collisions.

Under pytest's default `--import-mode=prepend`, a test module whose parent
directory has no `__init__.py` is imported as a bare top-level module named by
its stem. Two such test modules with the same stem in one session fail
collection with `import file mismatch`.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest

from tests.megakernel import conftest as mk_conftest

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _pytest_prepend_module_name(path: Path) -> str:
    """Return the module name pytest assigns under default prepend import mode."""
    parts = [path.stem]
    cur = path.parent
    while (cur / "__init__.py").is_file():
        parts.append(cur.name)
        cur = cur.parent
    return ".".join(reversed(parts))


def _is_test_module(path: Path) -> bool:
    return path.suffix == ".py" and (
        path.name.startswith("test_") or path.name.endswith("_test.py")
    )


def _opted_in_mk_roots(
    repo_root: Path, config: pytest.Config | None = None
) -> tuple[Path, ...]:
    roots: set[Path] = {(repo_root / "tests" / "megakernel").resolve()}
    models_dir = repo_root / "tests" / "models"
    if models_dir.is_dir():
        for cf in sorted(models_dir.glob("*/megakernel/conftest.py")):
            if mk_conftest.conftest_opts_in_root(cf):
                roots.add(cf.parent.resolve())
    if config is not None:
        resolved_repo = repo_root.resolve()
        for root in mk_conftest._mk_roots(config):
            resolved = root.resolve()
            if resolved == resolved_repo or resolved_repo in resolved.parents:
                roots.add(resolved)
    return tuple(sorted(roots))


def _find_prepend_name_collisions(
    repo_root: Path, mk_roots: tuple[Path, ...]
) -> dict[str, list[Path]]:
    """Find pytest prepend-mode module-name collisions involving `mk_roots`."""
    resolved_repo = repo_root.resolve()
    by_mod: dict[str, list[Path]] = defaultdict(list)
    tree = resolved_repo / "tests"
    if tree.is_dir():
        for path in sorted(tree.rglob("*.py")):
            if _is_test_module(path):
                by_mod[_pytest_prepend_module_name(path)].append(path.resolve())

    def _in_mk_roots(p: Path) -> bool:
        return any(root == p or root in p.parents for root in mk_roots)

    return {
        mod: paths
        for mod, paths in sorted(by_mod.items())
        if len(paths) > 1 and any(_in_mk_roots(p) for p in paths)
    }


def test_megakernel_test_module_names_are_unique_in_prepend_mode(
    pytestconfig: pytest.Config,
) -> None:
    """No megakernel test module collides in prepend mode across test trees."""
    mk_roots = _opted_in_mk_roots(_REPO_ROOT, pytestconfig)
    collisions = _find_prepend_name_collisions(_REPO_ROOT, mk_roots)
    if collisions:
        lines = [
            f"  {mod}: {[str(p.relative_to(_REPO_ROOT)) for p in paths]}"
            for mod, paths in collisions.items()
        ]
        pytest.fail(
            "Megakernel test modules collide under pytest prepend import mode:\n"
            + "\n".join(lines)
        )


def test_prepend_collision_guard_catches_unpackaged_duplicates_and_allows_packaged(
    tmp_path: Path,
) -> None:
    """Verify unpackaged collisions fail while packaged and non-mk duplicates pass."""
    mk_core = tmp_path / "tests" / "megakernel" / "core"
    opted = tmp_path / "tests" / "models" / "opted" / "megakernel"
    import_only = tmp_path / "tests" / "models" / "import_only" / "megakernel"
    other = tmp_path / "tests" / "models" / "other" / "megakernel"
    packaged = tmp_path / "tests" / "pkg"
    suite = tmp_path / "tests" / "suite"
    unrelated_a = tmp_path / "tests" / "a"
    unrelated_b = tmp_path / "tests" / "b"
    for d in (
        mk_core,
        opted,
        import_only,
        other,
        packaged,
        suite,
        unrelated_a,
        unrelated_b,
    ):
        d.mkdir(parents=True)

    (opted / "conftest.py").write_text(
        "from pathlib import Path\n"
        "from tests.megakernel.conftest import register_megakernel_cpu_plugin\n"
        "def pytest_configure(config):\n"
        "    register_megakernel_cpu_plugin(config, root=Path(__file__).parent)\n",
        encoding="utf-8",
    )
    # Merely importing or calling without a non-None `root` must not count as opt-in.
    (import_only / "conftest.py").write_text(
        "from tests.megakernel.conftest import register_megakernel_cpu_plugin\n"
        "def pytest_configure(config):\n"
        "    register_megakernel_cpu_plugin(config)\n"
        "    register_megakernel_cpu_plugin(config, root=None)\n",
        encoding="utf-8",
    )
    (packaged / "__init__.py").write_text("", encoding="utf-8")

    # Packaged duplicate does not collide (`test_ok` vs `pkg.test_ok`).
    (mk_core / "test_ok.py").write_text("", encoding="utf-8")
    (packaged / "test_ok.py").write_text("", encoding="utf-8")
    # Unrelated non-megakernel duplicate is outside this guard's scope.
    (unrelated_a / "test_unrelated.py").write_text("", encoding="utf-8")
    (unrelated_b / "test_unrelated.py").write_text("", encoding="utf-8")
    # Unpackaged collisions involving core and opted-in model roots.
    (mk_core / "test_dup_core.py").write_text("", encoding="utf-8")
    (other / "test_dup_core.py").write_text("", encoding="utf-8")
    (opted / "test_dup_opted.py").write_text("", encoding="utf-8")
    (suite / "test_dup_opted.py").write_text("", encoding="utf-8")

    mk_roots = _opted_in_mk_roots(tmp_path)
    assert opted.resolve() in mk_roots
    assert import_only.resolve() not in mk_roots
    assert other.resolve() not in mk_roots
    collisions = _find_prepend_name_collisions(tmp_path, mk_roots)
    assert set(collisions) == {"test_dup_core", "test_dup_opted"}
