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
"""Tests for the registry of --additional-config sections
(src/vllm_torchtpu/additional_config_sections.py) and the platform's check."""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import re
from unittest.mock import MagicMock

import pytest

import vllm_torchtpu
from vllm_torchtpu import additional_config_sections as sections

PACKAGE = pathlib.Path(vllm_torchtpu.__file__).parent


def _code_strings(tree: ast.Module) -> set[str]:
    """The string literals in a module's code, without its docstrings."""
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        )
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    }


def _registry_keys(tree: ast.Module) -> set[str]:
    """The keys a module takes from the registry's constants, by
    `from ...additional_config_sections import NAME` or
    `additional_config_sections.NAME`."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == sections.__name__:
            names.update(alias.name for alias in node.names)
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "additional_config_sections"
        ):
            names.add(node.attr)
    values = (getattr(sections, name, None) for name in names)
    return {value for value in values if isinstance(value, str)}


@dataclasses.dataclass(frozen=True)
class _Module:
    path: str  # relative to the package
    text: str
    strings: set[str]  # _code_strings of the module
    registry_keys: set[str]  # _registry_keys of the module


@pytest.fixture(scope="module")
def package_modules() -> list[_Module]:
    """Every module of the package but the registry, read and parsed once and
    shared by the scan tests."""
    modules = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "additional_config_sections.py":
            continue
        text = path.read_text()
        tree = ast.parse(text)
        modules.append(
            _Module(
                path.relative_to(PACKAGE).as_posix(),
                text,
                _code_strings(tree),
                _registry_keys(tree),
            )
        )
    return modules


@pytest.mark.parametrize("section", sorted(sections.KNOWN_SECTIONS))
def test_every_known_section_has_a_reader(section, package_modules):
    """Some module of the package must import a listed section's key (a
    docstring or comment does not count), or the list would accept a key that
    changes nothing."""
    readers = [m.path for m in package_modules if section in m.registry_keys]
    assert readers, f"no module of the package reads {section!r}"


# Owned strings (tpu_* or a model directory's name) that a module reading
# additional_config spells in its code for something other than a section,
# keyed by the module, so the same string read as a section anywhere else
# still has to be listed.
NOT_SECTIONS = frozenset(
    {
        ("__init__.py", "mamba"),  # a vLLM layer block type
        ("compilation/helper_cache.py", "tpu_helper_"),  # a helper's name prefix
        ("compilation/helper_cache.py", "tpu_helper_cache"),  # a cache directory
        ("distributed/pp_slices.py", "tpu_pp_slices"),  # a rendezvous namespace
        ("distributed/tpu_mp_multihost.py", "tpu_mp_dp"),  # a rendezvous key prefix
        ("distributed/tpu_mp_multihost.py", "tpu_mp_nnodes"),  # the same
        ("distributed/utils.py", "tpu_raiden_"),  # a metric name prefix
        # The model type a megakernel driver is registered for.
        ("models/qwen4_exp/experimental/megakernel/runtime/driver.py", "qwen3_5"),
        ("platforms/tpu_platform.py", "tpu_dist"),  # the torch.distributed backend
        ("platforms/tpu_platform.py", "tpu_int8"),  # a quantization method
    }
)


def _unlisted_owned_keys(modules: list[_Module]) -> dict[str, list[str]]:
    """The owned keys (tpu_* or a model directory's name) that a module takes
    from the registry, or that a module which reads additional_config names
    in its code, and that KNOWN_SECTIONS does not list, with the modules."""
    missing: dict[str, list[str]] = {}
    for module in modules:
        named = set(module.registry_keys)
        if "additional_config" in module.text:
            named |= module.strings
        for value in named:
            if (
                (re.fullmatch(r"tpu_[a-z0-9_]+", value) or value in sections.OWNED_KEYS)
                and value not in sections.KNOWN_SECTIONS
                and (module.path, value) not in NOT_SECTIONS
            ):
                missing.setdefault(value, []).append(module.path)
    return missing


def test_every_owned_key_a_reader_names_is_listed(package_modules):
    """An owned key that a module takes from the registry, or that a module
    which reads additional_config names in its code, must be in
    KNOWN_SECTIONS. The platform refuses an unlisted key on every model, so a
    reader added without its entry fails here first."""
    missing = _unlisted_owned_keys(package_modules)
    assert not missing, f"owned keys read but not in KNOWN_SECTIONS: {missing}"


def test_each_not_section_entry_is_spelled_by_its_module(package_modules):
    """Each exemption names a module that still spells the string in its
    code, so the list does not keep entries for code that is gone."""
    spelled = {
        (module.path, value)
        for module in package_modules
        if "additional_config" in module.text
        for value in module.strings
    }
    assert not NOT_SECTIONS - spelled, sorted(NOT_SECTIONS - spelled)


@pytest.mark.parametrize("value", ["tpu_test_exempt", "test_model_dir"])
def test_an_exempt_string_read_by_another_module_is_unlisted(monkeypatch, value):
    """An exemption covers its own module only: another module that reads
    additional_config and spells the same string still needs the key in
    KNOWN_SECTIONS. The exemption and the model directory name are
    test-only, so the case does not depend on which real sections are
    listed."""
    monkeypatch.setattr(
        sections, "OWNED_KEYS", sections.OWNED_KEYS | {"test_model_dir"}
    )
    monkeypatch.setitem(
        globals(), "NOT_SECTIONS", NOT_SECTIONS | {("exempt.py", value)}
    )
    exempt = _Module("exempt.py", "additional_config", {value}, set())
    reader = _Module("reader.py", "additional_config", {value}, set())
    assert _unlisted_owned_keys([exempt]) == {}
    assert _unlisted_owned_keys([exempt, reader]) == {value: ["reader.py"]}


# Listed keys that a module spells in its code for something other than the
# section.
NOT_SECTION_READS = frozenset(
    {
        # The artifact store's directory name.
        ("compilation/tpu_compiler.py", "tpu_artifact_store"),
        # The name of the model's compile-cache key.
        ("models/qwen4_exp/experimental/hooks.py", "qwen4_exp"),
        # The model type a megakernel driver is registered for.
        (
            "models/qwen4_exp/experimental/megakernel/runtime/qwen38_driver.py",
            "qwen4_exp",
        ),
        # The torch library namespace of the experimental megakernel ops.
        (
            "models/qwen4_exp/experimental/megakernel/runtime/exported_bridge.py",
            "qwen4_exp",
        ),
    }
)


def test_each_listed_key_is_spelled_only_in_the_registry(package_modules):
    """Modules import a listed key's constant from additional_config_sections
    instead of spelling the string again, so each key is defined once."""
    spelled = sorted(
        (module.path, value)
        for module in package_modules
        for value in module.strings & sections.KNOWN_SECTIONS
        if (module.path, value) not in NOT_SECTION_READS
    )
    assert not spelled, f"import these keys from the registry instead: {spelled}"


@pytest.mark.parametrize(
    "key,owned",
    [
        ("qwen4_exp", True),
        ("tpu_scheduler", True),
        ("tpu_", True),
        ("qwen4_exp_host", False),
        ("vllm", False),
        ("megakernel", False),
        ("abort_on_preemption", False),
        ("TPU_SCHEDULER", False),
    ],
)
def test_namespaces(key, owned):
    assert sections.is_owned(key) is owned


def test_unknown_sections_lists_only_unread_owned_keys():
    config = {"tpu_b": 1, "tpu_online_fp8": {}, "tpu_a": 2, "megakernel": {}, 3: "x"}
    assert sections.unknown_sections(config) == ["tpu_a", "tpu_b"]
    assert sections.unknown_sections(None) == []
    assert sections.unknown_sections("not a mapping") == []


def test_check_names_the_keys_and_the_known_sections():
    with pytest.raises(ValueError) as e:
        sections.check({"tpu_zz": {}})
    assert "['tpu_zz']" in str(e.value)
    assert str(sorted(sections.KNOWN_SECTIONS)) in str(e.value)
    sections.check({"tpu_online_fp8": {}, "other": 1})


def test_owned_keys_are_the_model_directory_names(tmp_path):
    """Only packages count: a README-only directory is not a model directory
    (a wheel built without the repository's metadata leaves it out), and
    neither are models/vllm and private or hidden directories."""
    for name in ("model_a", "vllm", "__pycache__", ".hidden", "not-a-name"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("")
    (tmp_path / "readme_only").mkdir()
    (tmp_path / "readme_only" / "README.md").write_text("")
    (tmp_path / "module.py").write_text("")
    assert sections.model_directory_names(tmp_path) == {"model_a"}
    assert sections.model_directory_names(PACKAGE / "models") == sections.OWNED_KEYS


def test_a_model_section_without_its_reader_is_refused(monkeypatch):
    """A model directory's section is owned, so it is refused until the change
    that reads it lists it, and the error names the owned model keys."""
    monkeypatch.setattr(sections, "OWNED_KEYS", frozenset({"model_a", "model_b"}))
    with pytest.raises(ValueError) as e:
        sections.check({"model_b": {}, "model_c": {}})
    assert "section(s) ['model_b']" in str(e.value)
    assert "the model directory names ['model_a', 'model_b']" in str(e.value)


# A name no change will register: a real section name stops being "unread"
# once its change lands in the same tree.
def test_the_platform_refuses_an_unread_section():
    """TpuPlatform.check_and_update_config runs the check before it reads the
    model config, so the refusal does not depend on the model."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    vllm_config = MagicMock()
    vllm_config.additional_config = {"tpu_not_a_section": {"x": 1}}
    with pytest.raises(ValueError, match=r"\['tpu_not_a_section'\]"):
        TpuPlatform.check_and_update_config(vllm_config)
