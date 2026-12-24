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
"""Checks of the copies of main's fused Conv1D-GDN v3 kernel tests in
kernels/gdn here, which run against the Qwen3.5 kernel copy.

The copied suites are the kernel tests and the unified-pool tests (the pool
state seam, the pooled prefill parity at production shape and the prefill
checkpoint metadata), since both Qwen3.5 MoE architectures run the copy on the
unified pool. Each of their test classes reads the kernel package from its class
attribute `kernel`, the copy's (`COPY`); the checks below hold every class to
it and keep the suites from reaching a kernel any other way.
"""

import ast
import inspect
import pathlib

import pytest

from tests.models.qwen3_5.kernels.gdn import (
    qwen3_5_gdn_kernel_package as kernel_package,
)
from tests.models.qwen3_5.kernels.gdn import (
    test_qwen3_5_gdn_attention_v3,
    test_qwen3_5_gdn_pooled_prefill_parity,
    test_qwen3_5_gdn_prefill_ckpt_metadata,
    test_qwen3_5_gdn_v3_pool_state_seam,
)

COPY_PACKAGE = "vllm_torchtpu.models.qwen3_5.kernels.gdn"
COPY = kernel_package.COPY
# Main's kernel, which the copied suites must not reach.
_V3 = "vllm_torchtpu.kernels.gdn.v3"

COPIED_SUITES = (
    test_qwen3_5_gdn_attention_v3,
    test_qwen3_5_gdn_v3_pool_state_seam,
    test_qwen3_5_gdn_pooled_prefill_parity,
    test_qwen3_5_gdn_prefill_ckpt_metadata,
)

# tests/, which is on sys.path: `kernels.gdn.v3.x` is tests/kernels/gdn/v3/x.py.
_TESTS = pathlib.Path(__file__).resolve().parents[2]
# The repository root, also on sys.path: `tests.models.x` is tests/models/x.py.
_ROOT = _TESTS.parent
_COPIES = pathlib.Path(kernel_package.__file__).resolve().parent
_KERNEL_PACKAGE = pathlib.Path(kernel_package.__file__).resolve()
# What a scanned module may take from qwen3_5_gdn_kernel_package.py.
_KERNEL_PACKAGE_NAMES = {"COPY", "GdnKernel"}


def test_every_test_module_of_the_copies_is_checked():
    files = {path.name for path in _COPIES.glob("test_*.py")}
    assert files == {pathlib.Path(m.__file__).name for m in COPIED_SUITES}
    # pytest imports these modules by file name (no __init__.py), so each keeps
    # a name apart from main's suite it copies.
    assert all(name.startswith("test_qwen3_5_") for name in files)


def test_every_class_of_the_copied_suites_runs_the_copy():
    classes = [
        cls
        for module in COPIED_SUITES
        for cls in vars(module).values()
        if inspect.isclass(cls) and cls.__module__ == module.__name__
    ]
    # 6 GDN v3 kernel classes; 7 in the pool-seam suite (the kernel package
    # check and 6 TPU classes); 2 pooled-parity; 1 checkpoint metadata.
    assert len(classes) == 16
    for cls in classes:
        assert cls.__dict__.get("kernel") is COPY, cls.__name__
    assert COPY.package == COPY_PACKAGE
    assert COPY.wrapper.__name__ == f"{COPY_PACKAGE}.wrapper"
    assert COPY.has_kda is False


def _annotation_nodes(tree):
    nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            every += [a for a in (args.vararg, args.kwarg) if a is not None]
            for annotated in [a.annotation for a in every] + [node.returns]:
                if annotated is not None:
                    nodes |= {id(n) for n in ast.walk(annotated)}
        elif isinstance(node, ast.AnnAssign):
            nodes |= {id(n) for n in ast.walk(node.annotation)}
    return nodes


# Names through which a suite could reach a kernel without its class's package:
# `gdn_attention.gdn_v3_wrapper` and the dispatch itself.
_LAYER_KERNEL_NAMES = {"gdn_v3_wrapper", "gdn_kernel_wrapper"}
# The GDN callers in layers/core; each call must name the class's kernel module.
_POOLED_CALLERS = (
    "run_jax_gdn_attention",
    "run_jax_gdn_attention_pooled",
    "run_jax_gdn_attention_pooled_local",
)
# A kernel package's parent and name, which `from parent import name` loads.
_PACKAGE_PARENTS = {
    "vllm_torchtpu.kernels.gdn": "v3",
    "vllm_torchtpu.models.qwen3_5.kernels": "gdn",
}


def _caller_name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _import_targets(node):
    """(module name, relative level) of each module an import may load."""
    if isinstance(node, ast.Import):
        return [(alias.name, 0) for alias in node.names]
    module = node.module or ""
    return [(module, node.level)] + [
        (f"{module}.{alias.name}".lstrip("."), node.level) for alias in node.names
    ]


def _local_module(name, level, importer):
    """The file under tests/ that importing `name` from `importer` loads, or
    None."""
    if level:
        base = importer.parents[level - 1]
    else:
        base = _ROOT if name.split(".")[0] == "tests" else _TESTS
    path = base.joinpath(*name.split(".")) if name else base
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _scanned_modules():
    """The copied suites and every module under tests/ that they import,
    directly or through another such module. qwen3_5_gdn_kernel_package.py is
    left out: it names the package, and the guard limits what the others take
    from it."""
    todo = [pathlib.Path(m.__file__).resolve() for m in COPIED_SUITES]
    seen = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for name, level in _import_targets(node):
                    module = _local_module(name, level, path)
                    if module is not None:
                        todo.append(module)
    seen.discard(_KERNEL_PACKAGE)
    return sorted(seen)


_SCANNED = _scanned_modules()


def test_the_guard_scans_the_helper_modules_of_the_suites():
    names = {path.name for path in _SCANNED}
    helpers = {"qwen3_5_gdn_vmem_test_utils.py", "gdn_pool_state_utils.py"}
    assert {pathlib.Path(m.__file__).name for m in COPIED_SUITES} | helpers <= names
    assert _KERNEL_PACKAGE not in _SCANNED


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _is_class_kernel_module(node):
    """`self.kernel.wrapper_module`: the module of the class's package."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "wrapper_module"
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "kernel"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "self"
    )


def _own_scope(function):
    """The nodes of `function` outside the functions and classes nested in it."""
    todo = list(ast.iter_child_nodes(function))
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, (*_SCOPES, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))


def _is_kernel_module_of_the_class(value, parents):
    """Whether a `kernel_module=` value is the class's kernel module:
    `self.kernel.wrapper_module` itself, a name that the nearest function
    binding it assigns exactly once, from `self.kernel.wrapper_module`, or that
    function's keyword-only `kernel_module` parameter without a default (its
    callers must then pass `kernel_module=`, which this checks the same way)."""
    if _is_class_kernel_module(value):
        return True
    if not isinstance(value, ast.Name):
        return False
    node = value
    while id(node) in parents:
        node = parents[id(node)]
        if not isinstance(node, _SCOPES):
            continue
        args = node.args
        params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        params += [a for a in (args.vararg, args.kwarg) if a is not None]
        if any(param.arg == value.id for param in params):
            return value.id == "kernel_module" and any(
                param.arg == value.id and default is None
                for param, default in zip(args.kwonlyargs, args.kw_defaults)
            )
        stores = [
            n
            for n in _own_scope(node)
            if isinstance(n, ast.Name)
            and n.id == value.id
            and isinstance(n.ctx, ast.Store)
        ]
        if stores:
            assign = parents[id(stores[0])]
            return (
                len(stores) == 1
                and isinstance(assign, ast.Assign)
                and len(assign.targets) == 1
                and assign.targets[0] is stores[0]
                and _is_class_kernel_module(assign.value)
            )
    return False


@pytest.mark.parametrize("path", _SCANNED, ids=lambda p: p.name)
def test_copied_suites_reach_the_kernel_only_through_the_class(path):
    """No copied suite reaches main's kernel, and none reaches the copy except
    through its class's package, so `kernel` decides what each class runs."""
    tree = ast.parse(path.read_text())
    annotations = _annotation_nodes(tree)
    parents = {
        id(child): node
        for node in ast.walk(tree)
        for child in ast.iter_child_nodes(node)
    }
    covered = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and any(
            kw.arg == "kernel_module" for kw in node.keywords
        ):
            covered.add(id(node.func))
            if node.args:
                covered.add(id(node.args[0]))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "kernel_module":
                    assert _is_kernel_module_of_the_class(keyword.value, parents), (
                        path.name,
                        keyword.value.lineno,
                    )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            targets = _import_targets(node)
            if isinstance(node, ast.ImportFrom) and (
                _local_module(*targets[0], path) == _KERNEL_PACKAGE
            ):
                names = {alias.name for alias in node.names}
                assert names <= _KERNEL_PACKAGE_NAMES, (path.name, node.lineno)
                targets = targets[1:]
            for name, level in targets:
                # The kernel package module object itself.
                module = _local_module(name, level, path)
                assert module != _KERNEL_PACKAGE, (path.name, node.lineno)
        if isinstance(node, ast.Name) and node.id == "GdnKernel":
            assert id(node) in annotations, (path.name, node.lineno)
        if isinstance(node, ast.ImportFrom):
            names = {alias.name for alias in node.names}
            assert names.isdisjoint(_LAYER_KERNEL_NAMES), (path.name, node.lineno)
            if node.module in _PACKAGE_PARENTS:
                assert _PACKAGE_PARENTS[node.module] not in names, (
                    path.name,
                    node.lineno,
                )
        if isinstance(node, ast.Attribute) and node.attr in _LAYER_KERNEL_NAMES:
            raise AssertionError((path.name, node.lineno))
        if _caller_name(node) in _POOLED_CALLERS and isinstance(
            node, (ast.Attribute, ast.Name)
        ):
            assert id(node) in covered, (path.name, node.lineno)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            (_V3, COPY_PACKAGE)
        ):
            names = {(alias.name, alias.asname) for alias in node.names}
            assert node.module == COPY_PACKAGE, (path.name, node.lineno)
            assert names <= {("config", "gdn_config")}, (path.name, node.lineno)
        if isinstance(node, ast.Import):
            assert not any(
                a.name.startswith((_V3, COPY_PACKAGE)) for a in node.names
            ), (path.name, node.lineno)
        if isinstance(node, ast.Name) and node.id == "gdn_config":
            assert id(node) in annotations, (path.name, node.lineno)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not node.value.startswith((_V3, COPY_PACKAGE)), (
                path.name,
                node.lineno,
            )
    # The copy's package object itself is only a class attribute's value
    # (`kernel = COPY`) or a module-level parametrization input, never used
    # inside a function, where it would bypass the class's `kernel`.
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(function):
                if isinstance(node, ast.Name) and node.id == "COPY":
                    raise AssertionError((path.name, node.lineno))
