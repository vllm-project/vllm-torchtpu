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
"""Main's fused Conv1D-GDN v3 kernel tests, run against the Qwen3.5 copy.

Main's GDN v3 test classes read the kernel package from their class attribute
`kernel` (tests/kernels/gdn/v3/kernel_package.py). Every such class of the
modules below is subclassed here with the copy's package, so the copy is held
to the same checks: the kernel tests, and the unified-pool tests (the pool
state seam, the pooled prefill parity at production shape and the prefill
checkpoint metadata), since both Qwen3.5 MoE architectures run the copy on the
unified pool. The TPU-only classes run in TPU CI, the rest on CPU. The copy has
no KDA (`has_kda=False`), so main's one KDA check (in
`test_invert_triangular_matrix_rejects_non_dividing_block`) is left out for it.
"""

import ast
import inspect
import pathlib

import pytest
from kernels import (
    test_gdn_attention_v3,
    test_gdn_pooled_prefill_parity,
    test_v3_pool_state_seam,
)
from kernels.gdn.v3 import kernel_package, test_prefill_ckpt_metadata

COPY_PACKAGE = "vllm_torchtpu.models.qwen3_5.kernels.gdn"
COPY = kernel_package.GdnKernel(COPY_PACKAGE, has_kda=False)

MAIN_SUITES = (
    test_gdn_attention_v3,
    test_v3_pool_state_seam,
    test_gdn_pooled_prefill_parity,
    test_prefill_ckpt_metadata,
)


def _main_classes(module):
    """The classes of `module` that take the kernel from `kernel`."""
    return [
        cls
        for cls in vars(module).values()
        if inspect.isclass(cls)
        and cls.__module__ == module.__name__
        and cls.__dict__.get("kernel") is kernel_package.V3
    ]


def _against_copy(module, base):
    """`base` with the copy's package, and the marks its module gives it."""
    name = (
        f"TestCopy{base.__name__[4:]}"
        if base.__name__.startswith("Test")
        else f"Copy{base.__name__}"
    )
    cls = type(name, (base,), {"kernel": COPY, "__module__": __name__})
    marks = getattr(module, "pytestmark", [])
    for mark in marks if isinstance(marks, list) else [marks]:
        cls = mark(cls)
    return cls


# A module-level fixture of a main suite that its classes use, made visible to
# the subclasses here.
static_tpu_info = test_prefill_ckpt_metadata.static_tpu_info

COPY_CLASSES = {}
for _module in MAIN_SUITES:
    for _base in _main_classes(_module):
        _cls = _against_copy(_module, _base)
        COPY_CLASSES[_cls.__name__] = _cls
        globals()[_cls.__name__] = _cls
del _module, _base, _cls


def test_every_main_class_runs_against_the_copy():
    expected = {
        (module.__name__, cls.__name__)
        for module in MAIN_SUITES
        for cls in _main_classes(module)
    }
    covered = {
        (cls.__bases__[0].__module__, cls.__bases__[0].__name__)
        for cls in COPY_CLASSES.values()
    }
    assert covered == expected
    # 6 GDN v3 kernel classes; 7 in the pool-seam module (the kernel package
    # check and 6 TPU classes); 2 pooled-parity; 1 checkpoint metadata.
    assert len(expected) == 16
    for cls in COPY_CLASSES.values():
        assert cls.kernel is COPY
        assert cls.kernel.wrapper.__name__ == f"{COPY_PACKAGE}.wrapper"


_V3 = kernel_package.GDN_V3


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


def test_main_package_keeps_its_kda_check():
    """Main's classes run main's package with its KDA check; only the copy's
    package says it has no KDA."""
    assert kernel_package.V3.package == kernel_package.GDN_V3
    assert kernel_package.V3.has_kda is True
    assert COPY.has_kda is False


# Names through which a main suite could reach main's kernel without its
# class's package: `gdn_attention.gdn_v3_wrapper`, the dispatch itself, and the
# `v3` package object.
_MAIN_KERNEL_NAMES = {"gdn_v3_wrapper", "gdn_kernel_wrapper"}
# The GDN callers in layers/core; each call must name the class's kernel module.
_POOLED_CALLERS = (
    "run_jax_gdn_attention",
    "run_jax_gdn_attention_pooled",
    "run_jax_gdn_attention_pooled_local",
)


def _caller_name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


# tests/, which is on sys.path: `kernels.gdn.v3.x` is tests/kernels/gdn/v3/x.py.
_TESTS = pathlib.Path(kernel_package.__file__).resolve().parents[3]
_KERNEL_PACKAGE = pathlib.Path(kernel_package.__file__).resolve()
# What a scanned module may take from kernel_package.py.
_KERNEL_PACKAGE_NAMES = {"V3", "GdnKernel"}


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
    base = _TESTS if level == 0 else importer.parents[level - 1]
    path = base.joinpath(*name.split(".")) if name else base
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _scanned_modules():
    """The main suites and every module under tests/ that they import, directly
    or through another such module. kernel_package.py is left out: it names the
    packages, and the guard limits what the others take from it."""
    todo = [pathlib.Path(m.__file__).resolve() for m in MAIN_SUITES]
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
    helpers = {"vmem_test_utils.py", "gdn_pool_state_utils.py"}
    assert {pathlib.Path(m.__file__).name for m in MAIN_SUITES} | helpers <= names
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
def test_main_suites_reach_the_kernel_only_through_the_class(path):
    """No main suite reaches main's kernel except through its class's package,
    so a subclass with another package cannot run main's kernel by mistake.
    This holds for the four suites and every module under tests/ that they
    import (`_scanned_modules`), such as vmem_test_utils.py and
    gdn_pool_state_utils.py:

    - the only import from kernels/gdn/v3 is `config as v3_config`, used in
      annotations only, and no string names that package;
    - nothing imports or names `gdn_v3_wrapper` or `gdn_kernel_wrapper`, or
      imports the `v3` package object from kernels/gdn;
    - from kernel_package.py only `V3` and `GdnKernel` are imported, and
      `GdnKernel` is used in annotations only;
    - every call of a layers/core GDN caller (`run_jax_gdn_attention*`),
      directly or through `functools.partial`, passes `kernel_module=`, and
      every `kernel_module=` value is the class's kernel module
      (`_is_kernel_module_of_the_class`);
    - main's package object `V3` appears only outside functions (as a class's
      `kernel` value or a module-level parametrization input).
    """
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
                # The kernel_package module object itself.
                module = _local_module(name, level, path)
                assert module != _KERNEL_PACKAGE, (path.name, node.lineno)
        if isinstance(node, ast.Name) and node.id == "GdnKernel":
            assert id(node) in annotations, (path.name, node.lineno)
        if isinstance(node, ast.ImportFrom):
            names = {alias.name for alias in node.names}
            assert names.isdisjoint(_MAIN_KERNEL_NAMES), (path.name, node.lineno)
            if node.module == "vllm_torchtpu.kernels.gdn":
                assert "v3" not in names, (path.name, node.lineno)
        if isinstance(node, ast.Attribute) and node.attr in _MAIN_KERNEL_NAMES:
            raise AssertionError((path.name, node.lineno))
        if _caller_name(node) in _POOLED_CALLERS and isinstance(
            node, (ast.Attribute, ast.Name)
        ):
            assert id(node) in covered, (path.name, node.lineno)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(_V3):
            names = {(alias.name, alias.asname) for alias in node.names}
            assert names <= {("config", "v3_config")}, (path.name, node.lineno)
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith(_V3) for a in node.names), node.lineno
        if isinstance(node, ast.Name) and node.id == "v3_config":
            assert id(node) in annotations, (path.name, node.lineno)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not node.value.startswith(_V3), (path.name, node.lineno)
    # Main's package object itself is only a class attribute's value
    # (`kernel = V3`) or a module-level parametrization input, never used inside
    # a function, where it would bypass the class's `kernel`.
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(function):
                if isinstance(node, ast.Name) and node.id == "V3":
                    raise AssertionError((path.name, node.lineno))
