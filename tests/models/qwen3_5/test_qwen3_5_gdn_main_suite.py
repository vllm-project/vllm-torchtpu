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


@pytest.mark.parametrize(
    "path",
    [pathlib.Path(m.__file__) for m in MAIN_SUITES]
    + [pathlib.Path(kernel_package.__file__).with_name("vmem_test_utils.py")],
    ids=lambda p: p.name,
)
def test_main_suites_reach_the_kernel_only_through_the_class(path):
    """No main suite reaches main's kernel except through its class's package,
    so a subclass with another package cannot run main's kernel by mistake:

    - the only import from kernels/gdn/v3 is `config as v3_config`, used in
      annotations only, and no string names that package;
    - nothing imports or names `gdn_v3_wrapper` or `gdn_kernel_wrapper`, or
      imports the `v3` package object from kernels/gdn;
    - every call of a layers/core GDN caller (`run_jax_gdn_attention*`),
      directly or through `functools.partial`, passes `kernel_module=`;
    - main's package object `V3` appears only outside functions (as a class's
      `kernel` value or a module-level parametrization input).
    """
    tree = ast.parse(path.read_text())
    annotations = _annotation_nodes(tree)
    covered = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and any(
            kw.arg == "kernel_module" for kw in node.keywords
        ):
            covered.add(id(node.func))
            if node.args:
                covered.add(id(node.args[0]))
    for node in ast.walk(tree):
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
