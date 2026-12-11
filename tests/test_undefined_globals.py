# SPDX-License-Identifier: Apache-2.0
"""Boot gate: no function in the served kernel / model modules reads a global name the module never binds.

c32 split arms j-c7ffbbab (and setup 2) died at server boot with `NameError: name 'interpret' is not defined` in
the served all-reduce kernel (kernels/collectives/tp_all_reduce.py): a parameter added to one kernel factory was
used in two sibling kernels' closures. Kernel bodies only run when traced on TPU, so imports and CPU tests that
never trace that kernel miss it. This walks every function scope (symtable) and checks each implicit-global read
against the module's top-level bindings and builtins."""

import builtins
import pathlib
import symtable

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "src" / "vllm_torchtpu"
DIRS = ("kernels", "models/minimax_m3", "distributed", "layers", "runner")


def _module_names(top: symtable.SymbolTable) -> set[str]:
    return {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}


def _undefined(path: pathlib.Path) -> list[str]:
    src = path.read_text()
    if "\ndef __getattr__(" in src:
        return []  # module-level __getattr__: names resolve dynamically
    if "import *" in src:
        return []
    top = symtable.symtable(src, str(path), "exec")
    known = _module_names(top) | set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__path__",
                                                        "__builtins__", "__package__", "__loader__"}
    bad = []

    def walk(t):
        for c in t.get_children():
            if c.get_type() == "function":
                for s in c.get_symbols():
                    if s.is_global() and not s.is_declared_global() and s.is_referenced() and s.get_name() not in known:
                        bad.append(f"{path.relative_to(ROOT)}:{c.get_lineno()} {c.get_name()}(): {s.get_name()}")
            walk(c)

    walk(top)
    return bad


FILES = sorted(p for d in DIRS for p in (ROOT / d).rglob("*.py"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_undefined_globals(path):
    assert not _undefined(path), _undefined(path)


def test_catches_the_tp_all_reduce_nameerror(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("def parts(n):\n    def kernel(x):\n        if interpret:\n            return x\n    return kernel\n")
    global ROOT
    old, ROOT = ROOT, tmp_path
    try:
        assert _undefined(p) and "interpret" in _undefined(p)[0]
    finally:
        ROOT = old
