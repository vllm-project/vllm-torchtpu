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
"""Rules every `models/<model>/experimental/` directory follows.

These checks are model-agnostic: they discover every experimental directory
under `vllm_torchtpu/models/` and apply the same rules, so a new model gets
them without adding a test of its own: one-way imports, no global env reads,
namespaced custom ops, and profiles that resolve.

- Shared code never imports (or names) a model's experimental code; a model's
  own outer files (e.g. its package `__init__`) may only import it lazily,
  inside a function or through a `"module:attr"` string target, so plugin load
  never pulls experimental code in. Relative imports are resolved first, and
  an outer file may not run a dynamic import with a computed name at module
  level.
- An experimental directory never imports another model's experimental code.
- Experimental code does not read process environment variables; the model
  plan selects behavior. A line that must read one (deployment config) carries
  `# experimental-env-read: <reason>`.
- Custom ops registered in experimental code carry the model name, so two
  models' ops cannot collide in `torch.ops`.
- If an experimental directory defines `profiles.py` and `variants.py`, every
  profile names existing variants and every `"module:attr"` target imports.
"""

import ast
import dataclasses
import importlib
import re
import sys
from pathlib import Path

import pytest

import vllm_torchtpu

SRC = Path(vllm_torchtpu.__file__).resolve().parent
MODELS = SRC / "models"
ENV_READ_MARKER = "# experimental-env-read:"
_EXPERIMENTAL_IMPORT = re.compile(r"vllm_torchtpu\.models\.(\w+)\.experimental\b")
_TARGET = re.compile(r"^(vllm_torchtpu(?:\.\w+)+):(\w+)$")
# A string shaped like a "module:attr" target (one colon), valid or not.
_TARGET_SHAPE = re.compile(r"^[\w.]+:[\w.]+$")
_OP_REGISTRARS = {"custom_op", "define"}
# Modules whose attribute reads are environment reads.
_ENV_MODULES = {"os.environ", "os.getenv", "vllm.envs", "vllm_torchtpu.envs"}


def _experimental_dirs() -> list[Path]:
    return sorted(
        d / "experimental"
        for d in MODELS.iterdir()
        if d.is_dir() and (d / "experimental").is_dir()
    )


def _py_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _model_of(path: Path) -> str | None:
    """The model directory a source file belongs to, if any."""
    rel = path.relative_to(SRC).parts
    if len(rel) >= 3 and rel[0] == "models" and rel[1] != "vllm":
        return rel[1]
    return None


def _in_experimental(path: Path) -> bool:
    rel = path.relative_to(SRC).parts
    return len(rel) >= 3 and rel[0] == "models" and rel[2] == "experimental"


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC.parent).with_suffix("")
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def _package_of(path: Path) -> str:
    """The package relative imports in `path` resolve against."""
    module = _module_name(path)
    return module if path.name == "__init__.py" else module.rpartition(".")[0]


def _absolute_module(node: ast.ImportFrom, package: str) -> str:
    """`node`'s module with a relative import resolved against `package`."""
    if not node.level:
        return node.module or ""
    base = package.split(".")
    base = base[: len(base) - (node.level - 1)]
    return ".".join([*base, node.module] if node.module else base)


def _resolve_name(name: str, package: str) -> str:
    """`importlib.import_module(name, package)`'s module name, without
    importing: a leading-dot name is resolved against `package`."""
    level = len(name) - len(name.lstrip("."))
    if not level:
        return name
    base = package.split(".")
    base = base[: len(base) - (level - 1)]
    return ".".join([*base, name[level:]] if name[level:] else base)


# The model of a dynamic import whose module name is computed at run time.
COMPUTED = "<computed>"


def _dynamic_import(
    call: ast.Call, package: str
) -> tuple[ast.AST, str, list[str]] | None:
    """(name node, resolved module, fromlist modules) of an
    ``import_module(name[, package])`` or ``__import__(name, globals, locals,
    fromlist, level)`` call, else None. A positive literal ``level`` resolves
    the ``__import__`` name relative to `package`. The module is `COMPUTED`
    when the name (or the level) is not a literal. Python also imports each
    ``fromlist`` entry that is a submodule, so a literal ``fromlist`` adds
    ``<module>.<entry>`` for each entry, and a computed one adds
    `COMPUTED`."""
    func = call.func
    callee = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    if callee not in ("import_module", "__import__"):
        return None
    name = call.args[0] if call.args else None
    for kw in call.keywords:
        if kw.arg == "name":
            name = kw.value
    if name is None:
        return None
    if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
        return name, COMPUTED, []
    anchor = package
    module = name.value
    fromlist: ast.AST | None = None
    if callee == "import_module":
        given = call.args[1] if len(call.args) > 1 else None
        for kw in call.keywords:
            if kw.arg == "package":
                given = kw.value
        if isinstance(given, ast.Constant) and isinstance(given.value, str):
            anchor = given.value
    else:
        fromlist = call.args[3] if len(call.args) > 3 else None
        level = call.args[4] if len(call.args) > 4 else None
        for kw in call.keywords:
            if kw.arg == "fromlist":
                fromlist = kw.value
            if kw.arg == "level":
                level = kw.value
        if level is not None:
            if not (isinstance(level, ast.Constant) and isinstance(level.value, int)):
                return name, COMPUTED, []
            module = "." * level.value + module
    resolved = _resolve_name(module, anchor)
    return name, resolved, _fromlist_modules(fromlist, resolved)


def _fromlist_modules(fromlist: ast.AST | None, module: str) -> list[str]:
    """``<module>.<entry>`` for each entry of a literal ``__import__``
    `fromlist` (None, ``[]`` and ``()`` add nothing), else [`COMPUTED`]."""
    if fromlist is None or (
        isinstance(fromlist, ast.Constant) and fromlist.value is None
    ):
        return []
    if isinstance(fromlist, (ast.List, ast.Tuple)) and all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in fromlist.elts
    ):
        return [
            f"{module}.{e.value}" for e in fromlist.elts if isinstance(e, ast.Constant)
        ]
    return [COMPUTED]


def _experimental_refs(tree: ast.AST, package: str = "") -> list[tuple[int, str, bool]]:
    """(line, model, at module level) for each reference to experimental code.

    `package` is the importing module's package, for relative imports. A
    literal ``import_module``/``__import__`` call is an import (relative names
    resolved against `package`); one with a computed name is reported with
    model `COMPUTED`, and so is one with a computed ``level`` (its literal
    name is then checked as a string) or ``fromlist``. Any other
    `"module:attr"` string names a lazy target: it counts as a reference, but
    never as a module-level import. Every name of an import is checked, so
    ``import a.experimental, b.experimental`` reports both models."""
    refs = []
    imported_names: set[int] = set()  # name constants of dynamic imports

    def visit(node: ast.AST, top: bool) -> None:
        for child in ast.iter_child_nodes(node):
            nested = isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            )
            names: list[str] = []
            eager = top
            if isinstance(child, ast.Import):
                names = [a.name for a in child.names]
            elif isinstance(child, ast.ImportFrom):
                module = _absolute_module(child, package)
                names = [module] + [f"{module}.{a.name}" for a in child.names]
            elif isinstance(child, ast.Call) and (
                dynamic := _dynamic_import(child, package)
            ):
                module, from_modules = dynamic[1], dynamic[2]
                # A literal name whose module is not known (computed level)
                # is still checked below as a string.
                if module != COMPUTED:
                    imported_names.add(id(dynamic[0]))
                if COMPUTED in (module, *from_modules):
                    refs.append((child.lineno, COMPUTED, eager))
                names = [m for m in (module, *from_modules) if m != COMPUTED]
            elif (
                isinstance(child, ast.Constant)
                and isinstance(child.value, str)
                and id(child) not in imported_names
            ):
                names = [child.value]
                eager = False
            models = []
            for name in names:
                if (m := _EXPERIMENTAL_IMPORT.search(name)) and m.group(
                    1
                ) not in models:
                    models.append(m.group(1))
            refs.extend((child.lineno, model, eager) for model in models)
            visit(child, top and not nested)

    visit(tree, True)
    return refs


def _boundary_error(
    model: str | None, in_experimental: bool, ref_model: str, top: bool
) -> str | None:
    """Why a reference to `ref_model`'s experimental code is not allowed from
    a file of `model` (None: shared code), or None if it is. `ref_model` is
    `COMPUTED` for a dynamic import whose module name is not a literal: a
    model's outer file may not do one at module level, since the check
    cannot tell whether it pulls experimental code in at plugin load."""
    if ref_model == COMPUTED:
        if model is not None and not in_experimental and top:
            return "dynamic import with a computed name at module level"
        return None
    if model is None or ref_model != model:
        return f"imports {ref_model}/experimental"
    if not in_experimental and top:
        return "imports experimental at module level"
    return None


def test_experimental_import_boundaries() -> None:
    bad = []
    for path in _py_files(SRC):
        model = _model_of(path)
        tree = ast.parse(path.read_text())
        for line, ref_model, top in _experimental_refs(tree, _package_of(path)):
            error = _boundary_error(model, _in_experimental(path), ref_model, top)
            if error:
                bad.append(f"{path.relative_to(SRC)}:{line} {error}")
    assert not bad, "\n".join(bad)


def env_reads(tree: ast.AST, package: str = "") -> list[tuple[int, str, str | None]]:
    """Each read of the process environment, as (line, name, key): imports of
    `os.environ`, `os.getenv` or an `envs` module, and every use of a name
    bound to one (``os.environ[...]``, ``vllm_envs.X``, ``from
    vllm_torchtpu.envs import X`` then ``X``), so a marker on the import line
    does not cover the reads. ``name`` is the dotted name read, its root
    resolved to the module it is bound to (``vllm_torchtpu.envs.X``); ``key``
    is the literal variable name handed to ``os.environ[...]``,
    ``os.environ.get`` or ``os.getenv``, else None. `package` is the module's
    package, for relative imports (``from .... import envs``)."""
    aliases: dict[str, str] = {"os": "os"}  # local name -> module it binds
    reads: set[tuple[int, str, str | None]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in _ENV_MODULES:
                    reads.add((node.lineno, a.name, None))
                if a.asname:
                    aliases[a.asname] = a.name
                else:
                    aliases[a.name.partition(".")[0]] = a.name.partition(".")[0]
        elif isinstance(node, ast.ImportFrom):
            module = _absolute_module(node, package)
            for a in node.names:
                full = f"{module}.{a.name}"
                if full in _ENV_MODULES or module in _ENV_MODULES:
                    reads.add((node.lineno, full, None))
                    aliases[a.asname or a.name] = full
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted(node, aliases)
            if dotted and _names_env(dotted):
                reads.add((node.lineno, dotted, None))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            bound = aliases.get(node.id, "")
            if _names_env(bound):
                reads.add((node.lineno, bound, None))
        literal = name = None
        if isinstance(node, ast.Subscript):
            name, literal = _dotted(node.value, aliases), node.slice
        elif isinstance(node, ast.Call) and node.args:
            name, literal = _dotted(node.func, aliases), node.args[0]
        if (
            name in ("os.environ", "os.getenv", "os.environ.get")
            and (name == "os.environ") == isinstance(node, ast.Subscript)
            and isinstance(literal, ast.Constant)
            and isinstance(literal.value, str)
        ):
            reads.add((node.lineno, name, literal.value))
    return sorted(reads, key=lambda r: (r[0], r[1], r[2] or ""))


def _names_env(dotted: str) -> bool:
    """Whether the dotted name ``dotted`` is one of `_ENV_MODULES` or in one."""
    return any(dotted == m or dotted.startswith(f"{m}.") for m in _ENV_MODULES)


def _env_reads(tree: ast.AST, package: str = "") -> list[int]:
    """The lines of `env_reads`."""
    return sorted({line for line, _, _ in env_reads(tree, package)})


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """``a.b.c`` with its root name replaced by the module it is bound to."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in aliases:
        return None
    return ".".join([aliases[node.id], *reversed(parts)])


@pytest.mark.parametrize("exp_dir", _experimental_dirs(), ids=lambda d: d.parent.name)
def test_experimental_reads_no_environment(exp_dir: Path) -> None:
    bad = []
    for path in _py_files(exp_dir):
        text = path.read_text()
        lines = text.splitlines()
        for line in _env_reads(ast.parse(text), _package_of(path)):
            if ENV_READ_MARKER not in lines[line - 1]:
                bad.append(f"{path.relative_to(SRC)}:{line}: {lines[line - 1].strip()}")
    assert not bad, (
        "experimental code reads the environment; select behavior through the "
        f"model plan, or mark a deployment-config read with '{ENV_READ_MARKER} "
        "<reason>':\n" + "\n".join(bad)
    )


def _literal_prefix(node: ast.AST) -> str | None:
    """The literal leading text of a string expression: a constant, an
    f-string up to its first placeholder, or such a string's method call
    (e.g. ``f"pallas::op_{x}".replace(".", "p")``)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        prefix = ""
        for part in node.values:
            if not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
                break
            prefix += part.value
        return prefix
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return _literal_prefix(node.func.value)
    return None


# The value of a name bound without a known value: a parameter, or a
# ``for``, ``with``, comprehension, ``:=`` or unpacking target. It has no
# literal prefix.
_UNKNOWN = ast.Constant(value=None)

# Nodes with their own scope: functions, lambdas and comprehensions.
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _bound_names(target: ast.AST) -> list[str]:
    """Every name a ``for``, ``with`` or assignment target binds."""
    return [
        n.id
        for n in ast.walk(target)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    ]


def _walrus_targets(comprehension: ast.AST) -> list[str]:
    """Names a ``:=`` in `comprehension` binds: they bind in the enclosing
    scope. Lambdas and functions inside it are their own scopes."""
    names = []
    stack = list(ast.iter_child_nodes(comprehension))
    while stack:
        node = stack.pop()
        if isinstance(node, _FUNCTIONS):
            continue
        if isinstance(node, ast.NamedExpr):
            names.append(node.target.id)
        stack.extend(ast.iter_child_nodes(node))
    return names


def _scopes(tree: ast.AST) -> list[tuple[list[ast.AST], dict[str, list[ast.AST]]]]:
    """Per function, lambda and comprehension (and the module): its own
    nodes, without nested scopes, and name -> values assigned to it (``=`` or
    an annotated assignment). A parameter, or a name bound by a ``for``,
    ``with``, comprehension, ``:=`` or unpacking target, also holds
    `_UNKNOWN`, so a later literal assignment does not hide the value it may
    hold (a ``:=`` in a comprehension also binds in the enclosing scope). A
    name bound in the scope replaces the enclosing binding; other names keep
    the enclosing scope's values (module-level constants included)."""
    scopes = []

    def collect(scope: ast.AST, outer: dict[str, list[ast.AST]]) -> None:
        nodes: list[ast.AST] = []
        own: dict[str, list[ast.AST]] = {}
        if isinstance(scope, _FUNCTIONS):
            a = scope.args
            for arg in [*a.posonlyargs, *a.args, a.vararg, *a.kwonlyargs, a.kwarg]:
                if arg is not None:
                    own[arg.arg] = [_UNKNOWN]
        elif isinstance(scope, _COMPREHENSIONS):
            for generator in scope.generators:
                for name in _bound_names(generator.target):
                    own.setdefault(name, []).append(_UNKNOWN)
        functions = []
        stack = list(ast.iter_child_nodes(scope))
        while stack:
            node = stack.pop()
            if isinstance(node, _FUNCTIONS):
                functions.append(node)
                continue
            if isinstance(node, _COMPREHENSIONS):
                for name in _walrus_targets(node):
                    own.setdefault(name, []).append(_UNKNOWN)
                functions.append(node)
                continue
            nodes.append(node)
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        own.setdefault(target.id, []).append(node.value)
                    else:
                        for name in _bound_names(target):
                            own.setdefault(name, []).append(_UNKNOWN)
            elif isinstance(node, ast.NamedExpr):
                own.setdefault(node.target.id, []).append(_UNKNOWN)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                for name in _bound_names(node.target):
                    own.setdefault(name, []).append(_UNKNOWN)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        for name in _bound_names(item.optional_vars):
                            own.setdefault(name, []).append(_UNKNOWN)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
            ):
                own.setdefault(node.target.id, []).append(node.value)
            stack.extend(ast.iter_child_nodes(node))
        names = {**outer, **own}
        scopes.append((nodes, names))
        for function in functions:
            collect(function, names)

    collect(tree, {})
    return scopes


def _strip_methods(node: ast.AST) -> ast.AST:
    """The receiver of a chain of method calls (``x.replace(...).lower()`` ->
    ``x``)."""
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        node = node.func.value
    return node


def _op_name_prefixes(
    node: ast.AST, names: dict[str, list[ast.AST]], seen: frozenset = frozenset()
) -> list[str | None]:
    """`_literal_prefix` of every value `node` may hold: a local name (or a
    method call on one, e.g. ``name.replace(...)``) is followed to every
    value assigned to it in scope, except self-referential ones (``name =
    name.replace(...)`` keeps the prefix of the earlier values). None stands
    for a value with no literal prefix (a parameter, a call, a dynamic
    string)."""
    node = _strip_methods(node)
    if not isinstance(node, ast.Name):
        return [_literal_prefix(node)]
    if node.id in seen:
        return [None]
    values = [
        v
        for v in names.get(node.id, [])
        if not (
            isinstance(stripped := _strip_methods(v), ast.Name)
            and stripped.id == node.id
        )
    ]
    if not values:
        return [None]
    return [
        prefix
        for value in values
        for prefix in _op_name_prefixes(value, names, seen | {node.id})
    ]


def _name_argument(call: ast.Call, keywords: tuple[str, ...]) -> ast.AST | None:
    """The first positional argument of `call`, else its first keyword
    argument named in `keywords`, else None."""
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg in keywords:
            return kw.value
    return None


def _op_name_errors(tree: ast.AST, model: str) -> list[tuple[int, str]]:
    """(line, problem) for each custom op registered without the model name.

    Registrars are any callee ending in ``jax_op`` (``pallas.jax_op``,
    ``sharded_jax_op``, wrappers) plus ``custom_op`` / ``define``, and a
    ``Library(ns, ...)`` must use the model's namespace. A ``jax_op`` name
    must resolve to a literal prefix (through local, enclosing or module
    assignments), and so must ``custom_op`` names and ``Library``
    namespaces; ``define`` schemas are checked when they are qualified
    (``ns::op``). The name is the first positional argument or the
    ``name``/``ns`` keyword. Every value a name may hold is checked. Calls of
    a name assigned in scope (``jax_op = pallas.jax_op(...)`` then
    ``jax_op(q)``) or of ``self.<x>`` attributes call an op object, not a
    registrar."""
    bad = []
    for nodes, names in _scopes(tree):
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in names:
                continue
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "self"
            ):
                continue
            callee = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", None)
            ) or ""
            if callee == "Library":
                arg = _name_argument(node, ("ns",))
                if arg is None:
                    bad.append((node.lineno, "Library namespace is missing"))
                    continue
                for namespace in _op_name_prefixes(arg, names):
                    if namespace is None:
                        bad.append(
                            (
                                node.lineno,
                                "Library namespace is not a resolvable literal",
                            )
                        )
                    elif namespace != model:
                        bad.append((node.lineno, f"Library({namespace!r})"))
                continue
            is_jax_op = callee.endswith("jax_op")
            if not is_jax_op and callee not in _OP_REGISTRARS:
                continue
            # A define schema may be unqualified: its Library sets the namespace.
            strict = callee != "define"
            arg = _name_argument(node, ("name",))
            if arg is None:
                if strict:
                    bad.append((node.lineno, "op name is missing"))
                continue
            for prefix in _op_name_prefixes(arg, names):
                if prefix is None:
                    if strict:
                        bad.append((node.lineno, "op name is not a resolvable literal"))
                    continue
                if "::" not in prefix:
                    if strict:
                        bad.append((node.lineno, f"{prefix!r} has no namespace"))
                    continue
                namespace, _, op = prefix.partition("::")
                if namespace != model and not op.startswith(f"{model}_"):
                    bad.append((node.lineno, repr(prefix)))
    return sorted(set(bad))


@pytest.mark.parametrize("exp_dir", _experimental_dirs(), ids=lambda d: d.parent.name)
def test_experimental_custom_ops_are_namespaced(exp_dir: Path) -> None:
    model = exp_dir.parent.name
    bad = [
        f"{path.relative_to(SRC)}:{line}: {problem}"
        for path in _py_files(exp_dir)
        for line, problem in _op_name_errors(ast.parse(path.read_text()), model)
    ]
    assert not bad, (
        f"custom ops must be named '{model}::<op>' or '<ns>::{model}_<op>':\n"
        + "\n".join(bad)
    )


def _plan_dirs() -> list[Path]:
    """Experimental directories with a model plan: either plan file present
    (the test then requires both)."""
    return [
        d
        for d in _experimental_dirs()
        if (d / "profiles.py").is_file() or (d / "variants.py").is_file()
    ]


def _targets(value: object):
    """Every ``"module:attr"``-shaped string (one colon) in a variant, valid
    or not: `_profile_errors` rejects those outside `_TARGET`."""
    if isinstance(value, str):
        if _TARGET_SHAPE.match(value):
            yield value
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            yield from _targets(getattr(value, f.name))
    elif isinstance(value, dict):
        for v in value.values():
            yield from _targets(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _targets(v)


def _profile_errors(profiles, variants) -> list[str]:
    """Problems of a plan: a default profile that is not defined, a profile
    naming an unknown slot or variant, a ``"module:attr"``-shaped target that
    is not an absolute ``vllm_torchtpu.<module>:<attr>``, or one that does
    not import (on CPU, as this lane runs)."""
    bad = []
    if profiles.DEFAULT_PROFILE not in profiles.PROFILES:
        bad.append(f"default profile {profiles.DEFAULT_PROFILE!r} is not defined")
    for profile, slots in profiles.PROFILES.items():
        for slot, names in slots.items():
            if slot not in variants:
                bad.append(f"{profile}: unknown slot {slot!r}")
                continue
            for name in (names,) if isinstance(names, str) else names:
                if name not in variants[slot]:
                    bad.append(f"{profile}: {slot}={name!r}")
    for slot, by_name in variants.items():
        for name, variant in by_name.items():
            for target in _targets(variant):
                if not _TARGET.match(target):
                    bad.append(
                        f"{slot}={name}: {target} is not a "
                        "'vllm_torchtpu.<module>:<attr>' target"
                    )
                    continue
                module, _, attr = target.partition(":")
                try:
                    resolved = hasattr(importlib.import_module(module), attr)
                except ImportError:
                    resolved = False
                if not resolved:
                    bad.append(f"{slot}={name}: {target} does not resolve")
    return bad


@pytest.mark.parametrize("exp_dir", _plan_dirs(), ids=lambda d: d.parent.name)
def test_experimental_profiles_resolve(exp_dir: Path) -> None:
    missing = [f for f in ("profiles.py", "variants.py") if not (exp_dir / f).is_file()]
    assert not missing, f"{exp_dir.relative_to(SRC)} has a model plan without {missing}"
    package = f"vllm_torchtpu.models.{exp_dir.parent.name}.experimental"
    profiles = importlib.import_module(f"{package}.profiles")
    variants = importlib.import_module(f"{package}.variants").VARIANTS
    bad = _profile_errors(profiles, variants)
    assert not bad, "\n".join(bad)


# Must-fail controls: the checks above run only over existing experimental
# directories, so the helpers are exercised here on snippets.

_PKG = "vllm_torchtpu.models.m"


@pytest.mark.parametrize(
    ("src", "package", "want"),
    [
        ("from .experimental import k\n", _PKG, [(1, "m", True)]),
        ("from . import experimental\n", _PKG, [(1, "m", True)]),
        ("from ..experimental.ops import k\n", f"{_PKG}.sub", [(1, "m", True)]),
        (
            "import vllm_torchtpu.models.other.experimental.ops\n",
            _PKG,
            [(1, "other", True)],
        ),
        ("def f():\n    from .experimental import k\n", _PKG, [(2, "m", False)]),
        ('T = "vllm_torchtpu.models.m.experimental.ops:fn"\n', _PKG, [(1, "m", False)]),
        ("from .layers import k\n", _PKG, []),
        (
            "import importlib\n"
            'm = importlib.import_module(".experimental.ops", __package__)\n',
            _PKG,
            [(2, "m", True)],
        ),
        (
            'm = import_module(".experimental", package="vllm_torchtpu.models.o")\n',
            _PKG,
            [(1, "o", True)],
        ),
        (
            'm = __import__("vllm_torchtpu.models.other.experimental")\n',
            _PKG,
            [(1, "other", True)],
        ),
        (
            "def f():\n"
            "    return importlib.import_module("
            '"vllm_torchtpu.models.m.experimental")\n',
            _PKG,
            [(2, "m", False)],
        ),
        (
            "import vllm_torchtpu.models.m.experimental, "
            "vllm_torchtpu.models.other.experimental\n",
            _PKG,
            [(1, "m", True), (1, "other", True)],
        ),
        (
            'm = importlib.import_module(f"{__name__}.experimental")\n',
            _PKG,
            [(1, COMPUTED, True)],
        ),
        (
            'def f(n):\n    return importlib.import_module(n + ".experimental")\n',
            _PKG,
            [(2, COMPUTED, False)],
        ),
        (
            'm = __import__("experimental", globals(), locals(), [], 1)\n',
            _PKG,
            [(1, "m", True)],
        ),
        (
            'm = __import__("experimental", level=1)\n',
            "vllm_torchtpu.models.other",
            [(1, "other", True)],
        ),
        ('m = __import__("experimental", level=lvl)\n', _PKG, [(1, COMPUTED, True)]),
        ('m = __import__("experimental")\n', _PKG, []),
        (
            'm = __import__("", globals(), locals(), ["experimental"], 1)\n',
            _PKG,
            [(1, "m", True)],
        ),
        (
            'm = __import__("vllm_torchtpu.models.o", fromlist=("experimental",))\n',
            _PKG,
            [(1, "o", True)],
        ),
        (
            'm = __import__("", globals(), locals(), xs, 1)\n',
            _PKG,
            [(1, COMPUTED, True)],
        ),
        ('m = __import__("experimental", fromlist=None)\n', _PKG, []),
        (
            'm = __import__("vllm_torchtpu.models.other.experimental", level=lvl)\n',
            _PKG,
            [(1, COMPUTED, True), (1, "other", False)],
        ),
    ],
)
def test_experimental_refs_controls(src, package, want) -> None:
    assert _experimental_refs(ast.parse(src), package) == want


@pytest.mark.parametrize(
    ("src", "path_model", "in_experimental"),
    [
        ("x = __import__(N, level=lvl)\n", None, False),  # shared code
        ("x = __import__(N, level=lvl)\n", "m", True),  # experimental file
        ("def f():\n    return __import__(N, level=lvl)\n", "m", False),  # lazy
    ],
)
def test_computed_level_literal_name_is_checked(
    src, path_model, in_experimental
) -> None:
    """A literal name with a computed ``level`` still names another model's
    experimental code, wherever the call is."""
    src = src.replace("N", '"vllm_torchtpu.models.other.experimental"')
    errors = [
        _boundary_error(path_model, in_experimental, ref_model, top)
        for _, ref_model, top in _experimental_refs(ast.parse(src), _PKG)
    ]
    assert "imports other/experimental" in errors


_EXP_PKG = f"{_PKG}.experimental"


@pytest.mark.parametrize(
    ("src", "want", "package"),
    [
        (src, want, "")
        for src, want in [
            ('import os\nx = os.environ["X"]\n', [2]),
            ('import os\nx = os.getenv("X")\n', [2]),
            ('from os import environ\nx = environ["X"]\n', [1, 2]),
            ("from vllm import envs as vllm_envs\nx = vllm_envs.VLLM_X\n", [1, 2]),
            (
                "from vllm_torchtpu import envs as tpu_envs\na = 1\nx = tpu_envs.X\n",
                [1, 3],
            ),
            ("from vllm_torchtpu.envs import X\ny = X\n", [1, 2]),
            ("import vllm\nx = vllm.envs.VLLM_X\n", [2]),
            ("import os\np = os.path.join('a', 'b')\n", []),
            ("from vllm_torchtpu import utils\nx = utils.cdiv(3, 2)\n", []),
        ]
    ]
    + [
        ("from .... import envs\nx = envs.X\n", [1, 2], _EXP_PKG),
        ("from ....envs import X\ny = X\n", [1, 2], _EXP_PKG),
        ("from ...m import envs\nx = envs.X\n", [], _EXP_PKG),
    ],
)
def test_env_reads_controls(src, want, package) -> None:
    assert _env_reads(ast.parse(src), package) == want


@pytest.mark.parametrize(
    ("src", "want", "package"),
    [
        ('import os\nx = os.environ["X"]\n', {"X"}, ""),
        ('import os\nx = os.environ.get("X", "")\n', {"X"}, ""),
        ('from os import getenv\nx = getenv("X")\n', {"X"}, ""),
        ("import os\nx = os.environ[name]\n", set(), ""),
        ('import os\nx = os.path.join("X")\n', set(), ""),
    ],
)
def test_env_reads_keys_controls(src, want, package) -> None:
    keys = {key for _, _, key in env_reads(ast.parse(src), package) if key}
    assert keys == want


@pytest.mark.parametrize(
    ("src", "want", "package"),
    [
        (
            "import vllm_torchtpu\nx = vllm_torchtpu.envs.X\n",
            "vllm_torchtpu.envs.X",
            "",
        ),
        ("from vllm_torchtpu.envs import X\ny = X\n", "vllm_torchtpu.envs.X", ""),
        ("from .... import envs\nx = envs.X\n", "vllm_torchtpu.envs.X", _EXP_PKG),
    ],
)
def test_env_reads_names_controls(src, want, package) -> None:
    assert want in {name for _, name, _ in env_reads(ast.parse(src), package)}


@pytest.mark.parametrize(
    ("src", "bad_lines"),
    [
        ('pallas.jax_op("pallas::foo", f)\n', [1]),
        ('pallas.jax_op("pallas::m_foo", f)\n', []),
        ('pallas.jax_op("m::foo", f)\n', []),
        (
            'def g(x):\n    op_name = f"pallas::gdn_{x}"\n'
            "    pallas.jax_op(op_name, f)\n",
            [3],
        ),
        (
            'def g(x):\n    name = f"pallas::m_draft_{x}".replace(".", "p")\n'
            "    pcp_streaming_jax_op(name, f)\n",
            [],
        ),
        (
            'def g(x):\n    name = f"pallas::draft_{x}"\n'
            '    name = name.replace(".", "p")\n'
            "    sharded_jax_op(name, f)\n",
            [4],
        ),
        ("def g(name):\n    pallas.jax_op(name, f)\n", [2]),
        ('torch.library.custom_op("other::foo")\n', [1]),
        ('lib.define("foo(Tensor x) -> Tensor")\n', []),
        (
            'def g():\n    jax_op = pallas.jax_op("pallas::m_a", f)\n'
            "    def op(q):\n        return jax_op(q)\n",
            [],
        ),
    ],
)
def test_op_name_controls(src, bad_lines) -> None:
    assert [line for line, _ in _op_name_errors(ast.parse(src), "m")] == bad_lines


@pytest.mark.parametrize(
    ("model", "in_experimental", "ref_model", "top", "bad"),
    [
        (None, False, "m", False, True),  # shared code, even lazily
        ("m", False, "other", False, True),  # outer file, another model, lazy
        ("m", True, "other", False, True),  # experimental, another model
        ("m", False, "m", True, True),  # outer file, own, module level
        ("m", False, "m", False, False),  # outer file, own, lazy
        ("m", True, "m", True, False),  # experimental, own
        ("m", False, COMPUTED, True, True),  # outer file, computed, module level
        ("m", False, COMPUTED, False, False),  # outer file, computed, lazy
        ("m", True, COMPUTED, True, False),  # experimental, computed
        (None, False, COMPUTED, True, False),  # shared code, computed
    ],
)
def test_boundary_error_controls(model, in_experimental, ref_model, top, bad) -> None:
    assert (_boundary_error(model, in_experimental, ref_model, top) is not None) == bad


@pytest.mark.parametrize(
    ("src", "bad_lines"),
    [
        ('NAME = "pallas::foo"\ndef g():\n    pallas.jax_op(NAME, f)\n', [3]),
        ('NAME = "pallas::m_foo"\ndef g():\n    pallas.jax_op(NAME, f)\n', []),
        ("def g(self, q):\n    return self._attend_jax_op(q)\n", []),
        ('lib = Library("other", "DEF")\n', [1]),
        ('lib = Library("m", "DEF")\n', []),
        ('lib = Library(ns="other", kind="DEF")\n', [1]),
        ('def g(ns):\n    lib = Library(ns, "DEF")\n', [2]),
        ('pallas.jax_op(name="pallas::foo", fn=f)\n', [1]),
        ('pallas.jax_op(name="pallas::m_foo", fn=f)\n', []),
        ('torch.library.custom_op(name="m::foo")\n', []),
        ("def g(x):\n    torch.library.custom_op(x)\n", [2]),
        (
            'def g(x):\n    name: str = f"pallas::foo_{x}"\n'
            "    pallas.jax_op(name, f)\n",
            [3],
        ),
        (
            'NAME = "pallas::m_foo"\ndef g(x):\n    NAME = x\n'
            "    pallas.jax_op(NAME, f)\n",
            [4],
        ),
        ('NAME = "pallas::m_foo"\ndef g(NAME):\n    pallas.jax_op(NAME, f)\n', [3]),
        (
            'def g(c):\n    if c:\n        name = "pallas::m_a"\n    else:\n'
            '        name = "pallas::b"\n    pallas.jax_op(name, f)\n',
            [6],
        ),
        (
            'def g(x):\n    name = "pallas::m_a"\n    name = x\n'
            "    pallas.jax_op(name, f)\n",
            [4],
        ),
        (
            "from torch_tpu._internal.pallas import jax_op\n"
            "def g():\n    jax_op = 1\n"
            'def h():\n    jax_op("pallas::foo", f)\n',
            [5],
        ),
        (
            "def g(name=None):\n    if name is None:\n"
            '        name = "pallas::m_a"\n    pallas.jax_op(name, f)\n',
            [4],
        ),
        (
            'NAME = "pallas::m_a"\ndef g(xs):\n    for NAME in xs:\n'
            "        pallas.jax_op(NAME, f)\n",
            [4],
        ),
        (
            'NAME = "pallas::m_a"\ndef g(c):\n    with c as NAME:\n'
            "        pallas.jax_op(NAME, f)\n",
            [4],
        ),
        (
            'NAME = "pallas::m_a"\ndef g(p):\n    NAME, _ = p\n'
            "    pallas.jax_op(NAME, f)\n",
            [4],
        ),
        (
            'def g(xs):\n    for x in xs:\n        name = "pallas::m_a"\n'
            "        pallas.jax_op(name, f)\n",
            [],
        ),
        (
            'NAME = "pallas::m_a"\ndef g(xs):\n'
            "    return [pallas.jax_op(NAME, f) for NAME in xs]\n",
            [3],
        ),
        (
            'NAME = "pallas::m_a"\ndef g(xs):\n'
            "    return {k: pallas.jax_op(NAME, f) for k, NAME in xs}\n",
            [3],
        ),
        (
            'NAME = "pallas::m_a"\nops = list(pallas.jax_op(NAME, f) for NAME in xs)\n',
            [2],
        ),
        (
            'NAME = "pallas::m_a"\ndef g(xs):\n'
            "    return [pallas.jax_op(NAME, f) for x in xs]\n",
            [],
        ),
        ('NAME = "pallas::m_a"\ng = lambda NAME: pallas.jax_op(NAME, f)\n', [2]),
        ('NAME = "pallas::m_a"\ng = lambda x: pallas.jax_op(NAME, f)\n', []),
        (
            'NAME = "pallas::m_a"\ndef g(xs):\n    if NAME := xs:\n'
            "        pallas.jax_op(NAME, f)\n",
            [4],
        ),
        (
            'NAME = "pallas::m_a"\ndef g(xs):\n    ys = [(NAME := x) for x in xs]\n'
            "    pallas.jax_op(NAME, f)\n",
            [4],
        ),
    ],
)
def test_op_name_scope_controls(src, bad_lines) -> None:
    assert [line for line, _ in _op_name_errors(ast.parse(src), "m")] == bad_lines


def test_profile_errors_controls() -> None:
    from types import SimpleNamespace

    variants = {
        "slot": {
            "good": {"impl": "vllm_torchtpu.envs:environment_variables"},
            "missing": {"impl": "vllm_torchtpu.envs:no_such_attr"},
        }
    }
    ok = SimpleNamespace(DEFAULT_PROFILE="p", PROFILES={"p": {"slot": "good"}})
    assert _profile_errors(ok, {"slot": {"good": variants["slot"]["good"]}}) == []
    bad = SimpleNamespace(
        DEFAULT_PROFILE="q", PROFILES={"p": {"slot": "nope", "other": "x"}}
    )
    errors = _profile_errors(bad, variants)
    assert len(errors) == 4, errors  # default, unknown variant, slot, target
    mistyped = {
        "slot": {
            "good": {
                "a": "models.m.experimental.ops:fn",
                "b": "vllm_torchtpu.models.m:Cls.fn",
                "c": "pallas::m_op",  # an op name, not a target
            }
        }
    }
    errors = _profile_errors(ok, mistyped)
    assert len(errors) == 2, errors
    assert all("is not a 'vllm_torchtpu.<module>:<attr>' target" in e for e in errors)


@pytest.mark.parametrize("present", ["profiles.py", "variants.py"])
def test_plan_dirs_finds_a_plan_with_one_file(tmp_path, monkeypatch, present):
    """A directory with only one plan file is still checked (and the profile
    test then fails on the missing one) instead of being skipped."""
    exp_dir = tmp_path / "m" / "experimental"
    exp_dir.mkdir(parents=True)
    (exp_dir / present).write_text("")
    (tmp_path / "other" / "experimental").mkdir(parents=True)
    monkeypatch.setattr(sys.modules[__name__], "MODELS", tmp_path)
    assert _plan_dirs() == [exp_dir]
