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
"""Static audit of Pallas ``collective_id`` values (CPU only, AST based).

A Pallas TPU kernel's ``collective_id`` names its barrier semaphore: every
kernel on one id shares one semaphore per device. A kernel whose barrier spans
only a subgroup of the TP ranks (one DCP group, one lane, one pair) lets the
subgroups drift apart; a rank of another subgroup that already runs a TP-wide
kernel on the same id then signals into the subgroup kernel's barrier and can
release it before its real peers entered the call (a hang or a corrupted
exchange). The rule:

  FAIL if an id is used by a subgroup-scoped family and by any other family
  that can be live in the same served (MiniMax-M3) program.

Sites are ``collective_id=`` keywords of ``CompilerParams`` /
``TPUCompilerParams`` / ``pallas_call`` / ``dict`` calls. Values resolve
through literals, module constants and cross-module aliases
(``msa_dcp_fused._COLLECTIVE_ID``, ``ar.COLLECTIVE_ID``); a value that comes
from a function argument or a local is reported "dynamic".

A family is a module (dotted path under ``vllm_torchtpu``), split further by
`SITE_FAMILY` where one module holds kernels of different scopes. Scopes are
"all" (every TP rank is in the call and no rank leaves it before all entered)
or "subgroup:<axis>". The scanner infers a hint from the barrier semaphore's
``semaphore_signal`` device ids (a ``{axis: ...}`` dict: subgroup; a 1-tuple
over a ``for d in range(n)`` loop: all); `DECLARED_SCOPE` overrides it.

    python -m vllm_torchtpu.kernels.collectives.collective_id_audit [--root DIR]
        [--allow-known]

prints the table and exits 1 on a clash (with ``--allow-known``: only on a
clash not in `KNOWN_CLASHES`).
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import sys
from collections import defaultdict
from typing import Iterable

PACKAGE = "vllm_torchtpu"
_SITE_CALLS = frozenset({"CompilerParams", "TPUCompilerParams", "pallas_call", "dict"})
DYNAMIC = "dynamic"

# (module, outermost enclosing function) -> family, for modules whose kernels
# differ in scope.
SITE_FAMILY: dict[tuple[str, str], str] = {
    ("kernels.collectives.tp_all_reduce", "_group_call"): (
        "kernels.collectives.tp_all_reduce:group_exchange"
    ),
}

# family -> (scope, one-line justification), for families whose scope the
# signal-pattern hint cannot settle (variable axis names, peer lists, helper
# indirection). Families whose barrier signals every rank of a
# `for d in range(n)` loop are inferred "all" and are not listed (markov_argmax,
# qar_all_reduce, qar_reduce_scatter, residual_ar, moe_tp_decode.all_reduce,
# fused_moe.v2, adaptive_fused_moe, mega_moe, fused_moe_decode).
DECLARED_SCOPE: dict[str, tuple[str, str]] = {
    "kernels.fused_moe.v2.kernel": (
        "all", "entry barrier `_signal_all` signals every i in range(ep) of the EP mesh"),
    "kernels.collectives.tp_all_reduce": (
        "all", "barrier signals every d in range(n) of the 1-D TP mesh"),
    "kernels.collectives.tp_all_reduce:group_exchange": (
        "subgroup:group", "barrier signals peer(j), j < g: only its stride group"),
    "kernels.collectives.tp_all_reduce_hier": (
        "all", "8-rank hierarchical AR; flat branch signals all _N, hier branch "
               "sibling + chip peers and the hops reach every rank before exit"),
    "kernels.collectives.tp_all_reduce_rh": (
        "all", "barrier on sib/p2/p3 (+ diag in the 1hop kernels; all 3 hypercube "
               "dims); recursive halving "
               "needs every rank's data before any rank leaves"),
    "kernels.collectives.pair_reduce_scatter": (
        "all", "8-core RS; two barrier rounds over partner, d^2, d^4, d^6 reach "
               "all 8 ranks (XOR closure) before any rank leaves"),
    "kernels.collectives.pair_lse_merge": (
        "subgroup:pair", "barrier signals one peer (meta_ref[0]) and waits 1: "
                         "disjoint pairs drift independently"),
    "kernels.collectives.axis_all_gather": (
        "subgroup:dcp", "device_id={mesh_axis: d}; served with the dcp axis of "
                        "the (lane, dcp) mesh (msa_dcp_heads._all_gather)"),
    "kernels.experimental.moe_tp_decode.kernel": (
        "all", "fused MoE + moe_tp_decode.all_reduce barrier over all n ranks"),
    "kernels.experimental.mkb.dcp4_stage": (
        "subgroup:dcp", "device_id={axis: peer(k)}, waits dcp - 1: one lane's "
                        "DCP-4 group"),
    "models.minimax_m3.kernels.msa_dcp_heads": (
        "subgroup:dcp", "device_id={axis: d} for d < dcp, waits dcp: one DCP "
                        "group (page exchange)"),
    "models.minimax_m3.kernels.msa_dcp_fused": (
        "subgroup:dcp", "device_id={axis: 1 - me}, waits 1: one lane's DCP-2 pair"),
    "models.minimax_m3.kernels.msa_dcp_fused4": (
        "subgroup:dcp", "device_id={axis: peer(k)}, waits dcp - 1: one lane's "
                        "DCP-4 group"),
    "kernels.deepseek_v4.o_projection": (
        "subgroup:ring", "barrier signals one ring neighbor, waits 1"),
    "kernels.collectives.all_gather_matmul": (
        "subgroup:ring", "util.local_barrier: left/right ring neighbors only"),
    "kernels.kimi_k3.collectives": (
        "all", "ring collectives over the whole kimi mesh"),
}

# Families that never run in a MiniMax-M3 served program (other models, or
# no in-tree caller). Keep short; every entry needs its reason.
NOT_CORESIDENT: dict[str, str] = {
    "kernels.kimi_k3.collectives": "Kimi-K3 model only",
    "kernels.deepseek_v4.o_projection": "DeepSeek-V4 model only",
    "kernels.experimental.fused_moe_decode.fused_moe_decode_kernel": (
        "experimental decode MoE, not armed for MiniMax-M3"),
    "kernels.collectives.all_gather_matmul": "no in-tree caller",
}

# Family pairs that never share one program (one server runs one DCP size).
MUTUALLY_EXCLUSIVE: frozenset[frozenset[str]] = frozenset({
    frozenset({"models.minimax_m3.kernels.msa_dcp_fused",
               "models.minimax_m3.kernels.msa_dcp_fused4"}),  # DCP-2 vs DCP-4
})

# (id, subgroup family) clashes found and reported on 2026-12-12; listed so
# `--allow-known` can gate on new clashes only. Not a fix: see
# levers/megakernel/stall/COLLECTIVE_ID_AUDIT.md.
KNOWN_CLASHES: frozenset[tuple[int, str]] = frozenset({
    (0, "kernels.collectives.pair_lse_merge"),
    (0, "models.minimax_m3.kernels.msa_dcp_heads"),
    (0, "models.minimax_m3.kernels.msa_dcp_fused"),
    (0, "models.minimax_m3.kernels.msa_dcp_fused4"),
})


@dataclasses.dataclass(frozen=True)
class Site:
    module: str  # dotted, relative to the package
    path: str
    line: int
    family: str
    expr: str  # source of the collective_id value
    value: int | None | str  # int, None (no barrier) or DYNAMIC
    note: str = ""


@dataclasses.dataclass(frozen=True)
class Clash:
    cid: int
    subgroup_family: str
    others: tuple[str, ...]


# --------------------------------------------------------------------------
# Module index and value resolution
# --------------------------------------------------------------------------


class _Module:
    def __init__(self, name: str, path: str, tree: ast.Module):
        self.name = name  # full dotted name
        self.path = path
        self.tree = tree
        self.assigns: dict[str, ast.expr] = {}
        self.imports: dict[str, str] = {}  # local name -> full dotted target
        package = name if path.endswith("__init__.py") else name.rpartition(".")[0]
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        self.assigns[t.id] = node.value
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self.imports[a.asname] = a.name
                    else:
                        self.imports[a.name.split(".")[0]] = a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".")
                    parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([base] if base else []))
                for a in node.names:
                    self.imports[a.asname or a.name] = f"{base}.{a.name}"


class Index:
    def __init__(self, root: str, package: str = PACKAGE):
        """root: the directory of the package (…/src/vllm_torchtpu)."""
        self.root = os.path.abspath(root)
        self.package = package
        self.modules: dict[str, _Module] = {}
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, self.root)[:-3].replace(os.sep, ".")
                if rel.endswith("__init__"):
                    rel = rel[: -len("__init__")].rstrip(".")
                name = f"{package}.{rel}" if rel else package
                try:
                    with open(path, encoding="utf-8") as f:
                        tree = ast.parse(f.read(), path)
                except (SyntaxError, UnicodeDecodeError):
                    continue
                self.modules[name] = _Module(name, path, tree)

    def short(self, name: str) -> str:
        return name[len(self.package) + 1 :] if name.startswith(self.package + ".") else name

    def _symbol(self, target: str, depth: int):
        """A dotted target -> (module, constant expr) / module / None."""
        if target in self.modules:
            return self.modules[target]
        mod, _, sym = target.rpartition(".")
        if mod in self.modules:
            return self._resolve_name(self.modules[mod], sym, depth + 1)
        return None

    def _resolve_name(self, mod: _Module, name: str, depth: int):
        if depth > 20:
            return None
        if name in mod.assigns:
            return self.resolve(mod, mod.assigns[name], frozenset(), depth + 1)
        if name in mod.imports:
            return self._symbol(mod.imports[name], depth + 1)
        return None

    def resolve(self, mod: _Module, expr: ast.expr, local: frozenset, depth: int = 0):
        """-> int | None | _Module | DYNAMIC-marker (str) | unresolvable (str)."""
        if depth > 20:
            return DYNAMIC
        if isinstance(expr, ast.Constant) and (
            expr.value is None or (isinstance(expr.value, int) and not isinstance(expr.value, bool))
        ):
            return expr.value
        if isinstance(expr, ast.Name):
            if expr.id in local:
                return DYNAMIC
            got = self._resolve_name(mod, expr.id, depth)
            return DYNAMIC if got is None else got
        if isinstance(expr, ast.Attribute):
            base = self.resolve(mod, expr.value, local, depth + 1)
            if isinstance(base, _Module):
                got = self._resolve_name(base, expr.attr, depth + 1)
                return DYNAMIC if got is None else got
            return DYNAMIC
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            a = self.resolve(mod, expr.left, local, depth + 1)
            b = self.resolve(mod, expr.right, local, depth + 1)
            if isinstance(a, int) and isinstance(b, int):
                return a + b if isinstance(expr.op, ast.Add) else a - b
        return DYNAMIC


# --------------------------------------------------------------------------
# Site scan
# --------------------------------------------------------------------------


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _local_names(fn: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> set[str]:
    args = fn.args
    names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    if not isinstance(fn, ast.Lambda):
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
    return names


def _param_default(fn, name: str):
    args = fn.args
    pos = args.posonlyargs + args.args
    for a, d in zip(pos[len(pos) - len(args.defaults):], args.defaults):
        if a.arg == name:
            return d
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        if a.arg == name and d is not None:
            return d
    return None


def _walk_with_scopes(tree: ast.AST):
    """Yields (node, enclosing function stack)."""
    stack: list = []

    def visit(node):
        is_fn = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        if is_fn:
            stack.append(node)
        yield node, tuple(stack)
        for child in ast.iter_child_nodes(node):
            yield from visit(child)
        if is_fn:
            stack.pop()

    yield from visit(tree)


def scan(index: Index) -> list[Site]:
    sites: list[Site] = []
    for name, mod in sorted(index.modules.items()):
        short = index.short(name)
        if short.endswith("collective_id_audit"):
            continue
        for node, fns in _walk_with_scopes(mod.tree):
            if not isinstance(node, ast.Call) or _call_name(node.func) not in _SITE_CALLS:
                continue
            for kw in node.keywords:
                if kw.arg != "collective_id":
                    continue
                local: set[str] = set()
                for fn in fns:
                    local |= _local_names(fn)
                value = index.resolve(mod, kw.value, frozenset(local))
                note = ""
                if isinstance(value, _Module):
                    value = DYNAMIC
                if value == DYNAMIC and isinstance(kw.value, ast.Name):
                    for fn in reversed(fns):
                        d = _param_default(fn, kw.value.id) if not isinstance(fn, ast.Lambda) else None
                        if d is not None:
                            dv = index.resolve(mod, d, frozenset())
                            note = f"argument `{kw.value.id}` (default {dv!r})"
                            break
                    else:
                        note = f"from `{kw.value.id}` (argument / local)"
                outer = next(
                    (f.name for f in fns if not isinstance(f, ast.Lambda)), "<module>"
                )
                family = SITE_FAMILY.get((short, outer), short)
                sites.append(Site(
                    module=short,
                    path=os.path.relpath(mod.path, os.path.dirname(index.root)),
                    line=kw.value.lineno,
                    family=family,
                    expr=ast.unparse(kw.value),
                    value=value,
                    note=note,
                ))
    return sites


# --------------------------------------------------------------------------
# Scope inference from the barrier semaphore's signals
# --------------------------------------------------------------------------


def _is_barrier_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _call_name(node.func) == "get_barrier_semaphore"


def _signal_scope(call: ast.Call, loop_vars: set[str], peer_vars: set[str]) -> str:
    dev = next((k.value for k in call.keywords if k.arg == "device_id"), None)
    if dev is None:
        return "?"
    if isinstance(dev, ast.Dict) and len(dev.keys) == 1 and dev.keys[0] is not None:
        key = dev.keys[0]
        axis = key.value if isinstance(key, ast.Constant) else ast.unparse(key)
        return f"subgroup:{axis}"
    if isinstance(dev, ast.Tuple) and len(dev.elts) == 1:
        e = dev.elts[0]
        if isinstance(e, ast.Call) and len(e.args) == 1:  # jnp.int32(i)
            e = e.args[0]
        if isinstance(e, ast.Name) and e.id in loop_vars:
            return "all"
        if isinstance(e, ast.Name) and e.id in peer_vars:
            return "subgroup:peers"  # a loop over a peer list
        if isinstance(e, ast.Name):
            return "subgroup:peer"  # one peer
    return "?"


def infer_scopes(index: Index) -> dict[str, str]:
    """module (short) -> inferred hint: "all", "subgroup:<axis>", "mixed" or "?"."""
    out: dict[str, str] = {}
    for name, mod in index.modules.items():
        found: set[str] = set()
        for fn in ast.walk(mod.tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body_nodes = list(ast.walk(fn))
            if not any(_is_barrier_call(n) for n in body_nodes):
                continue
            barrier_names = {
                t.id
                for n in body_nodes
                if isinstance(n, ast.Assign) and _is_barrier_call(n.value)
                for t in n.targets
                if isinstance(t, ast.Name)
            }
            # Loop variables of `for v in range(...)`.
            loop_vars = {
                n.target.id
                for n in body_nodes
                if isinstance(n, ast.For)
                and isinstance(n.target, ast.Name)
                and isinstance(n.iter, ast.Call)
                and _call_name(n.iter.func) == "range"
            }
            peer_vars = {
                n.target.id
                for n in body_nodes
                if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
            } - loop_vars
            for n in body_nodes:
                if not (isinstance(n, ast.Call) and _call_name(n.func) == "semaphore_signal"):
                    continue
                if not n.args:
                    continue
                first = n.args[0]
                if _is_barrier_call(first) or (
                    isinstance(first, ast.Name) and first.id in barrier_names
                ):
                    found.add(_signal_scope(n, loop_vars, peer_vars))
        if not found:
            continue
        short = index.short(name)
        known = found - {"?"}
        if len(known) == 1 and "?" not in found:
            out[short] = known.pop()
        elif len(known) > 1:
            out[short] = "mixed"
        else:
            out[short] = "?" if not known else f"{known.pop()}?"
    return out


def scope_of(family: str, inferred: dict[str, str]) -> tuple[str, str]:
    """-> (scope, source). Unclassified families count as subgroup."""
    if family in DECLARED_SCOPE:
        return DECLARED_SCOPE[family][0], "declared"
    hint = inferred.get(family.split(":")[0], "?")
    if hint == "all" or hint.startswith("subgroup:") and not hint.endswith("?"):
        return hint, "inferred"
    return "subgroup:unknown", "unclassified"


# --------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------


def _coresident(a: str, b: str) -> bool:
    return frozenset({a, b}) not in MUTUALLY_EXCLUSIVE


def find_clashes(sites: Iterable[Site], inferred: dict[str, str]) -> tuple[list[Clash], list[Site]]:
    """-> (clashes, unresolved co-resident sites)."""
    by_id: dict[int, set[str]] = defaultdict(set)
    unresolved = []
    for s in sites:
        if s.family in NOT_CORESIDENT:
            continue
        if s.value == DYNAMIC:
            unresolved.append(s)
        elif isinstance(s.value, int):
            by_id[s.value].add(s.family)
    clashes = []
    for cid, fams in sorted(by_id.items()):
        for fam in sorted(fams):
            if not scope_of(fam, inferred)[0].startswith("subgroup"):
                continue
            others = tuple(sorted(f for f in fams if f != fam and _coresident(fam, f)))
            if others:
                clashes.append(Clash(cid, fam, others))
    return clashes, unresolved


def format_table(sites: list[Site], inferred: dict[str, str]) -> str:
    rows = [("id", "family", "scope", "source", "co-resident", "file:line", "expr")]
    for s in sorted(sites, key=lambda s: (str(s.value) if not isinstance(s.value, int) else f"{s.value:04d}", s.family, s.line)):
        scope, source = scope_of(s.family, inferred)
        hint = inferred.get(s.family.split(":")[0])
        if source == "declared" and hint and hint != scope:
            source = f"declared (hint {hint})"
        val = "none" if s.value is None else str(s.value)
        if s.note:
            val += f" [{s.note}]"
        if s.value is None:  # no barrier semaphore
            scope = source = "-"
        rows.append((
            val, s.family, scope, source,
            "no" if s.family in NOT_CORESIDENT else "yes",
            f"{s.path}:{s.line}", s.expr,
        ))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def audit(root: str) -> tuple[list[Site], dict[str, str], list[Clash], list[Site]]:
    index = Index(root)
    sites = scan(index)
    inferred = infer_scopes(index)
    clashes, unresolved = find_clashes(sites, inferred)
    return sites, inferred, clashes, unresolved


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), help="package directory (…/src/vllm_torchtpu)")
    p.add_argument("--allow-known", action="store_true",
                   help="exit 0 when every clash is in KNOWN_CLASHES (implies "
                        "--allow-unresolved)")
    p.add_argument("--allow-unresolved", action="store_true",
                   help="report dynamic (unresolvable) collective_id sites without failing")
    args = p.parse_args(argv)
    sites, inferred, clashes, unresolved = audit(args.root)
    print(format_table(sites, inferred))
    print()
    for c in clashes:
        tag = "KNOWN" if (c.cid, c.subgroup_family) in KNOWN_CLASHES else "NEW"
        scope = scope_of(c.subgroup_family, inferred)[0]
        print(f"CLASH [{tag}] id {c.cid}: {c.subgroup_family} ({scope}) shares it with "
              + ", ".join(c.others))
    for s in unresolved:
        print(f"UNRESOLVED {s.family} {s.path}:{s.line} collective_id={s.expr} "
              f"({s.note}): co-resident with MiniMax-M3, cannot be checked")
    new = [c for c in clashes if (c.cid, c.subgroup_family) not in KNOWN_CLASHES]
    allow_unresolved = args.allow_unresolved or args.allow_known
    failing = (new if args.allow_known else clashes) or (
        [] if allow_unresolved else unresolved)
    print("FAIL" if failing else "OK", f"({len(sites)} sites, {len(clashes)} clashes, "
          f"{len(new)} new, {len(unresolved)} unresolved)")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
