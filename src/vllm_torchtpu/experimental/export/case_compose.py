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
"""Composes per-request-count variants of one module into a single module.

TorchTPU's trace cannot lower `torch.cond`, so a drafter that computes only the
step's live requests is lowered once per request count `N`
(`exporter.draft_slot_counts`) and the variants are merged here, at the
StableHLO text level, into one `@main` that runs the smallest `N` holding the
step's requests with `stablehlo.case`. The merged `@main` keeps the signature of
the largest variant, argument and result attributes (sharding, donation,
aliasing) included, so the artifact contract is unchanged: a runtime sees one
`draft_bucket{B}` with the inputs and outputs it always had.

`compose_by_selector` merges variants the same way, choosing between them by
the index a small selector module computes from the same arguments; the
samplers use it for their candidate-block top-k path.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence

_SYMBOL = re.compile(r"(?:func\.func|sdy\.mesh)\s+(?:public\s+|private\s+)?@([\w.$-]+)")
_MAIN_START = "func.func public @main("


def _close(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index just past the bracket closing `text[start]` (an `open_ch`),
    skipping quoted strings and nested brackets of every kind."""
    depth = 0
    i = start
    pairs = {"(": ")", "{": "}", "[": "]", "<": ">"}
    stack: list[str] = []
    while i < len(text):
        c = text[i]
        if c == '"':
            i += 1
            while text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c in pairs and not (c == "<" and text[i - 1 : i + 1] == "-<"):
            stack.append(pairs[c])
            depth += 1
        elif stack and c == stack[-1]:
            stack.pop()
            depth -= 1
            if depth == 0:
                assert text[start] == open_ch and c == close_ch
                return i + 1
        i += 1
    raise ValueError(f"unbalanced {open_ch!r} at {start}")


def _split_top(text: str) -> list[str]:
    """Splits on commas outside quotes and brackets."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(text):
        c = text[i]
        if c == '"':
            j = i + 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            cur.append(text[i : j + 1])
            i = j + 1
            continue
        if c in "([{<":
            depth += 1
        elif c in ")]}>":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _type_of(entry: str) -> str:
    """The type of an argument (`%arg0: T {attrs}`) or result (`T {attrs}`)."""
    body = entry.split(":", 1)[1].strip() if entry.startswith("%") else entry.strip()
    if body.startswith("tensor<"):
        return body[: _close(body, len("tensor"), "<", ">")]
    return body.split(" ", 1)[0]


def _module_open(text: str) -> tuple[int, int]:
    """`(start, end)` of the module header: `module @name attributes {...} {`,
    `end` just past its body's opening brace."""
    start = text.index("module")
    brace = text.index("{", start)
    attr_at = text.find("attributes", start)
    if 0 <= attr_at < brace:
        brace = text.index("{", _close(text, text.index("{", attr_at), "{", "}"))
    return start, brace + 1


class _Main:
    """The parsed `@main` of a module: its signature and where it sits."""

    def __init__(self, text: str) -> None:
        start = text.find(_MAIN_START)
        if start < 0:
            raise ValueError("variant has no public @main")
        args_open = start + len(_MAIN_START) - 1
        args_close = _close(text, args_open, "(", ")")
        self.args = _split_top(text[args_open + 1 : args_close - 1])
        rest = text[args_close:]
        m = re.match(r"\s*->\s*", rest)
        if m is None:
            raise ValueError("@main has no results")
        pos = args_close + m.end()
        if text[pos] == "(":
            rets_close = _close(text, pos, "(", ")")
            self.rets = _split_top(text[pos + 1 : rets_close - 1])
        else:
            rets_close = pos + len(_type_of(text[pos:]))
            self.rets = [text[pos:rets_close]]
        self.attrs_and_body = text[rets_close:]
        self.start = start
        self.header_end = rets_close
        self.names = [a.split(":", 1)[0].strip() for a in self.args]
        self.arg_types = [_type_of(a) for a in self.args]
        self.ret_types = [_type_of(r) for r in self.rets]


def _branch_functions(text: str, n: int | str) -> str:
    """The module's top-level ops with `@main` renamed `@branch_{n}` (private,
    without argument or result attributes) and every other symbol prefixed."""
    main = _Main(text)
    sig = (
        f"func.func private @branch_{n}("
        + ", ".join(
            f"{a}: {t}" for a, t in zip(main.names, main.arg_types, strict=True)
        )
        + f") -> ({', '.join(main.ret_types)})"
    )
    body = main.attrs_and_body
    # Function attributes after the results (`attributes {...}`) stay off a branch.
    body = body[body.index("{") :]
    text = text[: main.start] + sig + " " + body
    symbols: set[str] = set(_SYMBOL.findall(text)) - {f"branch_{n}"}
    for name in sorted(symbols, key=lambda s: len(s), reverse=True):
        text = re.sub(rf"@{re.escape(name)}\b", f"@b{n}_{name}", text)
    text = text.replace("func.func public", "func.func private")
    _, start = _module_open(text)
    return text[start : text.rindex("}")].strip("\n") + "\n"


def _merge(
    variants: Sequence[tuple[int | str, str]],
    index_lines: Callable[[list[str], list[str]], list[str]],
    extra_bodies: str = "",
) -> str:
    """Merges `variants` (`(tag, MLIR text)`, all with one `@main` signature)
    into one module whose `@main` runs, through `stablehlo.case`, the variant
    at the i32 index `%idx` that `index_lines(names, types)` computes from the
    arguments. The merged `@main` keeps the last variant's signature."""
    largest_text = variants[-1][1]
    largest = _Main(largest_text)
    for tag, text in variants[:-1]:
        other = _Main(text)
        if (other.arg_types, other.ret_types) != (largest.arg_types, largest.ret_types):
            raise ValueError(f"variant {tag} has another @main signature")
    names, types = largest.names, largest.arg_types
    rets = largest.ret_types
    rt = ", ".join(rets)
    call = f"{', '.join(names)}) : ({', '.join(types)}) -> ({rt})"
    results = ", ".join(f"%r#{i}" for i in range(len(rets)))
    regions = "    }, {\n".join(
        f"      %r:{len(rets)} = func.call @branch_{tag}({call}\n"
        f"      stablehlo.return {results} : {rt}\n"
        for tag, _ in variants
    )
    head = largest_text[largest.start : largest.header_end]
    attrs = largest.attrs_and_body[: largest.attrs_and_body.index("{")]
    outs = ", ".join(f"%out#{i}" for i in range(len(rets)))
    lines = [
        f"  {head}{attrs}{{",
        *index_lines(names, types),
        f'    %out:{len(rets)} = "stablehlo.case"(%idx) ({{',
        f"{regions}    }}) : (tensor<i32>) -> ({rt})",
        f"    return {outs} : {rt}",
        "  }",
    ]
    main = "\n".join(lines) + "\n"
    module_start, body_start = _module_open(largest_text)
    module_head = largest_text[module_start:body_start]
    bodies = "".join(_branch_functions(text, tag) for tag, text in variants)
    return f"{module_head}\n{bodies}{extra_bodies}{main}}}\n"


def compose_by_request_count(
    variants: Mapping[int, str],
    *,
    req_dist_arg: int,
    num_seqs_index: int = 2,
) -> str:
    """Merges `variants` (`N` -> MLIR text whose `@main` computes `N` request
    slots) into one module whose `@main` runs the smallest `N` that holds the
    step's request count, read from element `num_seqs_index` of argument
    `req_dist_arg` (`i32[k]`), or the largest. Every variant must have the same
    `@main` argument and result types; the largest `N` must hold every step.
    """
    ns = sorted(variants)
    k = len(ns)
    ki, k1 = f"tensor<{k}xi32>", f"tensor<{k}xi1>"
    i32 = "tensor<i32>"
    lo = num_seqs_index

    def index_lines(names: list[str], types: list[str]) -> list[str]:
        rd, rd_type = names[req_dist_arg], types[req_dist_arg]
        return [
            f"    %s1 = stablehlo.slice {rd} [{lo}:{lo + 1}]"
            f" : ({rd_type}) -> tensor<1xi32>",
            f"    %s = stablehlo.reshape %s1 : (tensor<1xi32>) -> {i32}",
            f"    %ns = stablehlo.constant dense<[{', '.join(map(str, ns))}]> : {ki}",
            f"    %sb = stablehlo.broadcast_in_dim %s, dims = [] : ({i32}) -> {ki}",
            f"    %lt = stablehlo.compare LT, %ns, %sb : ({ki}, {ki}) -> {k1}",
            f"    %one = stablehlo.constant dense<1> : {ki}",
            f"    %zero = stablehlo.constant dense<0> : {ki}",
            f"    %below = stablehlo.select %lt, %one, %zero : {k1}, {ki}",
            f"    %z = stablehlo.constant dense<0> : {i32}",
            "    %count = stablehlo.reduce(%below init: %z) applies stablehlo.add"
            f" across dimensions = [0] : ({ki}, {i32}) -> {i32}",
            f"    %last = stablehlo.constant dense<{k - 1}> : {i32}",
            f"    %idx = stablehlo.minimum %count, %last : {i32}",
        ]

    return _merge([(n, variants[n]) for n in ns], index_lines)


def compose_by_selector(
    variants: Sequence[str],
    selector: str,
    *,
    selector_args: Sequence[int] | None = None,
) -> str:
    """Merges `variants` (MLIR texts whose `@main` share one signature) into
    one module whose `@main` runs variant `i`, where `i` is the i32 scalar that
    `selector`'s `@main` returns for the same arguments (or the subset given by
    `selector_args`), clamped to the variants. TorchTPU cannot lower
    `torch.cond`, so a graph with a cheaper path for some batches is lowered
    once per path and chosen here."""
    sel = _Main(selector)
    main_arg_types = _Main(variants[-1]).arg_types
    if selector_args is not None and any(
        i < 0 or i >= len(main_arg_types) for i in selector_args
    ):
        raise ValueError(
            f"selector_args {list(selector_args)} out of range for "
            f"{len(main_arg_types)} @main arguments"
        )
    expected_arg_types = (
        main_arg_types
        if selector_args is None
        else [main_arg_types[i] for i in selector_args]
    )
    if sel.arg_types != expected_arg_types:
        raise ValueError("selector has another @main argument list")
    if len(sel.ret_types) != 1:
        raise ValueError("selector must return one i32 scalar")
    sel_type = sel.ret_types[0]
    i32 = "tensor<i32>"

    def index_lines(names: list[str], types: list[str]) -> list[str]:
        sel_names = (
            names if selector_args is None else [names[i] for i in selector_args]
        )
        sel_types = (
            types if selector_args is None else [types[i] for i in selector_args]
        )
        call = f"({', '.join(sel_names)}) : ({', '.join(sel_types)}) -> ({sel_type})"
        if sel_type == i32:
            lines = [f"    %sel = func.call @branch_sel{call}"]
        else:
            lines = [
                f"    %sel0 = func.call @branch_sel{call}",
                f"    %sel = stablehlo.reshape %sel0 : ({sel_type}) -> {i32}",
            ]
        return [
            f"    %zero = stablehlo.constant dense<0> : {i32}",
            *lines,
            f"    %last = stablehlo.constant dense<{len(variants) - 1}> : {i32}",
            f"    %low = stablehlo.maximum %sel, %zero : {i32}",
            f"    %idx = stablehlo.minimum %low, %last : {i32}",
        ]

    return _merge(
        list(enumerate(variants)),
        index_lines,
        extra_bodies=_branch_functions(selector, "sel"),
    )
