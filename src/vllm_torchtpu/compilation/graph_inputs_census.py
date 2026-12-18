# SPDX-License-Identifier: Apache-2.0
"""TPU_HOST_LOG_GRAPH_INPUTS: one log line set per compiled graph with at least
that many inputs, counting its placeholders by source kind and by name group.

Every graph input is one PJRT argument per call (~0.37 us each on the c16
backbone after TPU_HOST_FWD_DIRECT), so this census says which inputs are
per-step metadata and which are invariant weights / caches that a stacked
layout could fold into fewer arguments. Log only: nothing in the graph or the
call changes.

Dynamo names a placeholder after its source, e.g.
``l_self_modules_layers_modules_3_modules_mlp_parameters_w13_``; the group is
that name with every layer index replaced by ``N``.
"""

from __future__ import annotations

import collections
import re
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_LAYER_INDEX = re.compile(r"(?<=_)\d+(?=_)")
_SEEN: set[tuple[int, str, int]] = set()


def _kind(name: str) -> str:
    if "_parameters_" in name:
        return "parameter"
    if "_buffers_" in name:
        return "buffer"
    if name.startswith(("g_", "G_")) or "_globals_" in name:
        return "global"
    if "_modules_" in name or name.startswith(("l_self_", "L_self_")):
        return "module_attr"
    return "argument"


def _desc(v: Any) -> str:
    if isinstance(v, torch.Tensor):
        return f"{str(v.dtype).removeprefix('torch.')}{list(v.shape)}"
    return type(v).__name__


def census(graph: torch.fx.GraphModule, example_inputs: list[Any] | None = None) -> dict:
    """{"total", "kinds": Counter, "groups": [(group, kind, count, example,
    anchor_only)]}
    over the graph's placeholders (example values from the node meta, else
    from `example_inputs` in placeholder order)."""
    nodes = [n for n in graph.graph.nodes if n.op == "placeholder"]
    kinds: collections.Counter = collections.Counter()
    groups: dict[str, list] = {}
    sources: dict[str, str] = {}
    for i, node in enumerate(nodes):
        name = node.name
        kind = _kind(name)
        kinds[kind] += 1
        value = node.meta.get("example_value", node.meta.get("val"))
        if value is None and example_inputs is not None and i < len(example_inputs):
            value = example_inputs[i]
        if not isinstance(value, torch.Tensor):
            kinds["non_tensor"] += 1
        group = _LAYER_INDEX.sub("N", name)
        g = groups.setdefault(group, [group, kind, 0, _desc(value), 0])
        g[2] += 1
        if group not in sources:
            sources[group] = _source(node)
        if _anchor_only(node):
            g[4] += 1
            kinds["anchor_only"] += 1
    ordered = sorted(groups.values(), key=lambda g: (-g[2], g[0]))
    return {"total": len(nodes), "kinds": kinds, "groups": [tuple(g) for g in ordered], "sources": sources}


def _source(node: Any) -> str:
    """Dynamo's source of the placeholder (e.g. ``L['self']._modules['layers']._modules['N']._buffers['_rx_copies']``,
    layer indices as N): the real attribute names, which the placeholder name loses (leading underscores dropped).
    '' when the graph carries no Dynamo metadata."""
    ga = node.meta.get("grapharg")
    src = getattr(ga, "source", None)
    name = getattr(src, "name", None)
    if callable(name):
        name = name()
    return re.sub(r"(?<=\[')\d+(?='\])|(?<=\[)\d+(?=\])", "N", name) if isinstance(name, str) else ""


def _anchor_only(node: Any) -> bool:
    """Whether every use of the placeholder is an MKB anchor op (an input no
    computation of this graph reads)."""
    users = list(node.users)
    return bool(users) and all("mkb_anchor" in str(u.target) for u in users)


def log_census(
    graph: torch.fx.GraphModule,
    example_inputs: list[Any] | None,
    min_inputs: int,
    tag: str,
    top: int = 60,
) -> dict | None:
    """Log `census` once per (input count, first placeholder, anchor-only
    count) when the graph
    has at least `min_inputs` placeholders."""
    nodes = [n for n in graph.graph.nodes if n.op == "placeholder"]
    if min_inputs <= 0 or len(nodes) < min_inputs:
        return None
    c = census(graph, example_inputs)
    # Two traces with the same inputs can differ in which ones only the anchor reads.
    sig = (len(nodes), nodes[0].name if nodes else "", c["kinds"]["anchor_only"])
    if sig in _SEEN:
        return None
    _SEEN.add(sig)
    logger.info(
        "TPU_HOST_LOG_GRAPH_INPUTS %s: %d inputs, kinds %s, %d groups",
        tag,
        c["total"],
        dict(c["kinds"]),
        len(c["groups"]),
    )
    for group, kind, count, example, anchor_only in c["groups"][:top]:
        logger.info(
            "TPU_HOST_LOG_GRAPH_INPUTS %s group %4d x %-10s anchor-only %4d %s %s src %s",
            tag,
            count,
            kind,
            anchor_only,
            example,
            group[:200],
            c["sources"].get(group, "")[-160:],
        )
    return c
