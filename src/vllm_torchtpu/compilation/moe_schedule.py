# SPDX-License-Identifier: Apache-2.0
"""Order split-SC MoE submissions and independent scale layout copies, start a
chunked prefill kernel when its last activation gather lands, and run index scoring
under the exchanges of shared index scoring.

Graph-only protobuf fields follow openxla/xla's xla/service/hlo.proto.
Unknown fields (including layouts and backend configs) round-trip unchanged.
"""

import gc
import hashlib
import heapq
import itertools
import json
import threading
from pathlib import Path
from typing import Any

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from jax.extend import xla


def module_type():
    file = descriptor_pb2.FileDescriptorProto(
        name="edge_hlo.proto", package="edge", syntax="proto3"
    )

    def message(name, fields):
        msg = file.message_type.add(name=name)
        for name, number, typ, repeated, target in fields:
            f = msg.field.add(
                name=name, number=number, type=typ, label=3 if repeated else 1
            )
            if target:
                f.type_name = ".edge." + target

    message("Metadata", [("op_name", 2, 9, False, None)])
    message(
        "Instruction",
        [
            ("name", 1, 9, False, None),
            ("opcode", 2, 9, False, None),
            ("metadata", 7, 11, False, "Metadata"),
            ("id", 35, 3, False, None),
            ("operand_ids", 36, 3, True, None),
            ("control_predecessor_ids", 37, 3, True, None),
            ("backend_config", 43, 12, False, None),
        ],
    )
    message(
        "Computation",
        [
            ("name", 1, 9, False, None),
            ("instructions", 2, 11, True, "Instruction"),
            ("id", 5, 3, False, None),
            ("root_id", 6, 3, False, None),
        ],
    )
    message("Sequence", [("instruction_ids", 1, 3, True, None)])
    message(
        "ScheduleEntry",
        [("key", 1, 3, False, None), ("value", 2, 11, False, "Sequence")],
    )
    message("Schedule", [("sequences", 1, 11, True, "ScheduleEntry")])
    message(
        "Module",
        [
            ("name", 1, 9, False, None),
            ("computations", 3, 11, True, "Computation"),
            ("entry_computation_id", 6, 3, False, None),
            ("schedule", 7, 11, False, "Schedule"),
        ],
    )
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("edge.Module"))


Module = module_type()


# Name of kernels/fused_moe/v2/activation_all_gather.py's kernel and scope.
ACTIVATION_GATHER = "activation_all_gather"


def _without_views(node: Any, by_id: dict[int, Any]) -> Any:
    while node.opcode in ("bitcast", "get-tuple-element"):
        node = by_id[node.operand_ids[0]]
    return node


def _ancestors(node: Any, by_id: dict[int, Any]) -> set[int]:
    seen = set()
    stack = list(node.operand_ids) + list(node.control_predecessor_ids)
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        parent = by_id[current]
        stack.extend(parent.operand_ids)
        stack.extend(parent.control_predecessor_ids)
    return seen


def _nearest(
    node: Any,
    by_id: dict[int, Any],
    marker: str | tuple[str, ...],
    opcode: str,
    *,
    stop_at_other_starts: bool = False,
) -> Any:
    """Stop at the first matching depth, not at a previous layer's collective."""
    markers = (marker,) if isinstance(marker, str) else marker
    frontier = [node.id]
    visited = set()
    while frontier:
        found = [
            by_id[n]
            for n in frontier
            if by_id[n].opcode == opcode
            and any(m in by_id[n].metadata.op_name for m in markers)
        ]
        if found:
            return found[0] if len(found) == 1 else None
        if stop_at_other_starts and any(
            by_id[n].opcode == "async-start" for n in frontier
        ):
            return None
        visited.update(frontier)
        frontier = list(
            {p for n in frontier for p in by_id[n].operand_ids if p not in visited}
        )
    return None


def _sort(comp: Any, sequence: Any, priority_ids: dict[int, int]) -> None:
    by_id = {n.id: n for n in comp.instructions}
    nodes = (
        [by_id[n] for n in sequence.instruction_ids]
        if sequence is not None
        else list(comp.instructions)
    )
    position = {n.id: i for i, n in enumerate(nodes)}
    priority = {n: min(pos, priority_ids.get(n, pos)) for n, pos in position.items()}
    users: dict[int, list[int]] = {n.id: [] for n in nodes}
    pending = {}
    for node in nodes:
        deps = set(node.operand_ids) | set(node.control_predecessor_ids)
        pending[node.id] = len(deps)
        for predecessor in deps:
            users[predecessor].append(node.id)
    ready = [(priority[n], position[n]) for n, count in pending.items() if not count]
    heapq.heapify(ready)
    ordered = []
    while ready:
        node = nodes[heapq.heappop(ready)[1]]
        ordered.append(node)
        for user in users[node.id]:
            pending[user] -= 1
            if pending[user] == 0:
                heapq.heappush(ready, (priority[user], position[user]))
    if len(ordered) != len(nodes):
        raise ValueError("MoE scheduling control edges introduce a cycle")
    del comp.instructions[:]
    comp.instructions.extend(ordered)
    if sequence is not None:
        del sequence.instruction_ids[:]
        sequence.instruction_ids.extend(n.id for n in ordered)


# Ops a metadata wait cannot usefully hold: free, collective or control flow.
_NOT_FILLERS = {
    "parameter",
    "constant",
    "get-tuple-element",
    "bitcast",
    "tuple",
    "all-gather",
    "all-reduce",
    "all-to-all",
    "collective-permute",
    "reduce-scatter",
    "send",
    "recv",
    "infeed",
    "outfeed",
    "call",
    "conditional",
    "while",
}


def _fills(node: Any) -> bool:
    """Whether the node is TensorCore work that can cover a wait."""
    return node.opcode not in _NOT_FILLERS and not node.opcode.endswith(
        ("-start", "-update", "-done")
    )


def _reach(seeds: list[int], edges: dict[int, list[int]]) -> set[int]:
    seen: set[int] = set()
    stack = list(seeds)
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(edges[n])
    return seen


def _fill_metadata_waits(
    by_id: dict[int, Any],
    layers: list[tuple[Any, Any, Any]],
    kernels: list[Any],
    positions: dict[int, int],
) -> bool:
    """Run each layer's metadata-independent TensorCore work inside its wait.

    The TensorCore otherwise idles in the metadata all-gather's done while
    work that never reads it (in decode, the shared expert's gate/up, the next
    sublayer's mHC mixing and the local half of the routing plan) waits until
    after it. Candidates follow the previous MoE kernel, so later layers'
    position-only work stays put. Work after this kernel or after any
    completion, and inputs of submissions that do not depend on this layer,
    keep their place; the first layer of a graph has no bound and is skipped.
    """
    inputs = {
        n: [*node.operand_ids, *node.control_predecessor_ids]
        for n, node in by_id.items()
    }
    users: dict[int, list[int]] = {n: [] for n in by_id}
    for n, deps in inputs.items():
        for d in deps:
            users[d].append(n)
    changed = False
    for kernel, metadata_start, metadata_done in layers:
        # Recomputed per layer: earlier layers' edges are part of the graph.
        needed = _reach([metadata_start.id], inputs)
        earlier = [k for k in kernels if k.id in needed]
        if not earlier:
            continue
        previous = max(earlier, key=lambda k: positions[k.id])
        after = _reach(
            [kernel.id]
            + [
                n
                for n, node in by_id.items()
                if node.opcode.endswith("-done") and n not in needed
            ],
            users,
        )
        feeding = _reach(
            [
                n
                for n, node in by_id.items()
                if node.opcode.endswith(("-start", "-update"))
                and n not in needed
                and n not in after
            ],
            inputs,
        )
        fillers = [
            n
            for n in _reach([previous.id], users)
            if n not in needed
            and n not in after
            and n not in feeding
            and _fills(by_id[n])
        ]
        # A filler is neither needed by the submission nor reachable from the
        # completion, so neither edge closes a cycle.
        for n in fillers:
            for before, after_id in ((metadata_start.id, n), (n, metadata_done.id)):
                node = by_id[after_id]
                if before not in node.control_predecessor_ids:
                    node.control_predecessor_ids.append(before)
                    inputs[after_id].append(before)
                    users[before].append(after_id)
                    changed = True
    return changed


def _pin_sparse_core(node: Any, core_id: int) -> bool:
    """Pin an existing SC offload before scheduling, preserving other settings."""
    if not node.backend_config:
        return False
    config = json.loads(node.backend_config)
    sparse = config.get("sparse_core_config")
    if sparse is None:
        return False
    if (
        sparse.get("core_ids") == [str(core_id)]
        and sparse.get("core_id_mutability") is False
    ):
        return False
    sparse["core_ids"] = [str(core_id)]
    sparse["core_id_mutability"] = False
    node.backend_config = json.dumps(config).encode()
    return True


def _activation_gathers(kernel: Any, by_id: dict[int, Any]) -> list[Any]:
    """Completions of the activation gathers a MoE kernel reads, one a chunk."""
    gathers = []
    for operand in kernel.operand_ids:
        node = _without_views(by_id[operand], by_id)
        if node.opcode == "async-done":
            start = by_id[node.operand_ids[0]]
            if ACTIVATION_GATHER in start.metadata.op_name:
                gathers.append(node)
    return gathers


def _start_at_last_gather(
    by_id: dict[int, Any], kernels: list[Any], multicore_done: list[Any]
) -> bool:
    """Submit a chunked prefill layer's last activation gather as soon as its rows
    exist, and leave the kernel nothing to wait for after it.

    The activation gathers follow each other on one SparseCore; the routing
    exchange and the slab scatters run on the other. All are pinned: the scheduler
    ties the completion of an offload it may still move to those of both cores, and
    then finds no order. It also prices the exchange and the scatters at nothing and
    would idle in their completions, so edges put the work on this layer's rows
    that the kernel never reads (the shared expert's) under the exchange, and the
    kernel's other inputs under the scatters. Offloads that need both SparseCores
    finish before the gathers start, as in the split layer.
    """
    inputs = {
        n: [*node.operand_ids, *node.control_predecessor_ids]
        for n, node in by_id.items()
    }
    users: dict[int, list[int]] = {n: [] for n in by_id}
    for n, deps in inputs.items():
        for d in deps:
            users[d].append(n)
    changed = False

    def edge(before: int, after: int) -> None:
        nonlocal changed
        if before not in inputs[after] and after not in _reach([before], inputs):
            by_id[after].control_predecessor_ids.append(before)
            inputs[after].append(before)
            changed = True

    for kernel in kernels:
        gathers = _activation_gathers(kernel, by_id)
        exchanged = _nearest(
            by_id[kernel.operand_ids[10]],
            by_id,
            ("all_gather", "moe_direct_route_ag"),
            "async-done",
        )
        if len(gathers) < 2 or exchanged is None:
            continue
        reads = {_without_views(by_id[n], by_id).id for n in kernel.operand_ids}
        reads -= {gather.id for gather in gathers}
        scattered = {}
        for n in reads:
            edge(n, gathers[-1].id)
            done = _nearest(
                by_id[n], by_id, "scatter-add", "async-done", stop_at_other_starts=True
            )
            if done is not None:
                scattered[n] = done
        for done in (exchanged, *scattered.values()):
            changed |= _pin_sparse_core(by_id[done.operand_ids[0]], 0)
        submits = [gather.operand_ids[0] for gather in gathers]
        for submit in submits:
            changed |= _pin_sparse_core(by_id[submit], 1)
        for done in multicore_done:
            edge(done.id, submits[0])
        for before, after in itertools.pairwise([*submits, exchanged.operand_ids[0]]):
            edge(before, after)
        # What makes the last gather's rows also makes the layer's input.
        rows = _without_views(by_id[by_id[submits[-1]].operand_ids[0]], by_id)
        unread = _reach([rows.id], users) - _reach([kernel.id], inputs)
        for n in unread - _reach([kernel.id], users):
            if _fills(by_id[n]):
                edge(n, exchanged.id)
        for n in reads - scattered.keys():
            for done in scattered.values():
                edge(n, done.id)
    return changed


def _score_under_exchanges(by_id: dict[int, Any]) -> bool:
    """Run index scoring inside the exchanges of shared index scoring.

    Priced at nothing, the keys' exchange was submitted behind the score that is to
    hide it. Every score that neither feeds an exchange nor reads it runs between
    its submission and its completion: the first two own chunks under the keys, one
    under the ids (index_selection/shared.py).
    """
    exchanges = [
        node
        for node in by_id.values()
        if node.opcode == "async-start"
        and any(name in node.metadata.op_name for name in ("shared_rows", "shared_ids"))
    ]
    for start in exchanges:
        # Anew for each: an edge of one exchange orders a score against the next.
        inputs = {
            n: [*node.operand_ids, *node.control_predecessor_ids]
            for n, node in by_id.items()
        }
        users: dict[int, list[int]] = {n: [] for n in by_id}
        for n, deps in inputs.items():
            for d in deps:
                users[d].append(n)
        done = next(n for n in users[start.id] if by_id[n].opcode == "async-done")
        ordered = _reach([start.id], inputs) | _reach([done], users)
        for n in by_id.keys() - ordered:
            node = by_id[n]
            if "logits_dense" in node.metadata.op_name and node.opcode == "custom-call":
                node.control_predecessor_ids.append(start.id)
                by_id[done].control_predecessor_ids.append(n)
    return bool(exchanges)


def rewrite_moe_schedule(blob: bytes) -> bytes | None:
    """Match by kernel operands, never frontend argument names or module order.

    FP4 MoE's ABI has activation rows at 11, token indices at 10, and weight
    scales at 15/16 (see make_call in fused_moe/v2/kernel.py). A compiled
    graph can contain several MoE layers and unrelated collectives. Unsupported
    or ambiguous patterns are left untouched rather than ordered speculatively.
    """
    module = Module.FromString(blob)
    changed = False
    for comp in module.computations:
        by_id = {n.id: n for n in comp.instructions}
        sequence = next(
            (s.value for s in module.schedule.sequences if s.key == comp.id), None
        )
        positions = {
            n: i
            for i, n in enumerate(
                sequence.instruction_ids if sequence is not None else list(by_id)
            )
        }
        # Order independent multi-SC completions before advancing an AG.
        # Independent offloads otherwise can straddle the split-SC submissions
        # and stall libtpu's resource-aware scheduler in a full serving graph.
        multicore_done = []
        for node in comp.instructions:
            if node.opcode != "async-done" or len(node.operand_ids) != 1:
                continue
            start = by_id[node.operand_ids[0]]
            if start.opcode != "async-start":
                continue
            config = json.loads(start.backend_config or "{}")
            cores = config.get("sparse_core_config", {}).get("core_ids", [])
            if len(cores) > 1:
                multicore_done.append(node)
        priorities: dict[int, int] = {}
        comp_changed = False
        kernels: list[Any] = []
        layers: list[tuple[Any, Any, Any]] = []

        def edge(before: Any, after: Any, by_id=by_id) -> bool:
            nonlocal comp_changed, changed
            if before.id == after.id or after.id in _ancestors(before, by_id):
                return False
            if before.id not in after.control_predecessor_ids:
                after.control_predecessor_ids.append(before.id)
                comp_changed = changed = True
            return True

        for kernel in list(comp.instructions):
            if (
                kernel.opcode != "custom-call"
                or "fused_ep_moe_v2_fp4w_" not in kernel.metadata.op_name
                or len(kernel.operand_ids) < 17
            ):
                continue
            kernels.append(kernel)
            activation = _nearest(
                by_id[kernel.operand_ids[11]],
                by_id,
                ACTIVATION_GATHER,
                "async-start",
                stop_at_other_starts=True,
            )
            metadata_done = _nearest(
                by_id[kernel.operand_ids[10]],
                by_id,
                ("moe_metadata_ag", "all_gather"),
                "async-done",
            )
            if activation is None or metadata_done is None:
                continue
            if len(_activation_gathers(kernel, by_id)) > 1:
                continue  # _start_at_last_gather orders a chunked layer
            metadata_start = by_id[metadata_done.operand_ids[0]]
            if metadata_start.opcode not in ("async-start", "async-update"):
                continue
            layers.append((kernel, metadata_start, metadata_done))
            scatter = _nearest(
                by_id[kernel.operand_ids[10]],
                by_id,
                "moe_preprocess_sc_scatter",
                "async-start",
            )
            for node, core_id in ((activation, 1), (metadata_start, 0), (scatter, 0)):
                if node is not None and _pin_sparse_core(node, core_id):
                    comp_changed = changed = True
            activation_deps = _ancestors(activation, by_id)
            for done in multicore_done:
                # Serialized instruction order is not execution order. edge()
                # rejects downstream completions that would create a cycle.
                if done.id not in activation_deps:
                    edge(done, activation)
            activation_deps = _ancestors(activation, by_id)
            # Only this metadata producer's router nodes; prior layers and
            # activation input producers cannot be placed behind submission.
            for n in _ancestors(metadata_start, by_id):
                node = by_id[n]
                if (
                    n not in activation_deps
                    and "moe_early_ag_route" in node.metadata.op_name
                ):
                    edge(activation, node)
            edge(activation, metadata_start)
            for index in (15, 16):
                copy = by_id[kernel.operand_ids[index]]
                while (
                    copy.opcode in ("bitcast", "reshape") and len(copy.operand_ids) == 1
                ):
                    copy = by_id[copy.operand_ids[0]]
                if copy.opcode != "copy":
                    continue
                if metadata_done.id in _ancestors(copy, by_id) or copy.id in _ancestors(
                    metadata_start, by_id
                ):
                    continue
                edge(metadata_start, copy)
                edge(copy, metadata_done)
                for n in _ancestors(copy, by_id) | {copy.id}:
                    priorities[n] = min(
                        priorities.get(n, positions[n]), positions[metadata_done.id]
                    )
        if _fill_metadata_waits(by_id, layers, kernels, positions):
            comp_changed = changed = True
        if _start_at_last_gather(by_id, kernels, multicore_done):
            comp_changed = changed = True
        if _score_under_exchanges(by_id):
            comp_changed = changed = True
        if comp_changed:
            _sort(comp, sequence, priorities)
    return module.SerializeToString() if changed else None


_gc_lock = threading.Lock()
_gc_depth = 0
_gc_was_enabled = False


def rewrite_moe_schedule_without_gc(blob: bytes) -> bytes | None:
    """Run the rewrite with automatic cyclic GC deferred.

    XLA invokes this pass synchronously on torch_tpu compile threads, which
    are forbidden from touching thread-local context state. Parsing the HLO
    allocates enough to trigger a collection, and that collection can free an
    unrelated TPU tensor held in a reference cycle; torch_tpu 0.2.0's storage
    deleter then reads the eager mode and aborts with
    ``Check failed: allow_context_state_access``. Depth counting keeps GC off
    until the last of several concurrent compile threads leaves.
    """
    global _gc_depth, _gc_was_enabled
    with _gc_lock:
        if _gc_depth == 0:
            _gc_was_enabled = gc.isenabled()
            gc.disable()
        _gc_depth += 1
    try:
        return rewrite_moe_schedule(blob)
    finally:
        with _gc_lock:
            _gc_depth -= 1
            if _gc_depth == 0 and _gc_was_enabled:
                gc.enable()


_install_lock = threading.Lock()
_installed = False


def install_moe_schedule() -> None:
    """Register once per process; unrelated compilations are unchanged."""
    global _installed
    with _install_lock:
        if not _installed:
            xla.register_hlo_module_transformation(
                rewrite_moe_schedule_without_gc,
                name="moe_schedule",
                platforms="tpu",
                stage=xla.PipelineStage.PRE_SCHEDULER,
            )
            _installed = True


def moe_schedule_suffix() -> str:
    """Digest of this file for a MoE op's name; "" when the pass is not installed.

    torch_tpu keys its executables by op names, kernel MLIR and flags. It cannot see a
    module transformation, so an edited pass would load the executable of the old one.
    """
    if not _installed:
        return ""
    return "_" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
