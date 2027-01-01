# SPDX-License-Identifier: Apache-2.0
"""Order split-SC MoE submissions and independent scale layout copies.

Graph-only protobuf fields follow openxla/xla's xla/service/hlo.proto.
Unknown fields (including layouts and backend configs) round-trip unchanged.
"""

import gc
import heapq
import json
import threading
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
            ("fusion_kind", 11, 9, False, None),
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


def _reach(seeds: list[int], edges: dict[int, list[int]]) -> set[int]:
    seen: set[int] = set()
    stack = list(seeds)
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(edges[n])
    return seen


# Ops that only view another op's output.
_FREE = {"get-tuple-element", "bitcast"}

# Ops a filler chain may end in that do no work of their own.
_PASS_THROUGH = {"opt-barrier", "bitcast", "reshape", "copy"}


def _filler_tail(
    fillers: list[int],
    by_id: dict[int, Any],
    inputs: dict[int, list[int]],
    users: dict[int, list[int]],
    after: set[int],
    before: set[int],
) -> set[int]:
    """The last op of each filler chain read only after the kernel, with the
    pass-through ops behind it (the shared expert's down projection behind
    its barrier). The kernel's own inputs (``before``) are never in it."""
    fset = set(fillers) - before
    stack = [n for n in fset if users[n] and all(u in after for u in users[n])]
    tail: set[int] = set()
    while stack:
        n = stack.pop()
        if n in tail:
            continue
        tail.add(n)
        if by_id[n].opcode in _PASS_THROUGH:
            stack.extend(
                p
                for p in inputs[n]
                if p in fset and all(u in after or u in tail for u in users[p])
            )
    return tail


def _filler_epilogue(
    fillers: list[int],
    by_id: dict[int, Any],
    inputs: dict[int, list[int]],
    users: dict[int, list[int]],
    tail: set[int],
    before: set[int],
) -> set[int]:
    """The filler ops below a matmul of their chain (an output fusion: the
    shared expert's gate/up) that only the chain's tail reads, directly or
    through each other (the SwiGLU and its quantization ahead of the down
    projection)."""
    fset = set(fillers) - tail - before
    matmuls = [n for n in fset if by_id[n].fusion_kind == "kOutput"]
    below = _reach(matmuls, users) - set(matmuls)

    # A custom call's outputs are read through get-tuple-element.
    def across(n, edges):
        for m in edges[n]:
            if by_id[m].opcode in _FREE:
                yield from across(m, edges)
            else:
                yield m

    stack = [p for n in tail for p in across(n, inputs) if p in fset and p in below]
    epilogue: set[int] = set()
    while stack:
        n = stack.pop()
        if n in epilogue or not all(
            u in tail or u in epilogue for u in across(n, users)
        ):
            continue
        epilogue.add(n)
        stack.extend(p for p in across(n, inputs) if p in fset and p in below)
    return epilogue


def _post_kernel_gather(kernel: Any, by_id: dict[int, Any], users) -> Any:
    """The completion of an offloaded gather of the kernel's own output (the
    combine's arrival-scale lookup at the prefill buckets), or None."""
    stack, seen = [kernel.id], set()
    while stack:
        for u in users[stack.pop()]:
            if u in seen:
                continue
            seen.add(u)
            node = by_id[u]
            if node.opcode == "get-tuple-element":
                stack.append(u)
            elif (
                node.opcode == "async-start"
                and node.metadata.op_name.rsplit("/", 1)[-1] == "gather"
            ):
                return next(
                    (
                        by_id[d]
                        for d in users[u]
                        if by_id[d].opcode == "async-done"
                        and list(by_id[d].operand_ids) == [u]
                    ),
                    None,
                )
    return None


def _fill_metadata_waits(
    by_id: dict[int, Any],
    layers: list[tuple[Any, Any, Any, list[int], Any, Any]],
    kernels: list[Any],
    positions: dict[int, int],
) -> bool:
    """Run each layer's metadata-independent TensorCore work inside its wait.

    The TensorCore otherwise idles in the metadata all-gather's done while
    work that never reads it (in decode, the shared expert's gate/up, the next
    sublayer's mHC mixing and the local half of the routing plan) waits until
    after it. Candidates follow the previous MoE kernel, so later layers'
    position-only work stays put; a layer's own MoE inputs (``sources``, given
    for native layers) also seed candidates, which covers the first layer of a
    graph. Work after this kernel or after any completion, and inputs of
    submissions that do not depend on this layer, keep their place; a first
    layer without sources has no bound and is skipped.

    A layer whose kernel output is gathered before the combine (``post_done``,
    the gather's completion) keeps the tail of each filler chain for that
    wait instead: run after the gather is submitted and before it completes.
    Where the kernel also waits on the routing plan's own offloads
    (``scatters``: their submissions and completions, see
    _order_ragged_layer), that tail and the ops between each chain's matmul
    and its tail run there instead, after the submissions and before the
    completions.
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
    for kernel, metadata_start, metadata_done, sources, post_done, scatters in layers:
        # Recomputed per layer: earlier layers' edges are part of the graph.
        needed = _reach([metadata_start.id], inputs)
        earlier = [k for k in kernels if k.id in needed]
        seeds = list(sources)
        if earlier:
            seeds.append(max(earlier, key=lambda k: positions[k.id]).id)
        if not seeds:
            continue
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
            for n in _reach(seeds, users)
            if n not in needed
            and n not in after
            and n not in feeding
            and by_id[n].opcode not in _NOT_FILLERS
            and not by_id[n].opcode.endswith(("-start", "-update", "-done"))
        ]
        kernel_inputs = _reach([kernel.id], inputs)
        tail = (
            set()
            if post_done is None
            # The gather's submission reads the kernel: nothing it reads can
            # be tail work ordered after it.
            else _filler_tail(
                fillers,
                by_id,
                inputs,
                users,
                after,
                _reach([post_done.operand_ids[0]], inputs),
            )
        )
        epilogue = (
            set()
            if scatters is None
            else _filler_epilogue(fillers, by_id, inputs, users, tail, kernel_inputs)
        )
        # A filler is neither needed by the submission nor reachable from the
        # completion, so neither edge closes a cycle; a tail op is not the
        # gather submission's ancestor and is read only after it, so neither
        # are its; an epilogue or tail op reads no completion and feeds
        # neither the plan's offloads nor the kernel.
        for n in fillers:
            if scatters is not None and (n in tail or n in epilogue):
                submissions, waits = scatters
                edges = [(s, n) for s in submissions] + [(n, w) for w in waits]
            elif n in tail:
                edges = [(post_done.operand_ids[0], n), (n, post_done.id)]
            else:
                edges = [(metadata_start.id, n), (n, metadata_done.id)]
            for before, after_id in edges:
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


# The plan-kernel (packed tables) FP4 ABI of fused_moe/v2/kernel.py make_call:
# the plan's packed table, counts, rank (N_PACKED_PREFETCH), token gather, then
# the gathered activation rows, their scale slab, w1, w2 and both scales.
_PACKED_OPERANDS = 10
_PACKED_TABLE, _PACKED_ACTIVATION = 0, 4
# (token indices, activation rows, weight scales) of the dispatched layers:
# the per-table ABI, and the packed ABI the chunked routing plan feeds.
_TABLES_DISPATCH = (10, 11, (15, 16))
_PACKED_DISPATCH = (3, _PACKED_ACTIVATION, (8, 9))
# A ragged activation gather (fused_moe/v2 topology_all_gather.py): its named
# scope in a program compiled directly, the kernel's own name once the call is
# cloned into a stage program (there the scope is dropped).
_RAGGED_MARKERS = ("moe_ragged_activation_ag", "ragged_chain_ag")
# Router work an early activation submission may not hold back: free, copies
# whose start the scheduler places for prefetch, and other async pieces.
_NOT_ROUTER = _NOT_FILLERS | {"copy-start", "copy-done"}


def _native_layer(kernel: Any, by_id: dict[int, Any]) -> tuple[Any, Any, Any] | None:
    """(activation start, metadata start, metadata done) of a plan-kernel MoE.

    Native preprocessing gathers the activation rows and the routing payload
    with two plain all-gathers; the kernel reads the first directly and the
    second through the routing plan kernel's packed table.
    """
    activation_done = by_id[kernel.operand_ids[_PACKED_ACTIVATION]]
    if (
        activation_done.opcode != "async-done"
        or len(activation_done.operand_ids) != 1
        or "all_gather" not in activation_done.metadata.op_name
    ):
        return None
    activation = by_id[activation_done.operand_ids[0]]
    metadata_done = _nearest(
        by_id[kernel.operand_ids[_PACKED_TABLE]], by_id, "all_gather", "async-done"
    )
    if activation.opcode != "async-start" or metadata_done is None:
        return None
    metadata_start = by_id[metadata_done.operand_ids[0]]
    if metadata_start.opcode != "async-start" or metadata_start.id == activation.id:
        return None
    return activation, metadata_start, metadata_done


def _router_roots(
    activation: Any, metadata_start: Any, by_id: dict[int, Any]
) -> list[Any]:
    """The first ops of this layer's routing: those the metadata submission
    needs and the activation submission does not, whose own inputs are all
    outside that set. Ordering them after the activation submission puts the
    whole routing chain behind it without naming its ops."""
    activation_deps = _ancestors(activation, by_id) | {activation.id}
    routing = {
        n
        for n in _ancestors(metadata_start, by_id)
        if n not in activation_deps
        and by_id[n].opcode not in _NOT_ROUTER
        and not by_id[n].opcode.startswith("async-")
    }
    return [
        by_id[n]
        for n in sorted(routing)
        if not any(
            p in routing
            for p in (*by_id[n].operand_ids, *by_id[n].control_predecessor_ids)
        )
    ]


def _order_ragged_layer(
    kernel, gather, payload, payload_done, by_id, edge
) -> tuple[list[int], list[int]] | None:
    """Place a layer's ragged activation gather (fused_moe/v2 layer.py
    ragged_dispatch) between its routing payload gather and the routing plan.

    The rows are submitted right after the payload: ahead of it they would
    hold it up on the links, and later they lose lead on the expert kernel.
    The gather's completion is ordered after everything else the kernel
    reads from the payload, so the routing plan runs while the rows travel
    rather than behind their completion. Returns (submissions, completions)
    of the plan's own offloads the kernel waits on (the slab scatters), when
    it has any.
    """
    edge(payload, gather)
    gather_done = next(
        (
            n
            for n in by_id.values()
            if n.opcode == "async-done" and list(n.operand_ids) == [gather.id]
        ),
        None,
    )
    if gather_done is None:
        return None
    users: dict[int, list[int]] = {n: [] for n in by_id}
    for node in by_id.values():
        for p in node.operand_ids:
            users[p].append(node.id)
    from_payload = _reach([payload_done.id], users)
    for operand in kernel.operand_ids:
        if operand in from_payload:
            edge(by_id[operand], gather_done)
    waits = sorted(
        n
        for n in _ancestors(kernel, by_id) & from_payload
        if by_id[n].opcode == "async-done" and n != payload_done.id
    )
    return ([by_id[w].operand_ids[0] for w in waits], waits) if waits else None


def _ragged_count_gathers(gather: Any, by_id: dict[int, Any]) -> list[Any]:
    """The all-gathers of a ragged gather's row counts, its submission's inputs.

    XLA lifts the count exchange out of the gather's SparseCore call into a
    call of its own; left unpinned it queues behind the routing payload's
    gather on one core, and the rows' submission waits for both.
    """
    found = []
    stack = list(gather.operand_ids)
    seen = set()
    while stack:
        node = by_id[stack.pop()]
        if node.id in seen:
            continue
        seen.add(node.id)
        if node.opcode == "async-done" and len(node.operand_ids) == 1:
            start = by_id[node.operand_ids[0]]
            if start.opcode == "async-start" and "all_gather" in start.metadata.op_name:
                found.append(start)
        elif node.opcode in ("bitcast", "reshape", "copy", "get-tuple-element"):
            stack.extend(node.operand_ids)
    return found


def rewrite_moe_schedule(blob: bytes) -> bytes | None:
    """Match by kernel operands, never frontend argument names or module order.

    FP4 MoE's ABI has activation rows at 11, token indices at 10, and weight
    scales at 15/16 (see make_call in fused_moe/v2/kernel.py); the plan-kernel
    ABI (_PACKED_OPERANDS) has the activation rows at 4 and the routing plan's
    packed table at 0, and its layers get the same placement, early activation
    submission and metadata-wait filling. A compiled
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
        # (kernel, metadata start, metadata done, filler seeds of the layer,
        # completion of the gather between its kernel and combine, the routing
        # plan's offloads of _order_ragged_layer)
        layers: list[tuple[Any, Any, Any, list[int], Any, Any]] = []
        users: dict[int, list[int]] = {n: [] for n in by_id}
        for node in comp.instructions:
            for p in node.operand_ids:
                users[p].append(node.id)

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
            ):
                continue
            if len(kernel.operand_ids) == _PACKED_OPERANDS:
                native = _native_layer(kernel, by_id)
                dispatch = _PACKED_DISPATCH
            else:
                native = None
                dispatch = _TABLES_DISPATCH
            if native is not None:
                kernels.append(kernel)
                activation, metadata_start = native[0], native[1]
                roots = _router_roots(activation, metadata_start, by_id)
                activation_deps = _ancestors(activation, by_id)
                moe_inputs = sorted(
                    {
                        p
                        for root in roots
                        for p in root.operand_ids
                        if p in activation_deps
                        and by_id[p].opcode not in ("parameter", "constant")
                    }
                )
                layers.append(
                    (kernel, metadata_start, native[2], moe_inputs, None, None)
                )
                # The metadata gather is on the critical path to the plan;
                # DeepSeek-V4.1's indexer runs its SparseCore top-k on SC0, so
                # the metadata gather takes SC1 (symmetric for other models).
                for node, core_id in ((activation, 0), (metadata_start, 1)):
                    if _pin_sparse_core(node, core_id):
                        comp_changed = changed = True
                # Router edges first: a multi-SC completion that turns out to
                # be this layer's own metadata gather is then refused as a
                # cycle rather than refusing the router edges.
                for node in roots:
                    edge(activation, node)
                activation_deps = _ancestors(activation, by_id)
                for done in multicore_done:
                    if done.id not in activation_deps:
                        edge(done, activation)
                continue
            if dispatch is _TABLES_DISPATCH:
                if len(kernel.operand_ids) < 17:
                    continue
                kernels.append(kernel)
            tokens, rows, scales = dispatch
            activation = _nearest(
                by_id[kernel.operand_ids[rows]],
                by_id,
                ("moe_activation_ag", *_RAGGED_MARKERS, "topology_three_phase_ag"),
                "async-start",
                stop_at_other_starts=True,
            )
            metadata_done = _nearest(
                by_id[kernel.operand_ids[tokens]],
                by_id,
                ("moe_metadata_ag", "all_gather"),
                "async-done",
            )
            if activation is None or metadata_done is None:
                continue
            ragged = any(m in activation.metadata.op_name for m in _RAGGED_MARKERS)
            # The packed ABI is dispatched only by the ragged gather.
            if dispatch is _PACKED_DISPATCH:
                if not ragged:
                    continue
                kernels.append(kernel)
            metadata_start = by_id[metadata_done.operand_ids[0]]
            if metadata_start.opcode not in ("async-start", "async-update"):
                continue
            post_done = _post_kernel_gather(kernel, by_id, users) if ragged else None
            scatter = _nearest(
                by_id[kernel.operand_ids[tokens]],
                by_id,
                "moe_preprocess_sc_scatter",
                "async-start",
            )
            counts = _ragged_count_gathers(activation, by_id) if ragged else []
            pins = ((activation, 1), *((c, 1) for c in counts))
            for node, core_id in (*pins, (metadata_start, 0), (scatter, 0)):
                if node is not None and _pin_sparse_core(node, core_id):
                    comp_changed = changed = True
            scatters = (
                _order_ragged_layer(
                    kernel, activation, metadata_start, metadata_done, by_id, edge
                )
                if ragged
                else None
            )
            layers.append(
                (kernel, metadata_start, metadata_done, [], post_done, scatters)
            )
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
            if not ragged:
                edge(activation, metadata_start)
            for index in scales:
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
                name="split_sc_moe_schedule",
                platforms="tpu",
                stage=xla.PipelineStage.PRE_SCHEDULER,
            )
            _installed = True
