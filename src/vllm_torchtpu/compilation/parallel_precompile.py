# SPDX-License-Identifier: Apache-2.0
"""Host-local scheduling for TPU backbone precompilation."""

import functools
import os
from collections import defaultdict, deque

from vllm.compilation import piecewise_backend
from vllm.compilation.backends import CompilerManager

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Longer than any one bucket compiles (DeepSeek V4.1's 2,048-row encoder: 14 min on
# prefill, 21 on decode). A rank that gave up at 10 min compiled the same bucket
# again, and all ranks waited for it.
PEER_WAIT_S = 3600.0


def compile_entry(backend, range_entry) -> None:
    backend._log_compile_start(range_entry.compile_range)

    if range_entry.compile_range.is_single_size():
        args_list = piecewise_backend.create_concrete_args(
            backend.graph, range_entry.compile_range.start
        )
    else:
        args_list = piecewise_backend.get_fake_args_from_graph(backend.graph)

    range_entry.runnable = backend.vllm_backend.compiler_manager.compile(
        backend.graph,
        args_list,
        backend.vllm_backend.inductor_config,
        backend.compilation_config,
        compile_range=range_entry.compile_range,
        graph_index=backend.piecewise_compile_index,
        num_graphs=backend.total_piecewise_compiles,
        is_encoder=backend.vllm_backend.is_encoder,
    )

    range_entry.compiled = True


def compile_rotated(pairs, local_rank: int) -> None:
    """Compile every range here, each local rank starting on a different
    one: the order without peer replay."""
    range_entry_len = len(pairs)

    expanded_indexes = list(range((range_entry_len + 7) // 8 * 8))
    d = deque(sorted(expanded_indexes, key=lambda x: (x % 8, x)))
    d.rotate(-local_rank * (len(d) // 8))
    indexes = list(d)

    for i in indexes:
        if i >= range_entry_len:
            continue

        backend, range_entry = pairs[i]

        if range_entry.compiled:
            continue

        compile_entry(backend, range_entry)


def compile_ranges(pairs, *, deferred=False) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    host = shape_variants.peer_compile_slot()
    if any(b.vllm_backend.compiler_manager.disable_cache for b, _ in pairs):
        host = None
    entries = list(pairs)
    if host is not None or deferred:
        entries.sort(key=lambda p: p[1].compile_range.end, reverse=True)
    if host is None:
        compile_rotated(entries, local_rank)
        return

    from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

    ranks, slot = host
    # Deal in a snake so the owner of the smallest first bucket gets the next.
    mine, others = [], []
    for i, (backend, range_entry) in enumerate(entries):
        if range_entry.compiled:
            continue
        turn, position = divmod(i, ranks)
        owner = position if turn % 2 == 0 else ranks - 1 - position
        if owner == slot:
            mine.append((backend, range_entry))
        else:
            # In the order the owners finish them: by turn, small first.
            others.append((turn, range_entry.compile_range.end, backend, range_entry))

    for backend, range_entry in mine:
        compile_entry(backend, range_entry)
    with wait_for_peer_artifact(PEER_WAIT_S):
        for _, _, backend, range_entry in sorted(others, key=lambda o: o[:2]):
            compile_entry(backend, range_entry)


def _save_deferred_cache(snapshots: dict[CompilerManager, dict]) -> None:
    """Save one index with the handles produced by all traces that use it."""
    updates = {}
    writer = None
    for manager, before in snapshots.items():
        if not manager.is_cache_updated:
            continue
        for key, handle in manager.cache.items():
            if key not in before or handle != before[key]:
                updates[key] = handle
                writer = manager

    if writer is not None:
        # Each trace loaded its own copy of the index. Apply new handles last
        # so a stale copy in another trace cannot undo a replacement.
        for before in snapshots.values():
            writer.cache.update(before)
        writer.cache.update(updates)
        writer.save_to_file()


def compile_deferred(backends: list[shape_variants.DeferredTrace]) -> None:
    """Compile every bucket of every deferred trace in one pass.

    The same deal as compile_all_ranges, over the buckets of all traces at
    once rather than one trace's: biggest first, one owner per bucket per
    host, the others replay. Buckets a trace refused are handed over from
    the trace that built them last, once every trace has compiled.
    """
    cache_snapshots: dict[str, dict[CompilerManager, dict]] = defaultdict(dict)
    to_compile, to_hand_over = [], []
    for trace in backends:
        manager = trace.backend.vllm_backend.compiler_manager
        if not manager.disable_cache:
            snapshots = cache_snapshots[manager.cache_file_path]
            if manager not in snapshots:
                snapshots[manager] = manager.cache.copy()
        for range_entry, mode in trace.entries:
            if mode == "cached":
                to_compile.append((trace.backend, range_entry))
                continue
            range_entry.compiled = False
            range_entry.runnable = None
            if mode == "compile":
                to_compile.append((trace.backend, range_entry))
            else:
                to_hand_over.append((trace, range_entry))
    num_traces = len({trace.index for trace in backends})
    logger.info(
        "Deferred precompile: %d traces, %d buckets to compile, %d to hand over",
        num_traces,
        len(to_compile),
        len(to_hand_over),
    )
    if to_compile:
        compile_ranges(to_compile, deferred=True)

    # Only the last trace stays live (shape_variants.retrace replaced the
    # earlier ones), so only its refused buckets are handed over; an
    # earlier trace's would be checked against a graph that never runs.
    live = max((trace.index for trace in backends), default=0)
    for trace, range_entry in to_hand_over:
        if trace.index == live:
            compile_entry(trace.backend, range_entry)
        else:
            range_entry.runnable = shape_variants.refusing_runnable(
                str(range_entry.compile_range)
            )
            range_entry.compiled = True

    for snapshots in cache_snapshots.values():
        _save_deferred_cache(snapshots)


def install() -> None:
    """Install once per worker; choose the scheduling path for each model."""
    PiecewiseBackend = piecewise_backend.PiecewiseBackend
    if envs.TPU_PARALLEL_PRECOMPILE is False:
        return
    upstream = PiecewiseBackend.compile_all_ranges
    if upstream.__module__ == __name__:
        return

    @functools.wraps(upstream, assigned=())
    def compile_all_ranges(self) -> None:
        """Compile all range entries for this piecewise subgraph up front."""
        assert self.graph is not None, (
            "Cannot compile without a graph. "
            "When loading from cache/AOT artifacts, "
            "compile_all_ranges should not be called."
        )
        if shape_variants.deferring():
            # Compiled with every other trace's
            # buckets in compile_deferred, once the ladder has traced them all.
            shape_variants.defer(self)
            return

        if shape_variants.peer_compile_slot() is None:
            # Explicit opt-in retains the original rank-local rotation.
            if envs.TPU_PARALLEL_PRECOMPILE:
                compile_rotated(
                    [(self, e) for e in self.range_entries.values()],
                    int(os.environ.get("LOCAL_RANK", "0")),
                )
            else:
                upstream(self)
            return
        compile_ranges([(self, e) for e in self.range_entries.values()])

    shape_variants.register_deferred_compiler(compile_deferred)
    PiecewiseBackend.compile_all_ranges = compile_all_ranges
    logger.info("Applied TPU patch: compile_all_ranges.")
