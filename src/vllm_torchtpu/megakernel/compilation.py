# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile independent torch_tpu graphs before their ordered warmup execution.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``src/vllm_torchtpu/megakernel/compilation.py``.
"""

import socket
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompileCall:
    """One tuple-returning op and the exact eager compiler options it uses."""

    op: Any
    operands: tuple
    options: dict[str, str]
    priority: int = 0  # Larger independent graphs are submitted first.


_HOST_GROUP: tuple[int, int] | None = None


def _host_group(group: Any = None) -> tuple[int, int] | None:
    """``(index, count)`` of this worker among the workers of ``group`` on
    its host (default: all ranks of the default process group take part), or
    None without one."""
    import torch

    global _HOST_GROUP
    if group is not None:
        size = torch.distributed.get_world_size(group)
        if size <= 1:
            return None
        hosts: list[Any] = [None] * size
        torch.distributed.all_gather_object(hosts, socket.gethostname(), group=group)
        me = torch.distributed.get_rank(group)
        local = [r for r, host in enumerate(hosts) if host == hosts[me]]
        return local.index(me), len(local)
    if _HOST_GROUP is None:
        if not (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            return None
        hosts: list[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(hosts, socket.gethostname())
        mine = hosts[torch.distributed.get_rank()]
        local = [r for r, host in enumerate(hosts) if host == mine]
        _HOST_GROUP = (local.index(torch.distributed.get_rank()), len(local))
    return _HOST_GROUP


def compile_ops(calls: Iterable[CompileCall], group: Any = None) -> None:
    """Compile ``calls`` once per host, then populate every worker's eager
    executable cache from the host's.

    Every worker passes the same programs (each executable serves all ranks
    of its mesh). The workers of a host first compile disjoint round-robin
    shares of them, which fill the host's compile cache, and after a barrier
    each compiles the full list, which then loads from that cache instead of
    eight workers compiling every program. Every rank of ``group`` (default:
    the default process group) must call this.
    """
    import torch

    calls = list(calls)
    share = _host_group(group)
    if share is not None:
        index, count = share
        failure: BaseException | None = None
        try:
            _compile(calls[index::count])
        except BaseException as exc:
            failure = exc
        errors: list[Any] = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(
            errors, None if failure is None else repr(failure), group=group
        )
        if any(error is not None for error in errors):
            raise RuntimeError(f"host-shared compile failed: {errors}") from failure
    _compile(calls)


def _placeholder(tensor: Any) -> Any:
    from torch_tpu._internal.compile import tpu_torch_compile
    from torch_tpu._internal.compile.compiler import is_pinned_host_tensor

    return tpu_torch_compile.placeholder_like(
        tensor, is_pinned_host=is_pinned_host_tensor(tensor)
    )


def _placeholders(operands: tuple) -> tuple[tuple, list]:
    """Placeholders for ``operands`` and the graph's inputs. A list operand (a
    ``Tensor[]`` argument) is a list of tensors; a pinned-host operand keeps
    its memory kind. A tensor passed more than once is one input of the
    executed graph, so every occurrence gets the same placeholder and the
    inputs hold it once (else the compiled graph has an input more and the
    first run compiles the op again)."""
    made: dict[int, Any] = {}

    def placeholder(tensor: Any) -> Any:
        if id(tensor) not in made:
            made[id(tensor)] = _placeholder(tensor)
        return made[id(tensor)]

    inputs = tuple(
        [placeholder(x) for x in t] if isinstance(t, (list, tuple)) else placeholder(t)
        for t in operands
    )
    return inputs, list(made.values())


def _compile(calls: list[CompileCall]) -> None:
    """Populate the eager executable cache with at most eight pending compiles.

    Graphs are built on the caller's thread from fresh placeholders, so
    compiling cannot consume donated buffers or run collectives. This does not
    replace the warmup, which executes the graphs and the programs left out of
    this schedule. The bound also caps compiler memory on hosts shared by eight
    workers. Submitted work drains before a failure propagates.
    """
    from torch_tpu._internal import execution_mode
    from torch_tpu._internal.compile import tpu_torch_compile
    from torch_tpu._internal.compiler_options import custom_compiler_options

    pending: list[tuple[Any, tuple, Any]] = []

    def finish() -> None:
        # The first submitted graph may be the slowest. Reuse any completed
        # slot so it cannot hold the rest of the independent schedule back.
        while True:
            for index, (handle, _inputs, _outputs) in enumerate(pending):
                if handle.is_ready():
                    entry = pending.pop(index)
                    entry[0].get()
                    return
            time.sleep(0.01)

    failure: BaseException | None = None
    try:
        for call in calls:
            if len(pending) == 8:
                finish()
            inputs, flat = _placeholders(call.operands)
            with execution_mode.set_eager_mode(
                execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
            ):
                outputs = call.op(*inputs)
            with custom_compiler_options(call.options):
                handle = tpu_torch_compile.async_traverse_and_compile(
                    list(outputs), flat, fast_compile=True
                )
            pending.append((handle, inputs, outputs))
    except BaseException as exc:
        failure = exc
    finally:
        while pending:
            try:
                finish()
            except BaseException as exc:
                if failure is None:
                    failure = exc
    if failure is not None:
        raise failure
