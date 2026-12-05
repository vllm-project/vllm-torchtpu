# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How the prefill kernels' Pallas calls are built.

Standalone (the tools and tests) every call is side-effecting, so XLA keeps
each one even when a timing loop leaves an output unused, and each kernel
wrapper is its own ``jax.jit``. Inside the engine's torch op (:func:`engine`)
the calls carry no side-effect flag: torch_tpu's SPMD compile loses the
sharding of a side-effecting custom call and fails, as the decode program's
ops also avoid; every output of the prefill ops is consumed, which keeps
them. There the wrappers are plain functions (:func:`jit`): their
``shard_map``s trace into the op's own program (with the nested jits,
torch_tpu's SPMD compile fails on a partition id).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
from collections.abc import Callable, Iterator
from typing import Any

import jax
from jax.experimental.pallas import tpu as pltpu

_ENGINE = contextvars.ContextVar("dsv41_prefill_engine", default=False)


@contextlib.contextmanager
def engine() -> Iterator[None]:
    """Build (and trace) the prefill ops for the engine's torch op."""
    token = _ENGINE.set(True)
    try:
        yield
    finally:
        _ENGINE.reset(token)


def compiler_params(side_effects: bool = True, **kwargs) -> pltpu.CompilerParams:
    """``pltpu.CompilerParams`` of a prefill Pallas call: side-effecting
    unless built for the engine (or ``side_effects`` False)."""
    return pltpu.CompilerParams(
        has_side_effects=side_effects and not _ENGINE.get(), **kwargs
    )


def jit(fun: Callable | None = None, **kwargs: Any) -> Any:
    """``jax.jit(fun, **kwargs)`` of a prefill kernel wrapper, called as the
    plain ``fun`` while the engine's op is traced (:func:`engine`)."""
    if fun is None:
        return functools.partial(jit, **kwargs)
    jitted = jax.jit(fun, **kwargs)

    @functools.wraps(fun)
    def call(*args: Any, **kw: Any) -> Any:
        return (fun if _ENGINE.get() else jitted)(*args, **kw)

    return call


__all__ = ["compiler_params", "engine", "jit"]
