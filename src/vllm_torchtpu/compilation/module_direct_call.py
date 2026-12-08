# SPDX-License-Identifier: Apache-2.0
"""Run a ``@support_torch_compile`` module's compiled code without vLLM's and
Dynamo's per-call wrappers (VLLM_TPU_MODULE_DIRECT_CALL).

Once compiled, every call of such a module goes through vLLM's decorator
checks, ``TorchCompileWithNoGuardsWrapper``'s swap of ``forward.__code__`` for
the bytecode Dynamo generated, that bytecode, Dynamo's disable wrapper around
the compiled graph, ``VllmSerializableFunction`` and its stitching function,
and ``PiecewiseBackend``'s pick of the compiled runnable for the call's token
count, before it reaches that runnable. A decode step of a staged model pays
this chain once per stage.

``install(cls)`` makes ``cls``'s compiled instances call the generated
bytecode as a function of their own whose compiled-graph global is a
dispatcher calling the picked runnable directly. For each token count, the
dispatcher learns from calls through the chain which runnable it picks,
which graph inputs that runnable takes, and that the chain returns the
runnable's outputs as they are; it calls the runnable itself once
``_AGREEING_CALLS`` such calls agree. A module for which the chain does more
(the decorator would not run the compiled code, a graph that is not one
piecewise runnable, bytecode reading globals other than its imports and its
graph) keeps the wrapped call, with a warning.
"""

import ast
import builtins
import dis
import operator
import types
from collections.abc import Callable
from typing import Any

import torch
from vllm.compilation.caching import VllmSerializableFunction
from vllm.compilation.piecewise_backend import PiecewiseBackend
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CompilationMode
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import stage_fast_call
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Calls through the wrapped chain that must make the same call of a token
# count's runnable before the dispatcher makes it directly.
_AGREEING_CALLS = 3
_GLOBAL_OPS = ("LOAD_GLOBAL", "STORE_GLOBAL", "DELETE_GLOBAL")


class _Learned:
    """A token count's runnable and the graph inputs it takes, by position."""

    def __init__(self, runnable: Callable, select: tuple[int, ...], arity: int):
        self.runnable = runnable
        self.select = select
        self.take = (
            (lambda args: args)
            if select == tuple(range(arity))
            else operator.itemgetter(*select)
        )
        self.arity = arity
        self.agreed = 1

    def same(self, other: "_Learned") -> bool:
        return (
            self.runnable is other.runnable
            and self.select == other.select
            and self.arity == other.arity
        )


# The PiecewiseBackend calls made by the call being learned, else None. One
# list for the process: compiled stages run on the serving thread only, one
# at a time (a nested learn would fail the assert in _learn).
_piecewise_calls: list | None = None


def _record_piecewise_calls() -> None:
    """Record the stitching-function and PiecewiseBackend calls of a call
    being learned: (callee, args, kwargs, output)."""
    for cls in (VllmSerializableFunction, PiecewiseBackend):
        original = cls.__call__
        if getattr(original, "_tpu_direct_record", False):
            continue

        def call(self, *args, _original=original, **kwargs):
            out = _original(self, *args, **kwargs)
            if _piecewise_calls is not None:
                _piecewise_calls.append((self, args, kwargs, out))
            return out

        call._tpu_direct_record = True  # pyrefly: ignore[missing-attribute]
        cls.__call__ = call


def _runtime_entry(backend: PiecewiseBackend, args: tuple) -> tuple[int, Any]:
    """The token count (-1: the only one compiled) and the range entry
    ``PiecewiseBackend.__call__`` picks for ``args``, as vllm_torchtpu's patch
    of it does (``_patch_vllm_piecewise_backend``)."""
    if backend.sym_shape_indices:
        shape = int(args[backend.sym_shape_indices[0]])
    elif _dispatches_on_tensor_dim0(backend):
        first = next((x for x in args if isinstance(x, torch.Tensor)), None)
        if first is None:
            raise LookupError("no tensor input to dispatch on")
        shape = int(first.shape[0])
    else:
        compiled = [e for e in backend.range_entries.values() if e.compiled]
        if len(compiled) != 1:
            raise LookupError(f"{len(compiled)} compiled runnables, no token count")
        return -1, compiled[0]
    entry = backend._find_range_for_shape(shape)
    if entry is None or not entry.compiled:
        raise LookupError(f"no compiled runnable for {shape} tokens")
    return shape, entry


def _dispatches_on_tensor_dim0(backend: PiecewiseBackend) -> bool:
    return len(backend.range_entries) > 1 or bool(
        backend.compile_sizes and len(backend.compile_sizes) > 1
    )


def _stitched_inputs(stitch: VllmSerializableFunction) -> tuple[int, ...] | None:
    """The positions of the inputs the stitching function passes to its only
    piecewise runnable, in order, read from the code vLLM generated for it;
    None when that code does anything but call it with its own inputs."""
    code = stitch.execution_code
    if not code or len(stitch.submod_names or ()) != 1:
        return None
    fns = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1 or fns[0].name != "execution_fn":
        return None
    params = {a.arg: i for i, a in enumerate(fns[0].args.args)}
    calls = [
        n
        for n in ast.walk(fns[0])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Subscript)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "__vllm_submods__"
    ]
    if len(calls) != 1 or calls[0].keywords:
        return None
    names = [a.id if isinstance(a, ast.Name) else None for a in calls[0].args]
    if any(n not in params for n in names):
        return None
    return tuple(params[n] for n in names)


class _GraphDispatcher:
    """Stands in for Dynamo's compiled-graph global in the generated bytecode."""

    def __init__(self, compiled: Callable, owner: str) -> None:
        self._compiled = compiled
        self._owner = owner
        self._direct: dict[int, _Learned] = {}
        self._pending: dict[int, _Learned] = {}
        self._shape: Callable[[tuple], int] | None = None
        self._arity = -1
        self._refused = False

    def __call__(self, *args: Any) -> Any:
        if self._refused:
            return self._compiled(*args)
        if self._shape is not None and len(args) == self._arity:
            learned = self._direct.get(self._shape(args))
            if learned is not None:
                return tuple(learned.runnable(*learned.take(args)))
        return self._learn(args)

    def _learn(self, args: tuple) -> Any:
        global _piecewise_calls
        assert _piecewise_calls is None
        calls = _piecewise_calls = []
        try:
            out = self._compiled(*args)
        finally:
            _piecewise_calls = None
        read = self._read(args, calls, out)
        if read is None:
            return out
        shape, candidate = read
        known = self._direct.get(shape)
        if known is not None:
            # A learned token count reaches the chain again only by a call with
            # another argument count, refused in _read: it cannot get here.
            if not known.same(candidate):
                raise RuntimeError(
                    f"VLLM_TPU_MODULE_DIRECT_CALL: {self._owner}'s compiled call "
                    f"for {shape} tokens changed after it was learned"
                )
            return out
        pending = self._pending.get(shape)
        if pending is None or not pending.same(candidate):
            self._pending[shape] = candidate
        else:
            pending.agreed += 1
            if pending.agreed >= _AGREEING_CALLS:
                self._direct[shape] = self._pending.pop(shape)
                logger.info_once(
                    "%s calls its compiled runnable directly from %s-token calls on",
                    self._owner,
                    shape,
                )
        return out

    def _read(self, args: tuple, calls: list, out: Any):
        """The call of the runnable the chain made for ``args``, or None."""
        stitches = [c for c in calls if isinstance(c[0], VllmSerializableFunction)]
        pieces_calls = [c for c in calls if isinstance(c[0], PiecewiseBackend)]
        if len(calls) != 2 or len(stitches) != 1 or len(pieces_calls) != 1:
            return self._unsupported(f"{len(calls)} recorded calls per graph call")
        stitch, stitch_args, stitch_kwargs, _ = stitches[0]
        backend, pieces, kwargs, piece_out = pieces_calls[0]
        if (
            stitch_kwargs
            or kwargs
            or len(stitch_args) != len(args)
            or any(a is not b for a, b in zip(stitch_args, args))
        ):
            return self._unsupported("the compiled graph is not called as generated")
        if (
            not isinstance(out, tuple)
            or len(pieces) < 2
            or len(piece_out) != len(out)
            or any(a is not b for a, b in zip(out, piece_out))
        ):
            return self._unsupported("the stitching function does more than call")
        select = _stitched_inputs(stitch)
        if (
            select is None
            or len(select) != len(pieces)
            or any(args[i] is not piece for i, piece in zip(select, pieces))
        ):
            return self._unsupported("the stitching function's call is not read")
        try:
            shape, entry = _runtime_entry(backend, pieces)
        except LookupError as e:
            return self._unsupported(str(e))
        if self._shape is None:
            self._shape = self._shape_reader(backend, select, pieces)
            self._arity = len(args)
        if len(args) != self._arity or self._shape(args) != shape:
            return self._unsupported("the token count moved between graph inputs")
        return shape, _Learned(entry.runnable, select, len(args))

    @staticmethod
    def _shape_reader(backend, select, pieces) -> Callable[[tuple], int]:
        """Reads the token count ``_runtime_entry`` keys on from graph inputs."""
        if backend.sym_shape_indices:
            i = select[backend.sym_shape_indices[0]]
            return lambda args: int(args[i])
        if _dispatches_on_tensor_dim0(backend):
            first = next(k for k, x in enumerate(pieces) if isinstance(x, torch.Tensor))
            i = select[first]
            return lambda args: int(args[i].shape[0])
        return lambda args: -1

    def _unsupported(self, why: str) -> None:
        self._refused = True
        logger.warning_once(
            "VLLM_TPU_MODULE_DIRECT_CALL: %s keeps the wrapped call: %s",
            self._owner,
            why,
        )
        return None


def _direct_forward(module: torch.nn.Module, code: types.CodeType):
    """``forward`` running Dynamo's ``code`` with its compiled-graph global
    bound to a dispatcher, or None when ``code`` touches other globals."""
    forward = type(module).forward
    ops = [i for i in dis.get_instructions(code) if i.opname in _GLOBAL_OPS]
    names = {i.argval for i in ops}
    graphs = [n for n in names if n.startswith("__compiled_fn")]
    if (
        any(i.opname != "LOAD_GLOBAL" for i in ops)
        or len(graphs) != 1
        or any(
            not n.startswith(("__compiled_fn", "__import_")) and n not in vars(builtins)
            for n in names
        )
    ):
        return None
    # The imports Dynamo installed are module objects: a copy of the
    # namespace binds the same ones.
    namespace = dict(forward.__globals__)
    namespace[graphs[0]] = _GraphDispatcher(namespace[graphs[0]], type(module).__name__)
    fn = types.FunctionType(
        code, namespace, forward.__name__, forward.__defaults__, forward.__closure__
    )
    fn.__kwdefaults__ = forward.__kwdefaults__
    return fn


def _build(module: TorchCompileWithNoGuardsWrapper, code) -> Callable | None:
    """The direct forward, when vLLM's wrappers would just run ``code``."""
    from vllm import envs as vllm_envs

    if module.do_not_compile:
        return None  # the wrapped call runs the eager forward
    if code is None or not module.compiled:
        return None  # not compiled yet: the wrapped call compiles it
    if (
        # Set only once AOT compiled; vLLM's decorator probes it the same way.
        getattr(module, "aot_compiled_fn", None) is not None
        or not vllm_envs.VLLM_USE_BYTECODE_HOOK
        or module.vllm_config.compilation_config.mode
        == CompilationMode.STOCK_TORCH_COMPILE
        or module.layerwise_nvtx_tracing_enabled
    ):
        logger.warning_once(
            "VLLM_TPU_MODULE_DIRECT_CALL: %s's wrapper does more than run its "
            "generated code (AOT compile, no bytecode hook, stock torch.compile or "
            "NVTX tracing); keeping the wrapped call",
            type(module).__name__,
        )
        return None
    fn = _direct_forward(module, code)
    if fn is None:
        logger.warning_once(
            "VLLM_TPU_MODULE_DIRECT_CALL: %s's generated code touches globals "
            "other than its imports and compiled graph; keeping the wrapped call",
            type(module).__name__,
        )
    else:
        logger.info_once("%s calls its compiled code directly", type(module).__name__)
    return fn


def patch_module_direct_call() -> None:
    """Record PiecewiseBackend calls for learning, after vllm_torchtpu's own
    PiecewiseBackend patch (patch_registry orders the two)."""
    if envs.VLLM_TPU_MODULE_DIRECT_CALL:
        _record_piecewise_calls()


def install(cls: type) -> None:
    """Make ``cls``'s compiled instances call their generated code directly."""
    original = cls.__call__
    if getattr(original, "_tpu_module_direct", False):
        return
    if not issubclass(cls, TorchCompileWithNoGuardsWrapper):
        raise TypeError(f"{cls.__qualname__} is not a @support_torch_compile module")
    if not getattr(PiecewiseBackend.__call__, "_tpu_direct_record", False):
        raise RuntimeError(
            "VLLM_TPU_MODULE_DIRECT_CALL: PiecewiseBackend calls are not recorded "
            "(patch_module_direct_call did not run)"
        )

    # VLLM_TPU_STAGE_FAST_CALL: the direct forward also skips Dynamo's
    # re-gathering of fixed graph inputs (compilation/stage_fast_call.py).
    fast_call = envs.VLLM_TPU_STAGE_FAST_CALL

    def call(self, *args, **kwargs):
        code = self.__dict__.get("_compiled_bytecode")
        state = self.__dict__.get("_tpu_direct_forward")
        if state is None or state[0] is not code:
            # A retrace (bucket warmup) installs new bytecode: build anew.
            state = self._tpu_direct_forward = (code, _build(self, code))
        fn = state[1]
        if (
            fn is None
            or torch.compiler.is_compiling()
            or (is_forward_context_available() and get_forward_context().skip_compiled)
        ):
            return original(self, *args, **kwargs)
        if fast_call:
            return stage_fast_call.direct_call(self, code, fn, args, kwargs)
        return fn(self, *args, **kwargs)

    call._tpu_module_direct = True  # pyrefly: ignore[missing-attribute]
    cls.__call__ = call
