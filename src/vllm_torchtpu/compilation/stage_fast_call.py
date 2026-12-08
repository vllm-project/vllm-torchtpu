# SPDX-License-Identifier: Apache-2.0
"""Calls a compiled module's program without Dynamo's input-gathering bytecode.

vLLM runs a compiled module by swapping Dynamo's transformed bytecode into its
forward (``TorchCompileWithNoGuardsWrapper._dispatch_to_compiled_code``). That
bytecode re-reads every graph input on each call: a DeepSeek-V4.1 stage has 72
to 941 inputs, almost all of them parameters and buffers reached through 4 to 6
attribute and dict lookups each, about 0.3 us per input on the worker's main
thread, which the device waits for at every decode step.

Parameters and buffers stay the same tensor objects for the life of the
process, so a ``FastCall`` reads them once and per call reads only the other
inputs (forward arguments, their sizes, forward-context metadata, cache
attributes), from the source expressions Dynamo recorded for them. It calls the
same compiled function with the same argument list, then runs Dynamo's own
bytecode after the call unchanged (it picks the outputs and replays the
forward's Python side effects), so the program and its results do not change.

A module keeps vLLM's path unless all of these hold, checked once per traced
bytecode: the bytecode before the compiled call only gathers inputs (no stores,
branches or other calls) and leaves nothing else on the stack; the bytecode
after it reads none of the gathering's temporaries and has no jump into the
gathering or exception table; every recorded source evaluates; and on 1 real
call the gathered arguments are the very objects Dynamo passed.
"""

import dis
import inspect
import re
import threading
from types import CodeType, FunctionType
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# A parameter or buffer of the module tree under the forward's self; group 1
# is its key.
_FIXED_SOURCE = re.compile(
    r"^L\['self'\](?:\.\w+|\[(?:'[^']*'|\d+)\])*\._(?:parameters|buffers)\['([^']*)'\]$"
)
# Opcodes of a bytecode that only gathers inputs, calls and picks outputs.
_GATHER_OPS = frozenset(
    {
        "RESUME", "NOP", "CACHE", "LOAD_GLOBAL", "LOAD_ATTR", "LOAD_FAST",
        "LOAD_FAST_CHECK", "LOAD_CONST", "STORE_FAST", "DELETE_FAST", "COPY", "SWAP",
        "POP_TOP", "BINARY_SUBSCR", "CALL", "PUSH_NULL", "PRECALL", "KW_NAMES",
        "BUILD_LIST", "BUILD_TUPLE", "LIST_EXTEND", "RETURN_VALUE", "RETURN_CONST",
        "UNPACK_SEQUENCE", "EXTENDED_ARG",
    }
)  # fmt: skip
# Calls the gathering may make: Dynamo's helpers that read a graph input from
# its source (torch/_dynamo/source.py reconstruct) and its profiling markers.
# Any other call could have an effect the fast path would skip.
_READ_HELPERS = frozenset(
    {
        *(f"__import_torch_dot__dynamo_dot_utils.{f}" for f in (
            "call_size", "call_stride", "call_storage_offset", "dict_getitem",
            "list_getitem", "dict_keys_getitem", "set_getitem",
            "tuple_iterator_getitem", "dataclass_fields",
            "record_pregraph_bytecode_enter", "record_pregraph_bytecode_exit",
        )),
        "__import_torch_dot__dynamo_dot_utils.get_current_stream",
        "__import_torch.device", "__import_builtins.int", "__import_builtins.type",
    }
)  # fmt: skip
# Calls the gathering makes for their effect, which the fast path makes too:
# Dynamo registers the user objects the graph reads (the current stream) in a
# table the compiled graph looks them up in (torch/_dynamo/graph_bytecode_inputs.py).
_REGISTER = (
    "__import_torch_dot__dynamo_dot_graph_bytecode_inputs.store_user_object_weakrefs"
)
# Every this many fast calls the fixed inputs are read again and must be the
# same objects; a module whose weights are replaced in place of the old ones
# raises within this many calls instead of running stale tensors from then on.
REVERIFY_EVERY = 4096


class NotFast(Exception):
    """The module keeps vLLM's path; the message says why."""


def _non_gather(ops: list[dis.Instruction]) -> str:
    """The opcodes outside the gathering set, each with its first argument, for
    the log of a module that keeps vLLM's path."""
    found: dict[str, Any] = {}
    for i in ops:
        if i.opname not in _GATHER_OPS:
            found.setdefault(i.opname, i.argval)
    return ", ".join(
        f"{k}({v!r})" if v is not None else k for k, v in sorted(found.items())
    )


def _calls(ops: list[dis.Instruction]) -> list[tuple[str, str, list[str]]]:
    """Every CALL in a run of gathering opcodes as (dotted callable name, callable
    expression, argument expressions), found by running the opcodes on a stack of
    Python expressions over the frame's locals ``L`` and globals ``G``."""
    null, stack, temps, found = object(), [], {}, []
    op = ""
    try:
        for i in ops:
            # Every opcode handled below that reads its argument has one.
            op, n = i.opname, i.arg or 0
            if op == "LOAD_GLOBAL":
                stack += [null, f"G[{i.argval!r}]"] if n & 1 else [f"G[{i.argval!r}]"]
            elif op == "LOAD_ATTR":
                base = stack.pop()
                # 3.12's method form pushes the method and its object.
                stack += (
                    [f"{base}.{i.argval}", base] if n & 1 else [f"{base}.{i.argval}"]
                )
            elif op in ("LOAD_FAST", "LOAD_FAST_CHECK"):
                stack.append(temps.get(i.argval, f"L[{i.argval!r}]"))
            elif op == "LOAD_CONST":
                stack.append(repr(i.argval))
            elif op == "STORE_FAST":
                temps[i.argval] = stack.pop()
            elif op == "COPY":
                stack.append(stack[-n])
            elif op == "SWAP":
                stack[-1], stack[-n] = stack[-n], stack[-1]
            elif op == "POP_TOP":
                stack.pop()
            elif op == "PUSH_NULL":
                stack.append(null)
            elif op == "BINARY_SUBSCR":
                key, base = stack.pop(), stack.pop()
                stack.append(f"{base}[{key}]")
            elif op == "CALL":
                first, second, *args = stack[len(stack) - n - 2 :]
                callee = second if first is null else first
                found.append((re.sub(r"G\['([^']*)'\]", r"\1", callee), callee, args))
                del stack[len(stack) - n - 2 :]
                stack.append(f"{callee}({', '.join(args)})")
            elif op in ("BUILD_LIST", "BUILD_TUPLE"):
                del stack[len(stack) - n :]
                stack.append("[]")
            elif op == "LIST_EXTEND":
                stack.pop()
            elif op == "UNPACK_SEQUENCE":
                stack[-1:] = ["item"] * n
    except (IndexError, ValueError) as e:
        raise NotFast(f"gathering bytecode underflows its stack at {op}") from e
    return found


def split_bytecode(
    code: CodeType, num_inputs: int
) -> tuple[str, CodeType, list[tuple[str, list[str]]]]:
    """The global the bytecode calls with the graph inputs, the bytecode with
    its gathering replaced by a load of that call's result from the global
    ``<name>_out``, and the registration calls (callable and argument
    expressions) the gathering makes before the call; raises NotFast unless the
    split runs exactly what the original runs after the call."""
    compiled = [n for n in code.co_names if n.startswith("__compiled_fn")]
    if len(compiled) != 1:
        raise NotFast(f"{len(compiled)} compiled calls in the bytecode")
    if code.co_cellvars or code.co_freevars or code.co_exceptiontable:
        raise NotFast("the bytecode has cells or an exception table")
    ops = list(dis.get_instructions(code))
    # The compiled call: its callable is the first thing pushed, and the stack
    # holds only its result afterwards.
    depth, at, start = 0, None, None
    for k, i in enumerate(ops):
        if i.opname == "LOAD_GLOBAL" and i.argval == compiled[0] and start is None:
            if depth != 0:
                raise NotFast("the stack is not empty at the compiled callable")
            start = k
        if i.opname == "CALL" and start is not None and depth == (i.arg or 0) + 2:
            at = k
            break
        if i.opname in ("EXTENDED_ARG", "CACHE"):
            continue
        depth += dis.stack_effect(i.opcode, i.arg, jump=False)
    if at is None:
        raise NotFast("no compiled call found in the bytecode")
    prefix = ops[: at + 1]
    if other := sorted({i.opname for i in prefix} - _GATHER_OPS):
        raise NotFast(f"gathering has {', '.join(other)}")
    *calls, (compiled_call, _, _) = _calls(prefix)
    if compiled_call != compiled[0]:
        raise NotFast(
            f"the last gathering call is {compiled_call}, not the compiled call"
        )
    if other := sorted({c for c, _, _ in calls} - _READ_HELPERS - {_REGISTER}):
        raise NotFast(f"gathering calls {', '.join(other)}")
    registers = [(expr, args) for c, expr, args in calls if c == _REGISTER]
    if ops[at].arg != num_inputs:
        raise NotFast(
            f"compiled call takes {ops[at].arg} arguments, the graph {num_inputs}"
        )
    # Temporaries the gathering stored; Dynamo deletes them right after the call.
    temps = {i.argval for i in prefix if i.opname == "STORE_FAST"}
    tail = at + 1
    while True:
        k = tail
        while ops[k].opname == "EXTENDED_ARG":
            k += 1
        if ops[k].opname != "DELETE_FAST" or ops[k].argval not in temps:
            break
        tail = k + 1
    rest = ops[tail:]
    if read := sorted(
        {i.argval for i in rest if "FAST" in i.opname and i.argval in temps}
    ):
        raise NotFast(f"bytecode after the call reads gathering temporaries {read}")
    first = rest[0].offset
    if any(i.opcode in dis.hasjrel + dis.hasjabs and i.argval < first for i in rest):
        raise NotFast("bytecode after the call jumps into the gathering")
    out_name = f"{compiled[0]}_out"
    names = (*code.co_names, out_name)
    arg = len(names) - 1 << 1  # LOAD_GLOBAL's low bit pushes a NULL; none here
    load = bytes([dis.opmap["RESUME"], 0])
    if arg > 0xFF:
        load += bytes([dis.opmap["EXTENDED_ARG"], arg >> 8])
    load += bytes([dis.opmap["LOAD_GLOBAL"], arg & 0xFF])
    # pyrefly: ignore[missing-attribute]
    load += bytes(2 * dis._inline_cache_entries[dis.opmap["LOAD_GLOBAL"]])
    # Jumps in 3.11+ bytecode are relative, so the tail runs unchanged when moved.
    body = load + code.co_code[first:]
    return (
        compiled[0],
        code.replace(co_code=body, co_names=names, co_linetable=b""),
        registers,
    )


class FastCall:
    """One traced bytecode's compiled call, with its fixed inputs read once."""

    def __init__(self, code: CodeType, sources: list[str], forward):
        self.code = code
        self.sources = sources
        self.globals = forward.__globals__
        self.compiled_name, tail, registers = split_bytecode(code, len(sources))
        if self.compiled_name not in self.globals:
            raise NotFast(f"{self.compiled_name} is not a global of the forward")
        self.compiled = self.globals[self.compiled_name]
        self.out_name = f"{self.compiled_name}_out"
        self.tail = FunctionType(
            tail, self.globals, forward.__name__, forward.__defaults__
        )
        self.tail.__kwdefaults__ = forward.__kwdefaults__
        signature = inspect.signature(forward)
        self.signature = signature
        self.names = list(signature.parameters)
        if self.names[0] != "self" or any(
            p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            for p in signature.parameters.values()
        ):
            raise NotFast(f"forward signature {signature}")
        self.fixed = [i for i, s in enumerate(sources) if _FIXED_SOURCE.match(s)]
        _check_tail_keeps(
            tail, {m[1] for s in sources if (m := _FIXED_SOURCE.match(s))}
        )
        varying = [i for i in range(len(sources)) if i not in set(self.fixed)]
        self.gather = _compile(
            "gather",
            ["    a = C.copy()"] + [f"    a[{i}] = {sources[i]}" for i in varying],
        )
        # Each registration's arguments stay referenced until the call returns,
        # as Dynamo's temporaries keep them alive for the frame.
        self.register = _compile(
            "register",
            ["    a = []"]
            + [
                line
                for k, (fn, args) in enumerate(registers)
                for line in (f"    r{k} = ({''.join(x + ', ' for x in args)})",
                             f"    {fn}(*r{k})", f"    a.append(r{k})")
            ],
        )  # fmt: skip
        self.read_fixed = _compile(
            "read_fixed", [f"    a = [{', '.join(sources[i] for i in self.fixed)}]"]
        )
        self.constants: list[Any] = [None] * len(sources)
        self.learned = False
        self.failure: str | None = None
        self.calls = 0

    def locals_of(self, module: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
        """The forward's arguments by name, as Dynamo's L holds them."""
        if not kwargs and len(args) == len(self.names) - 1:
            bound = dict(zip(self.names[1:], args))
        else:
            b = self.signature.bind(module, *args, **kwargs)
            b.apply_defaults()
            bound = dict(b.arguments)
        bound["self"] = module
        return bound

    def learn(self, module: Any, args: tuple, kwargs: dict, stock) -> Any:
        """Runs vLLM's path once while recording the compiled call, and checks the
        gathered arguments and the picked outputs against it. Sets ``failure``
        instead of raising once the stock call has run, so it never runs twice."""
        L = self.locals_of(module, args, kwargs)
        try:
            for i, value in zip(self.fixed, self.read_fixed(L, self.globals, None)):
                self.constants[i] = value
            gathered = self.gather(L, self.globals, self.constants)
            kept = self.register(L, self.globals, None)
        except Exception as e:  # a source this module cannot evaluate
            raise NotFast(f"a recorded source does not evaluate: {e!r}") from e
        registered = _registered()
        seen: dict[str, Any] = {}

        def recorder(*call_args):
            seen["registered"] = _registered()
            out = self.compiled(*call_args)
            seen["args"], seen["out"] = call_args, out
            return out

        self.globals[self.compiled_name] = recorder
        try:
            result = stock()
        finally:
            self.globals[self.compiled_name] = self.compiled
        try:
            if "args" not in seen:
                raise NotFast("the stock call did not reach the compiled call")
            mismatched = [
                self.sources[i]
                for i, (a, b) in enumerate(zip(gathered, seen["args"]))
                if not (a is b or (type(a) is int and type(b) is int and a == b))
            ]
            if len(gathered) != len(seen["args"]) or mismatched:
                raise NotFast(f"gathered inputs differ from Dynamo's: {mismatched[:3]}")
            theirs = seen["registered"]
            if len(registered) != len(theirs) or any(
                not (a is b or a == b) for a, b in zip(registered, theirs)
            ):
                raise NotFast(
                    f"registered objects differ from Dynamo's: {registered} vs {theirs}"
                )
            del kept
            self.learned = True
        except NotFast as e:
            self.failure = str(e)
        return result

    def __call__(self, module: Any, args: tuple, kwargs: dict) -> Any:
        L = self.locals_of(module, args, kwargs)
        self.calls += 1
        if self.calls % REVERIFY_EVERY == 0:
            now = self.read_fixed(L, self.globals, None)
            if any(a is not self.constants[i] for i, a in zip(self.fixed, now)):
                raise RuntimeError(
                    f"{type(module).__name__}: a parameter or buffer was replaced "
                    "after its compiled call was cached (stage_fast_call.py)"
                )
        kept = self.register(L, self.globals, None)  # noqa: F841 (alive until the tail returns)
        self.globals[self.out_name] = self.compiled(
            *self.gather(L, self.globals, self.constants)
        )
        try:
            return self.tail(module, *args, **kwargs)
        finally:
            # The outputs live no longer than vLLM's path keeps them.
            del self.globals[self.out_name]


def _check_tail_keeps(tail: CodeType, keys: set[str]) -> None:
    """Raises NotFast if the bytecode after the call may rebind a parameter or
    buffer the fast path keeps (``keys``): the next call would pass the old one.
    Dynamo replays ``obj.key = t`` as STORE_ATTR, but for a module's registered
    key as ``module._buffers.update({'key': t})``, and ``del module.key`` as
    ``.clear()`` then ``.update(rest)`` (torch 2.13)."""
    ops = list(dis.get_instructions(tail))
    for k, i in enumerate(ops):
        if i.opname in ("STORE_ATTR", "DELETE_ATTR"):
            touched = {i.argval}
        elif (
            i.opname == "LOAD_ATTR"
            and i.argval in ("_parameters", "_buffers")
            and ops[k + 1].opname == "LOAD_ATTR"
        ):
            # An update with a literal dict names its keys before BUILD_MAP; any
            # other call on the dict may touch every key.
            end = next(
                (
                    j
                    for j in range(k + 2, len(ops))
                    if ops[j].opname in ("BUILD_MAP", "CALL")
                ),
                len(ops) - 1,
            )
            literal = ops[k + 1].argval == "update" and ops[end].opname == "BUILD_MAP"
            touched = (
                {o.argval for o in ops[k + 2 : end] if o.opname == "LOAD_CONST"}
                if literal
                else keys
            )
        else:
            continue
        if hit := sorted(touched & keys):
            raise NotFast(f"bytecode after the call rebinds {', '.join(hit[:3])}")


def _registered() -> list[Any]:
    """The user objects Dynamo's table holds for the compiled graph, by index."""
    from torch._dynamo import graph_bytecode_inputs as table

    refs = table.index_to_external_object_weakref
    return [refs[i]() for i in sorted(refs)]


def _compile(name: str, body: list[str]):
    namespace: dict[str, Any] = {}
    exec(compile("\n".join([f"def {name}(L, G, C):", *body, "    return a"]),
                 f"<stage_fast_call.{name}>", "exec"), namespace)  # fmt: skip
    return namespace[name]


def _learn(module: Any, code: CodeType, forward, args: tuple, kwargs: dict, stock):
    """Runs ``stock`` (the compiled bytecode's call) once while building and
    checking a FastCall over ``forward``, whose globals hold the compiled call.
    Returns the call's result and the learned FastCall, or False when the module
    keeps the stock path (logged once per module class and reason)."""
    name = type(module).__name__
    try:
        sources = getattr(module, "_tpu_fast_sources", None)
        if sources is None or not all(sources):
            raise NotFast("no recorded source for every graph input")
        if module.layerwise_nvtx_tracing_enabled:
            raise NotFast("layer-wise NVTX tracing")
        fast = FastCall(code, [s.name for s in sources], forward)
    except NotFast as e:
        # Same outputs at vLLM's speed; once per module class and reason.
        logger.warning_once(
            "Stage fast call: %s keeps vLLM's path: %s; bytecode has %s",
            name, str(e), _non_gather(list(dis.get_instructions(code))),
        )  # fmt: skip
        return stock(), False
    try:
        result = fast.learn(module, args, kwargs, stock)
    except NotFast as e:  # raised before the stock call ran
        logger.warning_once("Stage fast call: %s keeps vLLM's path: %s", name, str(e))
        return stock(), False
    if fast.failure is not None:
        logger.warning_once(
            "Stage fast call: %s keeps vLLM's path: %s", name, fast.failure
        )
        return result, False
    total, fixed = len(fast.sources), len(fast.fixed)
    logger.info(
        "Stage fast call: %s reads %d of %d inputs per call (%d fixed)",
        name, total - fixed, total, fixed,
    )  # fmt: skip
    return result, fast


def direct_call(module: Any, code: CodeType, forward, args: tuple, kwargs: dict):
    """``forward(module, *args, **kwargs)`` for VLLM_TPU_MODULE_DIRECT_CALL's
    direct forward (compilation/module_direct_call.py), through a FastCall
    learned on its first call. ``forward`` runs ``code`` with its compiled-graph
    global bound to the module's dispatcher, so the FastCall calls the same
    dispatcher with the same inputs."""
    fast = module.__dict__.get("_tpu_direct_fast")
    if fast is not None and fast[0] is code:
        if fast[1]:
            return fast[1](module, args, kwargs)
        return forward(module, *args, **kwargs)

    def stock():
        return forward(module, *args, **kwargs)

    result, learned = _learn(module, code, forward, args, kwargs, stock)
    module._tpu_direct_fast = (code, learned)
    return result


class _Compiling(threading.local):
    """Per thread, the modules whose first call is compiling, innermost last."""

    def __init__(self) -> None:
        self.stack: list[Any] = []


_compiling = _Compiling()


def install() -> None:
    """Routes compiled stage calls through FastCall when VLLM_TPU_STAGE_FAST_CALL
    is set (envs.py)."""
    from vllm_torchtpu import envs

    if not envs.VLLM_TPU_STAGE_FAST_CALL:
        return
    import vllm.envs as vllm_envs
    from vllm.compilation.backends import VllmBackend
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
    from vllm.config import CompilationMode

    if getattr(TorchCompileWithNoGuardsWrapper.__call__, "_tpu_stage_fast_call", False):
        return
    if not vllm_envs.VLLM_USE_BYTECODE_HOOK:
        logger.warning(
            "VLLM_TPU_STAGE_FAST_CALL has no effect: vLLM does not run compiled "
            "bytecode directly (VLLM_USE_BYTECODE_HOOK=0)."
        )
        return
    original_call = TorchCompileWithNoGuardsWrapper.__call__
    original_backend = VllmBackend.__call__

    def backend_call(self, graph, example_inputs):
        stack = _compiling.stack
        if stack:
            stack[-1]._tpu_fast_sources = [
                (n.meta.get("grapharg") and n.meta["grapharg"].source)
                for n in graph.graph.nodes
                if n.op == "placeholder"
            ]
        return original_backend(self, graph, example_inputs)

    def call(self, *args, **kwargs):
        fast = getattr(self, "_tpu_fast_call", None)
        if fast and fast.code is self._compiled_bytecode and fast.learned:
            return fast(self, args, kwargs)
        # vLLM keeps no compiled bytecode in stock torch.compile mode.
        if (
            self.vllm_config.compilation_config.mode
            == CompilationMode.STOCK_TORCH_COMPILE
        ):
            return original_call(self, *args, **kwargs)
        code = self._compiled_bytecode
        if code is None:
            # Every trace records its sources, also for a module that keeps
            # vLLM's path here: module_direct_call's direct forward learns
            # its own FastCall from them (direct_call).
            _compiling.stack.append(self)
            try:
                return original_call(self, *args, **kwargs)
            finally:
                _compiling.stack.pop()
        if fast is False:
            return original_call(self, *args, **kwargs)
        return _first_call(self, code, args, kwargs)

    def _first_call(self, code, args, kwargs):
        def stock():
            return original_call(self, *args, **kwargs)

        result, self._tpu_fast_call = _learn(
            self, code, type(self).forward, args, kwargs, stock
        )
        return result

    # pyrefly: ignore[missing-attribute]
    call._tpu_stage_fast_call = True
    TorchCompileWithNoGuardsWrapper.__call__ = call
    VllmBackend.__call__ = backend_call
    logger.info(
        "Applied TPU patch: compiled stage calls skip Dynamo's input gathering."
    )
