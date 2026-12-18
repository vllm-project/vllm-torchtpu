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
"""Per-token-bucket specialization of the compiled backbone graph.

vLLM traces the model once with the token dimension dynamic and every guard
dropped (``TorchCompileWithNoGuardsWrapper``), then compiles that one FX graph
for every entry of ``compile_sizes`` (``PiecewiseBackend.compile_all_ranges``
feeds it concrete inputs per size via ``create_concrete_args``). A model that
decides anything from the token count *while tracing* -- a wave or chunk count,
a threshold branch -- freezes that decision at whichever bucket was traced
first, and every other bucket inherits it, so a bucket the graph was not traced
for fails in the shape it was frozen at.

Dynamo does record what a trace assumed -- the ShapeEnv keeps the shape guards
it discharged, even though vLLM drops them for runtime checking -- and it is
reachable from the FX graph the compiler adaptor is handed. So a graph is asked
to build only the buckets its guards accept, and a bucket it refuses is compiled
by a later trace and handed back through :class:`BucketExecutables`. The graph
that stays live therefore ends up with one executable per bucket.

Nothing here runs at serving time: dispatch stays vLLM's own
(``PiecewiseBackend.__call__`` picks ``range_entries[Range(n, n)].runnable``),
and each bucket is still compiled exactly once, so the number of TPU programs --
each holding an HBM program region for the life of the process -- is unchanged.
Only the Dynamo traces multiply, by one per structurally distinct group.

The partition follows from the guards alone, so every DP/TP rank derives the
same one and stays in lockstep through the collectives inside the specialized
region. The decision has to come from a tensor shape: that is what leaves a
guard behind. A branch on some other python value is guarded outside the
ShapeEnv, vLLM drops that guard, and nothing here can see it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import sympy
import torch
import torch.fx as fx

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class ShapeSpecializationError(RuntimeError):
    """A token bucket cannot be served by the graph asked to compile it."""


# ---------------------------------------------------------------------------
# What a trace assumed about the token count
# ---------------------------------------------------------------------------


def _placeholder_value(node: fx.Node) -> Any:
    return node.meta.get("example_value", node.meta.get("val"))


def _placeholder_values(graph: fx.GraphModule) -> list[Any]:
    values = []
    for node in graph.graph.nodes:
        if node.op != "placeholder":
            break
        value = _placeholder_value(node)
        if value is not None:
            values.append(value)
    return values


def trace_shape_env(graph: fx.GraphModule) -> Any | None:
    """The ShapeEnv of the trace this graph came from, if it has one."""
    for value in _placeholder_values(graph):
        mode = getattr(value, "fake_mode", None)
        if mode is not None and mode.shape_env is not None:
            return mode.shape_env
    return None


def _finite(value: Any) -> int | None:
    """A ValueRanges endpoint as an int, or None when it is infinite."""
    try:
        return int(value)
    except (AttributeError, TypeError):
        # sympy int_oo raises AttributeError and sympy.oo raises TypeError;
        # neither raises OverflowError.
        return None


def _holds_at(expr: sympy.Expr, substitution: dict) -> bool | None:
    """Whether a guard holds under the substitution; None if undecidable."""
    try:
        value = expr.subs(substitution)
        if not isinstance(value, sympy.logic.boolalg.BooleanAtom):
            value = sympy.simplify(value)
    except Exception:  # pragma: no cover - defensive; sympy is total here
        return None
    return bool(value) if isinstance(value, sympy.logic.boolalg.BooleanAtom) else None


def _symbol_divisors(shape_env: Any) -> dict[Any, int]:
    """Return integer divisor ``max_val // val`` (> 1) for SP-sharded symbols.

    When a trace receives full-sequence tensors (e.g. ``positions`` of length
    ``T``) alongside sequence-parallel pre-sharded tensors (e.g.
    ``inputs_embeds`` of length ``T // tp`` under ``TPU_VIT_SP_LOCAL_HALO=1``),
    Dynamo assigns a distinct symbol to each length and records their traced
    values in ``shape_env.var_to_val``. Returns ``{}`` when all symbols share
    the same traced size (or ``var_to_val`` is absent), keeping upstream
    substitution unchanged.
    """
    if shape_env is None:
        return {}
    symbols = set(shape_env.var_to_range)
    if len(symbols) < 2:
        return {}
    var_to_val = getattr(shape_env, "var_to_val", None) or {}
    vals: dict[Any, int] = {}
    for sym in symbols:
        raw = var_to_val.get(sym)
        if raw is None:
            continue
        try:
            v = int(raw)
        except (TypeError, ValueError):
            continue
        if v > 0:
            vals[sym] = v
    if len(vals) < 2:
        return {}
    max_val = max(vals.values())
    return {
        sym: max_val // v for sym, v in vals.items() if v < max_val and max_val % v == 0
    }


def symbol_substitution(shape_env: Any, size: int) -> dict[Any, int]:
    """Map every symbol of ``shape_env`` to its concrete value for ``size``.

    Full-sequence symbols take ``size``; sequence-parallel pre-sharded symbols
    with integer divisor ``d`` take ``size // d`` when ``size % d == 0``.
    """
    if shape_env is None:
        return {}
    symbols = set(shape_env.var_to_range)
    if not symbols:
        return {}
    divisors = _symbol_divisors(shape_env)
    return {
        sym: (
            size // divisors[sym]
            if sym in divisors and size % divisors[sym] == 0
            else size
        )
        for sym in symbols
    }


def create_concrete_args(graph: fx.GraphModule, size: int) -> list[Any]:
    """Create Fake example inputs with each symbol replaced by its bucket size.

    Extends vLLM's ``create_concrete_args`` with :func:`symbol_substitution`
    so SP-sharded symbols (e.g. ``T // 2`` under ``TPU_VIT_SP_LOCAL_HALO=1``)
    concretize to ``size // d`` while full-sequence symbols concretize to
    ``size``. Identical to upstream when every symbol shares the full size.
    """
    from torch._prims_common import compute_required_storage_length
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv, is_symbolic

    substitution = symbol_substitution(trace_shape_env(graph), size)

    def concretize(sym_val: Any) -> int:
        if not is_symbolic(sym_val):
            return int(sym_val)
        expr = sym_val.node.expr
        return int(expr.subs({s: substitution.get(s, size) for s in expr.free_symbols}))

    fake_mode = FakeTensorMode(shape_env=ShapeEnv())
    args: list[Any] = []
    with fake_mode:
        for node in graph.graph.nodes:
            if node.op != "placeholder":
                break
            val = node.meta["example_value"]
            if isinstance(val, torch.SymInt):
                args.append(concretize(val))
            elif isinstance(val, torch.Tensor):
                new_shape = tuple(concretize(d) for d in val.shape)
                new_strides = tuple(concretize(s) for s in val.stride())
                new_storage_offset = concretize(val.storage_offset())
                needed_size = compute_required_storage_length(
                    new_shape, new_strides, new_storage_offset
                )
                t = torch.empty(needed_size, dtype=val.dtype, device=val.device)
                t = t.as_strided(new_shape, new_strides, new_storage_offset)
                args.append(t)
            else:
                args.append(val)
    return args


def unsupported_reason(shape_env: Any, size: int) -> str | None:
    """Why a trace cannot serve ``size`` tokens, or None if it can.

    Full-sequence symbols take ``size`` and SP-sharded symbols with integer
    divisor ``d`` take ``size // d``, matching :func:`create_concrete_args`.
    Reading the trace's symbols rather than one subgraph's placeholders keeps
    the verdict identical for every subgraph of the same trace. An expression
    that stays symbolic is treated as satisfied: this only ever refuses a
    bucket it can prove wrong.
    """
    if shape_env is None:
        return None
    symbols = set(shape_env.var_to_range)
    if not symbols:
        return None

    divisors = _symbol_divisors(shape_env)
    substitution: dict[Any, int] = {}
    for symbol in symbols:
        div = divisors.get(symbol, 1)
        if div > 1 and size % div != 0:
            return f"{symbol} == size // {div} (size {size} not divisible by {div})"
        sym_size = size // div
        substitution[symbol] = sym_size
        value_range = shape_env.var_to_range[symbol]
        lower, upper = _finite(value_range.lower), _finite(value_range.upper)
        # A backed size is guarded >= 2 only to dodge 0/1 specialization;
        # upstream discounts that same bound when it evaluates guards
        # (vllm/compilation/backends.py, evaluate_guards branch).
        if lower is not None and lower > 2 and sym_size < lower:
            return f"{symbol} >= {lower}"
        if upper is not None and sym_size > upper:
            return f"{symbol} <= {upper}"

    for guard in shape_env.guards:
        expr = guard.expr
        if _holds_at(expr, substitution) is False:
            return str(expr)
    return None


def _signature(graph: fx.GraphModule) -> tuple:
    """The submodule input list a handed-over runnable has to match.

    Symbolic dims compare as "?", so the token dimension matches across traces
    but a structural difference -- a split graph whose subgraph takes one chunk
    in one variant and two in another -- does not.
    """

    def shape(value: Any) -> Any:
        if not isinstance(value, torch.Tensor):
            return type(value).__name__
        dims = tuple(
            "?" if isinstance(d, torch.SymInt) else int(d) for d in value.shape
        )
        return (str(value.dtype), dims)

    return tuple(shape(value) for value in _placeholder_values(graph))


def _inputs(graph: fx.GraphModule) -> tuple:
    """Every placeholder as (identity or None, signature).

    A variant that uses more of the model than another -- say a weight
    replica for a sequence-parallel bucket -- lifts more inputs, and its own
    sizes, so the two input lists differ beyond position. What identifies an
    input across traces is what Dynamo recorded for it: a tensor it lifted
    (marked ``tensor_dict``) is named after its source, uniquely within the
    graph (``L['self'].norm.weight`` -> ``l_self_modules_norm_parameters_
    weight_``); a size is the symbol the trace's ShapeEnv bound to sources.
    An input with neither -- one a split subgraph receives from the subgraph
    before it -- is identified only by its position.
    """
    shape_env = trace_shape_env(graph)

    def entry(node: fx.Node) -> tuple:
        value = _placeholder_value(node)
        identity: tuple | None = None
        if isinstance(value, torch.Tensor):
            dims = tuple(
                "?" if isinstance(d, torch.SymInt) else int(d) for d in value.shape
            )
            signature: Any = (str(value.dtype), dims)
            if "tensor_dict" in node.meta:
                identity = ("tensor", node.name)
        else:
            signature = type(value).__name__
            if isinstance(value, torch.SymInt) and shape_env is not None:
                sources = shape_env.var_to_sources.get(value.node.expr, ())
                if sources:
                    identity = ("size", frozenset(s.name for s in sources))
        return (identity, signature)

    return tuple(entry(n) for n in graph.graph.nodes if n.op == "placeholder")


def _pick_inputs(handed: tuple, live: tuple) -> tuple[int, ...] | None:
    """Indices of the live graph's inputs that make up a handed graph's, or
    None when the handed graph needs one the live graph does not have.

    A size matches a live size bound to any of the same sources: the handed
    trace's guards made those sources equal, so any of them holds its value.
    """
    tensors = {key: i for i, (key, _) in enumerate(live) if key and key[0] == "tensor"}
    sizes = [(key[1], i) for i, (key, _) in enumerate(live) if key and key[0] == "size"]
    positional = iter([i for i, (key, _) in enumerate(live) if key is None])
    picks = []
    for key, signature in handed:
        if key is None:
            index = next(positional, None)
        elif key[0] == "tensor":
            index = tensors.get(key)
        else:
            index = next((i for sources, i in sizes if sources & key[1]), None)
        if index is None or live[index][1] != signature:
            return None
        picks.append(index)
    return tuple(picks) if next(positional, None) is None else None


def graph_signature(graph: fx.GraphModule) -> tuple:
    """:func:`_signature`, for callers outside this module.

    Stable across processes -- dtypes as strings, dims as ints or "?" -- so a
    compile cache written by one run can check that the graph it is being
    replayed against still takes the same inputs.
    """
    return _signature(graph)


# ---------------------------------------------------------------------------
# Handing a bucket from the trace that cannot serve it to the one that can
# ---------------------------------------------------------------------------


class BucketExecutables:
    """What earlier traces of the model being warmed up already compiled.

    Keyed by the compile cache directory -- one per compiled module and rank --
    and vLLM's own per-(subgraph, bucket) artifact key. Compile-time only:
    :func:`warmup` creates it and drops it, and nothing reads it while serving.
    Handing the object over rather than reloading the pickled artifact keeps one
    executable, and so one HBM program region, per bucket.
    """

    def __init__(self) -> None:
        self._runnables: dict[
            tuple[str | None, str], tuple[Callable[..., Any], tuple]
        ] = {}
        self.refused: set[int] = set()
        self.traces = 0

    def get(
        self, cache_dir: str | None, key: str, graph: fx.GraphModule
    ) -> Callable[..., Any] | None:
        found = self._runnables.get((cache_dir, key))
        if found is None:
            return None
        runnable, inputs = found
        live = _inputs(graph)
        if inputs == live:
            return runnable
        picks = _pick_inputs(inputs, live)
        if picks is None:
            raise ShapeSpecializationError(
                f"{key} was compiled by another trace of this model whose "
                f"inputs differ ({[sig for _, sig in inputs]} vs "
                f"{[sig for _, sig in live]}). "
                "The live graph may take more inputs than the handed one, but "
                "not fewer. If the graph is split, its subgraph boundaries move "
                "with the specialization and a bucket cannot be handed between "
                "traces. The split comes from compilation_config.splitting_ops "
                "(boundaries declared by the model's config hook or the "
                "caller, or the RPA boundaries TPU_KERNEL_ITER_MODE adds); "
                "drop those boundaries to serve this model."
            )
        return lambda *args: runnable(*[args[i] for i in picks])

    def put(
        self,
        cache_dir: str | None,
        key: str,
        graph: fx.GraphModule,
        runnable: Callable[..., Any],
    ) -> None:
        self._runnables[(cache_dir, key)] = (runnable, _inputs(graph))

    def needs_retrace(self, size: int) -> bool:
        """Whether a graph refused this bucket and no trace has built it yet.

        Built sizes cannot answer this: every module compiled inside the
        window shares one window, so a bucket some other module built would
        mask this one's refusal. A refusal is recorded only once the hand-over
        lookup has missed, and :func:`retrace` clears the set, so what is left
        is exactly what the traces made so far cannot serve.
        """
        return size in self.refused


_session: BucketExecutables | None = None


@contextlib.contextmanager
def warmup() -> Iterator[BucketExecutables]:
    """Scope in which traces of one model may hand buckets to one another."""
    global _session
    assert _session is None, "nested shape-specialization warmups"
    _session = BucketExecutables()
    try:
        yield _session
    finally:
        _session = None


def runnable_for(
    cache_dir: str | None, key: str, graph: fx.GraphModule, size: int | None = None
) -> Callable[..., Any] | None:
    """What this compile should use instead of compiling, if anything.

    The load path is screened too: the cache key is (subgraph, bucket) with no
    graph identity, so a graph would otherwise adopt an executable another
    trace compiled and wrap it in its own aot_autograd wrapper. On TPU that
    executes as "Donation requested for invalid buffer".
    Refusing here leaves the bucket to the trace that owns it, which is the
    only one that can rebuild a wrapper matching the executable.
    """
    ready = _session.get(cache_dir, key, graph) if _session else None
    if ready is not None:
        logger.info("[shape-variants] %s handed over by an earlier trace", key)
        return ready

    reason = None if size is None else unsupported_reason(trace_shape_env(graph), size)
    if reason is None:
        return None
    if _session is None:
        raise ShapeSpecializationError(
            f"Token bucket {size} cannot be served by the FX graph vLLM traced "
            f"for this model: it assumes {reason}. The model branches on the "
            "token count while tracing, so every compile_size would share the "
            "structure of the one that was traced. Only the backbone is "
            "re-traced per bucket group today (see _precompile_backbone); make "
            "this module's structure independent of the token count."
        )

    logger.info("[shape-variants] %s left to a later trace: %s", key, reason)
    assert size is not None
    _session.refused.add(size)

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise ShapeSpecializationError(
            f"{key} was left to a later trace ({reason}) and never compiled; "
            "the warmup ladder is out of step with the partition."
        )

    return refuse


def remember(
    cache_dir: str | None, key: str, graph: fx.GraphModule, runnable: Callable[..., Any]
) -> None:
    """Offer a bucket, freshly compiled or loaded, to the traces that follow."""
    if _session is not None:
        _session.put(cache_dir, key, graph, runnable)


def aot_cache_tag() -> str | None:
    """Discriminator for vLLM's AOT artifact path while several traces run.

    The path is keyed by the config and the forward code, which do not tell two
    traces of one model apart, so without this the second trace loads the
    first's artifact instead of tracing (and every bucket gets the first
    structure again). The trace ordinal is enough: the partition is a function
    of the guards, so the sequence replays identically on every rank and on a
    warm start. None outside a warmup, which keeps the key of every other
    compiled module exactly as it was.
    """
    return f"trace{_session.traces}" if _session is not None else None


def retrace(model: torch.nn.Module, vllm_config: VllmConfig) -> None:
    """Give the model's compiled modules a fresh, untraced torch.compile wrapper.

    ``VllmBackend`` refuses a second call ("VllmBackend can only be called
    once"), so another trace needs another backend, and upstream's
    ``reset_compile_wrapper`` builds one. It also restores the first-compile
    path in ``decorators.__call__``, so ``_mark_dynamic_inputs`` runs again and
    the new trace is dynamic like the first.

    Takes the whole model rather than a backbone: ``support_torch_compile``
    puts a wrapper wherever it is applied, which for a per-layer model is every
    decoder layer, and the wrappers are what hold the bytecode hooks that have
    to be dropped before they are replaced.
    """
    from vllm.compilation.wrapper import (
        TorchCompileWithNoGuardsWrapper,
        reset_compile_wrapper,
    )
    from vllm.config import set_current_vllm_config

    if _session is not None:
        _session.traces += 1
        # The refusals belong to the traces being replaced.
        _session.refused.clear()

    wrappers = (
        [model]
        if isinstance(model, TorchCompileWithNoGuardsWrapper)
        else [
            m for m in model.modules() if isinstance(m, TorchCompileWithNoGuardsWrapper)
        ]
    )
    for wrapper in wrappers:
        wrapper.cleanup()  # drop its bytecode hook before replacing it

    # reset_compile_wrapper blanks the cache dirs, which the next backend call
    # recomputes from the files Dynamo inlined -- a trace that inlines a
    # different set lands somewhere else and the hand-over misses. Pin them,
    # as profile_run does around its own reset.
    config = vllm_config.compilation_config
    saved = (config.cache_dir, config.local_cache_dir)
    with set_current_vllm_config(vllm_config):
        reset_compile_wrapper(model)
    config.cache_dir, config.local_cache_dir = saved


# ---------------------------------------------------------------------------
# Tracing every group before compiling any bucket (TPU_PRECOMPILE_TRACE_FIRST)
# ---------------------------------------------------------------------------


class DeferredTraces:
    """The piecewise backends traced while their compiles are deferred.

    In a :func:`warmup`, each trace compiles the buckets its guards accept
    before the ladder reaches the next group and traces again, so the groups
    compile one after another and at most a group's worth of buckets is ever
    in flight. Under :func:`trace_only` a backend records its buckets instead
    (:func:`defer`), the ladder traces every group back to back, and
    :meth:`compile` then compiles every bucket of every trace in one pass.
    Each bucket still compiles exactly once and is handed between the traces
    as before.
    """

    def __init__(self) -> None:
        self.backends: list[Any] = []
        # (subgraph index, bucket) pairs some trace already accepted: a later
        # trace that refuses one does not call for another trace.
        self.accepted: set[tuple[int, int]] = set()

    def compile(self) -> None:
        """Compile every deferred bucket (see ``_patch_vllm_compile_all_ranges``)."""
        if _deferred_compiler is None:
            raise RuntimeError(
                "TPU_PRECOMPILE_TRACE_FIRST needs TPU_PARALLEL_PRECOMPILE=1, which "
                "installs the compiler for deferred traces"
            )
        _deferred_compiler(self.backends)


_deferred: DeferredTraces | None = None
_deferred_compiler: Callable[[list[Any]], None] | None = None


def register_deferred_compiler(fn: Callable[[list[Any]], None]) -> None:
    global _deferred_compiler
    _deferred_compiler = fn


@contextlib.contextmanager
def trace_only() -> Iterator[DeferredTraces]:
    """Scope in which a traced backend defers its compiles (see DeferredTraces)."""
    global _deferred
    assert _session is not None, "trace_only() runs inside warmup()"
    assert _deferred is None, "nested trace_only()"
    _deferred = DeferredTraces()
    try:
        yield _deferred
    finally:
        _deferred = None


def deferring() -> bool:
    """Whether a backend traced now should defer its compiles."""
    return _deferred is not None


def defer(backend: Any) -> None:
    """Record a freshly traced piecewise backend instead of compiling it.

    A bucket the trace's guards accept is left for :meth:`DeferredTraces.compile`
    to build; one they refuse is left to be handed over from the trace that
    builds it, and counts as refused (so the ladder traces again) unless an
    earlier trace already accepted it. Every entry runs a placeholder until
    then, so the warmup forward that triggered the trace completes without
    executing anything on the device.
    """
    assert _deferred is not None and _session is not None
    shape_env = trace_shape_env(backend.graph)
    placeholder = _placeholder_runnable(backend.graph, backend.sym_shape_indices)
    for entry in backend.range_entries.values():
        if entry.compiled:
            continue
        size = (
            entry.compile_range.start if entry.compile_range.is_single_size() else None
        )
        subgraph_bucket = (
            (backend.piecewise_compile_index, size) if size is not None else None
        )
        if subgraph_bucket is not None and subgraph_bucket in _deferred.accepted:
            # An earlier trace builds it; hand it over, as runnable_for does.
            entry._tpu_deferred = "hand_over"
        elif size is None or unsupported_reason(shape_env, size) is None:
            entry._tpu_deferred = "compile"
            if subgraph_bucket is not None:
                _deferred.accepted.add(subgraph_bucket)
        else:
            entry._tpu_deferred = "hand_over"
            _session.refused.add(size)
        entry.runnable = placeholder(size)
        entry.compiled = True
    backend._tpu_trace = _session.traces
    _deferred.backends.append(backend)


def refusing_runnable(key: str) -> Callable[..., Any]:
    """The runnable of a bucket an earlier, replaced trace refused: never run."""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise ShapeSpecializationError(
            f"{key} belongs to a replaced trace and was never compiled there"
        )

    return refuse


def _placeholder_runnable(
    graph: fx.GraphModule, sym_shape_indices: Sequence[int]
) -> Callable[[int | None], Callable[..., Any]]:
    """A stand-in for a deferred bucket: zeros in the traced output's shapes.

    The output shapes are the trace's own, with every symbol taking the token
    count -- the substitution :func:`unsupported_reason` and vLLM's
    ``create_concrete_args`` use. Only the warmup forward that triggered the
    trace runs it; its outputs are discarded.
    """
    from torch.utils import _pytree as pytree

    output = next(node for node in graph.graph.nodes if node.op == "output")
    leaves, spec = pytree.tree_flatten(output.args[0])
    metas = [
        _placeholder_value(leaf) if isinstance(leaf, fx.Node) else leaf
        for leaf in leaves
    ]
    shape_env = trace_shape_env(graph)
    symbols = set(shape_env.var_to_range) if shape_env is not None else set()

    def concrete(dim: Any, substitution: dict) -> int:
        if isinstance(dim, torch.SymInt):
            value = sympy.sympify(dim.node.expr).xreplace(substitution)
            try:
                return int(value)
            except TypeError as e:
                raise ShapeSpecializationError(
                    f"deferred trace output dimension {dim} stays symbolic ({value})"
                ) from e
        return int(dim)

    def for_size(size: int | None) -> Callable[..., Any]:
        def run(*args: Any) -> Any:
            tokens = (
                max(int(args[i]) for i in sym_shape_indices)
                if sym_shape_indices
                else size
            )
            substitution = (
                symbol_substitution(shape_env, tokens)
                if shape_env is not None and tokens is not None
                else {symbol: tokens for symbol in symbols}
            )
            device = next(
                (arg.device for arg in args if isinstance(arg, torch.Tensor)), None
            )
            values: list[Any] = []
            for meta in metas:
                if isinstance(meta, torch.Tensor):
                    shape = [concrete(dim, substitution) for dim in meta.shape]
                    values.append(torch.zeros(shape, dtype=meta.dtype, device=device))
                elif isinstance(meta, torch.SymInt):
                    values.append(concrete(meta, substitution))
                else:
                    values.append(meta)
            return pytree.tree_unflatten(values, spec)

        return run

    return for_size
