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

Standard shape specialization does no serving-time dispatch: vLLM's own
``PiecewiseBackend.__call__`` picks ``range_entries[Range(n, n)].runnable``,
and each bucket is compiled once. When the opt-in decode-only overlay
(``TPU_RPA_DECODE_ONLY_GRAPH=1``) is attached to decode-sized buckets,
:func:`decode_only_runnable` checks at serving dispatch whether the active
wrapper context requests the decode-only executable for that bucket, adding
one TPU program region per covered decode bucket.
Only the Dynamo traces multiply, by one per structurally distinct group.

The partition follows from the guards alone, so every DP/TP rank derives the
same one and stays in lockstep through the collectives inside the specialized
region. The decision has to come from a tensor shape: that is what leaves a
guard behind. A branch on some other python value is guarded outside the
ShapeEnv, vLLM drops that guard, and nothing here can see it.
"""

from __future__ import annotations

import contextlib
import operator
import time
import weakref
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import sympy
import torch
import torch.fx as fx

from vllm_torchtpu.compilation import bucket_filter
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    is_rpa_decode_only_active,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class ShapeSpecializationError(RuntimeError):
    """A token bucket cannot be served by the graph asked to compile it."""


class _UncompiledRunnable:
    """Placeholder for a bucket refused or skipped by a trace; never executed."""

    def __init__(self, message: str) -> None:
        self._message = message

    def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
        raise ShapeSpecializationError(self._message)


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
        values.append(_placeholder_value(node))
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


def unsupported_reason(shape_env: Any, size: int) -> str | None:
    """Why a trace cannot serve ``size`` tokens, or None if it can.

    Every symbol of the trace takes the bucket size, which is the substitution
    vLLM itself performs to build the inputs this compilation will run on
    (``create_concrete_args``). Reading the trace's symbols rather than one
    subgraph's placeholders keeps the verdict identical for every subgraph of
    the same trace. An expression that stays symbolic is treated as satisfied:
    this only ever refuses a bucket it can prove wrong.
    """
    if shape_env is None:
        return None
    symbols = set(shape_env.var_to_range)
    if not symbols:
        return None

    for symbol in symbols:
        value_range = shape_env.var_to_range[symbol]
        lower, upper = _finite(value_range.lower), _finite(value_range.upper)
        # A backed size is guarded >= 2 only to dodge 0/1 specialization;
        # upstream discounts that same bound when it evaluates guards
        # (vllm/compilation/backends.py, evaluate_guards branch).
        if lower is not None and lower > 2 and size < lower:
            return f"{symbol} >= {lower}"
        if upper is not None and size > upper:
            return f"{symbol} <= {upper}"

    substitution = {symbol: size for symbol in symbols}
    for guard in shape_env.guards:
        expr = guard.expr
        if _holds_at(expr, substitution) is False:
            return str(expr)
    return None


def _input_signature(value: Any) -> Any:
    """One placeholder's dtype and dims, or its type if it is not a tensor."""
    if not isinstance(value, torch.Tensor):
        return type(value).__name__
    dims = tuple("?" if isinstance(d, torch.SymInt) else int(d) for d in value.shape)
    return (str(value.dtype), dims)


def _signature(graph: fx.GraphModule) -> tuple:
    """The submodule input list a handed-over runnable has to match.

    Symbolic dims compare as "?", so the token dimension matches across traces
    but a structural difference -- a split graph whose subgraph takes one chunk
    in one variant and two in another -- does not.
    """
    return tuple(_input_signature(value) for value in _placeholder_values(graph))


def _inputs(graph: fx.GraphModule) -> tuple:
    """Every placeholder as (identity or None, signature).

    A variant that uses more of the model than another -- say a weight
    replica for a sequence-parallel bucket -- lifts more inputs, and its own
    sizes, so the two input lists differ beyond position. What identifies an
    input across traces is what Dynamo recorded for it: a tensor it lifted
    (marked ``tensor_dict``) is named after its source, uniquely within the
    graph (``L['self'].norm.weight`` -> ``l_self_modules_norm_parameters_
    weight_``); a size is its expression in one root symbol, which the
    trace's ShapeEnv bound to sources. A tensor with neither -- one a split
    subgraph receives from the subgraph before it -- is identified only by its
    position; a size with neither (unbacked, or in two symbols) is not.
    """
    shape_env = trace_shape_env(graph)
    root_name = sympy.Symbol("root", integer=True)

    def entry(node: fx.Node) -> tuple:
        value = _placeholder_value(node)
        identity: tuple | None = None
        if isinstance(value, torch.Tensor):
            if "tensor_dict" in node.meta:
                identity = ("tensor", node.name)
        elif isinstance(value, torch.SymInt) and shape_env is not None:
            expr = shape_env.replace(value.node.expr)
            if len(expr.free_symbols) == 1:
                (root,) = expr.free_symbols
                sources = shape_env.var_to_sources.get(root, ())
                if sources:
                    names = frozenset(s.name for s in sources)
                    identity = ("size", names, str(expr.subs(root, root_name)))
        return (identity, _input_signature(value))

    return tuple(entry(n) for n in graph.graph.nodes if n.op == "placeholder")


def _pick_inputs(handed: tuple, live: tuple) -> tuple[int, ...] | None:
    """Indices of the live graph's inputs that make up a handed graph's, or
    None when the handed graph needs one the live graph does not have.

    A size matches a live size of the same expression in a root bound to any
    of the same sources: the handed trace's guards made those sources equal,
    so any of them holds its value.
    """
    tensors = {key: i for i, (key, _) in enumerate(live) if key and key[0] == "tensor"}
    sizes = [
        (key[1:], i) for i, (key, _) in enumerate(live) if key and key[0] == "size"
    ]
    positional = iter([i for i, (key, _) in enumerate(live) if key is None])
    picks = []
    for key, signature in handed:
        if key is None:
            index = None if signature == "SymInt" else next(positional, None)
        elif key[0] == "tensor":
            index = tensors.get(key)
        else:
            index = next(
                (i for (srcs, expr), i in sizes if srcs & key[1] and expr == key[2]),
                None,
            )
        if index is None or live[index][1] != signature:
            return None
        picks.append(index)
    return tuple(picks) if next(positional, None) is None else None


def _symint_sources(graph: fx.GraphModule) -> tuple:
    """Per placeholder: ``(root_source, expr_str)`` for a sourced SymInt, else None.

    Resolves through ``ShapeEnv`` replacements so symbol identity survives traces.
    """
    env = trace_shape_env(graph)
    root_name = sympy.Symbol("root", integer=True)

    def source(value: Any) -> Any:
        if not isinstance(value, torch.SymInt) or env is None:
            return None
        expr = env.replace(value.node.expr)
        free = expr.free_symbols
        if len(free) != 1:
            return None
        (root,) = free
        sources = env.var_to_sources.get(root)
        if not sources:
            return None
        return (sources[0].name, str(expr.subs(root, root_name)))

    return tuple(source(value) for value in _placeholder_values(graph))


def symint_permutation(
    old: tuple[tuple, tuple], new: tuple[tuple, tuple]
) -> list[int] | None:
    """Map old indices to new if only sourced SymInt positions differ, else None."""
    (old_sig, old_srcs), (new_sig, new_srcs) = old, new
    if len(old_sig) != len(new_sig):
        return None
    old_rest = [i for i, v in enumerate(old_sig) if v != "SymInt"]
    new_rest = [i for i, v in enumerate(new_sig) if v != "SymInt"]
    if [old_sig[i] for i in old_rest] != [new_sig[i] for i in new_rest]:
        return None
    old_ints = [i for i, v in enumerate(old_sig) if v == "SymInt"]
    new_ints = [i for i, v in enumerate(new_sig) if v == "SymInt"]
    keys = [old_srcs[i] for i in old_ints]
    new_keys = [new_srcs[i] for i in new_ints]
    if None in keys or None in new_keys or Counter(keys) != Counter(new_keys):
        return None
    # A key can repeat: a guard that equates two sizes (Qwen3.5's layer-0
    # token check, or rotary) replaces one symbol by the other, and both
    # placeholders then resolve to the same source and expression. Such
    # placeholders carry the same value, so they pair up in order.
    new_by_key: dict[Any, list[int]] = {}
    for n in new_ints:
        new_by_key.setdefault(new_srcs[n], []).append(n)
    perm = [0] * len(old_sig)
    for o, n in zip(old_rest, new_rest):
        perm[o] = n
    for o in old_ints:
        perm[o] = new_by_key[old_srcs[o]].pop(0)
    return perm


def _symint_exprs(graph: fx.GraphModule) -> tuple:
    """Per placeholder: ``(root, expr)`` for a sourced/constant SymInt, else None.

    Keeps live SymPy expressions to avoid round-tripping ``FloorDiv`` via ``str``.
    """
    env = trace_shape_env(graph)

    def expr_for(value: Any) -> Any:
        if not isinstance(value, torch.SymInt) or env is None:
            return None
        expr = env.replace(value.node.expr)
        free = expr.free_symbols
        if len(free) == 0:
            return (None, expr)
        if len(free) != 1:
            return None
        (root,) = free
        if not env.var_to_sources.get(root):
            return None
        return (root, expr)

    return tuple(expr_for(value) for value in _placeholder_values(graph))


def _symint_bucket_plan(
    old: tuple[tuple, tuple],
    new: tuple[tuple, tuple],
    size: int,
    old_exprs: tuple,
) -> list[tuple[bool, int]] | None:
    """Map ``new`` args to ``old`` as ``(is_arg, value)`` when SymInts are dropped.

    Non-SymInts match in order; kept SymInts match by source; dropped ones use ``size``.
    """
    (old_sig, old_srcs), (new_sig, new_srcs) = old, new
    old_rest = [i for i, v in enumerate(old_sig) if v != "SymInt"]
    new_rest = [i for i, v in enumerate(new_sig) if v != "SymInt"]
    if [old_sig[i] for i in old_rest] != [new_sig[i] for i in new_rest]:
        return None
    old_ints = [i for i, v in enumerate(old_sig) if v == "SymInt"]
    new_ints = [i for i, v in enumerate(new_sig) if v == "SymInt"]
    old_keys = {old_srcs[o] for o in old_ints if old_srcs[o] is not None}
    if any(new_srcs[i] is None or new_srcs[i] not in old_keys for i in new_ints):
        return None
    # A key can repeat, as in symint_permutation. Such placeholders carry the
    # same value, so any of them serves.
    new_by_key: dict[Any, int] = {}
    for n in new_ints:
        new_by_key.setdefault(new_srcs[n], n)
    plan: list[tuple[bool, int]] = [(False, 0)] * len(old_sig)
    for o, n in zip(old_rest, new_rest):
        plan[o] = (True, n)
    for o in old_ints:
        src = old_srcs[o]
        if src is not None and src in new_by_key:
            plan[o] = (True, new_by_key[src])
            continue
        if old_exprs[o] is None:
            return None
        try:
            root, expr = old_exprs[o]
            val = expr if root is None else expr.subs(root, int(size))
            if not val.is_number:
                return None
            plan[o] = (False, int(val))
        except Exception:
            return None
    return plan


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


class VariantRunnable(NamedTuple):
    """Compiled bucket runnable and the FX input metadata needed to adapt it."""

    runnable: Callable[..., Any]
    signature: tuple
    sources: tuple
    exprs: tuple
    inputs: tuple

    @classmethod
    def from_graph(
        cls, graph: fx.GraphModule, runnable: Callable[..., Any]
    ) -> VariantRunnable:
        return cls(
            runnable=runnable,
            signature=_signature(graph),
            sources=_symint_sources(graph),
            exprs=_symint_exprs(graph),
            inputs=_inputs(graph),
        )


def _signature_diff(
    old_sig: tuple, old_sources: tuple, new_sig: tuple, new_sources: tuple
) -> str:
    if old_sig == new_sig:
        return f"{old_sig} vs {new_sig}, sources {old_sources} vs {new_sources}"
    return f"{old_sig} vs {new_sig}"


def _adapt_runnable(
    entry: VariantRunnable,
    graph: fx.GraphModule,
    *,
    size: int | None,
    key: str,
    target_label: str,
) -> tuple[Callable[..., Any] | None, tuple, tuple]:
    """Adapt ``entry.runnable`` to ``graph``'s placeholders, or return ``None``.

    Returns ``(adapted_or_none, new_signature, new_sources)`` so callers can
    format mismatch diagnostics without recomputing graph metadata.
    """
    runnable, signature, sources, exprs, inputs = entry
    new_signature = _signature(graph)
    new_sources = _symint_sources(graph)
    if signature == new_signature and sources == new_sources:
        return runnable, new_signature, new_sources
    perm = symint_permutation((signature, sources), (new_signature, new_sources))
    if perm is not None:
        moved = [
            (o, n, sources[o]) if sources[o] is not None else (o, n)
            for o, n in enumerate(perm)
            if o != n
        ]
        logger.info(
            "[shape-variants] %s adopted by %s with SymInt placeholders "
            "permuted (old index <- new index[, source]): %s",
            key,
            target_label,
            moved,
        )

        resolved_perm = perm

        def adopted(*args: Any, **kwargs: Any) -> Any:
            return runnable(*[args[n] for n in resolved_perm], **kwargs)

        return adopted, new_signature, new_sources
    if size is not None:
        plan = _symint_bucket_plan(
            (signature, sources),
            (new_signature, new_sources),
            size,
            old_exprs=exprs,
        )
        if plan is not None:
            logger.info(
                "[shape-variants] %s adopted by %s with %d->%d SymInt "
                "placeholders bound for bucket %d",
                key,
                target_label,
                sum(1 for v in signature if v == "SymInt"),
                sum(1 for v in new_signature if v == "SymInt"),
                size,
            )

            bound_plan = plan

            def adapted(*args: Any, **kwargs: Any) -> Any:
                return runnable(
                    *[args[v] if is_arg else v for is_arg, v in bound_plan],
                    **kwargs,
                )

            return adapted, new_signature, new_sources
    # A variant that uses more of the model (a sequence-parallel bucket's
    # weight replicas) lifts more inputs: pick the handed graph's by name.
    # Lists of one length that the checks above refused differ for real.
    picks = (
        _pick_inputs(inputs, _inputs(graph))
        if len(new_signature) > len(signature)
        else None
    )
    if picks is not None:
        if not picks:
            return (lambda *_args: runnable()), new_signature, new_sources
        if len(picks) == 1:
            (index,) = picks
            return (lambda *args: runnable(args[index])), new_signature, new_sources
        pick = operator.itemgetter(*picks)
        return (lambda *args: runnable(*pick(args))), new_signature, new_sources
    return None, new_signature, new_sources


class BucketExecutables:
    """What earlier traces of the model being warmed up already compiled.

    Keyed by the compile cache directory -- one per compiled module and rank --
    and vLLM's own per-(subgraph, bucket) artifact key. Compile-time only:
    :func:`warmup` activates it for the warmup scope and clears the active
    session on exit, :func:`warmup_pass` returns the closed session to its
    caller, and nothing reads it while serving.
    Handing the object over rather than reloading the pickled artifact keeps one
    executable, and so one HBM program region, per bucket.
    """

    def __init__(
        self,
        *,
        allowed_sizes: frozenset[int] | None = None,
        cache_tag: str | None = None,
    ) -> None:
        self._runnables: dict[tuple[str | None, str], VariantRunnable] = {}
        self.refused: set[int] = set()
        self.traces = 0
        self.allowed_sizes = allowed_sizes
        self.cache_tag = cache_tag
        self.backends: list[tuple[int, object, Any]] = []

    def get(
        self,
        cache_dir: str | None,
        key: str,
        graph: fx.GraphModule,
        size: int | None = None,
    ) -> Callable[..., Any] | None:
        found = self._runnables.get((cache_dir, key))
        if found is None:
            return None
        adapted, new_signature, new_sources = _adapt_runnable(
            found,
            graph,
            size=size,
            key=key,
            target_label=f"trace {self.traces}",
        )
        if adapted is not None:
            return adapted
        diff = _signature_diff(
            found.signature, found.sources, new_signature, new_sources
        )
        raise ShapeSpecializationError(
            f"{key} was compiled by another trace of this model whose "
            f"inputs differ ({diff}). The live graph may take more inputs "
            "than the handed one, but not fewer. If the graph is split, its "
            "subgraph boundaries move with the specialization and a bucket "
            "cannot be handed between traces. "
            "The split comes from compilation_config.splitting_ops "
            "(boundaries declared by the model's config hook or the "
            "caller, or the RPA boundaries TPU_KERNEL_ITER_MODE adds); "
            "drop those boundaries to serve this model."
        )

    def put(
        self,
        cache_dir: str | None,
        key: str,
        graph: fx.GraphModule,
        runnable: Callable[..., Any],
    ) -> None:
        self._runnables[(cache_dir, key)] = VariantRunnable.from_graph(graph, runnable)

    def needs_retrace(self, size: int) -> bool:
        """Whether a graph refused this bucket and no trace has built it yet.

        Built sizes cannot answer this: every module compiled inside the
        window shares one window, so a bucket some other module built would
        mask this one's refusal. A refusal is recorded only once the hand-over
        lookup has missed, and :func:`retrace` clears the refusals of the
        modules it retraces (all of them unless the model routes buckets), so
        what is left is exactly what the live traces cannot serve.
        """
        return size in self.refused


_session: BucketExecutables | None = None


@contextlib.contextmanager
def warmup(
    *,
    allowed_sizes: frozenset[int] | None = None,
    cache_tag: str | None = None,
) -> Iterator[BucketExecutables]:
    """Scope in which traces of one model may hand buckets to one another."""
    global _session
    assert _session is None, "nested shape-specialization warmups"
    _session = BucketExecutables(allowed_sizes=allowed_sizes, cache_tag=cache_tag)
    try:
        yield _session
    finally:
        _session = None


def in_warmup() -> bool:
    """Whether execution is currently inside a :func:`warmup` scope."""
    return _session is not None


def skipped_runnable(key: str, size: int | None, tag: str | None) -> Callable[..., Any]:
    """Placeholder for a bucket excluded by a variant's allowed_sizes."""
    return _UncompiledRunnable(f"{key} (bucket {size}) was skipped by variant {tag!r}")


def register_backend(backend: Any) -> None:
    """Record a PiecewiseBackend instantiated during an active warmup session."""
    if _session is not None:
        _session.backends.append((_session.traces, bucket_filter.current(), backend))


def collect_variant_runnables(
    session: BucketExecutables,
    *,
    prefix_suffix: str = "",
) -> dict[tuple[str, int, int], VariantRunnable]:
    """Collect compiled `(base_prefix, subgraph_idx, size)` variant entries."""
    collected: dict[tuple[str, int, int], VariantRunnable] = {}
    for _, _, backend in session.backends:
        assert backend.graph is not None, (
            "collect_variant_runnables requires an FX graph (mega-AOT is unsupported)"
        )
        prefix = backend.vllm_backend.prefix
        base_prefix = prefix.removesuffix(prefix_suffix) if prefix_suffix else prefix
        sig = _signature(backend.graph)
        sources = _symint_sources(backend.graph)
        exprs = _symint_exprs(backend.graph)
        inputs = _inputs(backend.graph)
        for entry in backend.range_entries.values():
            if not entry.compiled or not entry.compile_range.is_single_size():
                continue
            runnable = entry.runnable
            if runnable is None or isinstance(runnable, _UncompiledRunnable):
                continue
            size = entry.compile_range.start
            if session.allowed_sizes is not None and size not in session.allowed_sizes:
                continue
            collected[(base_prefix, backend.piecewise_compile_index, size)] = (
                VariantRunnable(runnable, sig, sources, exprs, inputs)
            )
    return collected


def attach_decode_only_runnables(
    session: BucketExecutables,
    decode_runnables: dict[tuple[str, int, int], VariantRunnable],
) -> int:
    """Attach decode-only runnables onto live PiecewiseBackends with input checks."""
    # Track the latest trace per routed compiled module (bucket_filter.current();
    # None when unrouted) so a partial retrace keeps other modules' live
    # backends eligible, matching compile_deferred.
    live_trace: dict[object, int] = {}
    for trace_idx, module, _backend in session.backends:
        live_trace[module] = max(live_trace.get(module, -1), trace_idx)

    attached = 0
    for trace_idx, module, backend in session.backends:
        if trace_idx != live_trace[module]:
            continue
        assert backend.graph is not None, (
            "attach_decode_only_runnables requires an FX graph "
            "(mega-AOT is unsupported)"
        )
        prefix = backend.vllm_backend.prefix
        per_size: dict[int, Callable[..., Any]] = {}
        for entry in backend.range_entries.values():
            if not entry.compile_range.is_single_size():
                continue
            size = entry.compile_range.start
            found = decode_runnables.get(
                (prefix, backend.piecewise_compile_index, size)
            )
            if found is None:
                continue
            adapted, live_sig, live_sources = _adapt_runnable(
                found,
                backend.graph,
                size=size,
                key=(
                    f"decode-only subgraph {backend.piecewise_compile_index} "
                    f"bucket {size}"
                ),
                target_label=f"live trace {trace_idx}",
            )
            if adapted is None:
                diff = _signature_diff(
                    found.signature, found.sources, live_sig, live_sources
                )
                raise ShapeSpecializationError(
                    f"decode-only graph for subgraph {backend.piecewise_compile_index} "
                    f"bucket {size} has mismatched inputs ({diff})"
                )
            per_size[size] = adapted
            attached += 1
        if per_size:
            _decode_only_runnables[backend] = per_size
    if attached != len(decode_runnables):
        raise ShapeSpecializationError(
            f"attached {attached} decode-only entries out of "
            f"{len(decode_runnables)} compiled"
        )
    return attached


_decode_only_runnables: weakref.WeakKeyDictionary[
    Any, dict[int, Callable[..., Any]]
] = weakref.WeakKeyDictionary()
_base_compile_prefixes: weakref.WeakKeyDictionary[Any, str] = (
    weakref.WeakKeyDictionary()
)


def decode_only_runnable(
    backend: Any, runtime_shape: int | None
) -> Callable[..., Any] | None:
    """Return `backend`'s decode-only runnable for `runtime_shape` when active."""
    if runtime_shape is None or not _decode_only_runnables:
        return None
    decode_runnables = _decode_only_runnables.get(backend)
    if decode_runnables is None or not is_rpa_decode_only_active():
        return None
    return decode_runnables.get(runtime_shape)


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
    if (
        _session is not None
        and _session.allowed_sizes is not None
        and size is not None
        and size not in _session.allowed_sizes
    ):
        return skipped_runnable(key, size, _session.cache_tag)

    ready = _session.get(cache_dir, key, graph, size=size) if _session else None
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

    return _UncompiledRunnable(
        f"{key} was left to a later trace ({reason}) and never compiled; "
        "the warmup ladder is out of step with the partition."
    )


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
    if _session is None:
        return None
    if _session.cache_tag:
        return f"{_session.cache_tag}_trace{_session.traces}"
    return f"trace{_session.traces}"


def can_branch_on_token_count() -> bool:
    """Whether a forward pass may branch on the dynamic token count.

    True eagerly or inside backbone `warmup()`, where each side of a token-count
    branch gets its own trace; False for auxiliary compiles outside warmup (such
    as an MTP drafter), which must trace a single path.
    """
    return not torch.compiler.is_compiling() or aot_cache_tag() is not None


def retrace(
    model: torch.nn.Module,
    vllm_config: VllmConfig,
    size: int | None = None,
    *,
    prefix_suffix: str = "",
) -> None:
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

    With ``size``, only the wrappers serving that bucket are replaced (see
    compilation/bucket_filter): a model routing buckets to two compiled modules
    retraces one without dropping the other's graph, which the ladder may
    already be past.
    """
    from vllm.compilation import backends as vllm_backends
    from vllm.compilation.wrapper import (
        TorchCompileWithNoGuardsWrapper,
        reset_compile_wrapper,
    )
    from vllm.config import set_current_vllm_config

    wrappers = (
        [model]
        if isinstance(model, TorchCompileWithNoGuardsWrapper)
        else [
            m for m in model.modules() if isinstance(m, TorchCompileWithNoGuardsWrapper)
        ]
    )
    # Only a model that assigned buckets to its modules retraces part of itself.
    owner: object = None
    partial = size is not None and any(bucket_filter.is_assigned(w) for w in wrappers)
    if partial:
        owners = [
            w
            for w in wrappers
            if bucket_filter.is_assigned(w) and bucket_filter.module_serves(w, size)
        ]
        # One routing function gives each bucket one module; a route that
        # returns none of the model's assigned modules would reset nothing.
        assert len(owners) == 1, (
            f"bucket {size} is served by {len(owners)} assigned compiled modules"
        )
        owner = owners[0]
        # Unassigned wrappers (e.g. a vision encoder's) serve every bucket and
        # are reset as on a full retrace.
        wrappers = [w for w in wrappers if bucket_filter.module_serves(w, size)]

    if _session is not None:
        _session.traces += 1
        # The refusals belong to the traces being replaced. On a partial
        # retrace only the owner's trace is replaced: keep every refusal the
        # owner does not serve, which another module's live trace still owes.
        if partial:
            _session.refused = {
                refused
                for refused in _session.refused
                if not bucket_filter.module_serves(owner, refused)
            }
        else:
            _session.refused.clear()

    for wrapper in wrappers:
        wrapper.cleanup()  # drop its bytecode hook before replacing it
        if prefix_suffix or wrapper in _base_compile_prefixes:
            wrapper_any = cast(Any, wrapper)
            # Match VllmBackend.__init__ (`self.prefix = prefix or model_tag`):
            # when `_compile_prefix` is empty, suffixing `""` directly would
            # yield `"_decode_only"` while restoring `""` yields `model_tag`,
            # breaking prefix matching between variant and base passes.
            base_prefix = _base_compile_prefixes.setdefault(
                wrapper,
                cast(str, wrapper_any._compile_prefix) or vllm_backends.model_tag,
            )
            wrapper_any._compile_prefix = (
                f"{base_prefix}{prefix_suffix}" if prefix_suffix else base_prefix
            )

    # reset_compile_wrapper blanks the cache dirs, which the next backend call
    # recomputes from the files Dynamo inlined -- a trace that inlines a
    # different set lands somewhere else and the hand-over misses. Pin them,
    # as profile_run does around its own reset.
    config = vllm_config.compilation_config
    saved = (config.cache_dir, config.local_cache_dir)
    with set_current_vllm_config(vllm_config):
        if partial:
            for wrapper in wrappers:
                reset_compile_wrapper(wrapper)
        else:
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
    # RangeEntry uses slots=True in vLLM v0.35+, so store per-range modes on backend.
    deferred_modes: dict[Any, str] = {}
    for entry in backend.range_entries.values():
        if entry.compiled:
            continue
        size = (
            entry.compile_range.start if entry.compile_range.is_single_size() else None
        )
        if (
            _session.allowed_sizes is not None
            and size is not None
            and size not in _session.allowed_sizes
        ):
            deferred_modes[entry.compile_range] = "skip"
            entry.runnable = placeholder(size)
            entry.compiled = True
            continue
        subgraph_bucket = (
            (backend.piecewise_compile_index, size) if size is not None else None
        )
        if subgraph_bucket is not None and subgraph_bucket in _deferred.accepted:
            # An earlier trace builds it; hand it over, as runnable_for does.
            deferred_modes[entry.compile_range] = "hand_over"
        elif size is None or unsupported_reason(shape_env, size) is None:
            deferred_modes[entry.compile_range] = "compile"
            if subgraph_bucket is not None:
                _deferred.accepted.add(subgraph_bucket)
        else:
            deferred_modes[entry.compile_range] = "hand_over"
            _session.refused.add(size)
        entry.runnable = placeholder(size)
        entry.compiled = True
    backend._tpu_deferred = deferred_modes
    backend._tpu_skip_tag = _session.cache_tag
    backend._tpu_trace = _session.traces
    # Which compiled module this trace belongs to, when the model routes
    # buckets to several (compilation/bucket_filter); None otherwise.
    backend._tpu_serves = bucket_filter.current()
    _deferred.backends.append(backend)


def refusing_runnable(key: str) -> Callable[..., Any]:
    """The runnable of a bucket an earlier, replaced trace refused: never run."""
    return _UncompiledRunnable(
        f"{key} belongs to a replaced trace and was never compiled there"
    )


def warmup_pass(
    model: torch.nn.Module,
    vllm_config: VllmConfig,
    token_paddings: Sequence[int],
    run_bucket: Callable[[int], Any],
    *,
    trace_first: bool = False,
    allowed_sizes: frozenset[int] | None = None,
    cache_tag: str | None = None,
    prefix_suffix: str = "",
) -> BucketExecutables:
    """Run one warmup pass over ``token_paddings`` and return its session.

    Iterates through ``token_paddings``, retracing ``model`` whenever a bucket
    was refused by earlier traces, calls ``run_bucket(num_tokens)`` for each
    bucket, and rejects any refused bucket left uncompiled at the end of the
    pass. With ``trace_first=True``, compiles are deferred until every trace
    is captured, compiled together, and then ``run_bucket`` runs a second pass
    over ``token_paddings`` against the compiled executables.
    """
    with warmup(allowed_sizes=allowed_sizes, cache_tag=cache_tag) as buckets:
        with trace_only() if trace_first else contextlib.nullcontext() as deferred:
            for num_tokens in token_paddings:
                logger.info(
                    "  -- num_tokens: %d%s",
                    num_tokens,
                    f" ({cache_tag})" if cache_tag else "",
                )
                if buckets.needs_retrace(num_tokens):
                    retrace(
                        model,
                        vllm_config,
                        num_tokens,
                        prefix_suffix=prefix_suffix,
                    )
                run_bucket(num_tokens)
            if buckets.refused:
                # A refusal that no trace picked up leaves an
                # _UncompiledRunnable in the live graph, which would surface as
                # a failed request. Fail the start instead, where it can be
                # read.
                raise ShapeSpecializationError(
                    f"warmup left token buckets uncompiled: {sorted(buckets.refused)}"
                )
        if deferred is not None:
            started = time.perf_counter()
            deferred.compile()
            logger.info(
                "Deferred precompile of %d traces took %.1f s",
                buckets.traces + 1,
                time.perf_counter() - started,
            )
    if trace_first:
        for num_tokens in token_paddings:
            run_bucket(num_tokens)
    return buckets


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
            tokens = int(args[sym_shape_indices[0]]) if sym_shape_indices else size
            substitution = {symbol: tokens for symbol in symbols}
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
