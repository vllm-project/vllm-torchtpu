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


def graph_signature(graph: fx.GraphModule) -> tuple:
    """:func:`_signature`, for callers outside this module.

    Stable across processes -- dtypes as strings, dims as ints or "?" -- so a
    compile cache written by one run can check that the graph it is being
    replayed against still takes the same inputs.
    """
    return _signature(graph)


# ---------------------------------------------------------------------------
# The full input signature (TPU_SHAPE_VARIANTS_STRICT_KEY)
# ---------------------------------------------------------------------------


def strict_enabled() -> bool:
    from vllm_torchtpu import envs

    return bool(envs.TPU_SHAPE_VARIANTS_STRICT_KEY)


def _identity(node: fx.Node) -> str:
    """Which parameter a placeholder is, or "~" when that is not knowable.

    Two traces that put two same-shaped weights at a position in different
    order (two layers' norms, gate and up) agree on dtype and shape, so a
    handed-over executable would run with the weights swapped. A parameter is
    the same object in every trace of the model, and Dynamo keeps the real
    tensor behind each graph input (``grapharg``), so it compares by object.
    Not by name: the name is the attribute path the trace reached it by, and
    the served path and a kernel path reach the same weight by different
    paths. Other inputs (per-step tensors, buffers, a split subgraph's values
    from the previous subgraph) compare by position, dtype, shape and alias.
    """
    arg = node.meta.get("grapharg")
    try:
        example = getattr(arg, "example", None)
    except Exception:  # the real tensor was released after compiling
        return "~"
    if isinstance(example, torch.nn.Parameter):
        return f"param:{id(example):x}"
    return "~"


def placeholder_entries(graph: fx.GraphModule) -> list[tuple]:
    """One entry per placeholder, in order: what the strict key compares.

    ``(position, identity, kind, dtype, dims, alias)``: ``identity`` per
    :func:`_identity`; ``dims`` with symbolic dims as "?", as in
    :func:`_signature`; ``alias`` the position of the first placeholder that
    shares this one's storage (its own position if none does), so two
    buffers that alias in one trace and not in another differ. Placeholders
    with no example value are skipped, as :func:`_placeholder_values` does.
    The identities are only meaningful inside one process.
    """
    from torch.multiprocessing.reductions import StorageWeakRef

    entries: list[tuple] = []
    first_owner: dict[Any, int] = {}
    position = 0
    for node in graph.graph.nodes:
        if node.op != "placeholder":
            break
        value = _placeholder_value(node)
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            dims = tuple(
                "?" if isinstance(d, torch.SymInt) else int(d) for d in value.shape
            )
            try:
                storage = StorageWeakRef(value.untyped_storage())
                alias = first_owner.setdefault(storage, position)
            except Exception:  # no storage to compare (e.g. a sparse value)
                alias = position
            entry = (
                position,
                _identity(node),
                "Tensor",
                str(value.dtype),
                dims,
                alias,
            )
        else:
            entry = (position, "~", type(value).__name__, None, None, position)
        entries.append(entry)
        position += 1
    return entries


def strict_signature(graph: fx.GraphModule) -> tuple:
    """The full input signature: :func:`placeholder_entries` as a tuple."""
    return tuple(placeholder_entries(graph))


def _source_name(node: fx.Node) -> str | None:
    """The Dynamo source a placeholder was read from (``L['positions']``,
    a buffer's attribute path, a size), or None."""
    source = getattr(node.meta.get("grapharg"), "source", None)
    try:
        return None if source is None else source.name()
    except Exception:  # pragma: no cover - defensive
        return None


def input_keys(graph: fx.GraphModule) -> list[tuple] | None:
    """One key per placeholder naming what it is: ``(identity or source,
    kind, dtype, dims)``, a parameter by object (:func:`_identity`), any
    other input by its Dynamo source (or the placeholder name Dynamo derived
    from it), a symbolic size by its order among the sizes. None when some
    placeholder has no example value."""
    keys: list[tuple] = []
    for node in graph.graph.nodes:
        if node.op != "placeholder":
            break
        value = _placeholder_value(node)
        identity = _identity(node)
        # Dynamo names a placeholder after its source (``l_x_``,
        # ``l_self_buffers_bias_``) where the source is gone; a symbolic size
        # is named per trace (``s72``), so the sizes match by their order.
        name = identity if identity != "~" else (_source_name(node) or node.target)
        if isinstance(value, torch.SymInt):
            name = f"symint{sum(k[1] == 'SymInt' for k in keys)}"
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            dims = tuple(
                "?" if isinstance(d, torch.SymInt) else int(d) for d in value.shape
            )
            keys.append((name, "Tensor", str(value.dtype), dims))
        else:
            keys.append((name, type(value).__name__, None, None))
    return keys


def input_permutation(
    theirs_sig: Sequence[tuple],
    theirs: Sequence[tuple] | None,
    mine_sig: Sequence[tuple],
    mine: Sequence[tuple] | None,
) -> list[int] | None:
    """``perm``: this trace's input ``perm[i]`` is the earlier trace's input
    i. Where the strict entries agree (:func:`placeholder_entries`), the
    input stays where it is, as the strict check takes it today (the same
    weight may be reached by another attribute path, so another name, in
    each trace). The inputs where they differ must be the same inputs by
    name (:func:`input_keys`), each once, in another order. None otherwise."""
    n = len(theirs_sig)
    if (
        theirs is None
        or mine is None
        or not (len(mine_sig) == len(theirs) == len(mine) == n)
    ):
        return None
    moved = [i for i in range(n) if theirs_sig[i] != mine_sig[i]]
    where = {mine[j]: j for j in moved}
    if len(where) != len(moved) or len({theirs[i] for i in moved}) != len(moved):
        return None
    perm = list(range(n))
    for i in moved:
        if theirs[i] not in where:
            return None
        perm[i] = where[theirs[i]]
    return perm


def _moved(
    theirs: Sequence[tuple],
    mine: Sequence[tuple],
    theirs_sig: Sequence[tuple],
    mine_sig: Sequence[tuple],
) -> str:
    """By name, the inputs at which two traces' strict entries differ."""
    lines = [
        f"  [{i}] earlier {a} | this {b}"
        for i, (a, b, x, y) in enumerate(zip(theirs, mine, theirs_sig, mine_sig))
        if x != y
    ]
    return "\n".join(lines[:64]) or "  (none)"


def first_difference(theirs: Sequence[tuple], mine: Sequence[tuple]) -> str:
    """The first placeholder at which two strict signatures differ, in words."""
    fields = ("position", "identity", "kind", "dtype", "shape", "alias")

    def show(entry: tuple | None) -> str:
        if entry is None:
            return "<absent>"
        return ", ".join(f"{f}={v}" for f, v in zip(fields, entry) if v is not None)

    for index in range(max(len(theirs), len(mine))):
        a = theirs[index] if index < len(theirs) else None
        b = mine[index] if index < len(mine) else None
        if a != b:
            return (
                f"input {index} of {len(theirs)} vs {len(mine)}: "
                f"earlier trace ({show(a)}) vs this trace ({show(b)})"
            )
    return "no difference"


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
        # TPU_SHAPE_VARIANTS_STRICT_KEY only: every variant of a bucket, as
        # (strict signature, runnable, trace ordinal), the first one first.
        self._variants: dict[
            tuple[str | None, str], list[tuple[tuple, Callable[..., Any], int]]
        ] = {}
        # Each variant's input_keys, in the same order as ``_variants``.
        self._variant_keys: dict[tuple[str | None, str], list[list | None]] = {}

    def get(
        self, cache_dir: str | None, key: str, graph: fx.GraphModule
    ) -> Callable[..., Any] | None:
        found = self._runnables.get((cache_dir, key))
        if found is None:
            return None
        runnable, signature = found
        if signature != _signature(graph):
            raise ShapeSpecializationError(
                f"{key} was compiled by another trace of this model whose "
                f"inputs differ ({signature} vs {_signature(graph)}). The "
                "graph is split, so its subgraph boundaries move with the "
                "specialization and a bucket cannot be handed between traces; "
                "unset TPU_KERNEL_ITER_MODE to serve this model."
            )
        return runnable

    def put(
        self,
        cache_dir: str | None,
        key: str,
        graph: fx.GraphModule,
        runnable: Callable[..., Any],
    ) -> None:
        self._runnables[(cache_dir, key)] = (runnable, _signature(graph))
        if strict_enabled():
            signature = strict_signature(graph)
            variants = self._variants.setdefault((cache_dir, key), [])
            if all(theirs != signature for theirs, _, _ in variants):
                variants.append((signature, runnable, self.traces))
                self._variant_keys.setdefault((cache_dir, key), []).append(
                    input_keys(graph)
                )

    def get_strict(
        self, cache_dir: str | None, key: str, graph: fx.GraphModule
    ) -> tuple[Callable[..., Any] | None, str | None]:
        """:meth:`get` under the full input signature.

        Returns ``(runnable, None)`` for a variant compiled from these exact
        inputs, ``(None, difference)`` when only other variants exist (the
        first differing placeholder against the first variant, with the trace
        that built it), ``(None, None)`` when nothing built this bucket yet.
        """
        variants = self._variants.get((cache_dir, key))
        if not variants:
            return None, None
        mine = strict_signature(graph)
        for theirs, runnable, _ in variants:
            if theirs == mine:
                return runnable, None
        theirs, _, trace = variants[0]
        return None, (
            f"{first_difference(theirs, mine)}; built by trace {trace}, "
            f"this is trace {self.traces}; cache dir {cache_dir}"
        )

    def get_permuted(
        self, cache_dir: str | None, key: str, graph: fx.GraphModule
    ) -> tuple[Callable[..., Any] | None, str]:
        """An earlier variant of the bucket whose inputs are this graph's in
        another order (matched by name, :func:`input_keys`), wrapped to take
        them in this graph's order; else None. Also the moved inputs, in
        words (or why none matched)."""
        variants = self._variants.get((cache_dir, key), [])
        all_keys = self._variant_keys.get((cache_dir, key), [])
        mine = input_keys(graph)
        if mine is None:
            return None, "this trace's inputs are not all named"
        mine_sig = strict_signature(graph)
        why = "no earlier variant names the same inputs"
        for (theirs_sig, runnable, trace), theirs in zip(variants, all_keys):
            perm = input_permutation(theirs_sig, theirs, mine_sig, mine)
            if perm is None:
                if theirs is not None:
                    why = (
                        f"trace {trace} differs:\n"
                        f"{_moved(theirs, mine, theirs_sig, mine_sig)}"
                    )
                continue

            def permuted(*args: Any, _run=runnable, _perm=perm) -> Any:
                return _run(*[args[i] for i in _perm])

            assert theirs is not None
            moved = _moved(theirs, mine, theirs_sig, mine_sig)
            return permuted, f"trace {trace}, moved:\n{moved}"
        return None, why

    def variant_tag(
        self, cache_dir: str | None, key: str, graph: fx.GraphModule
    ) -> str | None:
        """Artifact suffix of this graph's variant of a bucket, None if first.

        The first variant keeps vLLM's own artifact path, so peer replay and a
        flag-off run read it as before; the n-th other one is saved next to it
        as ``<key>.sv<n>``, so no variant replays another's artifact. The
        traces run in the same order on every start (see :func:`aot_cache_tag`),
        so a variant gets the same ordinal on a warm start.
        """
        variants = self._variants.get((cache_dir, key))
        if not variants:
            return None
        mine = strict_signature(graph)
        index = next(
            (i for i, (theirs, _, _) in enumerate(variants) if theirs == mine),
            len(variants),
        )
        return None if index == 0 else f"sv{index}"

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
    if _session is not None:
        _dump(cache_dir, key, graph)
    if _session is not None and strict_enabled():
        return _strict_runnable_for(cache_dir, key, graph, size)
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


def _dump(cache_dir: str | None, key: str, graph: fx.GraphModule) -> None:
    """TPU_SHAPE_VARIANTS_DUMP: this trace's input list for the bucket, on
    rank 0 (its cache dir) only."""
    from vllm_torchtpu import envs

    if not envs.TPU_SHAPE_VARIANTS_DUMP or "rank_0_" not in str(cache_dir):
        return
    assert _session is not None
    nodes = [n for n in graph.graph.nodes if n.op == "placeholder"]
    named = {i: _source_name(n) for i, n in enumerate(nodes)}
    for i, entry in enumerate(placeholder_entries(graph)):
        logger.warning(
            "[shape-variants] dump trace%d %s [%d] %s %s",
            _session.traces,
            key,
            i,
            entry[2:5],
            named.get(i),
        )


def _strict_runnable_for(
    cache_dir: str | None, key: str, graph: fx.GraphModule, size: int | None
) -> Callable[..., Any] | None:
    """:func:`runnable_for` under TPU_SHAPE_VARIANTS_STRICT_KEY.

    A bucket another trace built from different inputs is not an error by
    itself: if this graph's guards accept the bucket it compiles its own
    variant, which runs the same program on its own input list. Only a bucket
    this graph can neither take over nor compile fails, here at warmup, with
    the first differing input of both traces.
    """
    assert _session is not None
    ready, difference = _session.get_strict(cache_dir, key, graph)
    if ready is not None:
        logger.info("[shape-variants] %s handed over by an earlier trace", key)
        return ready

    reason = None if size is None else unsupported_reason(trace_shape_env(graph), size)
    if difference is not None:
        if reason is None:
            logger.warning(
                "[shape-variants] %s compiled again for this trace (one more "
                "executable for this bucket): its inputs differ from the "
                "trace that built it, %s",
                key,
                difference,
            )
            return None
        permuted, moved = _session.get_permuted(cache_dir, key, graph)
        if permuted is not None:
            # The same inputs in another order: the earlier trace's executable
            # runs on this trace's inputs, reordered (by name, so never two
            # same-shaped inputs swapped).
            logger.warning(
                "[shape-variants] %s handed over by an earlier trace with its "
                "inputs reordered (%s); %s",
                key,
                difference,
                moved,
            )
            return permuted
        raise ShapeSpecializationError(
            f"{key}: this trace cannot compile the bucket ({reason}) and "
            "cannot take over the executable an earlier trace built, because "
            f"their inputs differ at {difference}. The subgraph's input list "
            "follows first use, so a buffer read in a different place, a "
            "different number of inputs, or two buffers that alias on one "
            "trace only moves it; make both traces read their inputs the same "
            "way (tests/utils/placeholder_signature.py checks this on CPU). "
            f"By name: {moved}"
        )
    if reason is None:
        return None

    logger.info("[shape-variants] %s left to a later trace: %s", key, reason)
    assert size is not None
    _session.refused.add(size)

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise ShapeSpecializationError(
            f"{key} was left to a later trace ({reason}) and never compiled; "
            "the warmup ladder is out of step with the partition."
        )

    return refuse


def variant_tag(cache_dir: str | None, key: str, graph: fx.GraphModule) -> str | None:
    """Suffix for this graph's artifact of a bucket, or None for vLLM's path.

    Always None unless TPU_SHAPE_VARIANTS_STRICT_KEY is set inside a warmup
    (see :meth:`BucketExecutables.variant_tag`). Ask after
    :func:`runnable_for` returned None and before :func:`remember`.
    """
    if _session is None or not strict_enabled():
        return None
    return _session.variant_tag(cache_dir, key, graph)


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
            from vllm_torchtpu import envs

            if envs.TPU_HOST_PIECEWISE_SHAPE_CACHE and not deferring():
                # A cached dispatch must never reach a placeholder: its
                # output is shapes only (zeros), not the model's.
                raise ShapeSpecializationError(
                    f"deferred placeholder runnable for bucket {size} was "
                    "invoked outside shape_variants.trace_only(); a stale "
                    "runnable reference survived deferred compilation"
                )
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
