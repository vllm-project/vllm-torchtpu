# SPDX-License-Identifier: Apache-2.0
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

Token-count decisions are half-open: ``tokens < B`` or ``tokens >= B`` with B a
compile size, so a trace's upper bounds sit one below a compile size and only
its lower bounds sit on one. An inclusive upper bound at a compile size
(``tokens <= B``) next to another decision's ``tokens >= B`` pins the trace at
B to that single value: torch replaces the token count with the constant, the
trace's graph drops the token-count SymInt inputs, and the other traces'
buckets can no longer be handed to it (j-037e02fd).

Slicing a persistent buffer by the token count (``buf[:tokens]``) leaves the
inclusive bound ``tokens <= len(buf)``. A buffer sized to the token budget puts
that bound on the largest compile size, and pins the trace at the largest
bucket whenever a ``tokens >= B`` gate sits at the budget (j-b03d84bd: budget
512 against the fused HC mix's ``tokens < 512`` gate). Buffers sliced by the
token count therefore hold one row past the largest bucket.
"""

from __future__ import annotations

import contextlib
import operator
import os
import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import sympy
import torch
import torch.fx as fx

from vllm_torchtpu.compilation import bucket_filter
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class ShapeSpecializationError(RuntimeError):
    """A token bucket cannot be served by the graph asked to compile it."""


# ---------------------------------------------------------------------------
# What a trace assumed about the token count
# ---------------------------------------------------------------------------


def _placeholder_nodes(graph: fx.GraphModule) -> list[fx.Node]:
    nodes = []
    for node in graph.graph.nodes:
        if node.op != "placeholder":
            break
        nodes.append(node)
    return nodes


def _placeholder_values(graph: fx.GraphModule) -> list[Any]:
    values = []
    for node in _placeholder_nodes(graph):
        value = node.meta.get("example_value", node.meta.get("val"))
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


def _identities(graph: fx.GraphModule) -> tuple:
    """Per placeholder (aligned with :func:`_signature`): which module state it
    is, else None.

    Dynamo lifts parameters and buffers as placeholders named after their path
    (``l_self_modules_..._modules_attn_hyper_connection_buffers__up_t_``);
    activations get trace-local names and match by shape only. Shapes alone
    cannot tell two same-shaped weights apart, so a trace that takes them in
    the other order would be handed a bucket with the two exchanged (t128:
    HC down and the kept up transpose, both [320, 10240]).
    """
    out = []
    for node in graph.graph.nodes:
        if node.op != "placeholder":
            break
        if node.meta.get("example_value", node.meta.get("val")) is None:
            continue
        name = str(node.target)
        if "_parameters_" in name or "_buffers_" in name:
            out.append(_MODULE_INDEX.sub("_modules_#_", name))
        else:
            out.append(None)
    return tuple(out)


def _identity_mismatch(old: tuple, new: tuple, perm: list[int] | None) -> str | None:
    """The first module state the new trace takes where the old one took
    another, or None (positions mapped through ``perm`` when given)."""
    if len(old) != len(new):
        return f"{len(old)} vs {len(new)} placeholders"
    for o, ident in enumerate(old):
        n = perm[o] if perm is not None else o
        if ident != new[n]:
            return f"input {o}: {ident} vs {new[n]}"
    return None


def _check_identities(key: str, old: tuple, new: tuple, perm: list[int] | None) -> None:
    mismatch = _identity_mismatch(old, new, perm)
    if mismatch is None:
        return
    message = (
        f"{key} was compiled by another trace of this model that takes its "
        f"module state in another order ({mismatch}); handing it over would "
        "bind those inputs exchanged."
    )
    if os.environ.get("VLLM_TPU_SHAPE_VARIANT_IDENTITY_WARN") == "1":
        logger.warning("[shape-variants] %s (VLLM_TPU_SHAPE_VARIANT_IDENTITY_WARN=1: "
                       "handing over anyway)", message)
        return
    raise ShapeSpecializationError(message)


def _symint_sources(graph: fx.GraphModule) -> tuple:
    """Per placeholder: where a SymInt's value comes from, else None.

    Aligned with :func:`_signature`. Symbol names are allocation order within
    one trace's ShapeEnv (the token count is ``s16`` in one trace and ``s72``
    in the next), so a SymInt is identified by the Dynamo source of its root
    symbol instead -- ``L['input_ids'].size()[0]`` in every trace of the same
    forward -- together with its expression in that root. The expression is
    resolved through the ShapeEnv's replacements first, so a derived or
    guard-introduced symbol maps to the root it stands for. A SymInt that does
    not resolve to exactly one sourced root symbol maps to None, which only
    ever matches by position.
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
        name = sources[0].name  # a property in recent torch, a method before
        return (name() if callable(name) else name, str(expr.subs(root, root_name)))

    return tuple(source(value) for value in _placeholder_values(graph))


def symint_permutation(
    old: tuple[tuple, tuple], new: tuple[tuple, tuple]
) -> list[int] | None:
    """For each input of the old trace, where it sits among the new one's.

    Two traces of one split graph can take the same inputs and differ only in
    where a SymInt placeholder sits: FX orders a subgraph's placeholders by first
    use, and a specialized branch can first touch the token count later. Returns
    None unless that is the only difference: every non-SymInt input in the same
    order, and the SymInts matched one to one by source (see
    :func:`_symint_sources`).
    """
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
    new_by_key = {new_srcs[i]: i for i in new_ints}
    if (
        any(key is None for key in keys)
        or None in new_by_key
        or len(set(keys)) != len(keys)
        or len(new_by_key) != len(new_ints)
        or set(keys) != set(new_by_key)
    ):
        return None
    perm = [0] * len(old_sig)
    for o, n in zip(old_rest, new_rest):
        perm[o] = n
    for o in old_ints:
        perm[o] = new_by_key[old_srcs[o]]
    return perm


# One compiled range can serve many decoder layers, so a layer index in a state
# path is not part of the state's identity when matching across layers.
_MODULE_INDEX = re.compile(r"_modules_\d+_")


def _normalize_source(source: str) -> str:
    return _MODULE_INDEX.sub("_modules_#_", source)


def _sources_match_positionally(old_srcs: tuple, new_srcs: tuple) -> bool:
    if len(old_srcs) != len(new_srcs):
        return False
    if old_srcs == new_srcs:
        return True
    # Layer-index normalization is only safe for per-layer graphs where every
    # sourced placeholder has a unique normalized path (no cross-layer collisions).
    old_non_none = [s for s in old_srcs if s is not None]
    new_non_none = [s for s in new_srcs if s is not None]
    if len(old_non_none) != len(new_non_none):
        return False
    old_norm = [_normalize_source(s) for s in old_non_none]
    new_norm = [_normalize_source(s) for s in new_non_none]
    if len(set(old_norm)) != len(old_norm) or len(set(new_norm)) != len(new_norm):
        return False
    return all(
        (o is None and n is None)
        or (
            o is not None
            and n is not None
            and _normalize_source(o) == _normalize_source(n)
        )
        for o, n in zip(old_srcs, new_srcs)
    )


def _tensor_source(node: fx.Node) -> str | None:
    """A trace-independent name for a tensor graph input, or None for an intermediate.

    Dynamo names lifted inputs after their source (parameters/buffers carry
    ``_parameters_`` / ``_buffers_``, forward args/locals start with ``l_`` /
    ``L_``, and every Dynamo tensor placeholder carries ``meta["tensor_dict"]``
    or ``meta["grapharg"]``). ``split_module`` copies parent placeholder meta
    into every subgraph that takes them, while split-boundary intermediates
    carry the producing node's creation-order name (e.g. ``getitem_7``) and
    inline lifted constants carry creation-order ``_lifted_tensor_constant*``
    names; both get ``None`` and stay fixed by position.
    """
    grapharg = node.meta.get("grapharg")
    source = getattr(grapharg, "source", None)
    if source is not None:
        name = source.name  # a property in recent torch, a method before
        return str(name() if callable(name) else name)
    target = str(node.target)
    if target.startswith("_lifted_tensor_constant"):
        return None
    if (
        "tensor_dict" in node.meta
        or "_parameters_" in target
        or "_buffers_" in target
        or target.startswith(("l_", "L_"))
    ):
        return target
    return None


def _tensor_sources(graph: fx.GraphModule) -> tuple:
    """Per placeholder (aligned with :func:`_signature`): :func:`_tensor_source`
    for a tensor graph input, else None."""
    sources = []
    for node in _placeholder_nodes(graph):
        value = node.meta.get("example_value", node.meta.get("val"))
        if value is None:
            continue
        sources.append(
            _tensor_source(node) if isinstance(value, torch.Tensor) else None
        )
    return tuple(sources)


def _match_sourced_tensors(
    old_indices: list[int],
    new_indices: list[int],
    old_sig: tuple,
    new_sig: tuple,
    old_srcs: tuple,
    new_srcs: tuple,
) -> dict[int, int] | None:
    """Match sourced tensor placeholders 1-to-1 by ``(source, dtype_and_shape)``.

    Tries exact source names first (required when one graph spans multiple
    decoder layers whose normalized names collide); falls back to
    layer-index-normalized names only when they remain unique on both sides.
    """
    if len(old_indices) != len(new_indices):
        return None
    for normalize in (False, True):
        old_keys = [
            (
                _normalize_source(old_srcs[i]) if normalize else old_srcs[i],
                old_sig[i],
            )
            for i in old_indices
        ]
        new_keys = [
            (
                _normalize_source(new_srcs[i]) if normalize else new_srcs[i],
                new_sig[i],
            )
            for i in new_indices
        ]
        if (
            len(set(old_keys)) == len(old_keys)
            and len(set(new_keys)) == len(new_keys)
            and set(old_keys) == set(new_keys)
        ):
            new_by_key = dict(zip(new_keys, new_indices))
            return {o: new_by_key[k] for o, k in zip(old_indices, old_keys)}
    return None


def placeholder_permutation(
    old: tuple[tuple, tuple, tuple],
    new: tuple[tuple, tuple, tuple],
) -> list[int] | None:
    """For each input of the old trace, where it sits among the new one's.

    ``old`` and ``new`` are ``(signature, symint_sources, tensor_sources)``
    tuples. Handles both:
    - SymInt placeholder reordering (matched 1-to-1 by ShapeEnv root source,
      as in :func:`symint_permutation`), and
    - Named Dynamo tensor graph-input reordering (lifted parameters, buffers,
      and forward args matched 1-to-1 by ``(tensor_source, dtype_and_shape)``).

    Unsourced placeholders (e.g. split-subgraph intermediate activations) are
    never reordered: they must keep their relative count, order, and
    ``(dtype, shape)`` across both traces. Returns ``None`` unless every
    placeholder matches unambiguously.
    """
    (old_sig, old_sym, old_tsrc), (new_sig, new_sym, new_tsrc) = old, new
    if len(old_sig) != len(new_sig):
        return None
    if (
        len(old_sym) != len(old_sig)
        or len(new_sym) != len(new_sig)
        or len(old_tsrc) != len(old_sig)
        or len(new_tsrc) != len(new_sig)
    ):
        return None

    old_ints = [i for i, v in enumerate(old_sig) if v == "SymInt"]
    new_ints = [i for i, v in enumerate(new_sig) if v == "SymInt"]
    if len(old_ints) != len(new_ints):
        return None

    perm = [-1] * len(old_sig)

    # 1. Match SymInt placeholders.
    if old_ints:
        if old_ints == new_ints and all(old_sym[i] == new_sym[i] for i in old_ints):
            for o in old_ints:
                perm[o] = o
        else:
            keys = [old_sym[i] for i in old_ints]
            new_by_key = {new_sym[i]: i for i in new_ints}
            if (
                any(key is None for key in keys)
                or None in new_by_key
                or len(set(keys)) != len(keys)
                or len(new_by_key) != len(new_ints)
                or set(keys) != set(new_by_key)
            ):
                return None
            for o in old_ints:
                perm[o] = new_by_key[old_sym[o]]

    # 2. Match non-SymInt placeholders.
    old_rest = [i for i, v in enumerate(old_sig) if v != "SymInt"]
    new_rest = [i for i, v in enumerate(new_sig) if v != "SymInt"]
    if len(old_rest) != len(new_rest):
        return None

    if [old_sig[i] for i in old_rest] == [
        new_sig[i] for i in new_rest
    ] and _sources_match_positionally(
        tuple(old_tsrc[i] for i in old_rest),
        tuple(new_tsrc[i] for i in new_rest),
    ):
        for o, n in zip(old_rest, new_rest):
            perm[o] = n
    else:
        old_sourced = [i for i in old_rest if old_tsrc[i] is not None]
        new_sourced = [i for i in new_rest if new_tsrc[i] is not None]
        old_unsourced = [i for i in old_rest if old_tsrc[i] is None]
        new_unsourced = [i for i in new_rest if new_tsrc[i] is None]
        if len(old_unsourced) != len(new_unsourced) or [
            old_sig[i] for i in old_unsourced
        ] != [new_sig[i] for i in new_unsourced]:
            return None
        if not old_sourced:
            return None
        matched = _match_sourced_tensors(
            old_sourced, new_sourced, old_sig, new_sig, old_tsrc, new_tsrc
        )
        if matched is None:
            return None
        for o, n in zip(old_unsourced, new_unsourced):
            perm[o] = n
        for o, n in matched.items():
            perm[o] = n

    if sorted(perm) != list(range(len(old_sig))):
        return None
    return perm


def _format_input_diffs(
    old_sig: tuple,
    new_sig: tuple,
    old_sym: tuple,
    new_sym: tuple,
    old_tsrc: tuple,
    new_tsrc: tuple,
    max_shown: int = 8,
) -> str:
    """Concise summary of differing placeholders for handover refusal logs."""
    diffs = []
    for i in range(min(len(old_sig), len(new_sig))):
        sig_diff = old_sig[i] != new_sig[i]
        tsrc_diff = old_tsrc[i] != new_tsrc[i]
        sym_diff = (
            old_sig[i] == "SymInt"
            and new_sig[i] == "SymInt"
            and old_sym[i] != new_sym[i]
        )
        if sig_diff or tsrc_diff or sym_diff:
            o_label = old_tsrc[i] if old_tsrc[i] is not None else old_sym[i]
            n_label = new_tsrc[i] if new_tsrc[i] is not None else new_sym[i]
            o_desc = f"{o_label}:{old_sig[i]}" if o_label is not None else f"{old_sig[i]}"
            n_desc = f"{n_label}:{new_sig[i]}" if n_label is not None else f"{new_sig[i]}"
            diffs.append(f"idx {i}: {o_desc} vs {n_desc}")
    shown = "; ".join(diffs[:max_shown])
    if len(diffs) > max_shown:
        shown += f"; ... ({len(diffs) - max_shown} more)"
    return (
        f"len={len(old_sig)} vs {len(new_sig)}, num_diffs={len(diffs)}"
        + (f" [{shown}]" if shown else "")
    )


def graph_signature(graph: fx.GraphModule) -> tuple:
    """:func:`_signature` and :func:`_identities`, for callers outside this
    module.

    Stable across processes -- dtypes as strings, dims as ints or "?", state
    paths as strings -- so a compile cache written by one run can check that
    the graph it is being replayed against still takes the same inputs, the
    same module state in the same order included.
    """
    return _signature(graph) + (("identities",) + _identities(graph),)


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
            tuple[str | None, str],
            tuple[Callable[..., Any], tuple, tuple, tuple, tuple, bool],
        ] = {}
        self.refused: set[int] = set()
        self.traces = 0

    def get(
        self, cache_dir: str | None, key: str, graph: fx.GraphModule
    ) -> Callable[..., Any] | None:
        found = self._runnables.get((cache_dir, key))
        if found is None:
            return None
        runnable, signature, sources, tensor_sources, identities, all_valued = found
        new_nodes = _placeholder_nodes(graph)
        new_signature = _signature(graph)
        new_sources = _symint_sources(graph)
        new_tensor_sources = _tensor_sources(graph)
        new_identities = _identities(graph)
        new_all_valued = len(new_nodes) == len(new_signature)
        if (
            signature == new_signature
            and sources == new_sources
            and _sources_match_positionally(tensor_sources, new_tensor_sources)
        ):
            _check_identities(key, identities, new_identities, None)
            return runnable
        perm = (
            placeholder_permutation(
                (signature, sources, tensor_sources),
                (new_signature, new_sources, new_tensor_sources),
            )
            if (all_valued and new_all_valued)
            else None
        )
        if perm is not None:
            _check_identities(key, identities, new_identities, perm)
            if all(o == n for o, n in enumerate(perm)):
                return runnable
            moved = [
                (o, n, sources[o] if sources[o] is not None else tensor_sources[o])
                if (sources[o] is not None or tensor_sources[o] is not None)
                else (o, n)
                for o, n in enumerate(perm)
                if o != n
            ]
            shown = moved[:8]
            suffix = f" (+{len(moved) - 8} more)" if len(moved) > 8 else ""
            logger.info(
                "[shape-variants] %s adopted by trace %d with %d of %d "
                "placeholders permuted (old index <- new index[, source]): %s%s",
                key,
                self.traces,
                len(moved),
                len(perm),
                shown,
                suffix,
            )
            # Non-identity permutation always has len(perm) >= 2, so itemgetter
            # returns a tuple.
            reorder = operator.itemgetter(*perm)

            def adopted(*args: Any, **kwargs: Any) -> Any:
                return runnable(*reorder(args), **kwargs)

            return adopted
        diff_summary = _format_input_diffs(
            signature,
            new_signature,
            sources,
            new_sources,
            tensor_sources,
            new_tensor_sources,
        )
        raise ShapeSpecializationError(
            f"{key} was compiled by another trace of this model whose "
            f"inputs differ ({diff_summary}). The "
            "graph is split, so its subgraph boundaries move with the "
            "specialization and a bucket cannot be handed between traces; "
            "unset TPU_KERNEL_ITER_MODE to serve this model."
        )

    def put(
        self,
        cache_dir: str | None,
        key: str,
        graph: fx.GraphModule,
        runnable: Callable[..., Any],
    ) -> None:
        nodes = _placeholder_nodes(graph)
        signature = _signature(graph)
        self._runnables[(cache_dir, key)] = (
            runnable,
            signature,
            _symint_sources(graph),
            _tensor_sources(graph),
            _identities(graph),
            len(nodes) == len(signature),
        )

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


def retrace(
    model: torch.nn.Module, vllm_config: VllmConfig, size: int | None = None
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
    if size is not None:
        wrappers = [w for w in wrappers if bucket_filter.module_serves(w, size)]

    if _session is not None:
        _session.traces += 1
        # The refusals belong to the traces being replaced.
        _session.refused = {
            refused
            for refused in _session.refused
            if not any(bucket_filter.module_serves(w, refused) for w in wrappers)
        }

    for wrapper in wrappers:
        wrapper.cleanup()  # drop its bytecode hook before replacing it

    # reset_compile_wrapper blanks the cache dirs, which the next backend call
    # recomputes from the files Dynamo inlined -- a trace that inlines a
    # different set lands somewhere else and the hand-over misses. Pin them,
    # as profile_run does around its own reset.
    config = vllm_config.compilation_config
    saved = (config.cache_dir, config.local_cache_dir)
    with set_current_vllm_config(vllm_config):
        for wrapper in wrappers:
            reset_compile_wrapper(wrapper)
    config.cache_dir, config.local_cache_dir = saved
