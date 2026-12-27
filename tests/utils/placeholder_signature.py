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
"""Check on CPU that a flag leaves a compiled region's input lists unchanged.

The shape-specialized warmup (``compilation/shape_variants.py``) compiles a
token bucket in one trace and hands the executable to every other trace of the
same (subgraph, bucket). That is only correct when both traces give the
subgraph the same inputs in the same order, and the subgraph's input list
follows *first use*: a buffer sliced earlier, a cached tensor reused as a
second buffer, or a read moved past another operand changes it. On TPU that
shows up after a long cold compile as ``artifact_compile_range_<a>_<b>_
subgraph_<k> was compiled by another trace of this model whose inputs
differ``. This helper finds it in seconds.

It traces a callable under Dynamo ``fullgraph=True`` once per token count,
with dim 0 of every tensor argument of that length marked dynamic, splits
each graph the way vLLM does (``split_graph``, at the given splitting ops;
with none, one subgraph whose inputs are in first-use order), and compares
every piecewise subgraph's placeholder list -- position, dtype, shape with
the token dim as "?", aliasing, and which ``nn.Parameter`` sits at each
position -- with ``shape_variants.placeholder_entries``, the same entries
``TPU_SHAPE_VARIANTS_STRICT_KEY`` keys artifacts on.

Usage, for a new flag read through ``vllm_torchtpu.envs``::

    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders


    def test_my_flag_keeps_the_subgraph_inputs(monkeypatch):
        layer = make_small_layer()
        assert_flag_keeps_placeholders(
            lambda x, r: my_forward(layer, x, r),
            lambda t: (torch.ones(t, 16), torch.ones(t, 16)),
            flag="TPU_MY_FLAG",
            monkeypatch=monkeypatch,
            num_tokens=(4, 8),
        )

or, with two code paths already in hand (served path vs a new kernel path)::

    assert_same_placeholders(
        {"served": served_forward, "kernel": kernel_forward}, make_args
    )

The full model does not run on CPU; give it a small layer or an op wrapper
whose heavy ops are ``torch.library`` ops with a CPU or fake implementation.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch

from vllm_torchtpu.compilation import shape_variants

Entries = tuple[tuple, ...]


@dataclasses.dataclass(frozen=True)
class TracedPlaceholders:
    """The piecewise subgraphs' placeholder entries of one trace."""

    label: str
    num_tokens: int
    subgraphs: tuple[Entries, ...]
    # Placeholder names, per subgraph, for messages only.
    names: tuple[tuple[str, ...], ...]


def trace_placeholders(
    fn: Callable[..., Any],
    make_args: Callable[[int], Sequence[Any]],
    num_tokens: Iterable[int] = (4, 8),
    *,
    splitting_ops: Sequence[str] = (),
    label: str = "",
) -> list[TracedPlaceholders]:
    """Trace ``fn(*make_args(t))`` once per ``t``, fresh each time.

    Each token count gets its own Dynamo trace (``torch._dynamo.reset()``
    first), as each bucket group of the warmup does, with dim 0 of every
    tensor argument whose length is ``t`` marked dynamic. Token counts below
    2 specialize under Dynamo and are rejected.
    """
    from vllm.compilation.backends import split_graph

    traces = []
    for t in num_tokens:
        if t < 2:
            raise ValueError(f"num_tokens {t}: Dynamo specializes sizes 0 and 1")
        captured: list[Entries] = []
        names: list[tuple[str, ...]] = []

        def backend(
            gm: torch.fx.GraphModule,
            example_inputs: Any,
            captured: list[Entries] = captured,
            names: list[tuple[str, ...]] = names,
        ) -> Any:
            split_gm, items = split_graph(gm, list(splitting_ops))
            for item in items:
                if item.is_splitting_graph:
                    continue
                module = item.graph
                captured.append(tuple(shape_variants.placeholder_entries(module)))
                names.append(
                    tuple(n.name for n in module.graph.nodes if n.op == "placeholder")
                )
            return split_gm

        torch._dynamo.reset()
        call_args = tuple(make_args(t))
        for arg in call_args:
            # Only the token dimension is dynamic, as vLLM marks it
            # (support_torch_compile's dynamic_arg_dims); every other dim
            # stays an int, as it does on the served path.
            if isinstance(arg, torch.Tensor) and arg.dim() and arg.shape[0] == t:
                torch._dynamo.mark_dynamic(arg, 0)
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        compiled(*call_args)
        if not captured:
            raise AssertionError(f"{label or fn}: nothing was traced at T={t}")
        traces.append(TracedPlaceholders(label, t, tuple(captured), tuple(names)))
    torch._dynamo.reset()
    return traces


def compare(reference: TracedPlaceholders, other: TracedPlaceholders) -> str | None:
    """Why ``other`` could not take over ``reference``'s executables, or None."""
    where = (
        f"{other.label or 'trace'}@T={other.num_tokens} vs "
        f"{reference.label or 'trace'}@T={reference.num_tokens}"
    )
    if len(reference.subgraphs) != len(other.subgraphs):
        return (
            f"{where}: {len(other.subgraphs)} piecewise subgraphs vs "
            f"{len(reference.subgraphs)}"
        )
    for k, (theirs, mine) in enumerate(zip(reference.subgraphs, other.subgraphs)):
        if theirs != mine:
            index = next(
                (i for i, (a, b) in enumerate(zip(theirs, mine)) if a != b),
                min(len(theirs), len(mine)),
            )

            def name(names: tuple[str, ...], index: int = index) -> str:
                return names[index] if index < len(names) else "<absent>"

            return (
                f"{where}: subgraph {k} {shape_variants.first_difference(theirs, mine)}"
                f" [placeholder {name(reference.names[k])!r} vs "
                f"{name(other.names[k])!r}]"
            )
    return None


def assert_same_placeholders(
    variants: Mapping[str, Callable[..., Any]],
    make_args: Callable[[int], Sequence[Any]],
    num_tokens: Iterable[int] = (4, 8),
    *,
    splitting_ops: Sequence[str] = (),
) -> list[TracedPlaceholders]:
    """Assert every variant, at every token count, has the first's inputs.

    ``variants`` maps a label to a callable taking ``make_args(t)``; the first
    variant at the first token count is the reference. Returns the traces.
    """
    num_tokens = tuple(num_tokens)
    if len(num_tokens) < 2:
        raise ValueError("compare at least two token counts (buckets)")
    traces = [
        trace
        for label, fn in variants.items()
        for trace in trace_placeholders(
            fn, make_args, num_tokens, splitting_ops=splitting_ops, label=label
        )
    ]
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)
    return traces


def assert_flag_keeps_placeholders(
    fn: Callable[..., Any],
    make_args: Callable[[int], Sequence[Any]],
    flag: str,
    monkeypatch: Any,
    num_tokens: Iterable[int] = (4, 8),
    *,
    values: tuple[Any, Any] = (False, True),
    splitting_ops: Sequence[str] = (),
    set_flag: Callable[[Any], None] | None = None,
) -> list[TracedPlaceholders]:
    """:func:`assert_same_placeholders` of ``fn`` with ``flag`` off and on.

    The flag is set on ``vllm_torchtpu.envs`` (where the code reads it) and
    in the environment, through pytest's ``monkeypatch``, or by ``set_flag``
    when given (e.g. a model plan knob; ``flag`` then only labels). A flag read once at
    import or construction time is not reached by this: build both variants
    yourself and call :func:`assert_same_placeholders`.
    """
    from vllm_torchtpu import envs

    def as_env(value: Any) -> str:
        return str(int(value)) if isinstance(value, bool) else str(value)

    traces = []
    for value in values:
        if set_flag is not None:
            set_flag(value)
        else:
            monkeypatch.setattr(envs, flag, value, raising=False)
            monkeypatch.setenv(flag, as_env(value))
        traces += trace_placeholders(
            fn,
            make_args,
            num_tokens,
            splitting_ops=splitting_ops,
            label=f"{flag}={value}",
        )
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)
    return traces
