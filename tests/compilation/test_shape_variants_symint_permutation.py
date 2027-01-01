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
"""Bucket hand-over between traces whose inputs differ only in SymInt order.

Two traces of a split backbone can take the same inputs with a SymInt
placeholder at a different position (FX orders placeholders by first use).
The hand-over matches SymInts by the Dynamo source of their root symbol and
permutes the arguments, or, with a fixed bucket size, binds old SymInts the new
trace lacks; any other difference still refuses.
"""

import torch
from torch import fx
from torch._dynamo.source import LocalSource, TensorProperty, TensorPropertySource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from vllm_torchtpu.compilation import shape_variants

KEY = "artifact_compile_range_4_4_subgraph_0"


def _size_source(name: str) -> TensorPropertySource:
    return TensorPropertySource(LocalSource(name), TensorProperty.SIZE, 0)


def _graph(
    order: tuple[str, ...],
    *,
    y_dtype=torch.float32,
    n_source="input_ids",
    via=None,
) -> fx.GraphModule:
    """A graph computing x * n + y with its placeholders in ``order``.

    Each graph gets its own ShapeEnv, as each Dynamo trace does. ``n`` is the
    size of ``n_source``; with ``via``, it is first allocated for that other
    source and replaced by the ``n_source`` symbol, as Dynamo does when a guard
    equates two sizes.
    """
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    root = env.create_symbol(4, _size_source(n_source))
    symbol = root
    if via is not None:
        symbol = env.create_symbol(4, _size_source(via))
        env._set_replacement(symbol, root, "guard equated the two sizes")
    meta = {
        "x": mode.from_tensor(torch.zeros(4, 8)),
        "y": mode.from_tensor(torch.zeros(4, 8, dtype=y_dtype)),
        "n": env.create_symintnode(symbol, hint=4),
    }
    graph = fx.Graph()
    nodes = {}
    for name in order:
        nodes[name] = graph.placeholder(name)
        nodes[name].meta["example_value"] = meta[name]
    out = graph.call_function(
        torch.add,
        (graph.call_function(torch.mul, (nodes["x"], nodes["n"])), nodes["y"]),
    )
    graph.output(out)
    return fx.GraphModule(torch.nn.Module(), graph)


def _args(graph: fx.GraphModule, x, y, n):
    values = {"x": x, "y": y, "n": n}
    return [values[node.name] for node in graph.graph.nodes if node.op == "placeholder"]


def _handed(first: fx.GraphModule, second: fx.GraphModule, *, size: int | None = None):
    session = shape_variants.BucketExecutables()
    session.put(None, KEY, first, first)
    return session.get(None, KEY, second, size=size)


def test_permuted_symint_is_handed_over_and_matches_a_fresh_compile():
    second = _graph(("x", "y", "n"))
    adopted = _handed(_graph(("x", "n", "y")), second)
    assert adopted is not None

    x, y = torch.randn(4, 8), torch.randn(4, 8)
    # Without the permutation this would compute x * y + n.
    assert torch.equal(
        adopted(*_args(second, x, y, 3)), second(*_args(second, x, y, 3))
    )


def test_a_replaced_symbol_resolves_to_its_root_source():
    # The new trace allocated the size for another tensor first; a guard then
    # replaced it by the input_ids size. Its symbol name differs, its root
    # source does not.
    second = _graph(("x", "y", "n"), via="positions")
    adopted = _handed(_graph(("x", "n", "y")), second)
    x, y = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.equal(
        adopted(*_args(second, x, y, 5)), second(*_args(second, x, y, 5))
    )


def test_identical_signature_hands_over_the_same_runnable():
    first = _graph(("x", "n", "y"))
    assert _handed(first, _graph(("x", "n", "y"))) is first


def _refused(second: fx.GraphModule, *, size: int | None = 4) -> bool:
    try:
        _handed(_graph(("x", "n", "y")), second, size=size)
    except shape_variants.ShapeSpecializationError as exc:
        return "inputs differ" in str(exc)
    return False


def test_a_real_input_difference_still_refuses():
    assert _refused(_graph(("x", "y", "n"), y_dtype=torch.bfloat16))


def test_a_symint_from_another_source_still_refuses():
    # Refuses both when SymInt position differs and when position matches,
    # even when a fixed bucket size is supplied.
    assert _refused(_graph(("x", "y", "n"), n_source="positions"), size=4)
    assert _refused(_graph(("x", "n", "y"), n_source="positions"), size=4)


def test_bucket_size_binds_missing_symint_and_matches_first_graph():
    first = _graph(("x", "n", "y"))
    # Second trace constant-folded n=4 so it has only (x, y) placeholders.
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    g = fx.Graph()
    x_node = g.placeholder("x")
    x_node.meta["example_value"] = mode.from_tensor(torch.zeros(4, 8))
    y_node = g.placeholder("y")
    y_node.meta["example_value"] = mode.from_tensor(torch.zeros(4, 8))
    g.output(
        g.call_function(torch.add, (g.call_function(torch.mul, (x_node, 4)), y_node))
    )
    second = fx.GraphModule(torch.nn.Module(), g)

    adapted = _handed(first, second, size=4)
    assert adapted is not None
    x, y = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.equal(adapted(x, y), first(x, 4, y))


def test_symint_bucket_plan_binds_plain_root_and_floordiv():
    import sympy
    from torch.utils._sympy.functions import FloorDiv

    s = sympy.Symbol("s16", integer=True)
    old_sig = (("torch.int32", ("?",)), "SymInt", "SymInt")
    old_srcs = (None, ("input_ids", "root"), ("input_ids", "(root//4)"))
    old_exprs = (None, (s, s), (s, FloorDiv(s, 4)))
    new_sig = (("torch.int32", ("?",)),)
    new_srcs = (None,)

    plan = shape_variants._symint_bucket_plan(
        (old_sig, old_srcs), (new_sig, new_srcs), size=16, old_exprs=old_exprs
    )
    assert plan == [(True, 0), (False, 16), (False, 4)]


def test_symint_bucket_plan_pairs_repeated_new_sources():
    import sympy
    from torch.utils._sympy.functions import FloorDiv

    s = sympy.Symbol("s16", integer=True)
    old_sig = (("torch.int32", ("?",)), "SymInt", "SymInt")
    old_srcs = (None, ("input_ids", "root"), ("input_ids", "(root//4)"))
    old_exprs = (None, (s, s), (s, FloorDiv(s, 4)))
    dup_sig = (("torch.int32", ("?",)), "SymInt", "SymInt")
    dup_srcs = (None, ("input_ids", "root"), ("input_ids", "root"))

    # Both new SymInts carry the root's value, so the first serves.
    plan = shape_variants._symint_bucket_plan(
        (old_sig, old_srcs), (dup_sig, dup_srcs), size=16, old_exprs=old_exprs
    )
    assert plan == [(True, 0), (True, 1), (False, 4)]


def test_two_symints_swapped_order_matches_by_source():
    def _two_symint_graph(order: tuple[str, str]) -> fx.GraphModule:
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        s_a = env.create_symintnode(
            env.create_symbol(3, source=_size_source("input_ids")), hint=3
        )
        s_b = env.create_symintnode(
            env.create_symbol(7, source=_size_source("positions")), hint=7
        )
        sym = {"a": s_a, "b": s_b}
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["example_value"] = mode.from_tensor(torch.zeros(4, 8))
        nodes = {}
        for name in order:
            node = g.placeholder(name)
            node.meta["example_value"] = sym[name]
            nodes[name] = node
        # Asymmetric combination so swapping (a, b) produces a different result.
        scaled = g.call_function(torch.mul, (x, nodes["a"]))
        g.output(g.call_function(torch.add, (scaled, nodes["b"])))
        return fx.GraphModule(torch.nn.Module(), g)

    first = _two_symint_graph(("a", "b"))
    second = _two_symint_graph(("b", "a"))
    adopted = _handed(first, second)
    assert adopted is not None
    x = torch.randn(4, 8)
    assert torch.equal(adopted(x, 7, 3), first(x, 3, 7))


def test_symints_equated_by_a_guard_pair_up_in_order():
    # As in Qwen3.5: a guard equated the input_ids and positions sizes, so
    # both SymInt placeholders resolve to the input_ids source, and the two
    # traces first use them at different points.
    def graph(order: tuple[str, ...]) -> fx.GraphModule:
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        root = env.create_symbol(4, _size_source("input_ids"))
        other = env.create_symbol(4, _size_source("positions"))
        env._set_replacement(other, root, "guard equated the two sizes")
        meta = {
            "x": mode.from_tensor(torch.zeros(4, 8)),
            "y": mode.from_tensor(torch.zeros(4, 8)),
            "n": env.create_symintnode(root, hint=4),
            "m": env.create_symintnode(other, hint=4),
        }
        g = fx.Graph()
        nodes = {}
        for name in order:
            nodes[name] = g.placeholder(name)
            nodes[name].meta["example_value"] = meta[name]
        # x / n is not symmetric in its operands, so passing a SymInt where
        # x belongs changes the result.
        xn = g.call_function(torch.div, (nodes["x"], nodes["n"]))
        ym = g.call_function(torch.mul, (nodes["y"], nodes["m"]))
        g.output(g.call_function(torch.add, (xn, ym)))
        return fx.GraphModule(torch.nn.Module(), g)

    def keys(g: fx.GraphModule) -> tuple[tuple, tuple]:
        return shape_variants._signature(g), shape_variants._symint_sources(g)

    first = graph(("x", "n", "y", "m"))
    second = graph(("m", "x", "y", "n"))
    # Tensors keep their order; the two SymInts pair up in order.
    assert shape_variants.symint_permutation(keys(first), keys(second)) == [1, 0, 2, 3]
    adopted = _handed(first, second)
    assert adopted is not None
    x, y = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.equal(adopted(5, x, y, 5), second(5, x, y, 5))


def test_repeated_keys_with_different_counts_refuse():
    # Same set of sources, different multiplicities: no pairing exists.
    sig = (("torch.float32", (4, 8)), "SymInt", "SymInt", "SymInt")
    a = ("L['input_ids'].size()[0]", "root")
    b = ("L['positions'].size()[1]", "root")
    old = (sig, (None, a, a, b))
    new = (sig, (None, a, b, b))
    assert shape_variants.symint_permutation(old, new) is None


def test_dropping_unsourced_symint_refuses_even_with_bucket_size():
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    unbacked = env.create_unbacked_symint()
    g1 = fx.Graph()
    x1 = g1.placeholder("x")
    x1.meta["example_value"] = mode.from_tensor(torch.zeros(4, 8))
    u1 = g1.placeholder("u")
    u1.meta["example_value"] = unbacked
    y1 = g1.placeholder("y")
    y1.meta["example_value"] = mode.from_tensor(torch.zeros(4, 8))
    g1.output(g1.call_function(torch.add, (g1.call_function(torch.mul, (x1, u1)), y1)))
    first = fx.GraphModule(torch.nn.Module(), g1)

    env2 = ShapeEnv()
    mode2 = FakeTensorMode(shape_env=env2)
    g2 = fx.Graph()
    x2 = g2.placeholder("x")
    x2.meta["example_value"] = mode2.from_tensor(torch.zeros(4, 8))
    y2 = g2.placeholder("y")
    y2.meta["example_value"] = mode2.from_tensor(torch.zeros(4, 8))
    g2.output(g2.call_function(torch.add, (x2, y2)))
    second = fx.GraphModule(torch.nn.Module(), g2)

    try:
        _handed(first, second, size=4)
    except shape_variants.ShapeSpecializationError as exc:
        assert "inputs differ" in str(exc)
    else:
        raise AssertionError("Expected ShapeSpecializationError for unsourced SymInt")


def test_none_placeholder_before_permuted_symint_keeps_arg_alignment():
    def _graph_with_none(order: tuple[str, ...]) -> fx.GraphModule:
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        root = env.create_symbol(4, _size_source("input_ids"))
        meta = {
            "unused": None,
            "x": mode.from_tensor(torch.zeros(4, 8)),
            "y": mode.from_tensor(torch.zeros(4, 8)),
            "n": env.create_symintnode(root, hint=4),
        }
        g = fx.Graph()
        nodes = {}
        for name in order:
            nodes[name] = g.placeholder(name)
            nodes[name].meta["example_value"] = meta[name]
        out = g.call_function(
            torch.add,
            (g.call_function(torch.mul, (nodes["x"], nodes["n"])), nodes["y"]),
        )
        g.output(out)
        return fx.GraphModule(torch.nn.Module(), g)

    first = _graph_with_none(("unused", "x", "n", "y"))
    second = _graph_with_none(("unused", "x", "y", "n"))
    adopted = _handed(first, second)
    assert adopted is not None

    x, y = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.equal(adopted(None, x, y, 3), second(None, x, y, 3))


def test_bucket_plan_forwards_kept_symint_and_binds_dropped_derived_symint():
    env1 = ShapeEnv()
    mode1 = FakeTensorMode(shape_env=env1)
    n1 = env1.create_symintnode(
        env1.create_symbol(16, _size_source("input_ids")), hint=16
    )
    n1_div4 = n1 // 4
    g1 = fx.Graph()
    x1 = g1.placeholder("x")
    x1.meta["example_value"] = mode1.from_tensor(torch.zeros(4, 8))
    p_n1 = g1.placeholder("n")
    p_n1.meta["example_value"] = n1
    p_d1 = g1.placeholder("n_div4")
    p_d1.meta["example_value"] = n1_div4
    g1.output(
        g1.call_function(torch.add, (g1.call_function(torch.mul, (x1, p_n1)), p_d1))
    )
    first = fx.GraphModule(torch.nn.Module(), g1)

    env2 = ShapeEnv()
    mode2 = FakeTensorMode(shape_env=env2)
    n2 = env2.create_symintnode(
        env2.create_symbol(16, _size_source("input_ids")), hint=16
    )
    g2 = fx.Graph()
    x2 = g2.placeholder("x")
    x2.meta["example_value"] = mode2.from_tensor(torch.zeros(4, 8))
    p_n2 = g2.placeholder("n")
    p_n2.meta["example_value"] = n2
    g2.output(g2.call_function(torch.add, (g2.call_function(torch.mul, (x2, p_n2)), 4)))
    second = fx.GraphModule(torch.nn.Module(), g2)

    adapted = _handed(first, second, size=16)
    assert adapted is not None

    x = torch.randn(4, 8)
    # Pass runtime n=12 != bucket size 16 to prove `n` is forwarded from args
    # while the dropped `n // 4` is bound to 16 // 4 == 4.
    assert torch.equal(adapted(x, 12), first(x, 12, 4))


def test_duplicate_identical_symint_sources_permute_cleanly():
    def _dup_graph(order: tuple[str, ...]) -> fx.GraphModule:
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env)
        root = env.create_symbol(4, _size_source("hidden_states"))
        meta = {
            "x": mode.from_tensor(torch.zeros(4, 8)),
            "w": mode.from_tensor(torch.zeros(8, 8)),
            "n1": env.create_symintnode(root, hint=4),
            "n2": env.create_symintnode(root, hint=4),
        }
        g = fx.Graph()
        nodes = {}
        for name in order:
            nodes[name] = g.placeholder(name)
            nodes[name].meta["example_value"] = meta[name]
        out = g.call_function(
            torch.add,
            (
                g.call_function(
                    torch.mul,
                    (
                        g.call_function(torch.matmul, (nodes["x"], nodes["w"])),
                        nodes["n1"],
                    ),
                ),
                nodes["n2"],
            ),
        )
        g.output(out)
        return fx.GraphModule(torch.nn.Module(), g)

    # Two SymInts from the same root source shifted before `x` in trace B.
    first = _dup_graph(("x", "n1", "w", "n2"))
    second = _dup_graph(("n1", "n2", "x", "w"))
    adopted = _handed(first, second)
    assert adopted is not None

    x, w = torch.randn(4, 8), torch.randn(8, 8)
    assert torch.equal(adopted(3, 3, x, w), first(x, 3, w, 3))


def test_duplicate_symint_source_count_mismatch_still_refuses():
    old_sig = (("torch.int32", ("?",)), "SymInt", "SymInt", "SymInt")
    old_srcs = (None, ("a", "root"), ("a", "root"), ("b", "root"))
    new_sig = (("torch.int32", ("?",)), "SymInt", "SymInt", "SymInt")
    new_srcs = (None, ("a", "root"), ("b", "root"), ("b", "root"))
    assert (
        shape_variants.symint_permutation((old_sig, old_srcs), (new_sig, new_srcs))
        is None
    )
