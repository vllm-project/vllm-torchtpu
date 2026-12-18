# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP: per-layer parameters / buffers that
match a pattern stay out of the MKB anchor's operands (so a tensor no trace
reads is no graph input), every other operand keeps its place."""

import pytest
import torch

from tests.models.minimax_m3.test_mkb_plans import _Layer, _site
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb


class _Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4))


class _NLayer(_Layer):
    def __init__(self):
        super().__init__()
        self.input_layernorm = _Norm()
        self.post_attention_layernorm = _Norm()


@pytest.fixture
def inner(monkeypatch):
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import mkb_layout

    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: type("G", (), {"ranks": [0]})())
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: None)
    monkeypatch.setattr(mkb_layout, "_STACKS", {})
    layers = [_NLayer() for _ in range(4)]
    m = torch.nn.Module()
    m.layers = torch.nn.ModuleList(layers)
    plan = mb.Plan(first=0, sites=[_site(i, layers[i]) for i in range(1, 4)], mesh=None, axis="x", n=8,
                   mode="full", stack=())
    m.__dict__[mb.PLAN_ATTR] = plan
    return m, plan, layers


def _ids(ts):
    return [id(t) for t in ts]


def test_empty_skip_anchors_everything(inner, monkeypatch):
    m, plan, layers = inner
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", raising=False)
    assert mb.anchor_skip_patterns() == ()
    ops = mb._anchor_operands(m, plan)
    for ly in layers[1:]:
        assert id(ly.input_layernorm.weight) in _ids(ops)
        assert id(ly.b) in _ids(ops)


def test_skip_drops_matching_params_and_buffers_only(inner, monkeypatch):
    m, plan, layers = inner
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", raising=False)
    full = mb._anchor_operands(m, plan)
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", " *_layernorm.weight , b ")
    assert mb.anchor_skip_patterns() == ("*_layernorm.weight", "b")
    ops = mb._anchor_operands(m, plan)
    dropped = {id(t) for ly in layers[1:] for t in (ly.input_layernorm.weight, ly.post_attention_layernorm.weight,
                                                   ly.b)}
    assert len(full) - len(ops) == len(dropped) == 9
    # Every other operand keeps its relative order; caches and attention params stay.
    assert _ids(ops) == [i for i in _ids(full) if i not in dropped]
    for ly in layers[1:]:
        for t in (ly.self_attn.w, ly.self_attn.kv_cache.kv_cache, ly.self_attn.index_cache.kv_cache,
                  ly.self_attn.scale_cache.kv_cache):
            assert id(t) in _ids(ops)
    # Deterministic across calls (every trace builds the same list).
    assert _ids(mb._anchor_operands(m, plan)) == _ids(ops)


def test_pattern_is_exact_fnmatch(inner, monkeypatch):
    m, plan, layers = inner
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", "layernorm.weight")  # no wildcard: no match
    assert id(layers[1].input_layernorm.weight) in _ids(mb._anchor_operands(m, plan))
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", "input_layernorm.weight")
    ops = _ids(mb._anchor_operands(m, plan))
    assert id(layers[1].input_layernorm.weight) not in ops
    assert id(layers[1].post_attention_layernorm.weight) in ops


# --- why: Dynamo lifts a module tensor only if something in the graph uses it ----------------------------------


@torch.library.custom_op("mkb_anchor_skip_test::anchor", mutates_args=())
def _anchor_op(ts: list[torch.Tensor]) -> torch.Tensor:
    return torch.zeros(1)


@_anchor_op.register_fake
def _(ts):
    return torch.empty(1)


class _M(torch.nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.layers = torch.nn.ModuleList(_NLayer() for _ in range(n))

    def forward(self, x, anchored):
        z = _anchor_op(anchored)
        for ly in self.layers:
            x = x * ly.self_attn.w.sum() + ly.b
        return x + z * 0


def _placeholders(m, anchored):
    seen = []

    def backend(gm, ex):
        seen.append(sum(1 for n in gm.graph.nodes if n.op == "placeholder"))
        return gm.forward

    torch._dynamo.reset()
    f = torch.compile(lambda x: m(x, anchored()), backend=backend, fullgraph=True, dynamic=False)
    f(torch.ones(2))
    return seen[0]


def test_skipped_unread_tensor_is_no_graph_input():
    m = _M()
    norms = [ly.input_layernorm.weight for ly in m.layers]
    read = [t for ly in m.layers for t in (ly.self_attn.w, ly.b)]
    with_norms = _placeholders(m, lambda: read + norms)
    without = _placeholders(m, lambda: read)
    assert with_norms - without == len(norms) == 3


def test_anchor_skip_plus_separator(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone

    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", "a.weight+ b.*,c")
    assert mkb_backbone.anchor_skip_patterns() == ("a.weight", "b.*", "c")


# --- the served form: the anchor list is built inside the compiled forward -------------------------------------


@pytest.fixture(autouse=True)
def _forget_primed():
    mb._ANCHOR_SKIP_NAMES.clear()
    yield
    mb._ANCHOR_SKIP_NAMES.clear()


class _Group:
    ranks = [0]


_GROUP = _Group()


def _compiled_count(m, plan):
    import vllm.distributed

    vllm.distributed.get_tp_group = lambda: _GROUP  # (the fixture's per-call type() is not traceable)
    torch._dynamo.reset()
    f = torch.compile(lambda x: x + len(mb._anchor_operands(m, plan)), backend="eager", fullgraph=True,
                      dynamic=False)
    return int(f(torch.zeros(1)).item())


def test_skip_traces_under_dynamo_after_prime(inner, monkeypatch):
    """fnmatch cannot be traced (object() in fnmatch.translate): arm primes the matched names, the traced anchor
    only tests membership; same list as eager."""
    m, plan, layers = inner
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", "*_layernorm.weight+b")
    assert mb.prime_anchor_skip(plan.sites) == frozenset({"input_layernorm.weight", "post_attention_layernorm.weight",
                                                          "b"})
    eager = mb._anchor_operands(m, plan)
    assert _compiled_count(m, plan) == len(eager)
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP")
    assert _compiled_count(m, plan) == len(eager) + 9


def test_unprimed_skip_fails_loud_under_dynamo(inner, monkeypatch):
    m, plan, layers = inner
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ANCHOR_SKIP", "b")
    with pytest.raises(Exception, match="not primed"):
        _compiled_count(m, plan)
