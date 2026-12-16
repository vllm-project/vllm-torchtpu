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
"""SharedFeatures.direct_dispatch: a region called again with inputs it has seen
calls its compiled graph directly and returns what Dynamo's path returns."""

import contextlib

import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu.compilation import direct_dispatch
from vllm_torchtpu.compilation.direct_dispatch import DirectDispatch


@pytest.fixture(autouse=True)
def _aot_eager_backend(monkeypatch):
    """The "tpu" backend traces TPU tensors only: compile with aot_eager,
    which keeps AOTAutograd's runtime wrapper (input mutations, aliasing)."""
    import torch._dynamo

    real = torch._dynamo.lookup_backend
    monkeypatch.setattr(
        torch._dynamo,
        "lookup_backend",
        lambda name: real("aot_eager" if name == "tpu" else name),
    )
    torch._dynamo.reset()


def _direct_only(region: DirectDispatch):
    """Makes any call that would go through Dynamo fail."""

    def fail(*a, **k):
        raise AssertionError("went through Dynamo")

    region._compiled = fail


def _spec_tail_like(next_tokens, drafts, rows: int, bound: int):
    src = torch.cat([next_tokens[:rows], drafts[:rows]], dim=1).reshape(-1)
    if src.shape[0] < bound:
        src = torch.nn.functional.pad(src, (0, bound - src.shape[0]))
    return src, (drafts[:rows] < 0).sum(dim=1)


def test_repeated_inputs_call_the_graph_directly():
    region = DirectDispatch(_spec_tail_like)
    a, b = torch.arange(8).view(4, 2), torch.arange(12).view(4, 3) - 5
    want = _spec_tail_like(a, b, 2, 16)
    first = region(a, b, 2, 16)
    _direct_only(region)
    for x, y in ((a, b), (a + 1, b * 2)):
        got = region(x, y, 2, 16)
        ref = _spec_tail_like(x, y, 2, 16)
        assert isinstance(got, tuple) and len(got) == 2
        for g, r in zip(got, ref):
            assert torch.equal(g, r)
    for g, w in zip(first, want):
        assert torch.equal(g, w)


def test_new_shapes_values_and_aliasing_go_through_dynamo():
    region = DirectDispatch(_spec_tail_like)
    a, b = torch.arange(8).view(4, 2), torch.arange(8).view(4, 2)
    region(a, b, 2, 16)
    calls = []
    compiled = region._compiled
    region._compiled = lambda *x, **k: calls.append(1) or compiled(*x, **k)
    region(a, b, 3, 16)  # an int Dynamo specializes on
    region(a[:3], b[:3], 2, 16)  # another shape
    region(a, a, 2, 16)  # the same tensor twice
    region(a.t().contiguous().t(), b, 2, 16)  # another stride
    assert len(calls) == 4
    region(a, b, 3, 16)
    assert len(calls) == 4


def _scatter(buf, idx, vals) -> None:
    buf.index_put_((idx,), vals)


def test_input_mutation_applies_on_direct_calls():
    region = DirectDispatch(_scatter)
    buf = torch.zeros(8, dtype=torch.int32)
    region(buf, torch.tensor([1, 2]), torch.tensor([5, 6], dtype=torch.int32))
    _direct_only(region)
    assert (
        region(buf, torch.tensor([3, 4]), torch.tensor([7, 8], dtype=torch.int32))
        is None
    )
    assert buf.tolist() == [0, 5, 6, 7, 8, 0, 0, 0]


def test_graph_returning_none_is_replayed(monkeypatch):
    """The tpu backend's graph of an input-only region can return None."""
    import torch._dynamo

    def none_backend(gm, example_inputs):
        def run(*args):
            gm(*args)

        return run

    monkeypatch.setattr(torch._dynamo, "lookup_backend", lambda name: none_backend)
    region = DirectDispatch(_scatter)
    buf = torch.zeros(4, dtype=torch.int32)
    region(buf, torch.tensor([0]), torch.tensor([1], dtype=torch.int32))
    _direct_only(region)
    assert region(buf, torch.tensor([3]), torch.tensor([2], dtype=torch.int32)) is None
    assert buf.tolist() == [1, 0, 0, 2]


def _fused_like(starts, groups, *, pooled: bool, substitution=None):
    out = starts * 2 if pooled else starts
    if substitution is not None:
        src, idx = substitution
        out = out + src.index_select(0, idx)
    return out + torch.stack(groups).sum(0), groups[0]


def test_lists_keywords_and_returned_inputs():
    region = DirectDispatch(_fused_like)
    groups = [torch.full((4,), i) for i in range(3)]
    sub = (torch.arange(10), torch.tensor([0, 2, 4, 6]))
    region(torch.ones(4, dtype=torch.int64), groups, pooled=True, substitution=sub)
    _direct_only(region)
    groups2 = [g + 1 for g in groups]
    starts = torch.arange(4)
    got, first = region(starts, groups2, pooled=True, substitution=sub)
    ref, _ = _fused_like(starts, groups2, pooled=True, substitution=sub)
    assert torch.equal(got, ref)
    assert first is groups2[0]


class _Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 3, bias=False)


def test_method_reads_module_weights_each_call():
    class Owner:
        def __init__(self):
            self.head = _Head()

        @DirectDispatch
        def logits(self, hidden, indices):
            return self.head.proj(hidden.index_select(0, indices))

    owner = Owner()
    hidden, idx = torch.randn(6, 4), torch.tensor([1, 3])
    with torch.no_grad():
        owner.logits(hidden, idx)
        _direct_only(Owner.logits)
        owner.head.proj.weight = torch.nn.Parameter(torch.randn(3, 4))
        got = owner.logits(hidden, idx)
        assert torch.allclose(got, owner.head.proj(hidden[idx]))


def test_reset_forgets_direct_calls():
    region = DirectDispatch(_spec_tail_like)
    a = torch.arange(8).view(4, 2)
    region(a, a + 1, 2, 16)
    assert any(e is not None for e in region._entries.values())
    direct_dispatch.reset()
    assert not region._entries


def test_tpu_compile_picks_the_path_at_first_call(monkeypatch):
    """The region follows the feature as configured at its first call, not
    at the time it was built (module import)."""

    seen = []

    def fake_compile(fn, **kw):
        seen.append(kw)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    turn_on(monkeypatch)
    region = direct_dispatch.tpu_compile(_scatter)
    # Built: the feature-off path's tpu_compile wrapper; nothing picked yet.
    assert seen == [dict(backend="tpu", fullgraph=True, dynamic=False)]
    assert region._compiled is None
    turn_on(monkeypatch, direct_dispatch=True)
    a = torch.zeros(4, dtype=torch.int64)
    region(a, torch.tensor([1, 2]), torch.tensor([5, 6]))
    assert isinstance(region._compiled, DirectDispatch)
    # Feature off at the first call: plain torch.compile, kept afterwards.
    seen.clear()
    turn_on(monkeypatch)
    region = direct_dispatch.tpu_compile(_scatter)
    region(a, torch.tensor([1, 2]), torch.tensor([5, 6]))
    assert seen == [dict(backend="tpu", fullgraph=True, dynamic=False)]
    assert region._compiled is _scatter


@pytest.mark.parametrize("enabled", [False, True])
def test_tpu_compile_first_call_inside_a_compiled_region(monkeypatch, enabled):
    """A first call that Dynamo traces (from another fullgraph region) inlines
    `fn` and picks no path; the next eager call picks it."""

    turn_on(monkeypatch, direct_dispatch=enabled)
    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, backend, **kw: real_compile(
            fn, backend="aot_eager" if backend == "tpu" else backend, **kw
        ),
    )
    inner = direct_dispatch.tpu_compile(_spec_tail_like)

    @real_compile(backend="aot_eager", fullgraph=True, dynamic=False)
    def outer(a, b):
        src, rejected = inner(a, b, 2, 16)
        return src + 1, rejected

    a, b = torch.arange(8).view(4, 2), torch.arange(12).view(4, 3) - 5
    src, rejected = outer(a, b)
    ref_src, ref_rejected = _spec_tail_like(a, b, 2, 16)
    assert torch.equal(src, ref_src + 1)
    assert torch.equal(rejected, ref_rejected)
    assert inner._compiled is None
    got = inner(a, b, 2, 16)
    assert torch.equal(got[0], ref_src)
    assert isinstance(inner._compiled, DirectDispatch) == enabled


def _counting(region: DirectDispatch) -> list:
    """Counts the calls that go through Dynamo."""
    calls: list = []
    compiled = region._compiled
    region._compiled = lambda *a, **k: calls.append(1) or compiled(*a, **k)
    return calls


def test_unkeyable_arguments_stay_on_dynamo():
    """An argument the key cannot hold (a set) sends every call to Dynamo and
    records nothing."""

    def add(x, names):
        return x + len(names)

    region = DirectDispatch(add)
    calls = _counting(region)
    x = torch.arange(4)
    for _ in range(2):
        assert torch.equal(region(x, {"a"}), x + 1)
    assert len(calls) == 2
    assert not region._entries


def _as_dict(x):
    return {"y": x + 1}


def test_unrebuildable_result_is_learned_once_and_kept_on_dynamo():
    """A dict result is not rebuilt from the graph: the key is recorded with
    no direct call, and the repeat goes to Dynamo without learning again."""
    region = DirectDispatch(_as_dict)
    x = torch.arange(4)
    assert torch.equal(region(x)["y"], x + 1)
    assert list(region._entries.values()) == [None]
    calls = _counting(region)
    learned = []
    region._learn = lambda *a: learned.append(1)
    assert torch.equal(region(x + 1)["y"], x + 2)
    assert len(calls) == 1
    assert learned == []
    assert any("not rebuilt" in note for note in region._notes)


def test_backend_with_a_context_stays_on_dynamo(monkeypatch):
    """Dynamo enters a backend's `backend_ctx_ctor` around every call, which
    a direct call would skip: such a region keeps every call on Dynamo."""
    region = DirectDispatch(_spec_tail_like)
    monkeypatch.setattr(
        region._backend, "tpu", _ContextBackend(region._backend.tpu), raising=True
    )
    a = torch.arange(8).view(4, 2)
    region(a, a + 1, 2, 16)
    assert list(region._entries.values()) == [None]
    assert any("backend_ctx_ctor" in note for note in region._notes)


class _ContextBackend:
    def __init__(self, backend):
        self.backend = backend
        self.backend_ctx_ctor = contextlib.nullcontext

    def __call__(self, gm, example_inputs):
        return self.backend(gm, example_inputs)


def test_full_region_logs_once_and_stays_on_dynamo(monkeypatch):
    monkeypatch.setattr(direct_dispatch, "_MAX_ENTRIES", 1)
    region = DirectDispatch(_spec_tail_like)
    a = torch.arange(8).view(4, 2)
    region(a, a + 1, 2, 16)
    calls = _counting(region)
    region(a, a + 1, 3, 16)
    region(a, a + 1, 1, 16)
    assert len(calls) == 2
    assert len(region._entries) == 1
    assert [n for n in region._notes if "remembered" in n] == [
        "kept on Dynamo: 1 input sets remembered"
    ]


def test_call_while_compiling_goes_to_dynamo(monkeypatch):
    """Traced from inside another compiled region, a region that already
    learned direct calls hands the call to Dynamo to inline."""
    region = DirectDispatch(_spec_tail_like)
    a = torch.arange(8).view(4, 2)
    region(a, a + 1, 2, 16)
    assert any(e is not None for e in region._entries.values())
    calls = []
    region._compiled = lambda *args, **kwargs: calls.append(args) or "dynamo"
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert region(a, a + 1, 2, 16) == "dynamo"
    assert len(calls) == 1


def test_grad_and_inference_modes_have_their_own_keys():
    """Grad, no_grad and inference_mode calls each get their own entry on one
    region: no_grad and inference_mode both have grad off, so only the
    inference-mode part of the key tells them apart."""
    region = DirectDispatch(_spec_tail_like)
    a = torch.arange(8).view(4, 2)
    with torch.enable_grad():
        region(a, a + 1, 2, 16)
    calls = _counting(region)
    with torch.no_grad():
        region(a, a + 1, 2, 16)
    with torch.inference_mode():
        region(a, a + 1, 2, 16)
    assert len(calls) == 2
    assert len(region._entries) == 3
