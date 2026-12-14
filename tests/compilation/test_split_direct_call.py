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
"""split_direct_call: a split executable runs its GraphModule's forward
directly, and takes nn.Module's call path whenever a hook could run."""

import functools
import operator
from types import SimpleNamespace

import pytest
import torch
import torch.fx
from model_features_test_utils import turn_on
from torch.fx import _symbolic_trace
from torch_tpu._internal.compile import split_compiler

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation import split_direct_call


class _Leaf:
    """Stands in for a compiled executable: returns its inputs reordered."""

    def __init__(self):
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        return (args[1] * 2, args[0] + 1)


class _Wrapper(torch.nn.Module):
    """TorchTPU's _WrapperModule."""

    def __init__(self, submod, unwrap_singleton_tuple: bool):
        super().__init__()
        self.submod = submod
        self.unwrap_singleton_tuple = unwrap_singleton_tuple

    def forward(self, *args):
        x = self.submod(*args)
        if self.unwrap_singleton_tuple and isinstance(x, (tuple, list)):
            return x[0]
        return x


class _Split:
    """TorchTPU's _SplitCompiledExecutable, as far as the patch reads it."""

    def __init__(self, gm):
        self._split_gm = gm
        self.recompile_fn = None
        self.handshakes = 0

    def _maybe_handshake_and_recompile(self):
        if self.recompile_fn is None:
            return
        self.handshakes += 1

    def __call__(self, *args, **kwargs):
        self._maybe_handshake_and_recompile()
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            args = args[0]
        return self._split_gm(*args)


def _split_of(leaf, split_cls=None, wrapper_cls=None):
    graph = torch.fx.Graph()
    a, b = graph.placeholder("arg0_1"), graph.placeholder("arg1_1")
    call = graph.call_module("compiled_submod_0", (b, a))
    graph.output(
        (
            graph.call_function(operator.getitem, (call, 0)),
            graph.call_function(operator.getitem, (call, 1)),
        )
    )
    root = torch.nn.Module()
    root.add_module("compiled_submod_0", (wrapper_cls or _Wrapper)(leaf, False))
    return (split_cls or _Split)(torch.fx.GraphModule(root, graph))


@pytest.fixture
def split_cls():
    class Split(_Split):
        pass

    split_direct_call.install(Split)
    return Split


def _patched_split(split_cls, leaf):
    exe = _split_of(leaf)
    exe.__class__ = split_cls
    return exe


def _count_call_impl(monkeypatch) -> list:
    """Records the type of every module that reaches `nn.Module._call_impl`."""
    calls = []
    call_impl = torch.nn.Module._call_impl

    def counted(self, *args, **kwargs):
        calls.append(type(self).__name__)
        return call_impl(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "_call_impl", counted)
    return calls


def test_direct_call_returns_what_the_module_path_returns(split_cls, monkeypatch):
    leaf = _Leaf()
    exe = _patched_split(split_cls, leaf)
    x, y = torch.arange(3), torch.arange(3) + 10
    ref = _split_of(_Leaf())(x, y)
    calls = _count_call_impl(monkeypatch)
    for got in (exe(x, y), exe([x, y])):
        assert all(torch.equal(g, r) for g, r in zip(got, ref))
    # Only the piece goes through nn.Module.__call__, not the GraphModule.
    assert calls == ["_Wrapper", "_Wrapper"] and leaf.calls == 2


def test_fx_tracing_takes_the_usual_path_without_the_warning(split_cls, monkeypatch):
    exe = _patched_split(split_cls, _Leaf())
    x, y = torch.arange(3), torch.arange(3) + 10
    # is_fx_tracing() logs a warning on its first call; the patch reads the flag.
    monkeypatch.setattr(_symbolic_trace, "is_fx_tracing_warning", lambda: 1 / 0)
    calls = _count_call_impl(monkeypatch)
    exe(x, y)
    assert "GraphModule" not in calls
    monkeypatch.setattr(_symbolic_trace, "_is_fx_tracing_flag", True)
    exe(x, y)
    assert calls.count("GraphModule") == 1


def test_hooks_and_handshakes_take_the_usual_path(split_cls, monkeypatch):
    leaf = _Leaf()
    exe = _patched_split(split_cls, leaf)
    x, y = torch.arange(3), torch.arange(3) + 10
    seen = []
    handle = torch.nn.modules.module.register_module_forward_hook(
        lambda m, args, out: seen.append(type(m).__name__)
    )
    try:
        exe(x, y)
    finally:
        handle.remove()
    assert len(seen) == 2  # the GraphModule and the piece
    exe.recompile_fn = lambda: None
    exe(x, y)
    assert exe.handshakes == 1
    # A local pre-hook on the split GraphModule itself: only
    # `m._forward_pre_hooks` in `_plain` sends this call to `_call_impl`.
    local = exe._split_gm.register_forward_pre_hook(lambda m, args: seen.append("pre"))
    exe.recompile_fn = None
    calls = _count_call_impl(monkeypatch)
    exe(x, y)
    local.remove()
    assert calls == ["GraphModule", "_Wrapper"]
    assert seen[-1] == "pre" and leaf.calls == 3


def test_lazy_graph_module_first_call_takes_the_usual_path(split_cls):
    """split_module builds a lazy GraphModule inside Dynamo: it has no
    _wrapped_call until its first call compiles it."""
    from torch.fx._lazy_graph_module import _use_lazy_graph_module
    from torch.fx.passes.split_module import split_module

    class Two(torch.nn.Module):
        def forward(self, a, b):
            return a + b, a * b

    with _use_lazy_graph_module(True):
        split_gm = split_module(torch.fx.symbolic_trace(Two()), Two(), lambda n: 0)
        split_gm.recompile()
    exe = _Split(split_gm)
    exe.__class__ = split_cls
    x, y = torch.arange(3), torch.arange(3) + 10
    assert getattr(type(split_gm), "_wrapped_call", None) is None
    for _ in range(2):
        got = exe(x, y)
        assert torch.equal(got[0], x + y) and torch.equal(got[1], x * y)
    assert type(split_gm)._wrapped_call.cls_call is None


def test_a_different_split_call_is_refused():
    class Split(_Split):
        def __call__(self, *args, **kwargs):
            self.resolve()
            return self._split_gm(*args)

    with pytest.raises(RuntimeError, match="not the code this patch replays"):
        split_direct_call.install(Split)


def _passthrough(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


def test_a_decorated_split_call_is_refused():
    # inspect.getsource follows functools.wraps to the same statements.
    class Split(_Split):
        __call__ = _passthrough(_Split.__call__)

    with pytest.raises(RuntimeError, match="decorated"):
        split_direct_call.install(Split)


def test_a_different_call_impl_is_refused(monkeypatch):
    class Split(_Split):
        pass

    def _call_impl(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "_call_impl", _call_impl)
    with pytest.raises(RuntimeError, match="_call_impl is not the code"):
        split_direct_call.install(Split)
    assert "__call__" not in vars(Split)


def test_installs_on_torch_tpu(monkeypatch):
    """The real TorchTPU classes: same outputs patched and unpatched, and the
    split GraphModule never reaches ``nn.Module._call_impl``."""
    split_cls = split_compiler._SplitCompiledExecutable
    wrapper_cls = split_compiler._WrapperModule
    split_call = split_cls.__call__
    a, b = torch.arange(3.0), torch.ones(3)
    leaf = _Leaf()
    exe = _split_of(leaf, split_cls, wrapper_cls)
    expected = exe(a, b)
    try:
        split_direct_call.install(split_cls)
        assert split_cls.__call__._tpu_direct
        assert "__call__" not in vars(wrapper_cls)
        impl_calls = _count_call_impl(monkeypatch)
        got = exe(a, b)
        assert impl_calls == ["_WrapperModule"]
        assert leaf.calls == 2
        assert all(torch.equal(x, y) for x, y in zip(got, expected, strict=True))
        # A hook could run: the usual call path again.
        exe._split_gm.register_forward_hook(lambda *args: None)
        assert all(torch.equal(x, y) for x, y in zip(exe(a, b), expected, strict=True))
        assert "GraphModule" in impl_calls
    finally:  # leave the class as the rest of the session expects it
        split_cls.__call__ = split_call


@pytest.mark.parametrize("enabled", [False, True])
def test_patch_installs_only_when_a_model_turns_it_on(monkeypatch, enabled):
    installed = []
    monkeypatch.setattr(split_direct_call, "install", lambda *a: installed.append(a))
    turn_on(monkeypatch, split_direct_call=enabled)
    split_direct_call.patch_split_direct_call()
    assert len(installed) == (1 if enabled else 0)


def test_patch_waits_for_the_model_features(monkeypatch):
    """Before a config with a model (`configure` ignores a bare
    `VllmConfig()`), the patch asks the registry to retry it later."""
    installed = []
    monkeypatch.setattr(split_direct_call, "install", lambda *a: installed.append(a))
    model_features.configure(SimpleNamespace(model_config=None))
    assert split_direct_call.patch_split_direct_call() is False
    turn_on(monkeypatch, split_direct_call=True)
    assert split_direct_call.patch_split_direct_call() is None
    assert len(installed) == 1
