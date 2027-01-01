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
"""lean_forward: the rewritten forward makes the same calls with the same
arguments, stores and returns the same values, and reads them at run time."""

from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.compilation import lean_forward

# The shape of a Dynamo-transformed forward: graph inputs loaded through the
# module tree and a global, one compiled call, then a list update replayed
# on a module attribute and the return.
_FORWARD = """
def forward(self, input_ids, positions, extra=None):
    tmp_0 = self._modules
    stream = record(input_ids)
    out = compiled(
        tmp_0['layers']._modules['0']._parameters['weight'],
        tmp_0['layers']._modules['1']._buffers['scale'],
        stream,
        positions,
        tmp_0['layers']._modules['1'].kv_cache[0],
        CTX.meta['layer'].seq_lens,
    )
    cache = tmp_0['layers']._modules['1'].kv_cache
    cache[:] = [out[1][0]]
    return out[0]
"""


class _Module:
    def __init__(self, **children):
        self._modules = dict(children)
        self._parameters = {}
        self._buffers = {}


def _model():
    first, second = _Module(), _Module()
    first._parameters["weight"] = "w0"
    second._buffers["scale"] = "s1"
    second.kv_cache = ["cache"]
    return _Module(layers=_Module(**{"0": first, "1": second})), first, second


def _forward(calls):
    def compiled(*args):
        calls.append(("compiled", args))
        return ("hidden", ["new_cache"])

    def record(x):
        calls.append(("record", x))
        return f"stream-{x}"

    ctx = SimpleNamespace(meta={"layer": SimpleNamespace(seq_lens="lens")})
    namespace = {"compiled": compiled, "record": record, "CTX": ctx}
    exec(_FORWARD, namespace)
    return namespace["forward"], ctx


def test_lean_forward_matches_the_original():
    calls = []
    forward, _ = _forward(calls)
    model, _, second = _model()
    lean = lean_forward.lean_function(forward, model)

    want = forward(model, 1, 2)
    want_calls, want_cache = list(calls), list(second.kv_cache)
    calls.clear()
    second.kv_cache[:] = ["cache"]
    got = lean(model, 1, 2)

    assert got == want == "hidden"
    assert calls == want_calls
    assert second.kv_cache == want_cache == ["new_cache"]
    # The module tree is resolved: no _modules lookup is left.
    assert "_modules" not in lean.__lean_source__
    assert lean.__defaults__ == (None,)


def test_lean_forward_reads_values_when_it_runs():
    calls = []
    forward, ctx = _forward(calls)
    model, first, second = _model()
    lean = lean_forward.lean_function(forward, model)

    first._parameters["weight"] = "w0-reloaded"
    second.kv_cache = ["other-cache"]
    ctx.meta["layer"] = SimpleNamespace(seq_lens="next-lens")
    lean(model, 1, 2)

    (_, args) = calls[1]
    assert args[0] == "w0-reloaded"
    assert args[4] == "other-cache"
    assert args[5] == "next-lens"


def test_lean_forward_reads_globals_when_it_runs():
    namespace = {"G": 1}
    exec("def forward(self):\n    return G\n", namespace)
    model = _Module()
    lean = lean_forward.lean_function(namespace["forward"], model)
    namespace["G"] = 2
    assert lean(model) == 2
    assert "__lean_make" not in namespace


def test_lean_forward_is_bound_to_its_module():
    forward, _ = _forward([])
    model, _, _ = _model()
    lean = lean_forward.lean_function(forward, model)
    with pytest.raises(RuntimeError, match="another module"):
        lean(_model()[0], 1, 2)


def test_code_with_a_branch_is_refused():
    namespace = {}
    exec("def forward(self, x):\n    return x if x else self\n", namespace)
    with pytest.raises(lean_forward.Unsupported):
        lean_forward.lean_function(namespace["forward"], _Module())


def test_a_load_is_read_before_a_call_that_may_change_it():
    """A value stored before an unknown call is read before it, as in the
    original; the module tree stays resolved."""

    def bump(module):
        module.value = 2

    namespace = {"bump": bump}
    exec(
        "def forward(self):\n"
        "    x = self.value\n"
        "    w = self._modules['layer']._parameters['weight']\n"
        "    bump(self)\n"
        "    return (x, w, self.value)\n",
        namespace,
    )
    layer = _Module()
    layer._parameters["weight"] = "w"
    model = _Module(layer=layer)
    model.value = 1
    lean = lean_forward.lean_function(namespace["forward"], model)
    assert lean(model) == (1, "w", 2)
    assert "_modules" not in lean.__lean_source__


def test_a_load_is_read_before_a_store_that_may_change_it():
    namespace = {}
    exec(
        "def forward(self, y):\n"
        "    x = self.lst[0]\n"
        "    tmp = self.lst\n"
        "    tmp[0] = y\n"
        "    return (x, tmp[0])\n",
        namespace,
    )
    model = _Module()
    model.lst = [1]
    lean = lean_forward.lean_function(namespace["forward"], model)
    assert lean(model, 7) == (1, 7)


def test_non_finite_float_constants_stay_objects():
    namespace = {}
    exec("def forward(self, x):\n    return (x, 1e400, -1e400)\n", namespace)
    model = _Module()
    lean = lean_forward.lean_function(namespace["forward"], model)
    assert lean(model, 2) == (2, float("inf"), float("-inf"))


def test_keyword_only_arguments_are_refused():
    namespace = {}
    exec("def forward(self, x, *, y=3):\n    return x\n", namespace)
    with pytest.raises(lean_forward.Unsupported):
        lean_forward.lean_function(namespace["forward"], _Module())


def test_install_refuses_a_forward_it_cannot_rewrite():
    namespace = {}
    exec("def forward(self, x):\n    return x if x else self\n", namespace)
    model = _Module()
    model.aot_compiled_fn = SimpleNamespace(fn=namespace["forward"])
    model.modules = lambda: [model]
    with pytest.raises(RuntimeError, match="lean_aot_forward cannot rewrite"):
        lean_forward.install(model)
    assert model.aot_compiled_fn.fn is namespace["forward"]


def test_keyword_arguments_are_passed_through():
    namespace = {}
    exec(
        "def forward(self, x, y=None, **kwargs):\n    return (x, y, kwargs)\n",
        namespace,
    )
    model = _Module()
    lean = lean_forward.lean_function(namespace["forward"], model)
    assert lean(model, 1, extra=2) == (1, None, {"extra": 2})
    assert lean(self=model, x=3, y=4) == (3, 4, {})


def test_install_replaces_each_aot_forward_once():
    forward, _ = _forward([])
    model, _, _ = _model()
    model.aot_compiled_fn = SimpleNamespace(fn=forward)
    model.modules = lambda: [model, model._modules["layers"]]

    assert lean_forward.install(model) == 1
    lean = model.aot_compiled_fn.fn
    assert lean is not forward and lean.__lean_source__
    assert lean_forward.install(model) == 0
    assert model.aot_compiled_fn.fn is lean


def _wide_model(num_layers):
    import torch

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for i in range(num_layers):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.full((1,), float(i)))
        layer.register_buffer("scale", torch.full((1,), 10.0 + i))
        model.layers.append(layer)
    return model


def _wide_forward(num_layers, calls):
    """A transformed forward whose graph call takes every layer's weight and
    scale, then a live argument."""
    loads = ", ".join(
        f"tmp_0['layers']._modules['{i}']._parameters['weight'], "
        f"tmp_0['layers']._modules['{i}']._buffers['scale']"
        for i in range(num_layers)
    )
    source = (
        "def forward(self, positions):\n"
        "    tmp_0 = self._modules\n"
        f"    out = compiled({loads}, positions)\n"
        "    return out\n"
    )

    def compiled(*args):
        calls.append(args)
        return len(args)

    namespace = {"compiled": compiled}
    exec(source, namespace)
    return namespace["forward"]


def test_the_graph_call_keeps_its_parameters_until_one_is_registered():
    import torch

    # Two held arguments per layer; Python compiles a call of more than about
    # 30 arguments with list-building instructions Dynamo does not emit.
    num_layers = lean_forward._MIN_HELD_ARGS // 2
    model = _wide_model(num_layers)
    calls = []
    forward = _wide_forward(num_layers, calls)
    lean = lean_forward.lean_function(forward, model)
    assert "_args" in lean.__lean_source__

    forward(model, "p")
    lean(model, "p")
    want, got = calls
    assert len(got) == len(want) == 2 * num_layers + 1
    assert all(a is b for a, b in zip(got, want))

    # Assigning a parameter or a buffer registers it: the next call reads
    # the new objects.
    new_weight = torch.nn.Parameter(torch.zeros(1))
    model.layers[3].weight = new_weight
    model.layers[5].scale = torch.ones(1)
    lean(model, "q")
    assert calls[-1][6] is new_weight
    assert calls[-1][11] is model.layers[5].scale
    assert calls[-1][-1] == "q"
    # Setting .data keeps the parameter object, which the call still gets.
    with torch.no_grad():
        model.layers[1].weight.data = torch.full((1,), 7.0)
    lean(model, "r")
    assert calls[-1][2] is model.layers[1].weight
    assert torch.equal(calls[-1][2], torch.full((1,), 7.0))


class _Deferred(NamedTuple):
    out: Any
    residual: Any


def _is_first_rank() -> bool:
    return True


class _Layer(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(width, width)
        self.register_buffer("scale", torch.full((width,), 0.5))

    def forward(self, streams, deferred):
        if deferred is not None:
            streams = deferred.out + deferred.residual
        return streams, _Deferred(self.proj(streams) * self.scale, streams)


class _Backbone(torch.nn.Module):
    """The shape of a served backbone's forward: keyword arguments swallowed
    by ``**kwargs``, a global deciding the stage, a loop over a slice of the
    layers carrying a NamedTuple, an embedding and a final norm."""

    def __init__(self, width: int = 8, num_layers: int = 3) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(32, width)
        self.layers = torch.nn.ModuleList(_Layer(width) for _ in range(num_layers))
        self.norm = torch.nn.LayerNorm(width)
        self.start_layer, self.end_layer = 0, num_layers

    def forward(self, input_ids, positions, intermediate_tensors=None, **kwargs):
        del kwargs
        if _is_first_rank():
            streams = self.embed(input_ids) + positions.unsqueeze(-1)
        else:
            streams = cast(torch.Tensor, intermediate_tensors)
        deferred: _Deferred | None = None
        for layer in self.layers[self.start_layer : self.end_layer]:
            streams, deferred = layer(streams, deferred)
        assert deferred is not None
        return self.norm(deferred.out + deferred.residual)


def test_install_rewrites_a_dynamo_aot_forward():
    """A forward as torch.compile's AOT path transforms it (dynamic token
    dimension, guards dropped as vLLM drops them): the rewrite accepts it and
    returns the same values, for a token count it was not compiled for."""
    torch.manual_seed(0)
    model = _Backbone().eval()
    ids, pos = torch.arange(5), torch.arange(5.0)
    torch._dynamo.reset()
    with torch._dynamo.config.patch(enable_aot_compile=True), torch.no_grad():
        compiled = torch.compile(
            model.forward,
            fullgraph=True,
            dynamic=False,
            backend="eager",
            options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
        )
        torch._dynamo.mark_dynamic(ids, 0)
        torch._dynamo.mark_dynamic(pos, 0)
        model.aot_compiled_fn = compiled.aot_compile(((ids, pos), {}))
    original = model.aot_compiled_fn.fn

    assert lean_forward.install(model) == 1
    assert model.aot_compiled_fn.fn is not original

    ids, pos = torch.arange(7), torch.arange(7.0)
    with torch.no_grad():
        want = original(model, input_ids=ids, positions=pos, unused=1)
        got = model.aot_compiled_fn(model, input_ids=ids, positions=pos, unused=1)
    assert torch.equal(got, want)
    assert torch.equal(want, model.forward(ids, pos))
    torch._dynamo.reset()


class _Stage(torch.nn.Module):
    """A non-last pipeline stage: it returns its hidden states in a new
    dataclass holding a dict, and updates a module attribute and a cache
    list as side effects."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.cache: list[Any] = [None]

    def forward(self, x, **kwargs):
        y = self.lin(x)
        self.lin.calls = 1
        self.cache[0] = y
        return IntermediateTensors({"hidden_states": y})


def test_install_rewrites_a_forward_that_builds_a_dict_and_stores():
    torch.manual_seed(0)
    model = _Stage().eval()
    x = torch.ones(3, 4)
    torch._dynamo.reset()
    with torch._dynamo.config.patch(enable_aot_compile=True), torch.no_grad():
        compiled = torch.compile(
            model.forward,
            fullgraph=True,
            dynamic=False,
            backend="eager",
            options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
        )
        model.aot_compiled_fn = compiled.aot_compile(((x,), {}))
    assert lean_forward.install(model) == 1

    model.cache[0] = None
    with torch.no_grad():
        out = model.aot_compiled_fn(model, x)
    assert isinstance(out, IntermediateTensors)
    assert torch.equal(out["hidden_states"], model.lin(x))
    assert model.cache[0] is out["hidden_states"]
    assert model.lin.calls == 1
    torch._dynamo.reset()
