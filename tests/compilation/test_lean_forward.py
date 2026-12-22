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

import pytest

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


def test_install_keeps_a_forward_it_cannot_rewrite():
    namespace = {}
    exec("def forward(self, x):\n    return x if x else self\n", namespace)
    model = _Module()
    model.aot_compiled_fn = SimpleNamespace(fn=namespace["forward"])
    model.modules = lambda: [model]
    assert lean_forward.install(model) == 0
    assert model.aot_compiled_fn.fn is namespace["forward"]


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
