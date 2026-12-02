# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_MODULE_DIRECT_CALL: a compiled module's generated code calls the
runnable PiecewiseBackend would pick, once calls through the chain agree."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from vllm.compilation.caching import VllmSerializableFunction
from vllm.compilation.piecewise_backend import PiecewiseBackend
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CompilationMode

from vllm_torchtpu.compilation import module_direct_call
from vllm_torchtpu.compilation.module_direct_call import _AGREEING_CALLS


class _Runnable:
    def __init__(self, tokens):
        self.tokens = tokens
        self.calls = 0

    def __call__(self, x, y, size):
        self.calls += 1
        assert x.shape[0] == size == self.tokens
        return [x + y, x * 2]


def _backend(sizes=(4, 8)):
    """A PiecewiseBackend with one compiled runnable per token count."""
    backend = object.__new__(PiecewiseBackend)
    entries = {n: SimpleNamespace(compiled=True, runnable=_Runnable(n)) for n in sizes}
    backend.sym_shape_indices = [2]
    backend.compile_sizes = list(sizes)
    backend.range_entries = entries
    backend._find_range_for_shape = entries.get
    return backend, entries


class _Chain:
    """Dynamo's compiled graph: vLLM's stitching function around one
    piecewise call, written the way vLLM generates it."""

    def __init__(
        self,
        backend,
        params=("x", "y", "size"),
        call=("x", "y", "size"),
        ret="(submod_0[0], submod_0[1])",
    ):
        code = (
            f"\ndef execution_fn({', '.join(params)}, *, __vllm_submods__):\n"
            f"    submod_0 = __vllm_submods__[0]({', '.join(call)})\n"
            f"    return {ret}\n"
        )
        namespace = {}
        exec(code, namespace)
        self.stitch = object.__new__(VllmSerializableFunction)
        self.stitch.execution_code = code
        self.stitch.submod_names = ["submod_0"]
        self.stitch.optimized_call = partial(
            namespace["execution_fn"], __vllm_submods__=[backend]
        )
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        return self.stitch(*args)


def _fail(*args):
    raise AssertionError("went through the wrapped chain")


@pytest.fixture(autouse=True)
def _restore_piecewise_call():
    originals = (VllmSerializableFunction.__call__, PiecewiseBackend.__call__)
    yield
    VllmSerializableFunction.__call__, PiecewiseBackend.__call__ = originals


@pytest.fixture(autouse=True)
def _recorded_piecewise_calls(_restore_piecewise_call):
    module_direct_call._record_piecewise_calls()


def _dispatcher(chain):
    return module_direct_call._GraphDispatcher(chain, "Test")


def test_agreeing_calls_hand_over_to_the_runnable():
    backend, entries = _backend()
    chain = _Chain(backend)
    dispatch = _dispatcher(chain)
    x, y = torch.arange(4.0), torch.ones(4)
    for _ in range(_AGREEING_CALLS):
        out = dispatch(x, y, 4)
    assert chain.calls == _AGREEING_CALLS
    dispatch._compiled = _fail
    a, b = torch.randn(4), torch.randn(4)
    got = dispatch(a, b, 4)
    assert isinstance(got, tuple)
    assert torch.equal(got[0], a + b) and torch.equal(got[1], a * 2)
    assert entries[4].runnable.calls == _AGREEING_CALLS + 1
    assert torch.equal(out[0], x + y)


def test_each_token_count_is_learned_on_its_own():
    backend, entries = _backend()
    chain = _Chain(backend)
    dispatch = _dispatcher(chain)
    for _ in range(_AGREEING_CALLS):
        dispatch(torch.ones(4), torch.ones(4), 4)
    dispatch(torch.ones(8), torch.ones(8), 8)
    assert chain.calls == _AGREEING_CALLS + 1
    dispatch(torch.ones(4), torch.ones(4), 4)
    assert chain.calls == _AGREEING_CALLS + 1
    assert entries[8].runnable.calls == 1


def test_stitching_that_reorders_outputs_keeps_the_chain():
    backend, _ = _backend()
    chain = _Chain(backend, ret="(submod_0[1], submod_0[0])")
    dispatch = _dispatcher(chain)
    for _ in range(2 * _AGREEING_CALLS):
        got = dispatch(torch.ones(4), torch.zeros(4), 4)
    assert chain.calls == 2 * _AGREEING_CALLS
    assert torch.equal(got[0], torch.full((4,), 2.0))


def test_runnable_inputs_are_selected_by_position():
    backend, entries = _backend()
    chain = _Chain(backend, params=("size", "y", "unused", "x"))
    dispatch = _dispatcher(chain)
    for _ in range(_AGREEING_CALLS):
        dispatch(4, torch.ones(4), None, torch.ones(4))
    dispatch._compiled = _fail
    x, y = torch.randn(4), torch.randn(4)
    got = dispatch(4, y, None, x)
    assert torch.equal(got[0], x + y) and torch.equal(got[1], x * 2)


def test_an_input_the_stitching_function_computes_keeps_the_chain():
    backend, _ = _backend()
    chain = _Chain(backend, call=("x", "y", "x.shape[0]"))
    dispatch = _dispatcher(chain)
    for _ in range(2 * _AGREEING_CALLS):
        dispatch(torch.ones(4), torch.ones(4), 4)
    assert chain.calls == 2 * _AGREEING_CALLS
    assert dispatch._refused


def test_a_changed_runnable_is_relearned():
    backend, entries = _backend()
    chain = _Chain(backend)
    dispatch = _dispatcher(chain)
    dispatch(torch.ones(4), torch.ones(4), 4)
    entries[4].runnable = _Runnable(4)
    for _ in range(_AGREEING_CALLS - 1):
        dispatch(torch.ones(4), torch.ones(4), 4)
    assert not dispatch._direct
    dispatch(torch.ones(4), torch.ones(4), 4)
    assert 4 in dispatch._direct


# --- install() on a compiled module ------------------------------------------


def _generated(self, x, y):
    return __compiled_fn_test(x, y, x.shape[0])[0]  # noqa: F821


def _reads_another_global(self, x, y):
    return _AGREEING_CALLS * __compiled_fn_test(x, y, x.shape[0])[0]  # noqa: F821


class _Module(TorchCompileWithNoGuardsWrapper):
    def __init__(self, code):
        self.compiled = True
        self.do_not_compile = False
        self.aot_compiled_fn = None
        self.layerwise_nvtx_tracing_enabled = False
        self.vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE)
        )
        self._compiled_bytecode = code
        self.wrapped = 0

    def forward(self, x, y):
        raise AssertionError("the original forward never runs once compiled")

    def __call__(self, *args, **kwargs):
        self.wrapped += 1
        return _generated(self, *args, **kwargs)


def test_installed_module_runs_its_generated_code_directly(monkeypatch):
    backend, entries = _backend()
    chain = _Chain(backend)
    monkeypatch.setitem(globals(), "__compiled_fn_test", chain)

    class Module(_Module):
        pass

    module_direct_call.install(Module)
    module = Module(_generated.__code__)
    for _ in range(_AGREEING_CALLS + 2):
        out = module(torch.ones(4), torch.ones(4))
    assert module.wrapped == 0
    assert chain.calls == _AGREEING_CALLS
    assert torch.equal(out, torch.full((4,), 2.0))
    assert globals()["__compiled_fn_test"] is chain


def test_code_reading_other_globals_keeps_the_wrapped_call(monkeypatch):
    backend, _ = _backend()
    monkeypatch.setitem(globals(), "__compiled_fn_test", _Chain(backend))

    class Module(_Module):
        pass

    module_direct_call.install(Module)
    module = Module(_reads_another_global.__code__)
    module(torch.ones(4), torch.ones(4))
    assert module.wrapped == 1


def test_compiling_callers_take_the_wrapped_call(monkeypatch):
    backend, _ = _backend()
    monkeypatch.setitem(globals(), "__compiled_fn_test", _Chain(backend))

    class Module(_Module):
        pass

    module_direct_call.install(Module)
    module = Module(_generated.__code__)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    module(torch.ones(4), torch.ones(4))
    assert module.wrapped == 1


def test_uncompiled_modules_take_the_wrapped_call(monkeypatch):
    backend, _ = _backend()
    monkeypatch.setitem(globals(), "__compiled_fn_test", _Chain(backend))

    class Module(_Module):
        pass

    module_direct_call.install(Module)
    module = Module(None)
    module(torch.ones(4), torch.ones(4))
    assert module.wrapped == 1
