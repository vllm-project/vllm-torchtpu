# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the compiled stage fast call (compilation/stage_fast_call.py).

The stages run vLLM's real ``TorchCompileWithNoGuardsWrapper.__call__`` (the
bytecode-hook path) on CPU. Only the wrapper's ``__init__``, which needs a full
VllmConfig, and ``VllmBackend.__call__``, which splits and compiles for the
device, are replaced: the backend by an aot_autograd graph run.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch._dynamo.backends.common import aot_autograd
from vllm.compilation.backends import VllmBackend
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import CompilationMode, CUDAGraphMode

from vllm_torchtpu.compilation import stage_fast_call

pytestmark = pytest.mark.cpu_test


def _cpu_backend(self, graph, example_inputs):
    # keep_inference_input_mutations=False: the cache write runs in the
    # compiled callable's epilogue, as a functionalized device graph does.
    return aot_autograd(
        fw_compiler=lambda gm, _: gm, keep_inference_input_mutations=False
    )(graph, example_inputs)


class _Stage(nn.Module, TorchCompileWithNoGuardsWrapper):
    """A compiled stage as vLLM's @support_torch_compile builds one, on CPU."""

    def compile_stage(self) -> None:
        # The attributes the wrapper's bytecode-hook path reads.
        self.vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.NONE
            ),
            compile_debug_dump_path=lambda: None,
        )
        self.layerwise_nvtx_tracing_enabled = False
        self._compiled_callable = torch.compile(
            self.forward,
            backend=object.__new__(VllmBackend),
            fullgraph=True,
            dynamic=True,
        )
        self._bytecode_hook_handle = torch._dynamo.convert_frame.register_bytecode_hook(
            self.bytecode_hook
        )
        self._compiled_bytecode = None

    def __call__(self, *args, **kwargs):
        return TorchCompileWithNoGuardsWrapper.__call__(self, *args, **kwargs)


@pytest.fixture
def stages(monkeypatch):
    """Installs the fast call over the CPU backend; collects stages to clean up."""
    monkeypatch.setenv("VLLM_TPU_STAGE_FAST_CALL", "1")
    monkeypatch.setenv("VLLM_USE_BYTECODE_HOOK", "1")
    monkeypatch.setattr(VllmBackend, "__call__", _cpu_backend)
    # Restores vLLM's own __call__ after install() replaces it.
    monkeypatch.setattr(
        TorchCompileWithNoGuardsWrapper,
        "__call__",
        TorchCompileWithNoGuardsWrapper.__call__,
    )
    stage_fast_call.install()
    assert TorchCompileWithNoGuardsWrapper.__call__._tpu_stage_fast_call
    made: list[_Stage] = []
    yield made
    for stage in made:
        stage.cleanup()
    torch._dynamo.reset()


@dataclasses.dataclass
class _ForwardContext:
    """Stands in for vLLM's ForwardContext: metadata replaced on every step."""

    meta: dict = dataclasses.field(default_factory=dict)
    is_padding: torch.Tensor | None = None


_CTX = _ForwardContext()
_SAVED: list = []
_SEEN: dict = {}


def _get_forward_context() -> _ForwardContext:
    return _CTX


class _Layers(_Stage):
    """Weights, a buffer, a KV-cache-like tensor written in place and
    forward-context metadata read every call."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])
        self.register_buffer("scale", torch.rand(8))
        self.cache = torch.zeros(64, 8)
        self.compile_stage()

    def forward(self, x, slots):
        h = x
        for layer in self.layers:
            h = torch.relu(layer(h)) * self.scale
        self.cache.index_copy_(0, slots, h)
        return h + _CTX.meta["shift"], h.sum(dim=0)


def test_fast_calls_match_eager_outputs_and_cache_writes(stages):
    torch.manual_seed(0)
    stage = _Layers()
    stages.append(stage)
    ref_cache = stage.cache.clone()
    with torch.no_grad():
        for i in range(12):
            n = [3, 5, 8, 2][i % 4]  # the token count changes every call
            _CTX.meta = {"shift": torch.randn(8)}
            x, slots = torch.randn(n, 8), torch.randperm(64)[:n]
            out = stage(x, slots)
            h = x
            for layer in stage.layers:
                h = torch.relu(layer(h)) * stage.scale
            ref_cache.index_copy_(0, slots, h)
            assert type(out) is tuple
            assert torch.equal(out[0], h + _CTX.meta["shift"]), i
            assert torch.equal(out[1], h.sum(dim=0)), i
            assert torch.equal(stage.cache, ref_cache), i
    fast = stage._tpu_fast_call
    # Call 1 compiles and call 2 checks against vLLM's path; the rest are fast.
    assert fast and fast.learned and fast.calls == 10
    # 3 weights, 3 biases and the buffer; the cache is read on every call.
    assert len(fast.fixed) == 7
    assert "L['self'].cache" in fast.sources


class _SideEffects(_Stage):
    """Bytecode after the compiled call replays an attribute store on the
    forward context, a list rewrite, a dict entry and a module counter."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)
        self.calls = 0
        self.compile_stage()

    def forward(self, x, positions):
        c = _get_forward_context()
        if c.is_padding is not None:
            c.is_padding = c.is_padding[: x.shape[0]] | (positions < 0)
        h = self.lin(x)
        _SAVED[:] = [h.sum()]
        _SEEN["last"] = positions * 2
        self.calls += 1
        return h


def test_side_effects_after_the_call_match_vllm_path(stages):
    stage = _SideEffects()
    stages.append(stage)
    with torch.no_grad():
        for i in range(9):
            n = [4, 6, 3][i % 3]
            x, positions = torch.randn(n, 8), torch.arange(n) - (i % 2)
            pad = torch.rand(8) > 0.5
            _CTX.is_padding = pad
            h = stage(x, positions)
            ref = stage.lin(x)
            assert torch.equal(h, ref), i
            assert torch.equal(_CTX.is_padding, pad[:n] | (positions < 0)), i
            assert len(_SAVED) == 1 and torch.equal(_SAVED[0], ref.sum()), i
            assert torch.equal(_SEEN["last"], positions * 2), i
    fast = stage._tpu_fast_call
    assert fast and fast.learned and fast.calls == 7
    assert fast.out_name not in fast.globals  # outputs do not outlive the call
    # vLLM's guard-free bytecode replays the traced store (calls = 1) on every
    # call; the fast path runs the same store.
    assert stage.calls == 1


class _RebindsBuffer(_Stage):
    """Rebinds a registered buffer the graph reads: the next call must read the
    new tensor, as vLLM's bytecode does."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("state", torch.zeros(4))
        self.compile_stage()

    def forward(self, x):
        h = self.lin(x) + self.state
        self.state = h.sum(dim=0)
        return h


def test_tail_rebinding_a_buffer_keeps_vllm_path(stages):
    stage = _RebindsBuffer()
    stages.append(stage)
    state = torch.zeros(4)
    with torch.no_grad():
        for i in range(6):
            x = torch.randn(2 + i % 2, 4)
            ref = stage.lin(x) + state
            state = ref.sum(dim=0)
            assert torch.equal(stage(x), ref), i
            assert torch.equal(stage.state, state), i
    assert stage._tpu_fast_call is False


def test_check_tail_keeps_names_rebound_keys():
    # Dynamo's forms of `self.state = t`, `del self.state` and an unrelated store.
    def update(self, out):
        self._buffers.update({"state": out[0]})

    def clear(self, out):
        self._buffers.clear()
        self._buffers.update({})

    def other(self, ctx, out):
        ctx.is_padding = out[0]
        self._buffers.update({"other": out[1]})

    keys = {"state", "weight"}
    with pytest.raises(stage_fast_call.NotFast, match="rebinds state$"):
        stage_fast_call._check_tail_keeps(update.__code__, keys)
    with pytest.raises(stage_fast_call.NotFast, match="rebinds state, weight"):
        stage_fast_call._check_tail_keeps(clear.__code__, keys)
    stage_fast_call._check_tail_keeps(other.__code__, keys)
    with pytest.raises(stage_fast_call.NotFast, match="rebinds is_padding"):
        stage_fast_call._check_tail_keeps(other.__code__, keys | {"is_padding"})
