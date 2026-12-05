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
"""CPU tests for VLLM_TPU_FAST_CALL_HELPERS: the D98 fast compiled call also
wraps helpers compiled through the helper-cache backend.

The "tpu" backend cannot run on CPU, so the helper backend here is a marked,
counting stand-in on ``aot_eager`` (same Dynamo cache entries and guards).
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.debugging import aot_eager

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import fast_compiled_call as fcc
from vllm_torchtpu.compilation import helper_cache, tpu_compiler

COMPILES = {"n": 0}


def _helper_backend(gm, example_inputs):
    COMPILES["n"] += 1
    return aot_eager(gm, example_inputs)


setattr(_helper_backend, fcc.HELPER_BACKEND_ATTR, True)


def _other_backend(gm, example_inputs):
    return aot_eager(gm, example_inputs)


def h_axpy(x: torch.Tensor, y: torch.Tensor, k: int) -> torch.Tensor:
    return x * k + y


def _clone(fn):
    """Same body; its own code object, so its own Dynamo cache."""
    g = types.FunctionType(
        fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__
    )
    g.__module__ = fn.__module__
    g.__qualname__ = fn.__qualname__
    return g


def _compile(backend):
    hook = fcc.make_hook(torch.compile, fast=True, drop_global_state=False)
    return hook(_clone(h_axpy), backend=backend, fullgraph=True, dynamic=False)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fcc, "MODULE_PREFIXES", ("vllm_torchtpu", __name__))
    monkeypatch.setattr(fcc, "_MEMO_MODE", "")
    monkeypatch.setattr(fcc, "_WRAPPED", [])
    monkeypatch.setattr(fcc, "_HELPERS", False)
    fcc._reset_stats_for_tests()
    COMPILES["n"] = 0
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def test_helper_backend_is_not_wrapped_by_default() -> None:
    assert not hasattr(_compile(_helper_backend), "_d98_fast_state")


def test_helper_backend_is_wrapped_and_dispatched_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    fn = _compile(_helper_backend)
    assert hasattr(fn, "_d98_fast_state")
    x, y = torch.randn(4), torch.randn(4)
    first = fn(x, y, 3)
    second = fn(x, y, 3)
    assert torch.equal(first, x * 3 + y) and torch.equal(second, first)
    assert COMPILES["n"] == 1
    assert fcc.STATS["slow"] == 1 and fcc.STATS["fast"] == 1


def test_unmarked_callable_backend_stays_ineligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    assert not hasattr(_compile(_other_backend), "_d98_fast_state")


def test_helper_cache_backends_are_marked() -> None:
    assert getattr(helper_cache.backend("x"), fcc.HELPER_BACKEND_ATTR) is True


def test_install_sets_the_helpers_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", torch.compile)
    monkeypatch.setattr(fcc, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(fcc, "_INSTALLED", False)
    assert fcc.install(fast=True, helpers=False)
    assert fcc._HELPERS is False
    assert fcc.install(fast=True, helpers=True)
    assert fcc._HELPERS is True


def test_key_is_host_only_and_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_TPU_FAST_CALL_HELPERS", raising=False)
    assert envs.VLLM_TPU_FAST_CALL_HELPERS is False
    assert "VLLM_TPU_FAST_CALL_HELPERS" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
