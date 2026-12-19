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
"""CPU tests for fast_compiled_call dispatch, guard memoization, and helpers.

The "tpu" backend cannot run on CPU, so the helper backend here is a marked,
counting stand-in on ``aot_eager`` (same Dynamo cache entries and guards).
"""

from __future__ import annotations

import gc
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


def h_kwargs(x: torch.Tensor, scale: int = 2, *, bias: int = 1) -> torch.Tensor:
    return x * scale + bias


def h_attr_guard(x: torch.Tensor, box: SimpleNamespace) -> torch.Tensor:
    return x * box.k


_EPHEMERAL_TAG: object = None


def h_type_guard(x: torch.Tensor, tag: object) -> torch.Tensor:
    return x + (1 if type(tag).__name__ == "TagA" else 2)


def h_global_tag_guard(x: torch.Tensor, use_tag: bool) -> torch.Tensor:
    if use_tag:
        return x + (1 if type(_EPHEMERAL_TAG).__name__ == "TagA" else 3)
    return x + 2


def _clone(fn):
    """Same body; its own code object, so its own Dynamo cache."""
    g = types.FunctionType(
        fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__
    )
    g.__kwdefaults__ = fn.__kwdefaults__
    g.__module__ = fn.__module__
    g.__qualname__ = fn.__qualname__
    return g


def _compile(backend, fn=h_axpy, *, drop_global_state: bool = False):
    hook = fcc.make_hook(torch.compile, fast=True, drop_global_state=drop_global_state)
    return hook(_clone(fn), backend=backend, fullgraph=True, dynamic=False)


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
    assert not hasattr(_compile(_helper_backend), "_fast_call_state")


def test_helper_backend_is_wrapped_and_dispatched_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    fn = _compile(_helper_backend)
    assert hasattr(fn, "_fast_call_state")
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
    assert not hasattr(_compile(_other_backend), "_fast_call_state")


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


@pytest.mark.parametrize("memo_mode", ["1", "check"])
def test_guard_memo_hit_recompile_grad_flip_and_reset(
    monkeypatch: pytest.MonkeyPatch, memo_mode: str
) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    monkeypatch.setattr(fcc, "_MEMO_MODE", memo_mode)
    fn = _compile(_helper_backend)

    x4, y4 = torch.randn(4), torch.randn(4)
    x8, y8 = torch.randn(8), torch.randn(8)

    # Warm up two shapes (each compiles once -> slow), then fast-store + memo-hit.
    assert torch.equal(fn(x4, y4, 2), x4 * 2 + y4)
    assert torch.equal(fn(x8, y8, 3), x8 * 3 + y8)
    assert COMPILES["n"] == 2

    # First fast call populates memo; second hits memo.
    assert torch.equal(fn(x4, y4, 2), x4 * 2 + y4)
    assert fcc.STATS["memo_store"] >= 1
    hits_before = fcc.STATS["memo_hit"]
    assert torch.equal(fn(x4, y4, 2), x4 * 2 + y4)
    assert fcc.STATS["memo_hit"] == hits_before + 1
    if memo_mode == "check":
        assert fcc.STATS["memo_check_ok"] >= 1

    # Recompile for a new shape invalidates the old memo via _clear().
    assert fn._fast_call_state["memo"]
    x12, y12 = torch.randn(12), torch.randn(12)
    assert torch.equal(fn(x12, y12, 4), x12 * 4 + y12)
    assert fn._fast_call_state["memo"] == {}

    # Repopulate memo, then global-state flip (grad mode) voids memo -> slow.
    assert torch.equal(fn(x4, y4, 2), x4 * 2 + y4)
    assert fn._fast_call_state["memo"]
    slow_before = fcc.STATS["slow"]
    with torch.no_grad():
        assert torch.equal(fn(x4, y4, 2), x4 * 2 + y4)
    assert fcc.STATS["slow"] > slow_before

    # torch._dynamo.reset() drops entries so next call goes slow and recompiles.
    compiles_before = COMPILES["n"]
    torch._dynamo.reset()
    assert torch.equal(fn(x4, y4, 2), x4 * 2 + y4)
    assert COMPILES["n"] == compiles_before + 1


def test_guard_memo_check_mode_detects_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    monkeypatch.setattr(fcc, "_MEMO_MODE", "check")
    fn = _compile(_helper_backend)

    x4, y4 = torch.randn(4), torch.randn(4)
    x8, y8 = torch.randn(8), torch.randn(8)
    fn(x4, y4, 2)
    fn(x8, y8, 3)
    # Populate memo for (x4, y4, 2).
    fn(x4, y4, 2)
    st = fn._fast_call_state
    assert len(st["memo"]) == 1

    # Deliberately point the memoized key at the other entry's direct fn.
    key = next(iter(st["memo"]))
    stored_gm, stored_direct = st["memo"][key]
    other = next(
        (gm, direct)
        for gm, direct, _safe in st["entries"]
        if direct is not stored_direct
    )
    st["memo"][key] = other

    out = fn(x4, y4, 2)
    assert torch.equal(out, x4 * 2 + y4)
    assert fcc.STATS["memo_mismatch"] == 1


def test_guard_memo_marks_attribute_guard_unsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    monkeypatch.setattr(fcc, "_MEMO_MODE", "1")
    fn = _compile(_helper_backend, h_attr_guard)

    box = SimpleNamespace(k=2)
    x = torch.randn(4)
    assert torch.equal(fn(x, box), x * 2)
    assert torch.equal(fn(x, box), x * 2)
    assert fcc.STATS["memo_unsafe"] >= 1
    assert fn._fast_call_state["memo"] == {}

    box.k = 5
    assert torch.equal(fn(x, box), x * 5)


def test_kwargs_and_defaults_dispatch_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    fn = _compile(_helper_backend, h_kwargs)
    x = torch.randn(4)

    assert torch.equal(fn(x), x * 2 + 1)
    assert torch.equal(fn(x), x * 2 + 1)
    assert fcc.STATS["fast"] == 1

    assert torch.equal(fn(x, scale=3, bias=4), x * 3 + 4)
    fast_before = fcc.STATS["fast"]
    assert torch.equal(fn(x, scale=3, bias=4), x * 3 + 4)
    assert fcc.STATS["fast"] == fast_before + 1


def test_drop_global_state_reuses_entry_across_grad_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fcc, "_HELPERS", True)
    fn = _compile(_helper_backend, drop_global_state=True)
    x, y = torch.randn(4), torch.randn(4)

    assert torch.equal(fn(x, y, 2), x * 2 + y)
    assert COMPILES["n"] == 1
    with torch.no_grad():
        assert torch.equal(fn(x, y, 2), x * 2 + y)
    assert COMPILES["n"] == 1
    assert fcc.STATS["fast"] == 1


def test_guard_memo_skips_uninterned_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un-interned objects must not be keyed by id(a) (prevents address reuse)."""
    monkeypatch.setattr(fcc, "_HELPERS", True)
    monkeypatch.setattr(fcc, "_MEMO_MODE", "1")
    fn = _compile(_helper_backend, h_type_guard)
    x = torch.randn(4)

    class TagA:
        pass

    tag_a = TagA()
    assert fcc.memo_key((x, tag_a)) is None
    assert torch.equal(fn(x, tag_a), x + 1)
    assert torch.equal(fn(x, tag_a), x + 1)
    assert fn._fast_call_state["memo"] == {}
    assert fcc.STATS["memo_nokey"] >= 1


def test_skips_invalidated_cache_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    global _EPHEMERAL_TAG
    monkeypatch.setattr(fcc, "_HELPERS", True)
    monkeypatch.setattr(fcc, "_MEMO_MODE", "1")
    fn = _compile(_helper_backend, h_global_tag_guard)
    x = torch.randn(4)

    # Compile entry 1 guarding on an ephemeral local class via a global, then
    # compile a live head entry 2 (use_tag=False) after it, and drop TagA while
    # keeping entry 2 alive at the head.
    def _compile_and_memoize_ephemeral() -> None:
        global _EPHEMERAL_TAG

        class TagA:
            pass

        _EPHEMERAL_TAG = TagA()
        assert torch.equal(fn(x, True), x + 1)
        # Compile live head entry after TagA so head stays valid when TagA dies.
        assert torch.equal(fn(x, False), x + 2)
        # Entry 2 (no global guard) populates memo_gs; entry 1 is memo-unsafe.
        assert torch.equal(fn(x, False), x + 2)
        assert torch.equal(fn(x, True), x + 1)
        st = fn._fast_call_state
        key = fcc.memo_key((x, True))
        assert key is not None and key not in st["memo"]
        # Seed a stale memo entry pointing at entry 1 so _memo_lookup's
        # cache_entry is None eviction is also exercised after TagA dies.
        entry1_gm, entry1_direct, _safe = next(e for e in st["entries"] if not e[2])
        st["memo"][key] = (entry1_gm, entry1_direct)
        _EPHEMERAL_TAG = None

    try:
        _compile_and_memoize_ephemeral()
        gc.collect()

        st = fn._fast_call_state
        # Entry 1 is invalidated (gm.cache_entry is None) while head entry 2
        # remains live, so _select enters both _memo_lookup and the entries loop.
        assert any(gm.cache_entry is None for gm, _direct, _safe in st["entries"])
        assert fcc._head_code(fn.__wrapped__.__code__) is st["head"]

        class TagB:
            pass

        _EPHEMERAL_TAG = TagB()
        # Exercises _memo_lookup's cache_entry is None eviction AND _select's
        # cache_entry is None skip, then recompiles for TagB via slow path.
        assert torch.equal(fn(x, True), x + 3)
        assert st["disabled"] == ""
        fast_before = fcc.STATS["fast"]
        assert torch.equal(fn(x, False), x + 2)
        assert torch.equal(fn(x, True), x + 3)
        assert fcc.STATS["fast"] == fast_before + 2
    finally:
        _EPHEMERAL_TAG = None


def test_guard_memo_marks_global_guard_unsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global _EPHEMERAL_TAG
    monkeypatch.setattr(fcc, "_HELPERS", True)
    monkeypatch.setattr(fcc, "_MEMO_MODE", "1")
    fn = _compile(_helper_backend, h_global_tag_guard)
    x = torch.randn(4)

    class TagA:
        pass

    class TagB:
        pass

    tag_a = TagA()
    tag_b = TagB()
    try:
        _EPHEMERAL_TAG = tag_a
        assert torch.equal(fn(x, True), x + 1)
        assert torch.equal(fn(x, True), x + 1)
        assert fcc.STATS["memo_unsafe"] >= 1
        assert fn._fast_call_state["memo"] == {}

        # Rebind the module global while TagA and tag_a remain alive.
        _EPHEMERAL_TAG = tag_b
        assert torch.equal(fn(x, True), x + 3)
    finally:
        _EPHEMERAL_TAG = None
