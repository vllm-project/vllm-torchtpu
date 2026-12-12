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
"""A model-owned (``tpu_native_kv``) KV cache: materialization, binding and
the worker's KV budget hook."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import utils
from vllm_torchtpu.runner import kv_cache_manager as kvm
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.worker.tpu_worker import TPUWorker


class _NativeLayer:
    tpu_native_kv = True

    def __init__(self):
        self.bound = None

    def bind_kv_cache(self, kv_cache, **kwargs):
        self.bound = (kv_cache, kwargs)


class _PlainLayer:
    kv_cache = None


def test_bind_hands_native_layers_their_raw_buffer_layout_and_scale_pool():
    names = [f"model.layers.{i}.self_attn" for i in range(4)]
    caches = {name: torch.zeros(2) for name in names}
    context = {
        names[0]: _NativeLayer(),
        names[1]: _NativeLayer(),
        names[2]: _NativeLayer(),
        names[3]: _PlainLayer(),
    }
    raw = {name: torch.ones(1) for name in names}
    layouts = {name: (i,) for i, name in enumerate(names)}
    utils.tpu_bind_kv_cache(
        caches,
        context,
        [],
        native_raw_cache=raw,
        native_cache_layouts=layouts,
        native_scale_pools={names[0]: "scales"},
    )
    assert context[names[0]].bound[1] == {
        "raw_cache": raw[names[0]],
        "layout": (0,),
        "scale_pool": "scales",
    }
    assert context[names[1]].bound[1]["scale_pool"] is None
    assert context[names[3]].kv_cache is caches[names[3]]
    # Without layouts a native layer gets only its raw buffer.
    layer = _NativeLayer()
    utils.tpu_bind_kv_cache(
        {names[0]: caches[names[0]]}, {names[0]: layer}, [], native_raw_cache=raw
    )
    assert layer.bound[1] == {"raw_cache": raw[names[0]]}
    layer = _NativeLayer()
    utils.tpu_bind_kv_cache(
        {names[0]: caches[names[0]]},
        {names[0]: layer},
        [],
        native_raw_cache=raw,
        native_cache_layouts=layouts,
    )
    assert layer.bound[1] == {"raw_cache": raw[names[0]], "layout": (0,)}


class _Hooks(ModelHooks):
    def __init__(self, materialized):
        self.materialized = materialized

    def materialize_kv_cache(self, runner, kv_cache_config):
        return self.materialized


def _manager(context, hooks=None):
    manager = object.__new__(kvm.KVCacheManager)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=context)
        ),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(name="BLHNC")
        ),
        mesh=None,
    )
    if hooks is not None:
        runner.model_hooks = hooks
    manager.runner = runner
    return manager


def test_native_cache_comes_from_the_model_hooks(monkeypatch):
    synced = []
    monkeypatch.setattr(kvm, "synchronize_tensors", synced.append)
    raw = [torch.zeros(4)]
    materialized = SimpleNamespace(kv_caches={"a": raw[0]}, raw_tensors=raw)
    context = {"a": _NativeLayer(), "b": _NativeLayer()}
    manager = _manager(context, _Hooks(materialized))
    assert manager._materialize_native_kv_cache(None, ["a", "b"]) is materialized
    assert synced == [raw]
    # A layer the runner allocates keeps the runner's path.
    context["c"] = _PlainLayer()
    assert manager._materialize_native_kv_cache(None, ["a", "c"]) is None
    assert manager._materialize_native_kv_cache(None, []) is None


def test_native_layers_without_a_materializing_hook_raise():
    manager = _manager({"a": _NativeLayer()})
    with pytest.raises(ValueError, match="do not materialize"):
        manager._materialize_native_kv_cache(None, ["a"])


def test_compressor_layouts_are_bound_after_the_caches(monkeypatch):
    monkeypatch.setattr(
        kvm, "set_vllm_model_wrapper_context", lambda **kw: contextlib.nullcontext()
    )
    calls = []
    module = SimpleNamespace(bind_compressor_layout=lambda: calls.append("bound"))
    _manager({"a": module, "b": _PlainLayer()})._bind_compressor_layouts()
    assert calls == ["bound"]


class _BudgetHooks(ModelHooks):
    def available_kv_cache_memory(self, runner, available, *, auto):
        return available - 10 if not auto else available


def test_explicit_kv_budget_goes_through_the_model_hook():
    runner = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(size_compact_mamba_kv_cache=lambda n: None)
    )
    worker = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1000), model_runner=runner
    )
    assert TPUWorker.determine_available_memory(worker) == 1000
    runner.model_hooks = _BudgetHooks()
    assert TPUWorker.determine_available_memory(worker) == 990
