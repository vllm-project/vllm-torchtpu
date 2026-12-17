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
"""Where the KV connector registers: deferred (#4188, the default) or eager.

`additional_config["tpu_defer_kv_connector_init"] = False` keeps the eager
registration point that predates deferral (inside `initialize_kv_cache`, at
the cache-init site); True stashes the caches for `TPUWorker` to register
after warmup.
"""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_torchtpu.runner import kv_cache_manager
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager


def _manager(monkeypatch, additional_config):
    registered = []
    connector = NS(
        register_kv_caches=lambda caches: registered.append(("caches", caches)),
        register_runner=lambda runner: registered.append(("runner", runner)),
    )
    monkeypatch.setattr(kv_cache_manager, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(kv_cache_manager, "get_kv_transfer_group", lambda: connector)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager._pending_kv_caches = None
    manager.runner = NS(vllm_config=NS(additional_config=additional_config))
    return manager, registered


@pytest.mark.parametrize(
    "additional_config", [{}, {"tpu_defer_kv_connector_init": True}]
)
def test_deferred_init_stashes_until_the_worker_registers(
    monkeypatch, additional_config
):
    manager, registered = _manager(monkeypatch, additional_config)
    caches = {"layer.0": torch.zeros(1)}
    manager._stash_pending_kv_caches(caches)
    assert registered == []
    assert manager.has_pending_kv_connector_caches is True
    assert manager.register_kv_connector_caches() is True
    assert registered == [("caches", caches), ("runner", manager.runner)]
    assert manager.has_pending_kv_connector_caches is False


def test_eager_init_registers_at_the_cache_init_site(monkeypatch):
    manager, registered = _manager(monkeypatch, {"tpu_defer_kv_connector_init": False})
    caches = {"layer.0": torch.zeros(1)}
    manager._stash_pending_kv_caches(caches)
    assert registered == [("caches", caches), ("runner", manager.runner)]
    assert manager.has_pending_kv_connector_caches is False
    # The worker's eager call afterwards finds nothing pending.
    assert manager.register_kv_connector_caches() is False
    assert len(registered) == 2


@pytest.mark.parametrize("defer", [True, False])
def test_missing_named_caches_raise_either_way(monkeypatch, defer):
    manager, registered = _manager(monkeypatch, {"tpu_defer_kv_connector_init": defer})
    with pytest.raises(NotImplementedError):
        manager._stash_pending_kv_caches(None)
    assert registered == []
