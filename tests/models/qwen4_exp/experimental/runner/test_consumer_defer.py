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
"""VLLM_TPU_PD_CONSUMER_DEFER: which KV connectors let Qwen38Runner wait for the
previous step's sampled tokens after the draft launch."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPURaidenConnector
from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner as qr
from vllm_torchtpu.models.qwen4_exp.experimental.runner.consumer_defer import (
    kv_consumer_defer_refusals,
)


class _Consumer(TPURaidenConnector):
    pass


class _Saver(TPURaidenConnector):
    def wait_for_save(self):
        pass


class _LayerSaver(TPURaidenConnector):
    def save_kv_layer(self, *args, **kwargs):
        pass


def _config(consumer=True, producer=False):
    return SimpleNamespace(is_kv_consumer=consumer, is_kv_producer=producer)


def _connector(cls):
    return object.__new__(cls)


def test_pure_consumer_without_a_save_path_defers():
    assert kv_consumer_defer_refusals(_config(), _connector(_Consumer)) == []


@pytest.mark.parametrize(
    "config, cls, reason",
    [
        (_config(producer=True), _Consumer, "not also a producer"),
        (_config(consumer=False, producer=True), _Consumer, "not also a producer"),
        (None, _Consumer, "not also a producer"),
        (_config(), object, "Raiden PD consumer connector"),
        (_config(), _Saver, "wait_for_save"),
        (_config(), _LayerSaver, "save_kv_layer"),
    ],
)
def test_producers_and_save_paths_keep_the_early_wait(config, cls, reason):
    why = kv_consumer_defer_refusals(config, _connector(cls))
    assert any(reason in w for w in why), why


def test_runner_decides_once_and_caches(monkeypatch):
    calls = []

    def group():
        calls.append(1)
        return _connector(_Consumer)

    monkeypatch.setattr(qr, "get_kv_transfer_group", group)
    runner = SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=_config()))
    assert qr.Qwen38Runner._pd_consumer_defer(runner) is True
    assert qr.Qwen38Runner._pd_consumer_defer(runner) is True
    assert len(calls) == 1

    monkeypatch.setattr(qr, "get_kv_transfer_group", lambda: _connector(_Saver))
    producer = SimpleNamespace(
        vllm_config=SimpleNamespace(kv_transfer_config=_config(producer=True))
    )
    assert qr.Qwen38Runner._pd_consumer_defer(producer) is False
