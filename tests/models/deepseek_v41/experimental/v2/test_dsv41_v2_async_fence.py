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
"""The lookback fence: the next upload waits for the previous one, the event
is recorded after the copy, and a second install keeps one wrapper."""

import torch

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import async_fence
from vllm_torchtpu.runner import tpu_runner


class _Event:
    def __init__(self, log):
        self.log = log
        self.id = sum(1 for entry in log if entry[0] == "new")
        log.append(("new", self.id))

    def record(self):
        self.log.append(("record", self.id))

    def synchronize(self):
        self.log.append(("synchronize", self.id))


def test_fence_orders_uploads_and_installs_once(monkeypatch):
    log = []

    class Runner:
        def _prepare_lookback_token_ids(self, num_reqs):
            log.append(("upload", num_reqs))
            return torch.full((num_reqs,), num_reqs)

    original = Runner._prepare_lookback_token_ids
    monkeypatch.setattr(tpu_runner, "TPUModelRunner", Runner)
    monkeypatch.setattr(torch.tpu, "Event", lambda: _Event(log), raising=False)

    async_fence.install_lookback_fence()
    wrapped = Runner._prepare_lookback_token_ids
    assert wrapped is not original
    async_fence.install_lookback_fence()
    assert Runner._prepare_lookback_token_ids is wrapped

    runner = Runner()
    assert runner._prepare_lookback_token_ids(2).tolist() == [2, 2]
    assert runner._prepare_lookback_token_ids(3).tolist() == [3, 3, 3]
    assert log == [
        ("upload", 2),
        ("new", 0),
        ("record", 0),
        ("synchronize", 0),
        ("upload", 3),
        ("new", 1),
        ("record", 1),
    ]
