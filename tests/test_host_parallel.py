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

import threading

import pytest
from vllm.utils import torch_utils

from vllm_torchtpu import host_parallel


@pytest.mark.parametrize("cap, cpus, want", [(8, 3, 3), (2, 3, 2), (16, 224, 16)])
def test_threads_stay_within_usable_cpus(monkeypatch, cap, cpus, want):
    """The count follows the CPU quota, not the host's CPU count."""
    monkeypatch.setattr(torch_utils, "available_cpu_count", lambda: cpus)
    assert host_parallel.threads(cap) == want


def test_run_all_raises_after_every_task_finishes():
    """A failing task surfaces only once the others are done writing."""
    release, done = threading.Event(), []

    def fail():
        release.set()
        raise ValueError("boom")

    def slow(i):
        release.wait()
        threading.Event().wait(0.05)
        done.append(i)

    with pytest.raises(ValueError, match="boom"):
        host_parallel.run_all([fail, *(lambda i=i: slow(i) for i in range(3))])
    assert sorted(done) == [0, 1, 2]
