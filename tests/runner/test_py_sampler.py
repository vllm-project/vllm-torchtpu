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

from vllm_torchtpu.runner import py_sampler


def _busy_leaf(stop):
    while not stop.is_set():
        sum(range(1000))


def test_sampler_attributes_samples_to_the_busy_function(monkeypatch):
    logged = []
    monkeypatch.setattr(
        py_sampler.logger, "info", lambda msg, *a: logged.append(msg % a)
    )
    stop = threading.Event()
    worker = threading.Thread(target=_busy_leaf, args=(stop,))
    worker.start()
    try:
        py_sampler._run(worker.ident, 0.3, 0.002, rank=0)
    finally:
        stop.set()
        worker.join()
    text = "\n".join(logged)
    assert "PYSAMPLER rank=0" in text and "_busy_leaf" in text


@pytest.mark.parametrize(
    "interval_ms,delay_s",
    [(0.0, 0.0), (-1.0, 0.0), (1.0, -5.0)],
)
def test_start_rejects_invalid_interval_or_delay(monkeypatch, interval_ms, delay_s):
    monkeypatch.setattr(py_sampler.envs, "VLLM_TPU_PY_SAMPLER_S", 10.0)
    monkeypatch.setattr(py_sampler.envs, "VLLM_TPU_PY_SAMPLER_INTERVAL_MS", interval_ms)
    monkeypatch.setattr(py_sampler.envs, "VLLM_TPU_PY_SAMPLER_DELAY_S", delay_s)
    with pytest.raises(ValueError):
        py_sampler.start(rank=0)
