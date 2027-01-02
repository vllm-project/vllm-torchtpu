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

from vllm_torchtpu import envs
from vllm_torchtpu.runner import py_sampler


def _busy_leaf(stop):
    while not stop.is_set():
        sum(range(1000))


def _busy_wrapper(stop):
    _busy_leaf(stop)


def test_sampler_attributes_self_and_inclusive_samples(monkeypatch):
    logged = []
    monkeypatch.setattr(
        py_sampler.logger, "info", lambda msg, *a: logged.append(msg % a)
    )
    stop = threading.Event()
    worker = threading.Thread(target=_busy_wrapper, args=(stop,))
    worker.start()
    try:
        py_sampler._run(worker.ident, 0.3, 0.002, rank=0)
    finally:
        stop.set()
        worker.join()
    self_lines = [line for line in logged if " SELF: " in line]
    incl_lines = [line for line in logged if " INCLUSIVE: " in line]
    assert len(self_lines) == 1 and len(incl_lines) == 1
    assert "PYSAMPLER rank=0" in self_lines[0]
    assert "_busy_leaf" in self_lines[0]
    assert "_busy_wrapper" not in self_lines[0]
    assert "_busy_wrapper" in incl_lines[0]


def test_start_samples_calling_thread_after_zero_delay(monkeypatch):
    logged = []
    done = threading.Event()

    def capture(msg, *a):
        line = msg % a
        logged.append(line)
        if " INCLUSIVE: " in line:
            done.set()

    monkeypatch.setattr(py_sampler.logger, "info", capture)
    monkeypatch.setenv("VLLM_TPU_PY_SAMPLER_S", "0.2")
    monkeypatch.setenv("VLLM_TPU_PY_SAMPLER_INTERVAL_MS", "2.0")
    monkeypatch.setenv("VLLM_TPU_PY_SAMPLER_DELAY_S", "0.0")

    def step_thread():
        py_sampler.start(rank=3)
        _busy_wrapper(done)

    t = threading.Thread(target=step_thread)
    t.start()
    try:
        assert done.wait(timeout=5.0), f"sampler did not finish; logged={logged}"
    finally:
        done.set()
        t.join(timeout=5.0)

    incl_lines = [line for line in logged if " INCLUSIVE: " in line]
    assert len(incl_lines) == 1
    assert "PYSAMPLER rank=3" in incl_lines[0]
    assert "_busy_wrapper" in incl_lines[0]


@pytest.mark.parametrize(
    "var_name,bad_value",
    [
        ("VLLM_TPU_PY_SAMPLER_S", "-1"),
        ("VLLM_TPU_PY_SAMPLER_S", "inf"),
        ("VLLM_TPU_PY_SAMPLER_S", "nan"),
        ("VLLM_TPU_PY_SAMPLER_DELAY_S", "-5"),
        ("VLLM_TPU_PY_SAMPLER_DELAY_S", "inf"),
        ("VLLM_TPU_PY_SAMPLER_DELAY_S", "nan"),
        ("VLLM_TPU_PY_SAMPLER_INTERVAL_MS", "0"),
        ("VLLM_TPU_PY_SAMPLER_INTERVAL_MS", "-1"),
        ("VLLM_TPU_PY_SAMPLER_INTERVAL_MS", "inf"),
        ("VLLM_TPU_PY_SAMPLER_INTERVAL_MS", "nan"),
    ],
)
def test_sampler_env_knobs_reject_invalid_values(monkeypatch, var_name, bad_value):
    monkeypatch.setenv(var_name, bad_value)
    with pytest.raises(ValueError, match=var_name):
        getattr(envs, var_name)


def test_sampler_distinguishes_nested_same_named_methods(monkeypatch):
    logged = []
    monkeypatch.setattr(
        py_sampler.logger, "info", lambda msg, *a: logged.append(msg % a)
    )

    class Outer:
        def forward(self, stop):
            Inner().forward(stop)

    class Inner:
        def forward(self, stop):
            while not stop.is_set():
                sum(range(1000))

    stop = threading.Event()
    worker = threading.Thread(target=Outer().forward, args=(stop,))
    worker.start()
    try:
        py_sampler._run(worker.ident, 0.3, 0.002, rank=0)
    finally:
        stop.set()
        worker.join()
    self_lines = [line for line in logged if " SELF: " in line]
    incl_lines = [line for line in logged if " INCLUSIVE: " in line]
    assert len(self_lines) == 1 and len(incl_lines) == 1
    assert "Inner.forward" in self_lines[0]
    assert "Outer.forward" not in self_lines[0]
    assert "Outer.forward" in incl_lines[0]
    assert "Inner.forward" in incl_lines[0]
