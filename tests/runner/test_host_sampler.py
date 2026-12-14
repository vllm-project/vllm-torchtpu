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
"""TPU_HOST_PYSAMPLE: parse, off by default, sampling a busy thread, report."""

import time
from collections import Counter

import pytest

from vllm_torchtpu.runner import host_sampler as hs


def test_parse():
    assert hs.parse("") is None
    assert hs.parse("  ") is None
    assert hs.parse("60000:60:250:120000") == hs.SampleConfig(
        60000, 60.0, 250.0, 120000
    )
    assert hs.parse("5:1.5:100") == hs.SampleConfig(5, 1.5, 100.0, 0)
    for bad in ("1:2", "1:2:3:4:5", "a:1:1", "1:0:100", "1:1:0", "-1:1:1"):
        with pytest.raises(ValueError):
            hs.parse(bad)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_HOST_PYSAMPLE", raising=False)

    class Runner:
        def execute_model(self):
            return 1

    r = Runner()
    assert hs.install(r, enabled=True) is None
    assert "execute_model" not in r.__dict__


def test_install_only_on_enabled_rank(monkeypatch):
    monkeypatch.setenv("TPU_HOST_PYSAMPLE", "1:1:100")

    class Runner:
        def execute_model(self, x):
            return x + 1

        def sample_tokens(self, g):
            return g

    assert hs.install(Runner(), enabled=False) is None
    r = Runner()
    s = hs.install(r, enabled=True)
    assert s is not None and r.execute_model(1) == 2 and r.sample_tokens(3) == 3


def _hot_whole(deadline):
    x = 0
    while time.perf_counter() < deadline:
        x += 1
    return x


def _hot_split(deadline):
    while time.perf_counter() < deadline:
        time.sleep(0.0005)


def test_samples_busy_thread_with_tags(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("TPU_LOG_DIR", str(tmp_path))
    s = hs.HostSampler(hs.SampleConfig(2, 0.6, 400.0, 0), name="test")

    def execute_model(i):
        whole = i % 2 == 0
        s.tag_bucket(8 if whole else 16, spec=True)
        if whole:
            s.tag_path("whole")
            _hot_whole(time.perf_counter() + 0.01)
        else:
            _hot_split(time.perf_counter() + 0.01)

    em = s.wrap("execute_model", execute_model, True)
    i = 0
    t_end = time.perf_counter() + 0.8
    while time.perf_counter() < t_end or s._active:
        em(i)
        i += 1
    s._thread.join(timeout=5)
    assert not s._active and s._windows == 1
    # No repeat: no second window.
    for _ in range(5):
        em(i)
        i += 1
    assert not s._active and s._windows == 1

    out = list(tmp_path.glob("host_pysample_test_*.collapsed"))
    assert len(out) == 1
    text = out[0].read_text()
    assert "tag_8_whole;" in text and "_hot_whole" in text
    assert "tag_16_split;" in text and "_hot_split" in text
    for line in text.splitlines():
        root, count = line.rsplit(" ", 1)
        assert int(count) > 0
        if "_hot_whole" in root:
            assert root.startswith("tag_8_whole;")
    # Histograms were recorded per tag.
    assert len(s._hists[(8, "whole")]["execute_model"]) > 5
    assert len(s._hists[(16, "split")]["period"]) > 5


def test_repeat_window_schedule():
    s = hs.HostSampler(hs.SampleConfig(3, 0.05, 200.0, 10), name="rep")
    em = s.wrap("execute_model", lambda: time.sleep(0.002), True)
    for _ in range(200):
        em()
        if s._windows >= 2:
            break
    if s._thread is not None:
        s._thread.join(timeout=5)
    assert s._windows >= 2


def test_format_report():
    stack_a = ("a.py:main:1", "b.py:loop:2", "c.py:wait:3")
    stack_b = ("a.py:main:1", "b.py:loop:5")
    samples = {(8, "whole"): Counter({stack_a: 3, stack_b: 1})}
    hists = {(8, "whole"): {"period": [0.006, 0.006, 0.007]}}
    lines = hs.format_report(samples, hists)
    assert lines[0].startswith("HOST_PYSAMPLE tag=(8, 'whole') samples=4 period[n=3")
    joined = "\n".join(lines)
    assert "self= 75.0% cum= 75.0% c.py:wait" in joined
    assert "self=  0.0% cum=100.0% a.py:main" in joined
    assert "self= 25.0% cum=100.0% b.py:loop" in joined
    assert "stack  75.0% ...;a.py:main:1;b.py:loop:2;c.py:wait:3" in joined
