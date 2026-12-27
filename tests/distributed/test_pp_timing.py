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
"""Per-stage forward timing records (`distributed.pp_timing`)."""

import re
import time

from vllm_torchtpu.distributed import pp_timing, pp_wave


class _Fence:
    def synchronize(self):
        time.sleep(0.001)


def test_records_every_forward_in_order(monkeypatch):
    monkeypatch.setattr(pp_wave, "_fence", lambda: _Fence())
    lines = []
    monkeypatch.setattr(
        pp_timing.logger, "info", lambda fmt, *args: lines.append(fmt % args)
    )
    monkeypatch.setattr(pp_timing, "_ACTIVE", None)
    timing = pp_timing.PPForwardTiming(stage=3, interval_s=0.05)
    for rows in (8192, 4096, 2048):
        timing.start()
        timing.end(rows)
    deadline = time.monotonic() + 5
    while not lines and time.monotonic() < deadline:
        time.sleep(0.01)
    assert lines, "no PPTIMING line"
    line = lines[0]
    assert line.startswith("PPTIMING stage=3 t0=")
    recs = re.search(r"recs=(.*)$", line).group(1).split(";")
    parsed = [tuple(float(x) for x in rec.split(":")) for rec in recs]
    assert [int(p[0]) for p in parsed] == [0, 1, 2]
    assert [int(p[3]) for p in parsed] == [8192, 4096, 2048]
    assert all(done >= submit for _, submit, done, _ in parsed)


def test_split_records_marks_and_host_spans(monkeypatch):
    monkeypatch.setattr(pp_wave, "_fence", lambda: _Fence())
    lines = []
    monkeypatch.setattr(
        pp_timing.logger, "info", lambda fmt, *args: lines.append(fmt % args)
    )
    timing = pp_timing.PPForwardTiming(stage=7, interval_s=0.05)
    try:
        timing.start()
        pp_timing.mark("pre")
        timing.end(16384)
        with pp_timing.host_span("hsync"):
            time.sleep(0.01)
        pp_timing.mark("s3pk")
        deadline = time.monotonic() + 5
        while not any(x.startswith("PPSPLIT") for x in lines):
            assert time.monotonic() < deadline, "no PPSPLIT line"
            time.sleep(0.01)
    finally:
        monkeypatch.setattr(pp_timing, "_ACTIVE", None)
    line = next(x for x in lines if x.startswith("PPSPLIT"))
    assert line.startswith("PPSPLIT stage=7 t0=")
    recs = [r.split(":") for r in re.search(r"recs=(.*)$", line).group(1).split(";")]
    assert [(r[0], r[1]) for r in recs] == [("0", "pre"), ("1", "hsync"), ("1", "s3pk")]
    assert float(recs[1][4]) >= 10.0  # the span's host duration
    assert float(recs[0][3]) >= float(recs[0][2])  # fence done after record


def test_split_is_a_noop_off_a_pipeline(monkeypatch):
    monkeypatch.setattr(pp_timing, "_ACTIVE", None)
    pp_timing.mark("pre")
    with pp_timing.host_span("hsync"):
        pass
