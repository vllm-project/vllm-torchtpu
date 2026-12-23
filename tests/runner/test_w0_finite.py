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
"""q38 W0: the FINITE line of a shadow step (runner/w0_step.py
``_log_finite``, runner/w0_check.py ``finite_line``).

Every shadow step logs, on every rank and before the watch's drain (whose
all-rows-non-finite refusal raises under strict), the live rows holding a
non-finite value in the entry streams both sides take, on stock's side and
on the program's (its mixed rows, streams and ex.fin flags), the side they
sit on, and two inputs as they stood before the dry run: page 0's e4m3fn NaN
codes and the first GDN span's non-finite words by region. The shadow step
runs on CPU through test_w0_shadow.py's fixture (fake program and stock)."""

import numpy as np
import pytest
import torch

from tests.runner.test_w0_shadow import PAGES_OK, REGIONS, Fixture, T, W, _run, _w0
from vllm_torchtpu.runner import w0_check, w0_step
from vllm_torchtpu.runner.w0_check import Schedule

LIVE = 3


@pytest.fixture
def cpu(monkeypatch):
    """test_w0_shadow.py's ``cpu``: no device sync, tight region bounds."""
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        w0_step.w0_check, "region_bounds", lambda regions: (1e-6,) * len(regions)
    )
    return fc


def _finite_lines(monkeypatch):
    got = []
    info = w0_step.logger.info

    def spy(fmt, *a):
        if fmt.startswith("q38 W0 FINITE"):
            got.append(fmt % a)
        return info(fmt, *a)

    monkeypatch.setattr(w0_step.logger, "info", spy)
    return got


def _nan_rows(t: torch.Tensor, rows) -> torch.Tensor:
    t = t.clone()
    t[list(rows)] = float("nan")
    return t


def _layers(program: int, stock: int) -> str:
    """The line's GDN-layer clause with ``program`` and ``stock`` layers
    non-finite, the first of each being the fixture's first GDN layer."""

    def side(n: int) -> str:
        return f"{n} of 2" + (" (first g1)" if n else "")

    return (
        "GDN layers whose written state is non-finite: on the program's side "
        f"{side(program)}, on stock's alone {side(stock)}"
    )


def _expected_tail(f: Fixture) -> str:
    """The line's page-0 and GDN-span clauses from the fixture's starting
    pool, read independently of w0_check."""
    p0 = f.pool0[0].numpy().reshape(-1).view(np.uint8)
    nan_codes = int(((p0 & 0x7F) == 0x7F).sum())
    span = f.pool0[PAGES_OK[0][0]].numpy().view(np.float32)
    words = [int((~np.isfinite(span[lo:hi])).sum()) for lo, hi in REGIONS]
    by_region = ", ".join(f"r{i} {n}" for i, n in enumerate(words))
    return (
        f"before the dry run, page 0 holds {nan_codes} e4m3fn NaN codes "
        f"(0x7F/0xFF) in {p0.size} bytes, the first GDN span (the program's first "
        f"GDN layer, request 0) non-finite f32 words by region: {by_region}"
    )


def test_finite_line_counts_each_side_and_reads_the_side():
    rows = 8
    ok = np.zeros((10, 3), np.float32)
    bad = ok.copy()
    bad[[1, 2, 3, 6]] = np.nan
    bad[9] = np.inf  # past the live rows: not counted
    text, reading = w0_check.finite_line(
        [
            ("entry streams", ok),
            ("stock mixed", ok),
            ("stock streams", ok),
            ("program mixed", bad),
            ("program streams", ok),
        ],
        np.array([1, 2, 3, 6]),
        rows,
    )
    assert text == (
        "entry streams 0, stock mixed 0, stock streams 0, program mixed 4 (rows "
        "1-3, 6), program streams 0, program ex.fin 4 (rows 1-3, 6) of 8 live rows "
        "non-finite"
    )
    assert reading == "program only"
    assert w0_check.finite_reading(0, 0, 0) == "neither"
    assert w0_check.finite_reading(0, 3, 3) == "both"
    assert w0_check.finite_reading(0, 3, 0) == "stock only"
    assert w0_check.finite_reading(2, 3, 3) == "entry streams"
    # The flags alone make the program's side non-finite (Compare's experts
    # select non-finite values out of the rows they pass on).
    _, reading = w0_check.finite_line([("stock mixed", ok)], np.array([0]), rows)
    assert reading == "program only"
    # No rowfinite output: no ex.fin clause.
    text, _ = w0_check.finite_line([("stock mixed", ok)], None, rows)
    assert text == "stock mixed 0 of 8 live rows non-finite"


def test_e4m3_nan_codes_and_nonfinite_words():
    b = np.zeros(16, np.uint8)
    b[[0, 5, 7]] = [0x7F, 0xFF, 0x7E]  # 0x7E is e4m3fn's largest finite code
    assert w0_check.e4m3_nan_codes(b.view(np.int32).reshape(2, 2)) == 2
    span = np.zeros((4, 2), np.float32)
    span[0, 1] = np.nan
    span[3, 0] = -np.inf
    assert w0_check.nonfinite_words(span.view(np.int32), [(0, 2), (2, 4)]) == [1, 1]


def test_shadow_step_logs_the_program_side_alone_non_finite(monkeypatch, cpu):
    """Request 1's rows non-finite in the program's mixed rows and streams,
    stock finite: the line names the rows and reads "program only"."""
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule())
    step = f.step

    def nan_program(*a, **k):
        mixed, streams, x, sel, word = step(*a, **k)
        return _nan_rows(mixed, range(W, 2 * W)), _nan_rows(streams, [W]), x, sel, word

    w._step = nan_program
    lines = _finite_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    assert lines == [
        (
            f"q38 W0 FINITE (serving, shadow 1, program step 1, rank 0, live {LIVE}): "
            "entry streams 0, stock mixed 0, stock streams 0, program mixed 4 (rows "
            f"4-7), program streams 1 (rows 4) of {LIVE * W} live rows non-finite; "
            f"reading: program only; {_layers(0, 0)}; {_expected_tail(f)}"
        )
    ]


def test_shadow_step_logs_both_sides_and_the_entry_streams(monkeypatch, cpu):
    """A non-finite entry row reaches both sides (reading "entry streams");
    stock and program non-finite on finite entry rows read "both"; a finite
    step reads "neither"."""
    f = Fixture(PAGES_OK, live=LIVE)
    f.x = _nan_rows(f.x, [2 * W])
    w = _w0(f, Schedule())
    lines = _finite_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = lines
    assert "entry streams 1 (rows 8), stock mixed 1 (rows 8)" in line
    assert "program mixed 1 (rows 8)" in line
    # Request 2's entry row is the fake layers' input: both sides write a
    # non-finite state in both GDN layers, which counts on the program's side.
    assert f"reading: entry streams; {_layers(2, 0)};" in line

    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule())
    step, stock = f.step, f.stock

    def nan_step(*a, **k):
        mixed, *rest = step(*a, **k)
        return (_nan_rows(mixed, range(LIVE * W)), *rest)

    def nan_stock(*a, **k):
        mixed, streams = stock(*a, **k)
        return _nan_rows(mixed, range(LIVE * W)), streams

    w._step, w.stock_model = nan_step, nan_stock
    lines = _finite_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = lines
    assert f"stock mixed {LIVE * W} (rows 0-{LIVE * W - 1})" in line
    assert f"reading: both; {_layers(0, 0)};" in line

    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule())
    lines = _finite_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = lines
    assert (
        f"program streams 0 of {LIVE * W} live rows non-finite; reading: neither; "
        f"{_layers(0, 0)};"
    ) in line


def test_gdn_layers_nonfinite_reads_each_side_from_the_compare_stats():
    """Per (layer, request) span, lanes 4r and 4r + 1 of the compare stats
    are region r's max |stock - program| and max |program| (inf where
    non-finite); pad requests' spans are not read."""
    layers, requests, regions = 3, 4, 2
    s = np.zeros((16, 128), np.float32)

    def at(layer, req, lane, v):
        s[layer * requests + req, lane] = v

    at(1, 0, 4 * 1 + 1, np.inf)  # program non-finite at layer 1, request 0
    at(1, 0, 4 * 1, np.inf)
    at(2, 1, 0, np.inf)  # stock alone non-finite at layer 2
    at(0, 3, 1, np.inf)  # a pad request (live 3): not read
    got = w0_check.gdn_layers_nonfinite(s, layers, requests, 3, regions)
    assert got == ([1], [2])
    assert w0_check.gdn_layers_nonfinite(s, layers, requests, 4, regions) == (
        [0, 1],
        [2],
    )


def test_shadow_step_names_the_first_gdn_layer_stock_alone_wrote_non_finite(
    monkeypatch, cpu
):
    """Stock fed a non-finite row of request 1 writes non-finite state in
    both GDN layers while the program's stays finite: on stock's alone, 2 of
    2, and the rows read "stock only"."""
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule())
    stock = f.stock

    def nan_stock(x, *a, **k):
        return stock(_nan_rows(x, [W]), *a, **k)

    w.stock_model = nan_stock
    lines = _finite_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = lines
    assert "stock mixed 1 (rows 4), stock streams 1 (rows 4)" in line
    assert f"reading: stock only; {_layers(0, 2)};" in line


def test_shadow_step_counts_page0_nan_codes_and_the_first_gdn_span(monkeypatch, cpu):
    """Page 0 and request 0's first GDN page as they stood before the dry run:
    planted NaN codes on page 0 and a NaN word in each region of the span are
    counted (the fake program writes that page; the count is the read side)."""
    f = Fixture(PAGES_OK, live=LIVE)
    p0 = f.pool0[0].numpy().reshape(-1).view(np.uint8).copy()
    p0[:40] = 0xFF
    f.pool0[0] = torch.from_numpy(p0.view(np.int32).reshape(f.pool0[0].shape))
    span = f.pool0[PAGES_OK[0][0]].numpy().view(np.float32).copy()
    for lo, _ in REGIONS:
        span[lo, 3] = np.nan
    f.pool0[PAGES_OK[0][0]] = torch.from_numpy(span.view(np.int32))
    f.pool.copy_(f.pool0)
    w = _w0(f, Schedule())
    lines = _finite_lines(monkeypatch)
    _run(f, w, monkeypatch, cpu)
    (line,) = lines
    tail = _expected_tail(f)
    # Both sides read and write the planted page: the program's side holds it.
    assert line.endswith(f"{_layers(1, 0)}; {tail}")
    nan_codes = int(tail.split("page 0 holds ")[1].split(" ")[0])
    assert nan_codes >= 40
    assert "r0 1, r1 1, r2 1" in tail


def test_the_line_is_logged_before_a_strict_refusal_raises(monkeypatch, cpu):
    """Every live row flagged in ex.fin: the drain refuses under strict and
    raises, and the FINITE line (with stock's side) is already logged."""
    f = Fixture(PAGES_OK, live=LIVE)
    w = _w0(f, Schedule(strict=1))
    w.other_roles = ["rowfinite"]
    step = f.step
    fin = np.zeros((T, 128), np.int32)
    fin[: LIVE * W, 0] = 1

    def flagged(*a, **k):
        *outs, _ = step(*a, **k)
        return (*outs, torch.from_numpy(fin))

    w._step = flagged
    lines = _finite_lines(monkeypatch)
    d_req = tuple(f"r{j}" for j in range(LIVE))
    real_pending = w0_step.Pending

    def pending(*a, **k):
        p = real_pending(*a, **k)
        p.req_ids = d_req
        return p

    monkeypatch.setattr(w0_step, "Pending", pending)
    with pytest.raises(RuntimeError, match="refusal all_rows_nonfinite"):
        _run(f, w, monkeypatch, cpu)
    (line,) = lines
    assert (
        f"stock mixed 0, stock streams 0, program mixed 0, program streams 0, "
        f"program ex.fin {LIVE * W} (rows 0-{LIVE * W - 1}) of {LIVE * W} live rows "
        "non-finite; reading: program only;"
    ) in line
