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
"""TPU_TP_PALLAS_ALL_REDUCE_COST_ESTIMATE_ROWS: the target op's flat and RH
kernel calls carry a cost estimate exactly at the listed row counts."""

import numpy as np
import pytest

par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")

HIDDEN, N = 6144, 8
# The served decode routing: flat at 16 rows, two-level at 32/48, RH from 64.
ROWS = [16, 32, 48, 64, 96, 128, 256, 480, 512]


def _estimates(monkeypatch, body, rows):
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce",
                        lambda x, r, n, d=0, e=False: calls.append(("flat", e)) or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d, m: calls.append(("hier", None)) or x)
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, mode, parts, e=False, g=None, xc=False:
                        calls.append(("rh", e)) or x)
    body(np.zeros((rows, HIDDEN), np.float32), None)
    return calls


def _body(spec):
    return par._body(N, 589824, "x", direct_rows=16, hier_rows=64, hier_tab=object(),
                     hier_min_rows=32, rh_tab=object(), rh_min_rows=64, rh_max_rows=512,
                     rh_mode="bf16", estimate_rows=par.row_ranges(spec))


@pytest.mark.parametrize("rows", ROWS)
def test_estimate_only_at_listed_rows(monkeypatch, rows):
    spec = "16-16,64-128;480-"
    (kind, est), = _estimates(monkeypatch, _body(spec), rows)
    if kind != "hier":
        assert est == par.rows_in(par.row_ranges(spec), rows)
    assert (kind, est) == {16: ("flat", True), 64: ("rh", True), 96: ("rh", True),
                           256: ("rh", False), 512: ("rh", True)}.get(rows, (kind, est))


@pytest.mark.parametrize("rows", ROWS)
def test_default_states_none(monkeypatch, rows):
    (kind, est), = _estimates(monkeypatch, _body(""), rows)
    assert kind == "hier" or est is False


def test_row_ranges():
    def holds(spec, rows):
        return par.rows_in(par.row_ranges(spec), rows)

    assert par.row_ranges("") == () and not holds("", 16)
    assert holds("16", 16) and not holds("16", 17)
    assert holds("64-", 4096) and holds("-32", 16)
    assert holds(" 16-16 ; 96-128", 128) and not holds("16-16,96-128", 64)
    with pytest.raises(ValueError, match="COST_ESTIMATE_ROWS"):
        par.row_ranges("16..32")
