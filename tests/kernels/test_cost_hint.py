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
"""TPU_PALLAS_COST_HINT: per-site opt-in measured cost estimates."""

import pytest

pytest.importorskip("jax")

from jax.experimental import pallas as pl  # noqa: E402

from vllm_torchtpu.compilation import cost_hint  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce  # noqa: E402


@pytest.fixture(autouse=True)
def _no_log(monkeypatch):
    monkeypatch.setattr(cost_hint, "_log_once", lambda *a: None)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_PALLAS_COST_HINT", raising=False)
    default = pl.CostEstimate(flops=7, transcendentals=0, bytes_accessed=0)
    for site in cost_hint.SITES:
        assert cost_hint.estimate(site, 64) is None
        assert cost_hint.estimate(site, 64, default) is default


def test_knots_and_interpolation(monkeypatch):
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "attend+dense_moe")
    rate = tp_all_reduce.PEAK_FLOPS_PER_US
    for rows, us in cost_hint.SITES["attend"]:
        assert cost_hint.estimate("attend", rows).flops == int(us * rate)
    assert cost_hint.site_us("attend", 144) == pytest.approx((20.8 + 24.3) / 2)
    # Outside the knots: the end knot's.
    assert cost_hint.site_us("attend", 8192) == cost_hint.SITES["attend"][-1][1]
    assert cost_hint.site_us("attend", 8) == cost_hint.SITES["attend"][0][1]
    assert cost_hint.site_us("dense_moe", 64) == cost_hint.SITES["dense_moe"][0][1]
    assert cost_hint.estimate("scores", 64) is None
    # A replaced estimate keeps its bytes.
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "fold")
    default = pl.CostEstimate(flops=7, transcendentals=0, bytes_accessed=12345)
    est = cost_hint.estimate("fold", 128, default)
    assert est.bytes_accessed == 12345 and est.flops == int(123.6 * rate)


def test_all_and_unknown(monkeypatch):
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "all")
    assert all(cost_hint.estimate(s, 128) is not None for s in cost_hint.SITES)
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "nope")
    with pytest.raises(ValueError):
        cost_hint.estimate("attend", 8)


def test_row_range(monkeypatch):
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "attend")
    monkeypatch.setenv("TPU_PALLAS_COST_HINT_ROWS", "128-256")
    default = pl.CostEstimate(flops=7, transcendentals=0, bytes_accessed=0)
    assert cost_hint.estimate("attend", 96, default) is default
    assert cost_hint.estimate("attend", 512) is None
    assert cost_hint.estimate("attend", 128) is not None
    assert cost_hint.estimate("attend", 256) is not None
    monkeypatch.setenv("TPU_PALLAS_COST_HINT_ROWS", "256-128")
    with pytest.raises(ValueError):
        cost_hint.estimate("attend", 128)
