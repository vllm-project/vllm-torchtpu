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
"""TPU_PALLAS_COST_HINT: per-site opt-in cost estimates for decode calls."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels import cost_hint, router_topk


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_PALLAS_COST_HINT", raising=False)
    for site in cost_hint.SITES:
        assert cost_hint.estimate(site, 8) is None


def test_sites_and_duration(monkeypatch):
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "fused,scores:4")
    est = cost_hint.estimate("fused", 8)
    a, b = cost_hint.SITES["fused"]
    assert est.flops == int((a + b * 8) * cost_hint._PEAK_FLOPS_PER_US)
    assert cost_hint.estimate("scores", 24).flops == int(4 * cost_hint._PEAK_FLOPS_PER_US)
    assert cost_hint.estimate("cands", 8) is None
    # Longer calls state more time.
    assert cost_hint.estimate("fused", 40).flops > est.flops


def test_all_and_row_cap(monkeypatch):
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "all")
    monkeypatch.setenv("TPU_PALLAS_COST_HINT_MAX_ROWS", "48")
    assert all(cost_hint.estimate(s, 48) is not None for s in cost_hint.SITES)
    assert all(cost_hint.estimate(s, 64) is None for s in cost_hint.SITES)


def test_unknown_site(monkeypatch):
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", "nope")
    with pytest.raises(ValueError):
        cost_hint.estimate("fused", 8)


@pytest.mark.parametrize("spec", ["", "router"])
def test_router_values_passes_estimate_and_same_result(monkeypatch, spec):
    monkeypatch.setenv("TPU_PALLAS_COST_HINT", spec)
    seen = {}
    real = pl.pallas_call

    def spy(*a, **kw):
        seen["cost_estimate"] = kw.get("cost_estimate")
        return real(*a, **kw)

    monkeypatch.setattr(router_topk.pl, "pallas_call", spy)
    rng = np.random.default_rng(0)
    scores = jnp.asarray(rng.standard_normal((16, 128)), jnp.float32)
    values = jnp.asarray(rng.standard_normal((16, 128)), jnp.float32)
    w, i = router_topk.select_values(scores, values, 8, interpret=True)
    assert (seen["cost_estimate"] is not None) == bool(spec)
    ref_i = jnp.argsort(-scores, axis=1)[:, :8]
    np.testing.assert_array_equal(np.asarray(i), np.asarray(ref_i))
    np.testing.assert_array_equal(
        np.asarray(w), np.asarray(jnp.take_along_axis(values, ref_i, axis=1))
    )
