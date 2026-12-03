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
"""TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS: the flat all-reduce kernel's cost
estimate (a scheduling hint: the traced kernel is otherwise the same)."""

import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier  # noqa: E402


def _pallas_eqn(estimate: bool, rows: int = 24):
    call = flat._call(8, rows, 6144, estimate)
    jaxpr = jax.make_jaxpr(call)(
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((rows, 6144), jnp.bfloat16),
    )
    (eqn,) = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "pallas_call"]
    return eqn


def test_cost_estimate_matches_hier_model():
    for rows in (8, 24, 48):
        view = rows * 6144 * 2
        assert flat.cost_estimate(view).flops == hier._cost_estimate(view).flops
    us = flat.cost_estimate(24 * 6144 * 2).flops / flat._PEAK_FLOPS_PER_US
    assert 11 < us < 13  # 24 rows: ~12 us, as measured (module docstring)


def test_estimate_changes_only_the_cost():
    plain, est = _pallas_eqn(False), _pallas_eqn(True)
    assert plain.params["cost_estimate"] is None
    assert est.params["cost_estimate"].flops == flat.cost_estimate(24 * 6144 * 2).flops
    keep = [k for k in plain.params if k != "cost_estimate"]
    for k in keep:
        assert str(plain.params[k]) == str(est.params[k]), k


def test_all_reduce_threshold(monkeypatch):
    seen = []
    real = flat._call

    def spy(n, m, h, estimate=False):
        seen.append((m, estimate))
        return real(n, m, h, estimate)

    monkeypatch.setattr(flat, "_call", spy)
    rank = jnp.zeros((1,), jnp.int32)
    for rows, min_rows in ((16, 24), (24, 24), (24, 0), (32, 24)):
        jax.make_jaxpr(
            lambda x: flat.all_reduce(x, rank, 8, direct_rows=8, cost_min_rows=min_rows)
        )(jax.ShapeDtypeStruct((rows, 6144), jnp.bfloat16))
    assert seen == [(16, False), (24, True), (24, False), (32, True)]


def test_body_reads_the_flag(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    seen = []
    monkeypatch.setattr(
        par.kernel, "all_reduce", lambda x, rank, n, d, c=0: seen.append(c) or x
    )
    body = par._body(8, 1 << 30, "x", direct_rows=8)
    x = jnp.zeros((24, 6144), jnp.bfloat16)
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS", raising=False)
    body(x, jnp.zeros((1,), jnp.int32))
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS", "24")
    body(x, jnp.zeros((1,), jnp.int32))
    assert seen == [0, 24]
