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
estimate on the target's calls of at least that many rows (a scheduling
hint: the traced kernel is otherwise the same)."""

import functools

import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402


def _pallas_eqn(estimate: bool, rows: int = 24):
    call = flat._call(8, rows, 6144, estimate)
    jaxpr = jax.make_jaxpr(call)(
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((rows, 6144), jnp.bfloat16),
    )
    (eqn,) = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "pallas_call"]
    return eqn


def test_cost_estimate_at_24_rows():
    us = flat.cost_estimate(24 * 6144 * 2).flops / flat.PEAK_FLOPS_PER_US
    assert 11 < us < 13  # 24 rows: ~12 us, as measured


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
        fn = functools.partial(
            flat.all_reduce, rank=rank, n=8, direct_rows=8, cost_min_rows=min_rows
        )
        jax.make_jaxpr(fn)(jax.ShapeDtypeStruct((rows, 6144), jnp.bfloat16))
    assert seen == [(16, False), (24, True), (24, False), (32, True)]


@pytest.mark.parametrize("estimate", [False, True])
def test_body_reads_the_flag(monkeypatch, estimate):
    """The flat call carries the estimate from COST_MIN_ROWS rows on (or
    always, with the op's own ``estimate``, e.g. the draft op); unset: the
    op's ``estimate`` alone, the call of the off path."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    seen = []
    monkeypatch.setattr(
        par.kernel, "all_reduce", lambda x, rank, n, d, e=False: seen.append(e) or x
    )
    body = par._body(8, 1 << 30, "x", direct_rows=8, estimate=estimate)
    rank = jnp.zeros((1,), jnp.int32)
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS", raising=False)
    for rows in (16, 24):
        body(jnp.zeros((rows, 6144), jnp.bfloat16), rank)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS", "24")
    for rows in (16, 24, 32):
        body(jnp.zeros((rows, 6144), jnp.bfloat16), rank)
    if estimate:
        assert seen == [True] * 5
    else:
        assert seen == [False, False, False, True, True]
    assert all(type(e) is bool for e in seen)
