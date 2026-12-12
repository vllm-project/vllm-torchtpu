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
"""moe_route_select (interpret mode) against the chain it replaces: the
biased top-k kernel, renorm, padding mask, skip-padded ids, replica moves."""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels import moe_replica_assign as mra  # noqa: E402
from vllm_torchtpu.kernels import moe_route_select as mrs  # noqa: E402
from vllm_torchtpu.kernels.router_topk import select_values  # noqa: E402

EP, LOCAL, REDUNDANT, TOPK, SCALE = 8, 16, 2, 4, 2.0
SLOTS = LOCAL + REDUNDANT
KW = dict(topk=TOPK, scale=SCALE, ep=EP, local=LOCAL, slots=SLOTS)


def _chain(scores, bias, padding, moves):
    w, ids = select_values(scores + bias[None, :], scores, TOPK, interpret=True)
    w = w / jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), 1e-20)
    w = (w * SCALE).astype(jnp.bfloat16)
    w = jnp.where(padding[:, None] != 0, jnp.zeros_like(w), w)
    ids = jnp.where(w != 0, ids, -1)
    phys = mra.replica_moves(
        ids,
        moves,
        num_experts=EP * LOCAL,
        ep=EP,
        local=LOCAL,
        slots=SLOTS,
        interpret=True,
    )
    return w, phys


def _moves(rng):
    rep, phys = [], []
    for r in range(EP):
        for j in range(REDUNDANT):
            e = int(rng.integers(0, EP * LOCAL))
            while e // LOCAL == r:
                e = int(rng.integers(0, EP * LOCAL))
            rep.append(e)
            phys.append(r * SLOTS + LOCAL + j)
    return jnp.asarray(mra.moves_table(rep, phys, EP, REDUNDANT), jnp.int32)


def _inputs(t, seed, *, hot=0.0, pad_rows=0, ties=False):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1, (t, EP * LOCAL)).astype(np.float32)
    logits[:, rng.choice(EP * LOCAL, 8, replace=False)] += hot
    scores = jax.nn.sigmoid(jnp.asarray(logits))
    if ties:  # equal biased scores: the lowest id must win
        scores = jnp.round(scores * 8) / 8
    bias = jnp.asarray(rng.normal(0, 0.05, EP * LOCAL).astype(np.float32))
    if ties:
        bias = jnp.zeros_like(bias)
    padding = (jnp.arange(t) >= t - pad_rows).astype(jnp.int32)
    return scores, bias, padding, _moves(rng)


def _assert_same(w0, p0, w1, p1):
    bits = [np.asarray(w).view(np.uint16) for w in (w1, w0)]
    np.testing.assert_array_equal(*bits)
    np.testing.assert_array_equal(np.asarray(p1), np.asarray(p0))


@pytest.mark.parametrize("t", [8, 16, 48, 128, 192, 320, 512])
@pytest.mark.parametrize("hot", [0.0, 2.0])
def test_matches_chain(t, hot):
    args = _inputs(t, t + int(hot), hot=hot, pad_rows=min(5, t // 4))
    w0, p0 = _chain(*args)
    w1, p1 = mrs.route_select(*args, interpret=True, **KW)
    _assert_same(w0, p0, w1, p1)


def test_moves_and_ties_exercised():
    args = _inputs(192, 3, hot=3.0, pad_rows=7, ties=True)
    w0, p0 = _chain(*args)
    w1, p1 = mrs.route_select(*args, interpret=True, **KW)
    moved = (np.asarray(p0) >= 0) & (np.asarray(p0) % SLOTS >= LOCAL)
    assert moved.any(), "no route took a replica copy: the walk is untested"
    assert (np.asarray(p0)[-7:] == -1).all()
    _assert_same(w0, p0, w1, p1)


def test_supported():
    assert mrs.supported(192, 128, 4)
    assert not mrs.supported(192, 128, 8)
    assert not mrs.supported(1024, 128, 4)
    assert not mrs.supported(12, 128, 4)
    assert not mrs.supported(192, 256, 4)
