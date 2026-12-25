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
"""The routing and fused expert MLP of the decode one-hot ring path in one call
give the bits of the routing call followed by gmm_v2's fused down GMM."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.kernels.moe_ring_onehot_mlp import (
    onehot_mlp_applies,
    ring_replica_onehot_mlp_from_scores,
)
from vllm_torchtpu.kernels.moe_ring_placement import (
    ring_replica_onehot_routing_from_scores,
)

GROUPS, PER_GROUP, REPLICAS = 4, 32, 16
HIDDEN, INTER = 512, 384
ACT, SCALE = "situ:4.0:25.0", 8.0


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


def _inputs(tokens, seed=0, inter=INTER, partner=0):
    """Skewed router scores over the ring's experts and one group's FP8
    weights (its experts, then the previous group's replicated ones, then
    with ``partner`` a partner replica) with one power-of-two scale per
    output channel."""
    rng = np.random.default_rng(seed)
    experts, local = GROUPS * PER_GROUP, PER_GROUP + REPLICAS + partner
    popularity = rng.dirichlet(np.full(experts, 0.3))
    scores = rng.random((tokens, experts)) * popularity
    choice = scores + rng.normal(scale=1e-3, size=(tokens, experts))
    keys = jax.random.split(jax.random.key(seed), 5)

    def weights(key, shape):
        return (jax.random.normal(key, shape) * 4).astype(jnp.float8_e4m3fn)

    def channel_scales(key, n):
        return jnp.exp2(jax.random.randint(key, (local, 1, 1, n), -8, -5)).astype(
            jnp.float32
        )

    return dict(
        choice=jnp.asarray(choice, jnp.float32),
        scores=jnp.asarray(scores, jnp.float32),
        hidden_states=jax.random.normal(keys[0], (tokens, HIDDEN), jnp.bfloat16),
        w1=weights(keys[1], (local, HIDDEN, 2 * inter)),
        w1_scale=channel_scales(keys[2], 2 * inter),
        w2=weights(keys[3], (local, inter, HIDDEN)),
        w2_scale=channel_scales(keys[4], HIDDEN),
    )


def _two_calls(x, group, valid, partner=0):
    """The chain the fused call replaces: the routing call, then gmm_v2 with
    the down GMM fused (``fused_moe_gmm._routed_gmm``'s decode branch)."""
    sizes, rows, combine, computed = ring_replica_onehot_routing_from_scores(
        x["choice"],
        x["scores"],
        x["hidden_states"],
        jnp.int32(group * PER_GROUP),
        topk=8,
        scale=SCALE,
        weights_dtype=jnp.bfloat16,
        num_groups=GROUPS,
        experts_per_group=PER_GROUP,
        replicas=REPLICAS,
        partner=partner,
        valid_tokens=valid,
    )
    out = gmm_v2(
        rows,
        x["w1"],
        sizes,
        rhs_scale=x["w1_scale"],
        group_offset=jnp.int32(0),
        maybe_quantize_lhs=False,
        zero_initialize=False,
        fuse_act=ACT,
        down_rhs=x["w2"],
        down_rhs_scale=x["w2_scale"],
        down_preferred_element_type=jnp.bfloat16,
    )
    return combine, computed, out


def _one_call(x, group, valid, partner=0):
    return ring_replica_onehot_mlp_from_scores(
        x["choice"],
        x["scores"],
        x["hidden_states"],
        jnp.int32(group * PER_GROUP),
        x["w1"],
        x["w1_scale"],
        x["w2"],
        x["w2_scale"],
        topk=8,
        scale=SCALE,
        activation=ACT,
        num_groups=GROUPS,
        replicas=REPLICAS,
        partner=partner,
        valid_tokens=valid,
    )


def _bits(combine, computed, rows):
    """The outputs a consumer reads: rows past the computed prefix are left
    unwritten by both paths."""
    computed = np.asarray(computed)
    rows = np.array(rows.astype(jnp.float32))
    rows[computed == 0] = 0
    return np.asarray(combine.astype(jnp.float32)), computed, rows


@pytest.mark.tpu_test
@pytest.mark.parametrize("partner", [0, 1])
@pytest.mark.parametrize(
    ("tokens", "valid"), [(4, 3), (8, 5), (16, 16), (16, None), (32, 25)]
)
def test_one_call_is_the_routing_and_gmm_chain_bit_for_bit(tokens, valid, partner):
    _require_tpu()
    x = _inputs(tokens, seed=tokens, partner=partner)
    assert onehot_mlp_applies(
        tokens, 8, jnp.bfloat16, x["w1"], x["w1_scale"], x["w2"], x["w2_scale"], ACT
    )
    count = None if valid is None else jnp.array([valid], jnp.int32)
    for group in range(GROUPS):
        want = _bits(*_two_calls(x, group, count, partner))
        got = _bits(*_one_call(x, group, count, partner))
        assert want[1].sum() > 0 and np.isfinite(want[2]).all()
        for g, w in zip(got, want):
            np.testing.assert_array_equal(g, w)


@pytest.mark.tpu_test
def test_one_call_check_sees_another_groups_experts():
    """The comparison above can fail: the same call for the next group's rank
    computes other routes."""
    _require_tpu()
    x = _inputs(32, seed=7)
    count = jnp.array([32], jnp.int32)
    want = _bits(*_two_calls(x, 0, count))
    got = _bits(*_one_call(x, 1, count))
    assert not all(np.array_equal(g, w) for g, w in zip(got, want))


@pytest.mark.tpu_test
def test_applies_only_to_whole_row_tiles_and_lane_chunks():
    _require_tpu()
    x = _inputs(16)
    args = (jnp.bfloat16, x["w1"], x["w1_scale"], x["w2"], x["w2_scale"], ACT)
    assert onehot_mlp_applies(16, 8, *args)
    assert not onehot_mlp_applies(1, 8, *args)  # 8 routes: half a row tile
    assert not onehot_mlp_applies(2, 8, *args)  # a 16-row tile: 2 + 15 rows
    assert not onehot_mlp_applies(3, 8, *args)  # 24 routes: 1.5 row tiles
    x = _inputs(16, inter=256)
    args = (jnp.bfloat16, x["w1"], x["w1_scale"], x["w2"], x["w2_scale"], ACT)
    assert not onehot_mlp_applies(16, 8, *args)
