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
"""The scattering expert kernel's 16-row bucket: bitwise the kernel without it
(each matmul row is computed alone, whatever the bucket height), and the owner
combine's buckets for the DP group's routes per expert."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

import vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core as a2a_core
from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import (
    capacity_branch,
    exchange_collective_id,
    poison_other_exchange,
    scatter_kernel,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    quantize_to_native_fp4_kmajor,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange_gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    TP_AXIS,
    ragged_a2a_moe,
)

HIDDEN = 2048
INTER = 512
# An expert kernel with the 16-row bucket below its 64-row tile in a lowered
# program, on either exchange.
BUCKET16 = scatter_kernel(bucket_ms=(16, 32, 64))


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


def _inputs(tp_size, num_tokens, num_experts, *, topk, skew):
    num_ranks = 8
    key = jax.random.key(num_ranks * 100 + num_tokens + 7 * skew)
    kx, kl, k1, k2 = jax.random.split(key, 4)
    engines = num_ranks // tp_size
    x = (jax.random.normal(kx, (engines, 1, num_tokens, HIDDEN)) / 4).astype(
        jnp.bfloat16
    )
    x = jnp.broadcast_to(x, (engines, tp_size, num_tokens, HIDDEN)).reshape(-1, HIDDEN)
    logits = jax.random.normal(kl, (engines, 1, num_tokens, num_experts))
    if skew:
        local = num_experts // num_ranks
        owner_dp = (jnp.arange(num_experts) // local) // tp_size
        logits = logits + jnp.where(owner_dp == 0, 4.0, 0.0)
    logits = jnp.broadcast_to(logits, (engines, tp_size, num_tokens, num_experts))
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits.reshape(-1, num_experts)), topk)
    w1 = jax.random.normal(k1, (num_experts, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (num_experts, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    es = jnp.arange(num_ranks, dtype=jnp.int32) * (num_experts // num_ranks)
    return x, w1, w2, s1, s2, weights.astype(jnp.bfloat16), ids.astype(jnp.int32), es


# (dp, tp, tokens per engine, topk, rows x, routes x, padded tokens, skewed
# routing). Every layout takes the capacity exchange with the plan kernel;
# with capacity-sized buffers the skewed one overflows into the full-size
# exchange: under uniform routing every rank's rows sit at least 4.9 and its
# routes at least 10 standard deviations below the capacity sizes, and the
# skewed routing sends all 192 token rows to rank 0, past its 176.
LAYOUTS = [
    (2, 4, 92, 10, 1.2, 2.0, "", False),
    (4, 2, 48, 10, 1.15, 1.5, "skip", False),  # padded tokens skipped
    (4, 2, 48, 10, 1.15, 1.5, "", False),
    (4, 2, 24, 2, 2.0, 0.0, "", False),  # top-2
    (8, 1, 24, 10, 1.15, 1.5, "", False),
    (8, 1, 24, 10, 1.15, 1.5, "", True),  # overflows: full size
]


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("layout", range(len(LAYOUTS)))
def test_bucket16_keeps_every_output_bit(monkeypatch, layout):
    """Every rank's result bitwise the exchange with the 32/64-row buckets
    only: TP 1 / 2 / 4, top-10 and top-2, padded tokens skipped, owner
    combine, capacity sizes, from the exchange the step takes. Without the
    module's buckets asked for, the owner combine keeps the 16-row bucket at
    top-2 alone."""
    dp_size, tp_size, num_tokens, topk, factor, route_factor, padded, skew = LAYOUTS[
        layout
    ]
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        tp_size, num_tokens, 64, topk=topk, skew=skew
    )
    if padded:
        weights = weights.reshape(8, num_tokens, topk).at[:, -5:].set(0)
        weights = weights.reshape(-1, topk)
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    _, _, branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=route_factor,
    )
    assert branch == ("overflow" if skew else "capacity")
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, branch)
    # The kernel of the exchange whose result is checked: with the 16-row
    # bucket, and with the 32-row bucket alone below its 64-row tile.
    taken = exchange_collective_id(branch)
    bucket16 = scatter_kernel(taken, bucket_ms=(16, 32, 64))
    bucket32 = scatter_kernel(taken, bucket_ms=(32, 64))
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * topk
        ),
        skip_padded_tokens=padded == "skip",
        capacity_factor=factor,
        route_factor=route_factor,
        row_gather=True,
        row_scatter=True,
        owner_combine=True,
        owner_tail=True,
        sorted_plan=True,
        routing_dma=True,
        send_index_rows_minor=True,
        plan_kernel=True,
    )
    rng = np.random.default_rng(3)
    kwargs = {
        "shared": jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    }
    # The owner combine's buckets from the helper: the routes of all engines
    # spread over the 64 experts are 3 per expert at top-2 (16-row bucket
    # kept) and 28.75 to 30 at top-10 (left out).
    rows_per_expert = []

    def buckets(per_expert):
        rows_per_expert.append(per_expert)
        return exchange_gmm.scatter_mlp_buckets(per_expert)

    monkeypatch.setattr(a2a_core, "scatter_mlp_buckets", buckets)
    real_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    real_lowered = real_run.lower(*stacked, **kwargs).as_text()
    assert set(rows_per_expert) == {dp_size * num_tokens * topk / 64}
    if topk == 2:
        assert bucket16.search(real_lowered)
    else:
        assert not BUCKET16.search(real_lowered)
        assert bucket32.search(real_lowered)
    jax.clear_caches()
    # At the top-10 shapes the owner combine leaves the 16-row bucket out
    # (more rows per expert than 16): ask for the module's buckets.
    monkeypatch.setattr(
        a2a_core, "scatter_mlp_buckets", lambda _: exchange_gmm._SCATTER_MLP_BUCKETS
    )
    run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert bucket16.search(lowered)
    got = np.asarray(run(*stacked, **kwargs))
    jax.clear_caches()
    monkeypatch.setattr(exchange_gmm, "_SCATTER_MLP_BUCKETS", (32,))
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    base_lowered = base_run.lower(*stacked, **kwargs).as_text()
    assert bucket32.search(base_lowered)
    assert not BUCKET16.search(base_lowered)
    base = np.asarray(base_run(*stacked, **kwargs))
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(base.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))


@pytest.mark.parametrize(
    "rows_per_expert, want",
    [(6.7, (16, 32)), (10.0, (16, 32)), (16.0, (16, 32)), (26.7, (32,)), (80.0, (32,))],
)
def test_scatter_buckets_skip_those_below_the_expected_rows(rows_per_expert, want):
    """Buckets below the expected rows per expert are left out, never the
    largest (the 64-row tile follows it in the kernel)."""
    assert exchange_gmm.scatter_mlp_buckets(rows_per_expert) == want
