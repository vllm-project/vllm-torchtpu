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
"""One-hot permute/combine against the SparseCore path at a decode batch."""

import functools
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange_gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops.fused_moe import fused_moe_func

pytestmark = pytest.mark.tpu_test


@pytest.mark.parametrize("num_tokens", [96, 192])
def test_onehot_combine_matches_sparse_core_path(num_tokens):
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    hidden, inter, topk, num_experts, local = 8192, 2048, 10, 512, 64
    experts_start = 2 * local
    kx, kl, k1, k2 = jax.random.split(jax.random.key(num_tokens), 4)
    x = (jax.random.normal(kx, (num_tokens, hidden)) / 4).astype(jnp.bfloat16)
    probs = jax.nn.softmax(jax.random.normal(kl, (num_tokens, num_experts)), axis=-1)
    weights, ids = jax.lax.top_k(probs, topk)
    w1, s1 = quantize_to_native_fp4_kmajor(
        jax.random.normal(k1, (local, hidden, 2 * inter), jnp.bfloat16) / 8,
        256,
        pack=False,
    )
    w2, s2 = quantize_to_native_fp4_kmajor(
        jax.random.normal(k2, (local, inter, hidden), jnp.bfloat16) / 8, 256, pack=False
    )

    def run(threshold):
        return np.asarray(
            jax.jit(
                lambda *a: fused_moe_func(
                    *a,
                    experts_start=jnp.int32(experts_start),
                    topk=topk,
                    activation="silu",
                    use_sparse_core=True,
                    onehot_moe_permute_threshold=threshold,
                )
            )(x, w1, w2, s1, s2, weights.astype(jnp.bfloat16), ids),
            np.float32,
        )

    fused_moe_func.clear_cache()
    with (
        patch.object(
            fused_moe_gmm, "ragged_gather_v2", wraps=fused_moe_gmm.ragged_gather_v2
        ) as gather,
        patch.object(
            fused_moe_gmm,
            "ragged_gather_reduce",
            wraps=fused_moe_gmm.ragged_gather_reduce,
        ) as gather_reduce,
    ):
        sparse_core = run(0)
        # Threshold 0: the SparseCore gather and gather-reduce move the rows.
        assert gather.called and gather_reduce.called
        gather.reset_mock()
        gather_reduce.reset_mock()
        onehot = run(num_tokens * topk)
        # At the step's routed rows: one-hot matmuls move them instead.
        assert not gather.called and not gather_reduce.called
    fused_moe_func.clear_cache()
    assert np.abs(sparse_core).max() > 0
    bf16 = np.abs(sparse_core).astype(jnp.bfloat16).astype(np.float32)
    # A bf16 ulp is 2**16 float32 ulps: bf16 keeps 16 fewer mantissa bits.
    ulp = np.spacing(bf16) * np.float32(2.0**16)
    ulp = np.maximum(ulp, np.float32(2.0**-126))
    worst = float((np.abs(onehot - sparse_core) / ulp).max())
    differ = float((onehot != sparse_core).mean())
    print(
        f"tokens={num_tokens} max diff {worst:.2f} bf16 ulp, "
        f"{differ:.4%} elements differ"
    )
    assert worst <= 2.0


HIDDEN, INTER, TOPK, NUM_EXPERTS, LOCAL = 8192, 2048, 10, 512, 64


def _fused_moe_ep(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    experts_start,
    *,
    topk,
    threshold,
    skip_padded_tokens=False,
    max_local_routes=0,
):
    """The fused-MoE copy's ``fused_moe_func`` on SparseCore TPUs: the default
    path, or the local-routes path (``exchange_gmm.onehot_moe_local_routes``)
    with ``max_local_routes``."""
    return fused_moe_func(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        skip_padded_tokens=skip_padded_tokens,
        max_local_routes=max_local_routes,
    )


def _experts(key, num_experts, *, fp4):
    """Expert shapes: NVFP4 at block 256 (a target model) or bf16 (a draft)."""
    k1, k2 = jax.random.split(key)
    w1 = jax.random.normal(k1, (num_experts, HIDDEN, 2 * INTER), jnp.bfloat16) / 8
    w2 = jax.random.normal(k2, (num_experts, INTER, HIDDEN), jnp.bfloat16) / 8
    if not fp4:
        return w1, w2, None, None
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    return w1, w2, s1, s2


def _routing(key, num_tokens, routing, *, skew_experts):
    """Router output for ``num_tokens``: ``uniform``; ``skewed`` (most routes
    on ``skew_experts``); ``padded`` (the last quarter are zero padding rows
    that keep their routing); ``zero_weight`` (those rows carry zero weights)."""
    kx, kl = jax.random.split(key)
    x = (jax.random.normal(kx, (num_tokens, HIDDEN)) / 4).astype(jnp.bfloat16)
    logits = jax.random.normal(kl, (num_tokens, NUM_EXPERTS))
    if routing == "skewed":
        logits = logits + jnp.where(jnp.arange(NUM_EXPERTS) < skew_experts, 4.0, 0.0)
    pad = num_tokens // 4 if routing in ("padded", "zero_weight") else 0
    if pad:
        x = x.at[-pad:].set(0)
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), TOPK)
    weights = weights.astype(jnp.bfloat16)
    if routing == "zero_weight":
        weights = weights.at[-pad:].set(0)
    return x, weights, ids.astype(jnp.int32)


def _assert_bitwise(got, want):
    got, want = np.asarray(got), np.asarray(want)
    assert np.isfinite(want.astype(np.float32)).all()
    assert np.abs(want.astype(np.float32)).max() > 0
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


def _require_one_tpu_device():
    devices = jax.devices()
    if devices[0].platform != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    return devices[0]


def _default_and_local_routes(device, args, num_tokens, **kw):
    """`_fused_moe_ep`'s default path and its local-routes path promised
    ``num_tokens * TOPK`` routes, traced afresh, and the spies on
    ``exchange_gmm.onehot_moe_local_routes`` and the route sort it runs,
    ``exchange_gmm.sort_local_routes`` (the default path calls neither)."""
    fused_moe_func.clear_cache()
    with (
        jax.default_device(device),
        patch.object(
            exchange_gmm,
            "onehot_moe_local_routes",
            wraps=exchange_gmm.onehot_moe_local_routes,
        ) as local,
        patch.object(
            exchange_gmm, "sort_local_routes", wraps=exchange_gmm.sort_local_routes
        ) as sort,
    ):
        want = jax.jit(functools.partial(_fused_moe_ep, **kw))(*args)
        assert not local.called and not sort.called
        got = jax.jit(
            functools.partial(_fused_moe_ep, max_local_routes=num_tokens * TOPK, **kw)
        )(*args)
    fused_moe_func.clear_cache()
    assert local.called == sort.called
    return want, got, local, sort


@pytest.mark.parametrize(
    "num_tokens,routing,fp4,skip_padded",
    [
        (24, "uniform", True, False),  # 240 routed rows: K=0 step, draft passes
        (96, "uniform", True, False),  # 960: dp2xtp4 K=3 verify
        (384, "uniform", True, False),  # 3840: 8 DP members at K=3, the cap
        (96, "skewed", True, False),  # every route of most tokens is local
        (384, "skewed", True, False),
        (96, "padded", True, False),
        (96, "zero_weight", True, True),  # skip_padded_tokens
        (96, "zero_weight", True, False),
        (24, "uniform", False, False),  # bf16 MTP draft experts
        (96, "skewed", False, False),
    ],
)
def test_local_routes_path_matches_the_default_path(
    num_tokens, routing, fp4, skip_padded
):
    """The local-routes one-hot permute/combine over every route, one sort
    over (expert, route) keys, is bitwise the default EP one-hot path. With
    ``skip_padded_tokens`` the sort drops the zero-weight routes: with a
    bound that counts only the other local routes, they would push real
    routes past it."""
    device = _require_one_tpu_device()
    experts_start = 2 * LOCAL
    w1, w2, s1, s2 = _experts(jax.random.key(1 + fp4), LOCAL, fp4=fp4)
    x, weights, ids = _routing(
        jax.random.key(num_tokens), num_tokens, routing, skew_experts=3 * LOCAL
    )
    kw = dict(topk=TOPK, threshold=num_tokens * TOPK, skip_padded_tokens=skip_padded)
    args = (x, w1, w2, s1, s2, weights, ids, jnp.int32(experts_start))
    want, got, local, sort = _default_and_local_routes(device, args, num_tokens, **kw)
    assert local.called
    assert local.call_args.kwargs["max_local_routes"] == num_tokens * TOPK
    assert sort.call_args.kwargs["skip_padded_tokens"] is skip_padded
    _assert_bitwise(got, want)


@pytest.mark.parametrize(
    "num_tokens,threshold,local_routes",
    [
        (384, 3840, True),  # at the cap
        (400, 3840, False),  # above: SparseCore (its gather tiles 16 tokens)
        (96, 960, True),  # threshold = the step's routed rows
        (96, 959, False),
    ],
)
def test_local_routes_path_onehot_cap_boundaries(num_tokens, threshold, local_routes):
    """At or below the threshold a bounded call takes the local-routes
    formulation; above it the SparseCore path is unchanged. Both match the
    default path bitwise."""
    device = _require_one_tpu_device()
    w1, w2, s1, s2 = _experts(jax.random.key(1), LOCAL, fp4=True)
    x, weights, ids = _routing(
        jax.random.key(num_tokens), num_tokens, "uniform", skew_experts=0
    )
    kw = dict(topk=TOPK, threshold=threshold)
    args = (x, w1, w2, s1, s2, weights, ids, jnp.int32(LOCAL))
    want, got, local, _ = _default_and_local_routes(device, args, num_tokens, **kw)
    assert local.called == local_routes
    if local_routes:
        assert local.call_args.kwargs["max_local_routes"] == num_tokens * TOPK
    _assert_bitwise(got, want)
