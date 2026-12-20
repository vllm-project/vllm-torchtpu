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
"""Routing MoE dispatch metadata kernel vs tokamax's XLA glue.

The reference is the glue the kernel replaces, as tokamax's routing MoE
(layer/modular.py) and output reduction (combine/kernel.py) write it, so
equality is bitwise. ``interpret=True`` runs the kernel body on the host; it
does not gate Mosaic lowering.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from vllm_torchtpu.kernels.routing_moe_replicated import dispatch_metadata

EXPERTS = 512
TOPK = 10
EP = 32
# The output reduction's records at <= 16 tokens per rank: 16-token batches,
# 3 input buffers, so 3 batches of 16 * 12 words padded to 256.
TOKENS_PER_BATCH = 16
INPUT_BUFFERS = 3
RECORD_WORDS = 768


def _tokamax_glue(ids, weights, shard, tokens_per_rank):
    """modular._routing_moe_local + output_reduce_unpack's record packing."""
    key = jnp.where(weights == 0, EXPERTS, ids).reshape(-1)
    _, order = lax.sort_key_val(key, jnp.arange(key.size, dtype=jnp.int32))
    sizes = jax.nn.one_hot(key, EXPERTS, dtype=jnp.int32).sum(axis=0)
    own = lax.dynamic_slice_in_dim(weights, shard * tokens_per_rank, tokens_per_rank)
    pad = TOKENS_PER_BATCH * INPUT_BUFFERS - tokens_per_rank
    own = jnp.pad(own, ((0, pad), (0, 0)))
    valid = own != 0
    k = jnp.arange(TOPK, dtype=jnp.int32)
    k_lo = jnp.min(jnp.where(valid, k, TOPK), axis=1)
    k_hi = jnp.max(jnp.where(valid, k, -1), axis=1)
    span = jnp.maximum(k_hi - k_lo + 1, 0)
    k_lo = jnp.where(span > 0, k_lo, 0)
    w16 = lax.bitcast_convert_type(own.astype(jnp.bfloat16), jnp.uint16)
    w16 = w16.astype(jnp.int32)
    words = jnp.concatenate([k_lo[:, None], span[:, None], (w16 << 16) | w16], 1)
    words = words.reshape(INPUT_BUFFERS, -1)
    words = jnp.pad(
        words, ((0, 0), (0, RECORD_WORDS // INPUT_BUFFERS - words.shape[1]))
    )
    return sizes, order, order // TOPK, words.reshape(-1)


def _routing(tokens, case, rng):
    if case == "mtp":  # verify windows: 4 rows per request share experts
        base = np.stack(
            [rng.choice(64, TOPK, replace=False) for _ in range(tokens // 4)]
        )
        ids = np.repeat(base, 4, axis=0)
    elif case == "same":
        ids = np.tile(rng.choice(EXPERTS, TOPK, replace=False), (tokens, 1))
    else:
        ids = np.stack(
            [rng.choice(EXPERTS, TOPK, replace=False) for _ in range(tokens)]
        )
    weights = rng.random((tokens, TOPK)).astype(np.float32) + 0.01
    weights /= weights.sum(axis=1, keepdims=True)
    if case == "padded":  # padded rows and dropped picks reach the op as zeros
        weights[tokens - 7 :] = 0
        weights[rng.random(weights.shape) < 0.2] = 0
        weights[0, 3] = -0.0  # inside token 0's span: packed with its sign
    return ids.astype(np.int32), weights


@pytest.mark.parametrize("tokens", [64, 128])
@pytest.mark.parametrize("case", ["uniform", "mtp", "same", "padded"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_matches_tokamax_glue(tokens, case, dtype):
    rng = np.random.default_rng(tokens)
    ids, weights = _routing(tokens, case, rng)
    ids, weights = jnp.asarray(ids), jnp.asarray(weights, dtype)
    tokens_per_rank = tokens // EP
    for shard in (0, 5, EP - 1):
        got = dispatch_metadata(
            ids,
            weights,
            jnp.array([shard], jnp.int32),
            num_experts=EXPERTS,
            tokens_per_rank=tokens_per_rank,
            interpret=True,
        )
        want = _tokamax_glue(ids, weights, shard, tokens_per_rank)
        # The kernel writes the records' first lane row: every real record.
        want = (*want[:3], want[3][:128])
        for name, g, w in zip(("sizes", "scatter", "gather", "records"), got, want):
            np.testing.assert_array_equal(np.asarray(g), np.asarray(w), err_msg=name)


@pytest.mark.parametrize("tokens", [64, 128])
@pytest.mark.parametrize("case", ["uniform", "padded"])
def test_split_matches_tokamax_glue_on_the_slices(tokens, case):
    """Expert slices: each rank's rows are its group's whole rows with each
    pick's slot that of the rank's slice, and its records weight every
    slice's pick, as tokamax's glue writes them for picks of both slices."""
    split = 2
    rng = np.random.default_rng(tokens)
    ids, weights = _routing(tokens, case, rng)
    ids, weights = jnp.asarray(ids), jnp.asarray(weights, jnp.bfloat16)
    tokens_per_rank = tokens // EP
    picks = tokens * TOPK
    for shard in (0, 5, EP - 1):
        sizes, scatter, gather, records = dispatch_metadata(
            ids,
            weights,
            jnp.array([shard], jnp.int32),
            num_experts=EXPERTS,
            tokens_per_rank=tokens_per_rank,
            split=split,
            interpret=True,
        )
        want_sizes, order, want_gather, _ = _tokamax_glue(
            ids, weights, shard, tokens_per_rank
        )
        pad = np.zeros(picks * (split - 1), np.int32)
        np.testing.assert_array_equal(np.asarray(sizes), np.asarray(want_sizes))
        np.testing.assert_array_equal(
            np.asarray(scatter),
            np.concatenate([np.asarray(order) * split + shard % split, pad]),
        )
        np.testing.assert_array_equal(
            np.asarray(gather), np.concatenate([np.asarray(want_gather), pad])
        )
        # tokamax's records of the slices' picks: each weight once per slice.
        want = _slice_records(
            np.repeat(np.asarray(weights), split, 1), shard, tokens_per_rank
        )
        np.testing.assert_array_equal(np.asarray(records)[: want.size], want)
        assert not np.asarray(records)[want.size :].any()


def _slice_records(weights, shard, tokens_per_rank):
    """output_reduce_unpack's records for these weights' picks, unpadded."""
    topk = weights.shape[1]
    own = weights[shard * tokens_per_rank : (shard + 1) * tokens_per_rank]
    valid = own != 0
    k = np.arange(topk)
    k_lo = np.where(valid, k, topk).min(1)
    k_hi = np.where(valid, k, -1).max(1)
    span = np.maximum(k_hi - k_lo + 1, 0)
    k_lo = np.where(span > 0, k_lo, 0)
    w16 = np.asarray(jnp.asarray(own, jnp.bfloat16).view(jnp.uint16)).astype(np.int32)
    return np.concatenate([k_lo[:, None], span[:, None], (w16 << 16) | w16], 1).reshape(
        -1
    )


def test_refuses_shapes_without_whole_lane_tiles():
    ids = jnp.zeros((32, TOPK), jnp.int32)
    with pytest.raises(ValueError, match="unsupported"):
        dispatch_metadata(
            ids,
            jnp.ones((32, TOPK)),
            jnp.zeros((1,), jnp.int32),
            num_experts=EXPERTS,
            tokens_per_rank=1,
        )
