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
"""Interpret-mode tests of the ragged Mamba-2 prefill conv1d Pallas kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ssd_scan import (
    ragged_conv1d_block_tokens,
    ragged_conv1d_pallas,
    ragged_conv1d_supported,
)
from vllm_torchtpu.layers.core import causal_conv1d
from vllm_torchtpu.layers.core.mamba_utils import clip_query_start_loc

WIDTH, X_OFFSET, DIM, KERNEL = 1288, 512, 768, 4
NUM_SLOTS, MAX_SEQS = 33, 32


def _batch(num_tokens, lens, num_valid, slots, prior, seed, kernel=KERNEL):
    rng = np.random.default_rng(seed)
    n = len(lens)
    qsl = np.zeros(MAX_SEQS + 1, np.int32)
    qsl[1 : n + 1] = np.cumsum(lens)
    qsl[n + 1 :] = qsl[n]
    state_indices = np.full(MAX_SEQS, -1, np.int32)
    state_indices[:n] = slots
    seq_lens = np.zeros(MAX_SEQS, np.int32)
    seq_lens[:n] = np.asarray(lens) + np.asarray(prior)
    return dict(
        projected=jnp.asarray(rng.standard_normal((num_tokens, WIDTH)), jnp.bfloat16),
        conv_state=jnp.asarray(
            rng.standard_normal((NUM_SLOTS, kernel - 1, DIM)), jnp.float32
        ),
        weight=jnp.asarray(rng.standard_normal((DIM, 1, kernel)) * 0.5, jnp.bfloat16),
        bias=jnp.asarray(rng.standard_normal(DIM) * 0.1, jnp.bfloat16),
        query_start_loc=jnp.asarray(qsl),
        state_indices=jnp.asarray(state_indices),
        distribution=jnp.asarray([0, 0, num_valid], jnp.int32),
        seq_lens=jnp.asarray(seq_lens),
    )


def _run_both(b, *, silu, with_bias, block_tokens):
    num_tokens = b["projected"].shape[0]
    bias = b["bias"] if with_bias else None
    num_valid, qsl, query_lens = clip_query_start_loc(
        b["query_start_loc"], b["distribution"]
    )
    has_init = (b["seq_lens"] - query_lens) > 0
    slot_ok = (b["state_indices"] >= 0) & (b["state_indices"] < NUM_SLOTS)
    live = slot_ok & (jnp.arange(MAX_SEQS) < num_valid) & (query_lens > 0)
    total = jnp.minimum(qsl[-1], num_tokens)
    ref_out, ref_state = causal_conv1d.ragged_causal_conv1d(
        b["projected"][:, X_OFFSET : X_OFFSET + DIM],
        b["conv_state"],
        b["weight"],
        bias,
        b["query_start_loc"],
        b["state_indices"],
        b["distribution"],
        has_init,
        activation="silu" if silu else None,
    )
    out, state = jax.jit(
        lambda *a: ragged_conv1d_pallas(
            *a,
            x_offset=X_OFFSET,
            dim=DIM,
            silu=silu,
            block_tokens=block_tokens,
            interpret=True,
        )
    )(
        b["projected"].T,
        jnp.swapaxes(b["conv_state"], 0, 1),
        jnp.swapaxes(b["weight"][:, 0, :], 0, 1),
        bias,
        qsl,
        b["state_indices"],
        live & has_init,
        live & (qsl[1:] <= total),
        total,
    )
    return (ref_out, ref_state), (out, jnp.swapaxes(state, 0, 1))


@pytest.mark.parametrize(
    ("silu", "with_bias"), [(True, True), (True, False), (False, True)]
)
@pytest.mark.parametrize("kernel", [4, 2])
@pytest.mark.parametrize(
    ("num_tokens", "block_tokens", "lens", "num_valid", "slots", "prior"),
    [
        # Decode rows, a continuing chunk and fresh prefills; trailing padding.
        (
            1024,
            256,
            [1] * 6 + [200, 300, 250],
            9,
            [4, 1, 9, 2, 7, 3, 11, 5, 6],
            [40] * 6 + [100, 0, 0],
        ),
        # Sequences shorter than the kernel and across block edges, a request
        # with no slot, one past the valid count, and one cut by the bucket.
        (
            512,
            128,
            [1, 2, 1, 126, 3, 125, 2, 250, 1, 40],
            9,
            [3, 1, -1, 7, 2, 5, 4, 9, 6, 8],
            [9, 0, 4, 100, 0, 1, 2, 0, 5, 0],
        ),
    ],
)
def test_matches_causal_conv1d_bitwise(
    silu, with_bias, kernel, num_tokens, block_tokens, lens, num_valid, slots, prior
):
    b = _batch(num_tokens, lens, num_valid, slots, prior, seed=len(lens), kernel=kernel)
    (ref_out, ref_state), (out, state) = _run_both(
        b, silu=silu, with_bias=with_bias, block_tokens=block_tokens
    )
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), np.asarray(ref_out).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(state), np.asarray(ref_state))


@pytest.mark.parametrize(
    ("num_tokens", "dim", "vmem", "expected"),
    [
        (8192, 768, 64 << 20, 2048),
        (6144, 768, 64 << 20, 2048),
        (5120, 768, 64 << 20, 1280),  # largest 128-multiple divisor under the cap
        (3072, 768, 64 << 20, 1536),
        (256, 768, 64 << 20, 256),
        (8192, 6144, 64 << 20, 256),  # wide convs take short blocks
        (8192, 6144, 16 << 20, None),
    ],
)
def test_block_tokens(num_tokens, dim, vmem, expected):
    assert ragged_conv1d_block_tokens(num_tokens, dim, MAX_SEQS, vmem) == expected


def test_supported_shapes():
    assert ragged_conv1d_supported(
        WIDTH, 8192, X_OFFSET, DIM, KERNEL, jnp.bfloat16, jnp.float32
    )
    assert not ragged_conv1d_supported(
        WIDTH, 8200, X_OFFSET, DIM, KERNEL, jnp.bfloat16, jnp.float32
    )
    assert not ragged_conv1d_supported(
        WIDTH, 8192, 500, DIM, KERNEL, jnp.bfloat16, jnp.float32
    )
    assert not ragged_conv1d_supported(
        WIDTH, 8192, X_OFFSET, DIM, KERNEL, jnp.float32, jnp.float32
    )
