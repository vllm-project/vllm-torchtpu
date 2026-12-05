# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the embedding gather and the greedy head."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.deepseek_v41.kernels import head

from .helpers import interpret_params

pytestmark = pytest.mark.cpu_test

BF16, F32 = jnp.bfloat16, jnp.float32


def test_embedding_rows_and_first_table():
    rng = np.random.default_rng(0)
    vocab = 64
    embed = np.asarray(jnp.asarray(rng.standard_normal((vocab, head.HIDDEN)), BF16))
    first = rng.standard_normal((vocab // 4, 128)).astype(np.float32)
    spec = head.EmbeddingSpec(3)
    ids = np.array([5, 63, 0] + [0] * (spec.padded_rows - 3), np.int32)
    out, first_rows = head.embedding_call(spec, interpret=interpret_params())(
        jnp.array([1], jnp.int32),
        jnp.asarray(ids),
        jnp.asarray(head.pack_embedding(embed)),
        jnp.asarray(head.pack_first_table(first)),
    )
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), embed[ids].view(np.uint16)
    )
    rows = first.reshape(-1, 32)[ids]
    np.testing.assert_array_equal(np.asarray(first_rows)[: spec.padded_rows, :32], rows)
    np.testing.assert_array_equal(np.asarray(first_rows)[:, 32:], 0)


@pytest.mark.parametrize("rows", [1, 18])
def test_head_greedy_ties_lowest_id(rows):
    devices = sorted(jax.devices(), key=lambda d: d.id)
    if len(devices) < 8:
        pytest.skip("needs 8 devices")
    mesh = Mesh(np.array(devices[:8]), ("x",))
    vocab, tile = 8 * 600, 256  # 600 rows per rank: tiles 256, 256, 88
    spec = head.HeadSpec(rows, vocab=vocab, tile_rows=tile, depth=2, logits=True)
    rng = np.random.default_rng(rows)
    hidden = np.asarray(
        jnp.asarray(rng.standard_normal((spec.padded_rows, head.HIDDEN)), BF16)
    )
    weight = np.array(
        jnp.asarray(rng.standard_normal((vocab, head.HIDDEN)) * 0.02, BF16)
    )
    ties = {0: (7, 3 * 600 + 5), 1: (600 + 10, 600 + 300)}  # across ranks, across tiles
    for r, (a, b) in ties.items():
        if r < rows:
            weight[a] = weight[b] = (
                np.sign(hidden[r].astype(np.float32)) * 0.25
            ).astype(weight.dtype)
    ids, logits = head.head_call(mesh, spec, interpret=interpret_params())(
        jnp.array([1], jnp.int32), jnp.asarray(hidden), jnp.asarray(weight)
    )
    ids = np.asarray(ids)[:, :rows, 0]
    want_logits = np.asarray(
        jnp.dot(jnp.asarray(hidden), jnp.asarray(weight).T, preferred_element_type=F32)
    )[:rows]
    got_logits = np.concatenate(list(np.asarray(logits)[:, :rows, :600]), axis=1)
    np.testing.assert_allclose(got_logits, want_logits, rtol=1e-5, atol=1e-5)
    want = np.argmax(got_logits, axis=-1)
    assert (ids == want[None]).all()
    for r, (a, _) in ties.items():
        if r < rows:
            assert ids[0, r] == a
