# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill stripe embedding against the stock embedding rows and the
layer-0 first-boundary table (interpret mode on CPU, compiled on TPU)."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import head, mhc
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_embed as pe

from .helpers import interpret_params

pytestmark = pytest.mark.cpu_test

VOCAB = 1024


@pytest.mark.parametrize("rows, tile", [(64, 64), (256, 64), (128, 32)])
def test_stripe_rows_are_the_stock_embedding_rows(rows, tile):
    rng = np.random.default_rng(rows)
    embed = np.asarray(jnp.asarray(rng.standard_normal((VOCAB, 5120)), jnp.bfloat16))
    first = rng.standard_normal((VOCAB, mhc.FIRST_COLUMNS)).astype(np.float32)
    ids = rng.integers(0, VOCAB, rows).astype(np.int32)
    ids[-5:] = -1  # padding rows read token 0
    spec = pe.EmbedSpec(rows=rows, tile=tile)
    out, first_rows = pe.embed_kernel(spec, interpret=interpret_params())(
        jnp.asarray(ids),
        jnp.asarray(head.pack_embedding(embed)),
        jnp.asarray(head.pack_first_table(first.reshape(VOCAB // 4, 128))),
    )
    safe = np.maximum(ids, 0)
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), embed[safe].view(np.uint16)
    )
    got = np.asarray(first_rows)
    np.testing.assert_array_equal(got[:, : mhc.FIRST_COLUMNS], first[safe])
    assert not got[:, mhc.FIRST_COLUMNS :].any()
