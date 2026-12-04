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
"""Token-sharded prefill indexer (VLLM_TPU_QSA_INDEXER_TOKEN_SHARD).

Under prefill sequence parallelism every rank indexes the whole gathered
step. With the token shard each rank indexes one contiguous 1/size of the
rows (``token_shard_step``); the concatenated shards must select exactly the
replicated indexer's blocks. Real StreamIndex kernel in TPU interpret mode on
CPU, a JAX top-k in place of the SparseCore selector.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# TODO(DRZDONG): drop this guard once #2608 is on main. Until then the shared code this
# module needs is missing there and the module is skipped.
try:
    from vllm_torchtpu.worker import cpu_pinning  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #2608 (not on main yet)",
        allow_module_level=True,
    )

import tests.models.qwen4_exp.experimental.kernels.test_mtp_draft_rows as mtp_rows
from tests.models.qwen4_exp.experimental.kernels.test_indexer_shard import (  # noqa: F401 (fixtures)
    assert_same_selection,
    reference_kernel,
    select,
)
from tests.models.qwen4_exp.experimental.kernels.test_mtp_draft_rows import (
    rowwise_attention,  # noqa: F401
)
from tests.models.qwen4_exp.experimental.kernels.test_shared_stream_indexer import (  # noqa: F401 (fixtures)
    inputs,
    interpret,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import pooled_qsa


def token_sharded(args, size):
    tokens = len(args["query"])
    rows = tokens // size
    shards = []
    for s in range(size):
        base, starts, context = pooled_qsa.token_shard_step(
            args["starts"], args["context"], jnp.asarray([s], jnp.int32), rows
        )
        assert int(base) == s * rows
        part = dict(args, starts=starts, context=context)
        for name in ("query", "lengths", "req"):
            part[name] = args[name][s * rows : (s + 1) * rows]
        shards.append(select(part))
    return np.concatenate(shards)


@pytest.mark.parametrize(
    "q_lens,context,tokens,size",
    [
        # Requests crossing shard borders, an idle row, a partial group tail
        # and a request shorter than the budget; the bucket's tail is empty.
        ([40, 0, 20, 4], [700, 0, 1500, 9], 64, 8),
        # Leading one-token decodes (the decode prefix lands in shard 0) and
        # a shard boundary leaving a single row of a request in a shard.
        ([1, 1, 25, 37], [900, 33, 1203, 0], 64, 8),
        # A full bucket, every shard live, one long request.
        ([128], [2999], 128, 8),
        ([60, 68], [1500, 260], 128, 4),
    ],
)
def test_token_shards_match_replicated(
    reference_kernel,  # noqa: F811
    q_lens,
    context,
    tokens,
    size,
):
    args = inputs(5, q_lens, context, tokens, "integer")
    expected = select(args)
    actual = token_sharded(args, size)
    assert_same_selection(actual, expected, args["lengths"])


def test_shard_step_layout():
    starts = jnp.asarray([0, 1, 2, 27, 64], jnp.int32)
    context = jnp.asarray([900, 33, 1203, 0], jnp.int32)
    base, sub, ctx = pooled_qsa.token_shard_step(
        starts, context, jnp.asarray([3], jnp.int32), 8
    )
    assert int(base) == 24
    np.testing.assert_array_equal(np.asarray(sub), [0, 0, 0, 3, 8])
    np.testing.assert_array_equal(np.asarray(ctx), [901, 34, 1225, 0])


@pytest.mark.parametrize("size", [2, 4, 8])
def test_token_shard_steps_compose_to_the_pooled_step(
    rowwise_attention,  # noqa: F811
    size,
):
    """select on every token shard -> gather -> attend equals the replicated
    step. The stand-in indexer shifts its blocks when the shard's ragged
    batch (starts, context) disagrees with the rows' lengths and requests."""
    head, pool, tail = mtp_rows._inputs(False, mtp_rows.STARTS, mtp_rows.CONTEXT)
    options = dict(mtp_rows.OPTIONS, token_topk=256)
    want_pool, want_out, want_selected = jax.jit(
        lambda *args: pooled_qsa.pooled_qsa_step(*args, **options)
    )(*head, pool, *tail)

    results = [
        jax.jit(
            lambda *args: pooled_qsa.pooled_qsa_token_select_step(
                *args, shard_size=size, **options
            )
        )(*head, pool, *tail, jnp.asarray([s], jnp.int32))
        for s in range(size)
    ]
    new_pool, q, gate, lengths, req, starts, _ = results[0]
    np.testing.assert_array_equal(
        np.asarray(new_pool).view(np.uint8), np.asarray(want_pool).view(np.uint8)
    )
    gathered = jnp.concatenate([result[-1] for result in results])
    _, out, selected = jax.jit(
        lambda *args: pooled_qsa.pooled_qsa_shard_attend_step(
            *args, kv_heads=2, compress_ratio=4, token_topk=256, merged=True
        )
    )(q, gate, lengths, req, starts, tail[3], tail[1], new_pool, gathered)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(want_out))
    np.testing.assert_array_equal(np.asarray(selected), np.asarray(want_selected))


@pytest.mark.parametrize("max_num_seqs,active", [(32, True), (128, False)])
def test_mode_is_decided_once_for_the_smallest_sp_bucket(
    monkeypatch, max_num_seqs, active
):
    from vllm_torchtpu.models.qwen4_exp.experimental import plan
    from vllm_torchtpu.models.qwen4_exp.experimental.attention import Qwen4ExpQSA

    features = {
        "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD": True,
        "QWEN4_EXP_PREFILL_SP": True,
    }
    monkeypatch.setattr(plan, "value", lambda name: features[name])
    assert Qwen4ExpQSA._token_shard_mode(8, True, max_num_seqs) is active
    assert Qwen4ExpQSA._token_shard_mode(1, True, max_num_seqs) is False
    assert Qwen4ExpQSA._token_shard_mode(8, False, max_num_seqs) is False
    features["QWEN4_EXP_PREFILL_SP"] = False
    assert Qwen4ExpQSA._token_shard_mode(8, True, max_num_seqs) is False
