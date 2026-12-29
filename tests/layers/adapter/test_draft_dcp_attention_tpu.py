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
"""A draft attention layer's forward at DCP 2 matches DCP 1, on a TPU.

Under DCP a DFlash/DSpark draft layer keeps its KV whole on every rank
(`PallasAttentionBackendImpl.kv_replicated_over_dcp`): its pages hold
``block_size * dcp`` tokens and the target's logical block table (one entry
per ``block_size * dcp`` tokens) addresses them. Every rank then runs the
same non-DCP kernel over the full context, with no collective, so one rank
on one chip covers the computation of each rank of the group.

The test runs the real Pallas kernel through `initialize_kernel` and
`forward` (the LOCAL kernel a tp=1 draft binds, which runs without
shard_map), writes a context with one forward, then runs a non-causal draft
query block over it: at DCP 1 with ``block_size``-token pages, and at DCP 2
with whole ``2 * block_size``-token pages. Both outputs must match each
other and a NumPy reference.
"""

from types import SimpleNamespace

import jax
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
    _pallas_rpa_kernel_local,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

pytestmark = pytest.mark.tpu_test

BF16 = torch.bfloat16
NUM_HEADS, HEAD_SIZE = 4, 128
BLOCK_SIZE = 128
# The query block (tokens 250..265) crosses token 256: a page boundary at
# DCP 1 and at DCP 2, so each run reads more than one page.
CONTEXT, QUERY = 250, 16
MAX_PAGES = 4  # per request at DCP 1


@pytest.fixture(autouse=True)
def _require_tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("the Pallas RPA kernel requires a TPU")


def _impl() -> PallasAttentionBackendImpl:
    impl = PallasAttentionBackendImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        scale=HEAD_SIZE**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="bf16",
    )
    impl.use_causal_mask = False  # a DFlash/DSpark draft block
    # As `_initialize_attention_kernels` binds for a tp=1 draft.
    impl._kernel_entry = _pallas_rpa_kernel_local  # pyrefly: ignore[read-only]
    impl._kernel_op_prefix = (  # pyrefly: ignore[read-only]
        "pallas::rpa_kernel_local_draft_dcp_test"
    )
    return impl


def _config(dcp: int) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
        )
    )


def _metadata(start: int, length: int, block_table: np.ndarray) -> AttentionMetadata:
    """One request: `length` new tokens at positions `start..`, over a KV of
    `start + length` tokens."""
    return AttentionMetadata(
        input_positions=torch.arange(start, start + length, dtype=torch.int32).to(
            "tpu"
        ),
        block_tables=torch.from_numpy(block_table).to("tpu"),
        seq_lens=torch.tensor([start + length], dtype=torch.int32).to("tpu"),
        query_start_loc=torch.tensor([0, length], dtype=torch.int32).to("tpu"),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32).to("tpu"),
    )


def _draft_forward(dcp: int, query, keys, values) -> np.ndarray:
    """The query block's output at `dcp`, after a forward that writes the
    context K/V."""
    page_tokens = BLOCK_SIZE * dcp
    pages_per_seq = MAX_PAGES // dcp
    num_pages = pages_per_seq + 3  # unused pages around the request's
    # Non-contiguous physical pages, as a live block table has.
    block_table = np.arange(num_pages, dtype=np.int32)[::-1][:pages_per_seq].copy()
    kv_cache = torch.zeros(
        PallasAttentionBackend.get_kv_cache_shape(
            num_pages, page_tokens, 1, HEAD_SIZE, BF16
        ),
        dtype=BF16,
    ).to("tpu")
    impl = _impl()
    impl.kv_replicated_over_dcp = dcp > 1
    layer = SimpleNamespace(_k_scale_float=0.0, _v_scale_float=0.0)
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=_config(dcp)):
        impl.initialize_kernel(layer)
        # A layer kept whole runs the plain kernel, not the DCP kernels.
        assert impl.dcp_world_size == 1 and impl.rpa_kernel is not None
        assert impl.rpa_dcp_cache_kernel is None
        tpu = {name: t.to("tpu") for name, t in (("k", keys), ("v", values))}
        # The target's context K/V write, through the same kernel.
        impl.forward(
            layer,
            query[:CONTEXT].to("tpu"),
            tpu["k"][:CONTEXT],
            tpu["v"][:CONTEXT],
            kv_cache,
            _metadata(0, CONTEXT, block_table),
        )
        out = impl.forward(
            layer,
            query[CONTEXT:].to("tpu"),
            tpu["k"][CONTEXT:],
            tpu["v"][CONTEXT:],
            kv_cache,
            _metadata(CONTEXT, QUERY, block_table),
        )
    return out.cpu().float().numpy()


def _reference(query, keys, values, causal: bool = False) -> np.ndarray:
    """Attention of the query block over every token (non-causal), or over
    the tokens up to each query's own position (`causal`)."""
    q = query[CONTEXT:].float().numpy()  # [Q, H, D]
    k = keys[:, 0].float().numpy()  # [T, D]
    v = values[:, 0].float().numpy()
    scores = np.einsum("qhd,td->qht", q, k) * HEAD_SIZE**-0.5
    if causal:
        q_pos = np.arange(CONTEXT, CONTEXT + QUERY)[:, None, None]
        scores = np.where(np.arange(len(k)) <= q_pos, scores, -np.inf)
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("qht,td->qhd", weights, v)


def test_draft_forward_at_dcp2_matches_dcp1(vllm_config_context):
    rng = np.random.default_rng(20261130)
    total = CONTEXT + QUERY

    def rand(*shape):
        return torch.from_numpy(rng.normal(0, 0.5, shape).astype(np.float32)).to(BF16)

    query = rand(total, NUM_HEADS, HEAD_SIZE)
    keys = rand(total, 1, HEAD_SIZE)
    values = rand(total, 1, HEAD_SIZE)
    # The key of the last block token dominates every block query, so a causal
    # mask (which hides it from the earlier queries) changes the outputs by
    # far more than the tolerance.
    query[CONTEXT:] += 0.5
    keys[-1] = 1.5
    reference = _reference(query, keys, values)
    causal_gap = np.abs(reference - _reference(query, keys, values, causal=True))
    assert causal_gap[:-1].max(axis=(1, 2)).min() > 0.5

    dcp1 = _draft_forward(1, query, keys, values)
    dcp2 = _draft_forward(2, query, keys, values)

    assert dcp1.shape == dcp2.shape == (QUERY, NUM_HEADS, HEAD_SIZE)
    np.testing.assert_allclose(dcp2, dcp1, atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(dcp1, reference, atol=3e-2, rtol=3e-2)
