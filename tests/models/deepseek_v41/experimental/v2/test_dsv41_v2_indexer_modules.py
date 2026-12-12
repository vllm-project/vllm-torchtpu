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
"""The FP8-only indexer refusal and the arguments SparseMQAIndexer forwards to
the packed FP8 indexer."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import indexer_fp8
from vllm_torchtpu.models.deepseek_v41.experimental.v2.indexer_cache import (
    indexer_uses_fp4,
)
from vllm_torchtpu.models.deepseek_v41.experimental.v2.sparse_mqa_indexer import (
    SparseMQAIndexer,
)


def _config(dtype):
    return SimpleNamespace(
        attention_config=SimpleNamespace(resolve_indexer_kv_dtype=lambda default: dtype)
    )


def test_indexer_serves_fp8_only():
    assert indexer_uses_fp4(_config("fp8")) is False
    with pytest.raises(ValueError, match="indexer_kv_dtype=fp8"):
        indexer_uses_fp4(_config("bfloat16"))


@pytest.mark.parametrize(
    ("candidate_blocks", "candidate_write", "sparse_logits"),
    [
        (None, False, False),
        (torch.zeros(1), False, True),
        (torch.zeros(1), True, False),
    ],
)
def test_sparse_mqa_indexer_forwards_its_settings(
    monkeypatch, candidate_blocks, candidate_write, sparse_logits
):
    seen = {}

    def paged_fp8_indexer(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return "indices", "published"

    monkeypatch.setattr(indexer_fp8, "paged_fp8_indexer", paged_fp8_indexer)
    indexer = SparseMQAIndexer(
        SimpleNamespace(prefix="model.layers.2.attn.indexer.k_cache"),
        512,
        candidate_blocks,
        0,
        candidate_source_layer=2,
        candidate_write=candidate_write,
    )
    q, weights, cache, records, lengths, requests, candidates, batch_max = (
        object() for _ in range(8)
    )
    out = indexer(
        q,
        weights,
        cache,
        records,
        lengths,
        requests,
        candidates=candidates,
        batch_max=batch_max,
        unordered=True,
        score_width=2048,
        stage_cache=None,
    )
    assert out == ("indices", "published")
    assert seen["args"] == (q, cache, records, weights, lengths, candidates, requests)
    kwargs = seen["kwargs"]
    assert kwargs["topk"] == 512
    assert kwargs["block_size"] == 1  # max(1, candidate_block_size)
    assert kwargs["candidate_write"] is candidate_write
    assert kwargs["sparse_logits"] is sparse_logits
    assert kwargs["source_prefix"] == "model.layers.2.attn.indexer.k_cache"
    assert kwargs["candidate_source"] == 2
    assert kwargs["batch_max"] is batch_max
    assert kwargs["score_width"] == 2048
