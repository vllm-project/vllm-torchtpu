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
"""`_patch_vllm_vocab_parallel_embedding`: the shard bounds are int32 buffers,
int32 token ids reach the embedding as int32, and the TP-sharded embedding
(summed over ranks, as the all-reduce does) equals an int64 lookup of the full
table, original and added vocab alike."""

import pytest
import torch
import torch.nn.functional as F
import vllm.distributed
import vllm.model_executor.layers.vocab_parallel_embedding as vpe

import vllm_torchtpu

ORG, ADDED, PAD, HIDDEN = 100, 10, 64, 8
BOUNDS = (
    "org_vocab_start_index",
    "org_vocab_end_index",
    "num_org_vocab_padding",
    "added_vocab_start_index",
    "added_vocab_end_index",
)


@pytest.fixture
def embedding_cls(monkeypatch):
    """A fresh VocabParallelEmbedding subclass patched by the function under
    test; the module-level names it rebinds are restored afterwards."""
    seen = []

    class _Method:
        def embedding(self, layer, ids):
            seen.append(ids.dtype)
            return F.embedding(ids, layer.weight)

    class Embed(vpe.VocabParallelEmbedding):
        _tpu_vocab_parallel_embedding_patch = False

        def __init__(self, full, tp_rank, tp_size):
            torch.nn.Module.__init__(self)
            self.tp_size = tp_size
            org_padded = vpe.pad_vocab_size(ORG, PAD)
            self.shard_indices = vpe.VocabParallelEmbedding._get_indices(
                org_padded + vpe.pad_vocab_size(ADDED, PAD),
                org_padded,
                ORG + ADDED,
                ORG,
                tp_rank,
                tp_size,
            )
            si = self.shard_indices
            weight = torch.zeros(si.num_elements_padded, HIDDEN)
            weight[: si.num_org_elements] = full[
                si.org_vocab_start_index : si.org_vocab_end_index
            ]
            n = si.num_added_elements
            at = si.num_org_elements_padded
            weight[at : at + n] = full[
                si.added_vocab_start_index : si.added_vocab_end_index
            ]
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.quant_method = _Method()

    monkeypatch.setattr(vpe, "VocabParallelEmbedding", Embed)
    monkeypatch.setattr(vpe, "get_masked_input_and_mask", vpe.get_masked_input_and_mask)
    monkeypatch.setattr(vllm.distributed, "tensor_model_parallel_all_reduce", lambda x: x)
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    assert Embed._tpu_vocab_parallel_embedding_patch
    return Embed, seen


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_bounds_int32(embedding_cls, tp_size):
    Embed, _ = embedding_cls
    full = torch.randn(ORG + ADDED, HIDDEN)
    for rank in range(tp_size):
        layer = Embed(full, rank, tp_size)
        for name in BOUNDS:
            buf = getattr(layer, name)
            assert buf.dtype == torch.int32, name
            assert int(buf) == getattr(layer.shard_indices, name), name
        assert not any(name in layer.state_dict() for name in BOUNDS)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_embedding_matches_int64_reference(embedding_cls, tp_size):
    Embed, seen = embedding_cls
    torch.manual_seed(tp_size)
    full = torch.randn(ORG + ADDED, HIDDEN)
    # One rank masks nothing (as vLLM): its added rows sit past the org
    # padding, so only original-vocab ids map straight to rows.
    vocab = ORG if tp_size == 1 else ORG + ADDED
    ids = torch.cat([torch.randint(0, vocab, (40,)), torch.arange(vocab)]).to(
        torch.int32
    )
    out = sum(Embed(full, rank, tp_size)(ids) for rank in range(tp_size))
    want = F.embedding(ids.long(), full)
    torch.testing.assert_close(out, want, rtol=0, atol=0)
    assert seen and all(dtype == torch.int32 for dtype in seen)
