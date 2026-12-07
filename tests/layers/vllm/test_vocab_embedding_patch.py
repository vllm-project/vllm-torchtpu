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
"""`_patch_vllm_vocab_parallel_embedding`: int32 shard bounds and ids.

The patched embedding registers its shard bounds as int32 buffers (int64
scalar inputs each cost the compiled step a split into 32-bit halves) and
hands the masked int32 ids to the embedding as they are, with the values an
int64 path gives.
"""

from types import SimpleNamespace

import pytest
import torch
import vllm.distributed
import vllm.model_executor.layers.vocab_parallel_embedding as vpe

from vllm_torchtpu import _patch_vllm_vocab_parallel_embedding

_BOUNDS = (
    "org_vocab_start_index",
    "org_vocab_end_index",
    "num_org_vocab_padding",
    "added_vocab_start_index",
    "added_vocab_end_index",
)
VOCAB, HIDDEN, TP = 8, 3, 2


class _Embedding:
    """The quant method's embedding, recording the index dtype it gets."""

    def __init__(self):
        self.dtypes = []

    def embedding(self, layer, ids):
        self.dtypes.append(ids.dtype)
        return torch.nn.functional.embedding(ids, layer.weight)


def _fake_init(self, rank: int) -> None:
    torch.nn.Module.__init__(self)
    shard = VOCAB // TP
    self.tp_size = TP
    self.shard_indices = SimpleNamespace(
        org_vocab_start_index=rank * shard,
        org_vocab_end_index=(rank + 1) * shard,
        num_org_vocab_padding=0,
        added_vocab_start_index=VOCAB,
        added_vocab_end_index=VOCAB,
    )
    self.weight = torch.nn.Parameter(
        torch.arange(shard * HIDDEN, dtype=torch.float32).view(shard, HIDDEN)
        + 100 * rank,
        requires_grad=False,
    )
    self.quant_method = _Embedding()


@pytest.fixture
def patched(monkeypatch):
    """The patch applied over a stub VocabParallelEmbedding.__init__; the
    class and module attributes are restored afterwards."""
    cls = vpe.VocabParallelEmbedding
    monkeypatch.setattr(cls, "__init__", _fake_init)
    monkeypatch.setattr(cls, "forward", cls.forward)
    monkeypatch.setattr(cls, "_tpu_vocab_parallel_embedding_patch", False, raising=False)
    monkeypatch.setattr(vpe, "get_masked_input_and_mask", vpe.get_masked_input_and_mask)
    monkeypatch.setattr(
        vllm.distributed, "tensor_model_parallel_all_reduce", lambda x: x
    )
    _patch_vllm_vocab_parallel_embedding()
    return cls


def test_shard_bounds_are_int32_buffers(patched):
    layer = patched(1)
    for name in _BOUNDS:
        bound = getattr(layer, name)
        assert bound.dtype == torch.int32, name
        assert int(bound) == getattr(layer.shard_indices, name), name
        assert name in dict(layer.named_buffers()), name


def test_forward_embeds_int32_ids_as_the_int64_path(patched):
    ids = torch.tensor([0, 3, 4, 5, 7, 2, 6], dtype=torch.int32)
    total = torch.zeros(ids.shape[0], HIDDEN)
    for rank in range(TP):
        layer = patched(rank)
        out = layer(ids)
        # The masked ids reach the embedding as int32, not through .long().
        assert layer.quant_method.dtypes == [torch.int32]
        start = layer.shard_indices.org_vocab_start_index
        mine = (ids >= start) & (ids < start + VOCAB // TP)
        local = torch.where(mine, ids.long() - start, 0)
        want = torch.nn.functional.embedding(local, layer.weight)
        want = want.masked_fill(~mine.unsqueeze(-1), 0)
        assert torch.equal(out, want)
        total += out
    full = torch.cat([patched(r).weight for r in range(TP)])
    assert torch.equal(total, full[ids.long()])
