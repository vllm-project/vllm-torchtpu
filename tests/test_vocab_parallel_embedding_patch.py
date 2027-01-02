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
"""The TPU patch of vLLM's VocabParallelEmbedding (vllm_torchtpu/__init__.py)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import vllm.model_executor.layers.vocab_parallel_embedding as vpe

import vllm_torchtpu

_BOUNDS = (
    "org_vocab_start_index",
    "org_vocab_end_index",
    "num_org_vocab_padding",
    "added_vocab_start_index",
    "added_vocab_end_index",
)


def test_int32_shard_bounds_mask_int32_ids_as_int64_bounds_do():
    """get_masked_input_and_mask produces matching int32 output with int32 bounds."""
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    indices = SimpleNamespace(
        org_vocab_start_index=7760,
        org_vocab_end_index=15520,
        num_org_vocab_padding=16,
        added_vocab_start_index=248320,
        added_vocab_end_index=248328,
    )
    ids = torch.tensor(
        [-1, 0, 7759, 7760, 9000, 15519, 15520, 248320, 248327], dtype=torch.int32
    )
    bounds32 = [torch.tensor(getattr(indices, n), dtype=torch.int32) for n in _BOUNDS]
    bounds64 = [b.to(torch.int64) for b in bounds32]
    masked32, mask32 = vpe.get_masked_input_and_mask(ids, *bounds32)
    masked64, mask64 = vpe.get_masked_input_and_mask(ids, *bounds64)
    assert masked32.dtype == torch.int32
    assert torch.equal(masked32.to(torch.int64), masked64)
    assert torch.equal(mask32, mask64)
    assert masked32.tolist() == [0, 0, 0, 0, 1240, 7759, 0, 7776, 7783]
    assert mask32.tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
    ]


def test_patched_embedding_registers_int32_shard_bounds(monkeypatch):
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=31040,
        num_org_vocab_padding=0,
        added_vocab_start_index=248320,
        added_vocab_end_index=248320,
    )
    fake_self = torch.nn.Module()
    monkeypatch.setattr(
        vpe.VocabParallelEmbedding,
        "__init__",
        lambda self, *a, **kw: setattr(self, "shard_indices", shard_indices),
    )
    monkeypatch.delattr(
        vpe.VocabParallelEmbedding, "_tpu_vocab_parallel_embedding_patch"
    )
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    vpe.VocabParallelEmbedding.__init__(fake_self)
    for name in _BOUNDS:
        buf = getattr(fake_self, name)
        assert buf.dtype == torch.int32, f"{name} has dtype {buf.dtype}"
        assert name not in fake_self.state_dict()


@pytest.mark.parametrize("reduce_results", [False, True])
def test_patched_embedding_honors_reduce_results(reduce_results: bool):
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        num_org_vocab_padding=0,
        added_vocab_start_index=4,
        added_vocab_end_index=4,
    )
    weight = torch.arange(12, dtype=torch.float32).reshape(4, 3)

    class _FakeQM:
        def embedding(self, _layer, idx):
            return weight[idx]

    embed = torch.nn.Module()
    embed.tp_size = 2
    embed.reduce_results = reduce_results
    embed.weight = weight
    embed.shard_indices = indices
    embed.quant_method = _FakeQM()
    for name in _BOUNDS:
        embed.register_buffer(
            name, torch.tensor(getattr(indices, name), dtype=torch.int32)
        )

    ids = torch.tensor([1, 5], dtype=torch.int32)
    reduced_sentinel = torch.full((2, 3), 99.0)
    with patch(
        "vllm.distributed.tensor_model_parallel_all_reduce",
        return_value=reduced_sentinel,
    ) as all_reduce:
        out = vpe.VocabParallelEmbedding.forward(embed, ids)
    assert out.shape == (2, 3)
    if reduce_results:
        all_reduce.assert_called_once()
        arg = all_reduce.call_args.args[0]
        assert torch.equal(arg[0], weight[1])
        assert torch.equal(arg[1], torch.zeros(3))
        assert out is reduced_sentinel
    else:
        all_reduce.assert_not_called()
        assert torch.equal(out[0], weight[1])
        assert torch.equal(out[1], torch.zeros(3))
