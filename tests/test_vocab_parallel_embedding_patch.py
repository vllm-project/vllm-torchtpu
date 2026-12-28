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
    """The patch registers shard bounds as int32 buffers and keeps ids int32."""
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


def test_patched_embedding_registers_int32_shard_bounds():
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()

    class _DummyEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=0,
                org_vocab_end_index=31040,
                num_org_vocab_padding=0,
                added_vocab_start_index=248320,
                added_vocab_end_index=248320,
            )

    mod = _DummyEmbed()
    fake_self = torch.nn.Module()
    fake_self.shard_indices = mod.shard_indices
    with patch.object(vpe, "VocabParallelEmbedding", vpe.VocabParallelEmbedding):
        orig_cls_init = vpe.VocabParallelEmbedding.__init__
        orig_flag = getattr(
            vpe.VocabParallelEmbedding, "_tpu_vocab_parallel_embedding_patch", False
        )
        try:
            delattr(vpe.VocabParallelEmbedding, "_tpu_vocab_parallel_embedding_patch")
            vpe.VocabParallelEmbedding.__init__ = lambda self, *a, **kw: setattr(
                self, "shard_indices", mod.shard_indices
            )
            vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
            vpe.VocabParallelEmbedding.__init__(fake_self)
        finally:
            vpe.VocabParallelEmbedding.__init__ = orig_cls_init
            if orig_flag:
                vpe.VocabParallelEmbedding._tpu_vocab_parallel_embedding_patch = (
                    orig_flag
                )
    for name in _BOUNDS:
        buf = getattr(fake_self, name)
        assert buf.dtype == torch.int32, f"{name} has dtype {buf.dtype}"
        assert name not in fake_self.state_dict()


def test_patched_embedding_honors_reduce_results_false():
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
    embed.reduce_results = False
    embed.weight = weight
    embed.shard_indices = indices
    embed.quant_method = _FakeQM()
    for name in _BOUNDS:
        embed.register_buffer(
            name, torch.tensor(getattr(indices, name), dtype=torch.int32)
        )

    ids = torch.tensor([1, 5], dtype=torch.int32)
    with patch(
        "vllm.distributed.tensor_model_parallel_all_reduce",
        side_effect=AssertionError("all_reduce should not be called"),
    ):
        out = vpe.VocabParallelEmbedding.forward(embed, ids)
    assert out.shape == (2, 3)
    assert torch.equal(out[0], weight[1])
    assert torch.equal(out[1], torch.zeros(3))
