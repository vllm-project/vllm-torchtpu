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
    """The patch registers the shard bounds as int32 buffers: masking int32
    token ids against them gives the ids and mask the int64 bounds gave, and
    stays int32."""
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    indices = SimpleNamespace(
        org_vocab_start_index=7760,
        org_vocab_end_index=15520,
        num_org_vocab_padding=16,
        added_vocab_start_index=248320,
        added_vocab_end_index=248328,
    )
    ids = torch.tensor(
        [0, 7759, 7760, 9000, 15519, 15520, 248320, 248327], dtype=torch.int32
    )
    bounds32 = [torch.tensor(getattr(indices, n), dtype=torch.int32) for n in _BOUNDS]
    bounds64 = [b.to(torch.int64) for b in bounds32]
    masked32, mask32 = vpe.get_masked_input_and_mask(ids, *bounds32)
    masked64, mask64 = vpe.get_masked_input_and_mask(ids, *bounds64)
    assert masked32.dtype == torch.int32
    assert torch.equal(masked32.to(torch.int64), masked64)
    assert torch.equal(mask32, mask64)
    assert masked32.tolist() == [0, 0, 0, 1240, 7759, 0, 7776, 7783]
    assert mask32.tolist() == [True, True, False, False, False, True, False, False]


def test_patched_embedding_registers_int32_shard_bounds():
    """The patched init registers every shard bound as an int32 buffer
    holding the layer's own shard index."""
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    with (
        patch.object(vpe, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(vpe, "get_tensor_model_parallel_world_size", return_value=1),
    ):
        layer = vpe.VocabParallelEmbedding(1000, 16, params_dtype=torch.float32)
    for name in _BOUNDS:
        buf = getattr(layer, name)
        assert buf.dtype == torch.int32, name
        assert int(buf) == getattr(layer.shard_indices, name), name
