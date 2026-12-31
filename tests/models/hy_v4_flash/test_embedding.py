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
"""The token embedding on the gather kernel: which embeddings take it, and
its rows against vLLM's masked `F.embedding`."""

import pytest
import torch


def _embedding(vocab, hidden, dtype=torch.bfloat16):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    return VocabParallelEmbedding(vocab, hidden, params_dtype=dtype)


def test_gather_kernel_takes_only_a_plain_bf16_tp_embedding(tensor_parallel_group):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from vllm_torchtpu.layers.adapter.dp_vocab_parallel import DP_VOCAB_ATTR
    from vllm_torchtpu.models.hy_v4_flash.model import gathers_with_kernel

    assert gathers_with_kernel(_embedding(512, 256))
    assert not gathers_with_kernel(_embedding(512, 256, dtype=torch.float32))
    quantized = _embedding(512, 256)
    quantized.quant_method = type("OtherMethod", (UnquantizedEmbeddingMethod,), {})()
    assert not gathers_with_kernel(quantized)
    # Sharded over every DP x TP rank (TPU_DP_VOCAB_PARALLEL).
    dp_vocab = _embedding(512, 256)
    setattr(dp_vocab, DP_VOCAB_ATTR, True)
    assert not gathers_with_kernel(dp_vocab)


@pytest.mark.tpu_test
def test_gather_kernel_matches_masked_f_embedding(tensor_parallel_group):
    from vllm_torchtpu.models.hy_v4_flash.ops.dense import vocab_embedding_op

    gen = torch.Generator().manual_seed(0)
    table = torch.randn(1000, 3072, generator=gen).bfloat16()
    ids = torch.randint(0, 2000, (48,), generator=gen, dtype=torch.int32)
    start = 1000  # the second of two shards
    bounds = torch.tensor([start, start + 1000], dtype=torch.int32)

    got = vocab_embedding_op()(ids.to("tpu"), table.to("tpu"), bounds.to("tpu"))

    outside = (ids < start) | (ids >= start + 1000)
    want = torch.nn.functional.embedding((ids - start).masked_fill(outside, 0), table)
    want = want.masked_fill(outside.unsqueeze(-1), 0)
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
