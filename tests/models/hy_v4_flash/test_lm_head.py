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
"""The lm_head's logits on the streamed matmul kernel: which heads take it,
and its logits against `F.linear`."""

import pytest
import torch


def _head(vocab, hidden, dtype=torch.bfloat16):
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    return ParallelLMHead(vocab, hidden, params_dtype=dtype)


def test_streamed_logits_take_only_a_plain_bf16_head(tensor_parallel_group):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from vllm_torchtpu.models.hy_v4_flash.model import (
        StreamedLogitsMethod,
        use_streamed_logits,
    )

    plain = _head(512, 256)
    assert use_streamed_logits(plain)
    assert isinstance(plain.quant_method, StreamedLogitsMethod)

    fp32 = _head(512, 256, dtype=torch.float32)
    # A quantized head has another method.
    other = _head(512, 256)
    other.quant_method = type("OtherMethod", (UnquantizedEmbeddingMethod,), {})()
    for head in (fp32, other):
        method = head.quant_method
        assert not use_streamed_logits(head)
        assert head.quant_method is method


@pytest.mark.tpu_test
def test_streamed_logits_match_f_linear(tensor_parallel_group):
    from vllm_torchtpu.models.hy_v4_flash.model import use_streamed_logits

    gen = torch.Generator().manual_seed(0)
    head = _head(2176, 3072)  # a partial last weight block
    head.weight.data = (torch.randn(2176, 3072, generator=gen) / 64).bfloat16()
    x = torch.randn(24, 3072, generator=gen).bfloat16()
    want = torch.nn.functional.linear(x.float(), head.weight.data.float())

    assert use_streamed_logits(head)
    head = head.to("tpu")
    got = head.quant_method.apply(head, x.to("tpu")).cpu()

    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), want, rtol=2.0**-8, atol=1e-5)
