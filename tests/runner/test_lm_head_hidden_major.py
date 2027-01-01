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
"""`runner.utils.relayout_lm_heads` and the hidden-major LM head projection."""

import pytest
import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.layers.adapter.lm_head_top1 import HiddenMajorLMHeadMethod
from vllm_torchtpu.runner import utils as runner_utils

SHARD, HIDDEN = 200, 128  # 200 columns are stored as 256


def _head(weight: torch.nn.Parameter) -> ParallelLMHead:
    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.weight = weight
    head.register_parameter("bias", None)
    head.quant_method = UnquantizedEmbeddingMethod()
    head.num_embeddings_per_partition = weight.shape[0]
    return head


class _Model(torch.nn.Module):
    def __init__(self, head: ParallelLMHead, embed: torch.nn.Module | None = None):
        super().__init__()
        self.lm_head = head
        self.logits_processor = _processor()
        if embed is not None:
            self.embed = embed


def _processor() -> LogitsProcessor:
    processor = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.scale = 1.0
    processor.vocab_size = processor.org_vocab_size = SHARD
    processor.logits_as_input = False
    processor.soft_cap = None
    processor.use_all_gather = True
    processor.head_dtype = torch.bfloat16
    return processor


def _weight(seed=0) -> torch.nn.Parameter:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(SHARD, HIDDEN, generator=g).to(torch.bfloat16)
    return torch.nn.Parameter(w, requires_grad=False)


def test_relayout_keeps_the_logits():
    model = _Model(_head(_weight()))
    x = torch.randn(5, HIDDEN).to(torch.bfloat16)
    before = model.logits_processor(model.lm_head, x, skip_gather=True)
    assert runner_utils.relayout_lm_heads(model) == 1
    head = model.lm_head
    assert isinstance(head.quant_method, HiddenMajorLMHeadMethod)
    assert tuple(head.weight.shape) == (HIDDEN, 256)
    assert torch.count_nonzero(head.weight[:, SHARD:]) == 0
    after = model.logits_processor(head, x, skip_gather=True)
    assert after.shape == before.shape == (5, SHARD)
    torch.testing.assert_close(after.float(), before.float(), rtol=1e-2, atol=1e-2)
    with pytest.raises(RuntimeError):
        head.quant_method.embedding(head, torch.zeros(1, dtype=torch.long))


def test_shared_head_is_relayouted_once():
    weight = _weight()
    target, draft = _Model(_head(weight)), _Model(_head(weight))
    assert runner_utils.relayout_lm_heads(target, draft) == 1
    assert target.lm_head.weight is draft.lm_head.weight
    assert tuple(draft.lm_head.weight.shape) == (HIDDEN, 256)
    assert isinstance(draft.lm_head.quant_method, HiddenMajorLMHeadMethod)


def test_tied_and_scaled_heads_are_kept():
    weight = _weight()
    embed = torch.nn.Module()
    embed.weight = weight
    tied = _Model(_head(weight), embed=embed)
    scaled = _Model(_head(_weight(1)))
    scaled.logits_processor.scale = 0.5
    assert runner_utils.relayout_lm_heads(tied, scaled) == 0
    for model in (tied, scaled):
        assert type(model.lm_head.quant_method) is UnquantizedEmbeddingMethod
        assert tuple(model.lm_head.weight.shape) == (SHARD, HIDDEN)


class _TpuHidden:
    def __init__(self, rows: int, hidden: int):
        self.shape = (rows, hidden)
        self.dtype = torch.bfloat16
        self.device = type("Device", (), {"type": "tpu"})()

    def dim(self) -> int:
        return 2


def test_kernel_dispatch():
    from vllm_torchtpu.layers.adapter import lm_head_top1

    model = _Model(_head(_weight()))
    processor, head = model.logits_processor, model.lm_head
    rows = lm_head_top1.XLA_MAX_ROWS + 1
    assert not lm_head_top1.supports(processor, head, _TpuHidden(rows, HIDDEN))
    runner_utils.relayout_lm_heads(model)
    assert lm_head_top1.supports(processor, head, _TpuHidden(rows, HIDDEN))
    assert not lm_head_top1.supports(processor, head, _TpuHidden(rows - 1, HIDDEN))
    assert not lm_head_top1.supports(processor, head, _TpuHidden(129, HIDDEN))
    processor.scale = 2.0
    assert not lm_head_top1.supports(processor, head, _TpuHidden(rows, HIDDEN))


@pytest.mark.parametrize("draft_rows", [0, 64, 128, 256])
def test_draft_head_takes_one_path_for_every_bucket(monkeypatch, draft_rows):
    from vllm_torchtpu.kernels import lm_head_top1 as kernel
    from vllm_torchtpu.layers.adapter import lm_head_top1
    from vllm_torchtpu.layers.adapter.sample import distributed_sampling

    model = _Model(_head(_weight()))
    head = model.lm_head
    head.tp_size = 1
    head.org_vocab_start_index = torch.tensor(0, dtype=torch.int32)
    head.num_org_vocab_padding = torch.tensor(0, dtype=torch.int32)
    runner_utils.relayout_lm_heads(model, draft_model=model, draft_top1_rows=draft_rows)

    class _FakeTpuTensor(torch.Tensor):
        @property
        def device(self):
            return type("Device", (), {"type": "tpu"})()

    kernel_calls: list[tuple[int, bool]] = []
    xla_calls: list[int] = []

    monkeypatch.setattr(
        lm_head_top1,
        "shard_top1",
        lambda _head, hidden, valid, *, with_logits: (
            kernel_calls.append((hidden.shape[0], with_logits)),
            (
                torch.zeros(hidden.shape[0], 1, dtype=torch.float32),
                torch.arange(hidden.shape[0], dtype=torch.int32).unsqueeze(-1) % SHARD,
            ),
        )[1],
    )
    monkeypatch.setattr(
        distributed_sampling,
        "_xla_shard_logits",
        lambda proc, hd, hidden, num_pad: (
            xla_calls.append(hidden.shape[0]),
            (
                None,
                torch.zeros(hidden.shape[0], 1, dtype=torch.bfloat16),
                torch.zeros(hidden.shape[0], 1, dtype=torch.int64),
            ),
        )[1],
    )
    monkeypatch.setattr(
        distributed_sampling,
        "tensor_model_parallel_all_gather",
        lambda x, dim=-1: x,
    )

    buckets = [r for r in (1, 16, 64, 65, 128) if r <= max(draft_rows, 1)]
    for rows in buckets:
        h = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16).as_subclass(_FakeTpuTensor)
        out = distributed_sampling.greedy_tokens(model, h)
        assert out.shape == (rows, 1)

    expect_kernel = 0 < draft_rows <= kernel.MAX_M
    if expect_kernel:
        assert kernel_calls == [(r, False) for r in buckets]
        assert not xla_calls
    else:
        assert xla_calls == buckets
        assert not kernel_calls


def test_separate_head_dtype_is_kept():
    model = _Model(_head(_weight()))
    model.logits_processor.head_dtype = torch.float32
    assert runner_utils.relayout_lm_heads(model) == 0
    assert tuple(model.lm_head.weight.shape) == (SHARD, HIDDEN)


@pytest.mark.parametrize("draft_rows", [0, 128])
@pytest.mark.parametrize("rows, expect_kernel", [(64, False), (128, True)])
def test_top_tokens_dispatches_on_hidden_major_head(
    monkeypatch, draft_rows, rows, expect_kernel
):
    from vllm_torchtpu.runner import greedy_top_tokens

    model = _Model(_head(_weight()))
    runner_utils.relayout_lm_heads(model, draft_model=model, draft_top1_rows=draft_rows)

    class _FakeTpuTensor(torch.Tensor):
        @property
        def device(self):
            return type("Device", (), {"type": "tpu"})()

    kernel_calls: list[int] = []
    xla_calls: list[int] = []
    monkeypatch.setattr(
        greedy_top_tokens,
        "_kernel_top_tokens",
        lambda _proc, _hd, hidden: (
            kernel_calls.append(hidden.shape[0]),
            torch.zeros(hidden.shape[0], 1, dtype=torch.int64),
        )[1],
    )
    monkeypatch.setattr(
        model.logits_processor,
        "get_top_tokens",
        lambda _hd, hidden, _bias: (
            xla_calls.append(hidden.shape[0]),
            torch.zeros(hidden.shape[0], 1, dtype=torch.int64),
        )[1],
    )
    h = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16).as_subclass(_FakeTpuTensor)
    out = greedy_top_tokens.top_tokens(model, h)
    assert out.shape == (rows, 1)
    assert kernel_calls == ([rows] if expect_kernel else [])
    assert xla_calls == ([] if expect_kernel else [rows])
