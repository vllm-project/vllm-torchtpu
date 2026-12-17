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
"""An LM head stored [hidden, vocab shard] projects like vLLM's layout."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import vllm.model_executor.layers.logits_processor as lp_module
import vllm.model_executor.layers.vocab_parallel_embedding as vpe
from torch_tpu._internal.compile import compiler as tt_compiler
from vllm.lora.layers import LogitsProcessorWithLoRA
from vllm.lora.layers import logits_processor as lora_lp_module

from tests.log_capture import captured_records
from vllm_torchtpu.additional_config_flags import LM_HEAD_HIDDEN_MAJOR_KEY
from vllm_torchtpu.layers.adapter.dp_vocab_parallel import TpuLogitsProcessor
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    HiddenMajorLMHeadMethod,
)
from vllm_torchtpu.runner import utils as runner_utils
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _head(weight, cls=vpe.ParallelLMHead):
    head = cls.__new__(cls)
    torch.nn.Module.__init__(head)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    head.quant_method = vpe.UnquantizedEmbeddingMethod()
    head.num_embeddings_per_partition = weight.shape[0]
    head.shard_indices = SimpleNamespace()
    return head


def _processor(head_dtype=None):
    config = SimpleNamespace(model_config=SimpleNamespace(head_dtype=head_dtype))
    with patch.object(lp_module, "get_current_vllm_config", return_value=config):
        return lp_module.LogitsProcessor(40)


def _model(head, processor=None):
    model = torch.nn.Module()
    model.lm_head = head
    model.logits_processor = _processor() if processor is None else processor
    model.model = torch.nn.Module()
    return model


class _CustomLogitsProcessor(lp_module.LogitsProcessor):
    pass


def _relayout(model, row_major_by_default=True):
    """`relayout_lm_head` on CPU, with the TPU default layout given."""
    with patch.object(
        runner_utils,
        "_row_major_by_default",
        lambda dtype, shape: row_major_by_default,
    ):
        return runner_utils.relayout_lm_head(model)


@pytest.mark.parametrize("bias", [False, True])
# Serving sets head_dtype to the model dtype, here the weight's.
@pytest.mark.parametrize("head_dtype", [None, torch.float32])
# TPU_DP_VOCAB_PARALLEL builds every LogitsProcessor as a TpuLogitsProcessor.
@pytest.mark.parametrize("tpu_processor", [False, True])
def test_hidden_major_head_projects_like_the_vocab_major_head(
    bias, head_dtype, tpu_processor
):
    # Small integers: every sum is exact, so any accumulation order agrees.
    weight = torch.randint(-3, 4, (40, 16)).float()
    x = torch.randint(-3, 4, (2, 5, 16)).float()
    b = torch.randint(-3, 4, (40,)).float() if bias else None
    head = _head(weight.clone())
    processor = _processor(head_dtype)
    if tpu_processor:
        processor.__class__ = TpuLogitsProcessor
    # The projection behind LogitsProcessor._get_logits and get_logits.
    want = processor._apply_head(head, x, b)
    assert _relayout(_model(head, processor))
    assert head.weight.shape == (16, 40)
    assert torch.equal(head.weight, weight.t())
    assert isinstance(head.quant_method, HiddenMajorLMHeadMethod)
    assert torch.equal(processor._apply_head(head, x, b), want)
    with pytest.raises(RuntimeError):
        head.quant_method.embedding(head, torch.tensor([1]))
    # A second pass leaves the stored head alone.
    assert not _relayout(_model(head))
    assert head.weight.shape == (16, 40)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("tied", "tied"),
        ("tied_elsewhere", "tied"),
        ("embedding_head", "not a ParallelLMHead"),
        ("fp32_head", "head_dtype"),
        ("quantized", "uses object"),
        ("lora_processor", "logits_processor is a LogitsProcessorWithLoRA"),
        ("processor_subclass", "logits_processor is a _CustomLogitsProcessor"),
        ("logits_as_input", "takes logits as input"),
        ("compute_logits_reads_the_weight", "custom pre- or post-processing"),
        ("column_major_by_default", "not row-major in its default device layout"),
    ],
)
def test_head_kept_when_its_weight_is_read_another_way(monkeypatch, case, reason):
    weight = torch.randn(40, 16).to(torch.bfloat16)
    head = _head(
        weight,
        vpe.VocabParallelEmbedding if case == "embedding_head" else vpe.ParallelLMHead,
    )
    processor = _processor(torch.float32 if case == "fp32_head" else None)
    if case == "lora_processor":
        # A single rank, with no process group.
        monkeypatch.setattr(
            lora_lp_module, "get_tensor_model_parallel_world_size", lambda: 1
        )
        monkeypatch.setattr(lora_lp_module, "get_tensor_model_parallel_rank", lambda: 0)
        processor = LogitsProcessorWithLoRA(
            processor, 16, torch.bfloat16, torch.device("cpu"), None
        )
    if case == "processor_subclass":
        processor.__class__ = _CustomLogitsProcessor
    elif case == "logits_as_input":
        processor.logits_as_input = True
    model = _model(head, processor)
    if case == "quantized":
        head.quant_method = object()
    elif case == "tied":
        model.model.embed_tokens = torch.nn.Module()
        model.model.embed_tokens.weight = head.weight
    elif case == "tied_elsewhere":
        model.transformer = torch.nn.Module()
        model.transformer.wte = torch.nn.Module()
        model.transformer.wte.weight = head.weight
    elif case == "embedding_head":
        # Mamba3 ties by using the backbone's embedding module as the head.
        model.backbone = torch.nn.Module()
        model.backbone.embedding = head
    elif case == "compute_logits_reads_the_weight":
        model.compute_logits = lambda hidden: hidden @ model.lm_head.weight.t()
    method = head.quant_method
    with captured_records(runner_utils.logger) as records:
        changed = _relayout(model, case != "column_major_by_default")
    assert not changed
    assert head.weight.shape == (40, 16)
    assert head.quant_method is method
    [warning] = [r.getMessage() for r in records]
    assert LM_HEAD_HIDDEN_MAJOR_KEY in warning and reason in warning, warning


@pytest.mark.parametrize(
    ("pp_is_last", "pooling", "relayouted"),
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_runner_relayouts_the_head_of_a_last_stage_generative_model(
    monkeypatch, pp_is_last, pooling, relayouted
):
    # Non-last pipeline stages hold a PPMissingLayer, pooling models no head.
    seen = []
    monkeypatch.setattr(runner_utils, "relayout_lm_head", seen.append)
    runner = SimpleNamespace(
        _pp_is_last=pp_is_last, is_pooling_model=pooling, model=torch.nn.Module()
    )
    TPUModelRunner._relayout_lm_head(runner)
    assert seen == ([runner.model] if relayouted else [])


@pytest.mark.tpu_test
@pytest.mark.parametrize("bias", [False, True])
# 256 columns: row-major by default, so the head is stored [hidden, vocab
# shard]. 200 columns: column-major by default, so it keeps vLLM's layout.
@pytest.mark.parametrize("vocab_shard", [256, 200])
def test_hidden_major_head_compiles_on_tpu(monkeypatch, vocab_shard, bias):
    """relayout_lm_head and the compiled LogitsProcessor._apply_head on TPU. A
    stored head reaches the program in the layout the program takes, with no
    entry pin, so a same-shape activation keeps its own layout."""
    from torch_tpu._internal.compile import tpu_torch_compile as ttc

    torch._dynamo.reset()
    hidden = 384
    stored = vocab_shard % 128 == 0
    assert (
        runner_utils._row_major_by_default(torch.bfloat16, (hidden, vocab_shard))
        is stored
    )
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(vocab_shard, hidden, generator=gen).to(torch.bfloat16)
    x = torch.randn(8, hidden, generator=gen).to(torch.bfloat16)
    b = torch.randn(vocab_shard, generator=gen).to(torch.bfloat16) if bias else None
    head = _head(weight.to("tpu"))
    processor = _processor()
    compiles = []
    real_call = tt_compiler.StaticCompiler.__call__

    def compile_call(self, graph_module, example_inputs, *args, **kwargs):
        artifact = real_call(self, graph_module, example_inputs, *args, **kwargs)
        shapes = [tuple(v.shape) for v in example_inputs if isinstance(v, torch.Tensor)]
        compiles.append((shapes, kwargs.get("argument_layouts"), artifact))
        return artifact

    monkeypatch.setattr(tt_compiler.StaticCompiler, "__call__", compile_call)
    pins_before = dict(runner_utils._PINNED_ENTRY_LAYOUTS)

    assert runner_utils.relayout_lm_head(_model(head, processor)) is stored
    b_dev = None if b is None else b.to("tpu")
    project = torch.compile(
        lambda h: processor._apply_head(head, h, b_dev), backend="tpu", fullgraph=True
    )
    got = project(x.to("tpu")).cpu()

    want = x.float() @ weight.float().t()
    if b is not None:
        want = want + b.float()
    # One bf16 rounding of an fp32-accumulated product.
    torch.testing.assert_close(got.float(), want, rtol=2**-8, atol=1e-3)
    assert pins_before == runner_utils._PINNED_ENTRY_LAYOUTS
    assert isinstance(head.quant_method, HiddenMajorLMHeadMethod) is stored
    if not stored:
        assert head.weight.shape == (vocab_shard, hidden)
        return
    assert head.weight.shape == (hidden, vocab_shard)
    assert ttc.get_device_layout_if_materialized(head.weight)[0] == [1, 0]
    # The program's entry for the head is the stored row-major layout.
    [(shapes, layouts, artifact)] = compiles
    assert layouts is None, compiles
    entry = artifact.parameter_layouts[shapes.index((hidden, vocab_shard))]
    assert entry[0] == [1, 0], (shapes, artifact.parameter_layouts)

    # A [rows, vocab shard] tensor with rows == hidden, as logits can be.
    logits = torch.randn(hidden, vocab_shard, generator=gen).to(torch.bfloat16)
    double = torch.compile(lambda t: t * 2, backend="tpu", fullgraph=True)
    assert torch.equal(double(logits.to("tpu")).cpu(), logits * 2)
