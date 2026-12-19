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
"""The target's LM head computes in W8A8 FP8 while the draft's stays BF16.

Qwen3.5-397B-A17B-FP8 ships ``lm_head`` in BF16, and its MTP draft has no head
of its own: it binds the target's when it loads. With
``tpu_draft_path.quantize_target_lm_head`` the runner then gives the target a
W8A8 FP8 copy of that head (``greedy_top_tokens.quantize_target_lm_head``),
after the draft bound the BF16 module, which the draft keeps; a BF16 head no
draft holds is freed with the target's reference to it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.runner.greedy_top_tokens_test_utils import set_greedy_top_tokens
from vllm_torchtpu.runner import greedy_top_tokens as gtt
from vllm_torchtpu.spec_decode import utils

VOCAB, HIDDEN = 256, 128


class _UnquantizedMethod:
    """Stands in for vLLM's UnquantizedEmbeddingMethod: F.linear on the weight."""

    def apply(self, layer, x, bias=None):
        out = x @ layer.weight.t().to(x.dtype)
        return out if bias is None else out + bias


class ParallelLMHead(torch.nn.Module):
    """Stands in for vLLM's ParallelLMHead; the fixture below makes
    quantize_target_lm_head's type check match this class."""

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.weight = torch.nn.Parameter(
            torch.randn(VOCAB, HIDDEN, generator=generator).to(torch.bfloat16),
            requires_grad=False,
        )
        self.tp_size = 1
        self.num_embeddings = VOCAB
        self.org_vocab_size = VOCAB
        self.org_vocab_size_padded = VOCAB
        self.embedding_dim = HIDDEN
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=0, num_org_vocab_padding=0
        )
        self.quant_method = _UnquantizedMethod()


class _Processor:
    """A LogitsProcessor stand-in that resolve_head_owner accepts."""

    scale = 1.0
    soft_cap = None

    def get_top_tokens(self, lm_head, hidden):
        return gtt.tpu_get_top_tokens(self, lm_head, hidden)

    def _apply_head(self, lm_head, hidden, bias=None):
        return lm_head.quant_method.apply(lm_head, hidden, bias)


class _Draft(torch.nn.Module):
    """A Qwen3.5-MTP-shaped draft: top-level lm_head + logits_processor."""

    def __init__(self) -> None:
        super().__init__()
        self.lm_head = ParallelLMHead()  # replaced by sharing
        self.logits_processor = _Processor()


@pytest.fixture(autouse=True)
def _stand_in_lm_head_class(monkeypatch):
    from vllm.model_executor.layers import vocab_parallel_embedding

    monkeypatch.setattr(vocab_parallel_embedding, "ParallelLMHead", ParallelLMHead)


class _Target(torch.nn.Module):
    """A target with a top-level lm_head and an embedding of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(VOCAB, HIDDEN)
        self.lm_head = ParallelLMHead()


def _shared_draft() -> tuple[_Draft, _Target]:
    target = _Target()
    draft = _Draft()
    utils.maybe_share_lm_head(
        draft, target, draft_replicated=False, tp_layout_matches=True
    )
    assert draft.lm_head is target.lm_head
    return draft, target


def test_the_target_gets_an_fp8_copy_and_the_draft_keeps_the_bf16_head():
    draft, target = _shared_draft()
    bf16 = target.lm_head
    weight, method = bf16.weight, bf16.quant_method

    quantized = gtt.quantize_target_lm_head(target)

    assert quantized is target.lm_head and quantized is not bf16
    assert quantized._quant_mode == "fp8"
    assert "weight" not in quantized._parameters
    assert isinstance(quantized.quant_method, gtt._W8A8EmbeddingQuantMethod)
    # The draft's head is the module it bound, unchanged.
    assert draft.lm_head is bf16
    assert bf16.weight is weight and bf16.weight.dtype == torch.bfloat16
    assert bf16.quant_method is method
    assert getattr(bf16, "_quant_mode", None) is None
    assert gtt.head_precision(bf16) == "bf16"
    assert gtt.head_precision(quantized) == "w8a8"


def test_draft_logits_stay_bf16_exact_target_logits_are_fp8():
    draft, target = _shared_draft()
    w = target.lm_head.weight.detach().clone()
    gtt.quantize_target_lm_head(target)
    x = torch.randn(4, HIDDEN).to(torch.bfloat16)
    ref = x @ w.t()

    draft_logits = draft.lm_head.quant_method.apply(draft.lm_head, x)
    target_logits = target.lm_head.quant_method.apply(target.lm_head, x)

    assert torch.equal(draft_logits, ref)
    assert not torch.equal(target_logits, ref)


@pytest.mark.parametrize("draft", ["none", "own_head"])
def test_no_bf16_head_stays_when_no_draft_holds_it(draft):
    """Without a draft, or with a draft that keeps its own head, nothing holds
    the target's BF16 head once the target holds its FP8 copy, so it is
    freed."""
    import gc
    import weakref

    target = _Target()
    held = None
    if draft == "own_head":
        held = _Draft()
        held.has_own_lm_head = True
        own = held.lm_head
        utils.maybe_share_lm_head(
            held, target, draft_replicated=False, tp_layout_matches=True
        )
        assert held.lm_head is own
    bf16 = weakref.ref(target.lm_head)

    assert gtt.quantize_target_lm_head(target) is not None
    gc.collect()

    assert bf16() is None


def test_a_head_tied_to_the_embedding_keeps_its_precision():
    target = _Target()
    target.model.embed_tokens.weight = target.lm_head.weight
    head = target.lm_head
    assert gtt.quantize_target_lm_head(target) is None
    assert target.lm_head is head and getattr(head, "_quant_mode", None) is None


@pytest.mark.parametrize(
    "state", ["fp8_on_load", "fp8_weight", "scale", "scale_inv", "flipped"]
)
def test_an_already_quantized_head_keeps_its_precision(state):
    """A head a quantization method already processed is left alone.
    ``fp8_on_load`` is what VllmFp8LinearMethodTPU leaves on an LM head that
    QUANTIZE_ON_LOAD_PREFIXES selects: a transposed float8_e4m3fn weight, its
    per-row scale, the flipped flag and its own quant_method, with
    ``_quant_mode`` still None. The other cases each carry one of those marks
    alone."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    target = _Target()
    head = target.lm_head
    if state in ("fp8_on_load", "fp8_weight"):
        transposed = head.weight.detach().t().contiguous()
        head.weight = torch.nn.Parameter(
            transposed.to(torch.float8_e4m3fn), requires_grad=False
        )
    if state in ("fp8_on_load", "scale"):
        head.weight_scale = torch.nn.Parameter(torch.ones(VOCAB), requires_grad=False)
    if state == "scale_inv":
        head.weight_scale_inv = torch.nn.Parameter(
            torch.ones(VOCAB), requires_grad=False
        )
    if state in ("fp8_on_load", "flipped"):
        setattr(head, WEIGHT_FLIPPED_ATTR, True)
    if state == "fp8_on_load":
        head.quant_method = object()
    weight, method = head.weight, head.quant_method

    assert gtt.quantize_target_lm_head(target) is None

    assert target.lm_head is head
    assert head.weight is weight and head.quant_method is method
    assert getattr(head, "_quant_mode", None) is None
    assert not hasattr(head, "_w8a8_weight_kn")


def _init_greedy_head(draft: torch.nn.Module, lockstep: bool = False):
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    proposer = SimpleNamespace(
        draft_model=draft,
        vllm_config=None,
        runner=SimpleNamespace(_dp_lockstep_enabled=lambda: lockstep),
        _dp_lockstep_sharded=lambda: lockstep,
        _draft_replicated=False,
    )
    Eagle3Proposer._init_draft_greedy_head(proposer)
    return proposer._draft_greedy_head_owner


def test_draft_greedy_head_stays_bf16_with_no_proxy(monkeypatch):
    set_greedy_top_tokens(monkeypatch)
    draft, target = _shared_draft()
    gtt.quantize_target_lm_head(target)

    owner = _init_greedy_head(draft)

    assert owner is not None
    assert owner.lm_head is draft.lm_head  # the BF16 head itself, no proxy
    assert getattr(owner.lm_head, "_quant_desc", "bf16") == "bf16"
    x = torch.randn(5, HIDDEN).to(torch.bfloat16)
    tokens = owner.logits_processor.get_top_tokens(owner.lm_head, x)
    ref = (x @ draft.lm_head.weight.t()).argmax(dim=-1)
    assert torch.equal(tokens, ref)


def test_under_lockstep_the_draft_holds_its_vocab_parallel_slice(monkeypatch):
    """Under EP-DP lockstep the vocab-parallel draft head keeps its own slice
    of the head the draft bound, and the draft's modules hold it instead; the
    BF16 head then lives only through the target, so the target's FP8 copy
    frees it."""
    import gc
    import weakref

    set_greedy_top_tokens(monkeypatch)
    draft, target = _shared_draft()
    bf16 = target.lm_head
    upper_rows = bf16.weight.detach()[VOCAB // 2 :].clone()
    monkeypatch.setattr(
        gtt,
        "vocab_parallel_draft_owner",
        lambda owner: gtt._DraftHeadOwnerProxy(
            owner.logits_processor,
            gtt._VocabParallelDraftHead(owner.lm_head, dp_rank=1, dp_size=2, tp_size=1),
        ),
    )

    owner = _init_greedy_head(draft, lockstep=True)

    assert isinstance(owner.lm_head, gtt._VocabParallelDraftHead)
    assert draft.lm_head is owner.lm_head
    assert all(module is not bf16 for module in draft.modules())
    assert torch.equal(owner.lm_head.weight, upper_rows)
    ref = weakref.ref(bf16)
    del bf16
    gtt.quantize_target_lm_head(target)
    gc.collect()
    assert ref() is None


def _engine_options(qwen3_5=None, draft_path=None):
    additional = {}
    if qwen3_5 is not None:
        additional["qwen3_5"] = qwen3_5
    if draft_path is not None:
        additional["tpu_draft_path"] = draft_path
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Qwen3_5MoeForConditionalGeneration",
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            hf_text_config=SimpleNamespace(
                num_experts=512, hidden_size=4096, num_hidden_layers=60
            ),
        ),
        speculative_config=None,
        additional_config=additional,
    )


@pytest.mark.parametrize(
    ("qwen3_5", "draft_path", "expected"),
    [
        (None, None, False),
        ({"quantize_target_lm_head": True}, None, True),
        ({"quantize_target_lm_head": False}, None, False),
        (None, {"quantize_target_lm_head": True}, True),
    ],
)
def test_the_qwen3_5_setting_reaches_the_runner_field(
    monkeypatch, qwen3_5, draft_path, expected
):
    """The Qwen3.5 setting fills the runner's tpu_draft_path field when the
    user left that key unset; a key the user set keeps its value."""
    from vllm_torchtpu.models.qwen3_5 import hooks
    from vllm_torchtpu.spec_decode import draft_path_options

    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: "tpu7x-8")
    config = _engine_options(qwen3_5, draft_path)
    hooks.apply_serving_defaults(config)
    assert draft_path_options.get(config).quantize_target_lm_head is expected


@pytest.mark.parametrize(
    ("qwen3_5", "draft_path"),
    [
        ({"quantize_target_lm_head": True}, {"quantize_target_lm_head": False}),
        ({"quantize_target_lm_head": False}, {"quantize_target_lm_head": True}),
    ],
    ids=["setting_on_key_off", "setting_off_key_on"],
)
def test_a_setting_and_a_section_key_that_disagree_are_refused(
    monkeypatch, qwen3_5, draft_path
):
    """When the user sets both the Qwen3.5 setting and the runner's key and
    they differ, the engine start fails and names both, instead of the key
    winning without a word."""
    from vllm_torchtpu.models.qwen3_5 import hooks

    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: "tpu7x-8")
    config = _engine_options(qwen3_5, draft_path)
    with pytest.raises(ValueError, match="qwen3_5.*tpu_draft_path"):
        hooks.apply_serving_defaults(config)


def test_a_setting_and_a_section_key_that_agree_are_accepted(monkeypatch):
    from vllm_torchtpu.models.qwen3_5 import hooks
    from vllm_torchtpu.spec_decode import draft_path_options

    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: "tpu7x-8")
    config = _engine_options(
        {"quantize_target_lm_head": True}, {"quantize_target_lm_head": True}
    )
    hooks.apply_serving_defaults(config)
    assert draft_path_options.get(config).quantize_target_lm_head is True


def _quantizing_runner(target, draft):
    """A stand-in runner for TPUModelRunner._quantize_target_lm_head."""
    return SimpleNamespace(
        model=target,
        _is_async_drafter=draft is not None,
        _async_drafter=SimpleNamespace(draft_model=draft),
    )


@pytest.mark.parametrize("draft", ["bound", "none"])
def test_the_runner_quantizes_the_target_head_and_names_who_keeps_bf16(
    monkeypatch, draft
):
    """TPUModelRunner._quantize_target_lm_head gives the target its FP8 copy.
    A draft that bound the BF16 head keeps that module; the log line says
    whether a draft holds it."""
    from vllm_torchtpu.runner import tpu_runner

    if draft == "bound":
        held, target = _shared_draft()
    else:
        held, target = None, _Target()
    bf16 = target.lm_head
    lines = []
    monkeypatch.setattr(
        tpu_runner.logger, "info", lambda msg, *a, **k: lines.append(msg % a)
    )

    tpu_runner.TPUModelRunner._quantize_target_lm_head(_quantizing_runner(target, held))

    assert target.lm_head is not bf16
    assert target.lm_head._quant_mode == "fp8"
    if held is not None:
        assert held.lm_head is bf16
        assert gtt.head_precision(held.lm_head) == "bf16"
    expected = (
        "keeps the BF16 head it bound"
        if held is not None
        else "does not hold the BF16 head, which is freed"
    )
    assert [line for line in lines if line.startswith("Target lm_head: ")] == [
        f"Target lm_head: w8a8; the draft {expected}."
    ]


def _load_model_runner(monkeypatch, quantize, pp_is_last):
    """A CPU stand-in on which the real TPUModelRunner.load_model runs, as in
    tests/runner/test_model_hooks.py: the loader returns a _Target, and the
    drafter's load binds the target's BF16 head to a _Draft."""
    import contextlib

    from vllm_torchtpu import model_loader_patches, rope_in_graph_flag
    from vllm_torchtpu.layers.adapter import (
        dp_vocab_parallel,
        expert_placement,
        moe_skip_policy,
    )
    from vllm_torchtpu.runner import distributed_sampling, tpu_runner

    nullctx = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    real_device = torch.device
    monkeypatch.setattr(
        tpu_runner.torch,
        "device",
        lambda dev, *a, **k: real_device("cpu" if dev == "tpu" else dev, *a, **k),
    )
    monkeypatch.setattr(tpu_runner, "get_tpu_quantization_config", lambda cfg: None)
    monkeypatch.setattr(tpu_runner, "set_vllm_model_wrapper_context", nullctx)
    monkeypatch.setattr(tpu_runner, "set_current_vllm_config", nullctx)
    monkeypatch.setattr(moe_skip_policy, "bf16_policy_scope", nullctx)
    monkeypatch.setattr(expert_placement, "reset_model_state", lambda: None)
    monkeypatch.setattr(expert_placement, "check_routers_permuted", lambda: None)
    target = _Target()
    monkeypatch.setattr(
        tpu_runner,
        "get_model_loader",
        lambda cfg: SimpleNamespace(load_model=lambda **kw: target),
    )
    monkeypatch.setattr(tpu_runner, "validate_online_fp8", lambda *a: None)
    monkeypatch.setattr(
        dp_vocab_parallel, "check_layers_sharded_over_dp", lambda m: False
    )
    monkeypatch.setattr(
        distributed_sampling, "get_vocab_parallel_sampling_config", lambda c: None
    )
    monkeypatch.setattr(rope_in_graph_flag, "in_graph_enabled", lambda c: False)
    monkeypatch.setattr(
        model_loader_patches, "evict_loaded_weights_page_cache", lambda: None
    )
    monkeypatch.setattr(tpu_runner.megakernel_adapter, "maybe_create", lambda r: None)
    for flag in (
        "TPU_GREEDY_TOP_TOKENS",
        "TPU_ROPE_CACHE_TRUNCATE",
        "TPU_ROPE_CACHE_ROW_MAJOR",
        "TPU_MOE_HASH_TABLE_ROW_MAJOR",
        "FUSED_MOE_DECODE_KERNEL",
        "TPU_MOE_SKIP_PADDED_TOKENS",
        "USE_MOE_TP_DECODE_KERNEL",
    ):
        monkeypatch.setattr(tpu_runner.envs, flag, False)

    def load_async_drafter():
        draft = _Draft()
        utils.maybe_share_lm_head(
            draft, runner.model, draft_replicated=False, tp_layout_matches=True
        )
        runner._async_drafter = runner.drafter = SimpleNamespace(draft_model=draft)

    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="DraftHeadStandInForCausalLM", quantization=None
        ),
        kv_cache_manager=SimpleNamespace(),
        device_config=SimpleNamespace(),
        vllm_config=SimpleNamespace(
            additional_config={"tpu_draft_path": {"quantize_target_lm_head": quantize}},
            parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        ),
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        is_pooling_model=False,
        _pp_is_last=pp_is_last,
        _is_async_drafter=True,
        _get_sampling_generator=lambda: None,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _load_async_drafter=load_async_drafter,
        _relayout_tables=lambda model: None,
        _initialize_pallas_kernels=lambda: None,
        _install_model_all_reduce=lambda: None,
        _arm_hier_reduce_scatter=lambda: None,
        _update_num_xla_graphs=lambda case: None,
    )
    runner._quantize_target_lm_head = (
        lambda: tpu_runner.TPUModelRunner._quantize_target_lm_head(runner)
    )
    return runner, target


@pytest.mark.parametrize(
    ("quantize", "pp_is_last", "quantized"),
    [(True, True, True), (False, True, False), (True, False, False)],
    ids=["on", "off", "not_last_stage"],
)
def test_load_model_quantizes_the_target_head_after_the_draft_binds_it(
    monkeypatch, quantize, pp_is_last, quantized
):
    """load_model quantizes the target's head only with the field on and on
    the last pipeline stage, and only after the drafter loaded: the draft
    binds the BF16 head, and the target gets the FP8 copy."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner, target = _load_model_runner(monkeypatch, quantize, pp_is_last)
    bf16 = target.lm_head

    TPUModelRunner.load_model(runner)

    draft = runner._async_drafter.draft_model
    assert runner.model is target
    assert draft.lm_head is bf16
    assert getattr(bf16, "_quant_mode", None) is None
    assert gtt.head_precision(draft.lm_head) == "bf16"
    if quantized:
        assert target.lm_head is not bf16
        assert target.lm_head._quant_mode == "fp8"
    else:
        assert target.lm_head is bf16
