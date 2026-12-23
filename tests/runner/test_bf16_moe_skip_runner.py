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
"""Runner-side tests for BF16 MoE padded-token skipping."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.additional_config_flags import MOE_DEVICE_PADDING_MASK_KEY
from vllm_torchtpu.layers.adapter import moe_skip_policy as msp
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.quantization import unquantized
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_w4an_mxfp4 as mxfp4_moe_mod,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.runner import tpu_runner as runner_module
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer


def _runner():
    runner = object.__new__(TPUModelRunner)
    runner._token_padding_state = None
    runner._bf16_moe_skip_policy = msp.Bf16MoeSkipPolicy(enabled=False)
    runner._last_sequence_layout_plan = None
    runner._unfenced_h2d_sources = []
    return runner


def _step(runner, valid: int, padded: int) -> None:
    runner._last_sequence_layout_plan = SimpleNamespace(
        kind=runner_module.SequenceLayoutKind.ALL, local_num_tokens=valid
    )
    runner._token_padding_update(padded)


def _supported_runner(monkeypatch):
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    monkeypatch.delenv("TPU_MOE_COLLECTION_CHUNK_SIZE", raising=False)
    monkeypatch.delenv("TPU_MOE_SEQUENCE_PARALLEL", raising=False)
    monkeypatch.delenv("USE_MOE_TP_DECODE_KERNEL", raising=False)
    monkeypatch.delenv("FUSED_MOE_DECODE_KERNEL", raising=False)

    runner = _runner()
    runner.vllm_config = SimpleNamespace(quant_config=VllmUnquantizedConfig())
    runner.parallel_config = SimpleNamespace(
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=False,
        use_sequence_parallel_moe=False,
    )
    runner.speculative_config = None
    runner.drafter = None
    runner.lora_config = None
    return runner


def test_every_step_updates_padding_state_including_full_buckets():
    """Single graph: every step, full buckets included, writes the padding
    mask before forward."""
    runner = _runner()
    state = token_padding.TokenPaddingState.create(
        256,
        "cpu",
        retain_host=lambda host: runner._unfenced_h2d_sources.append((host, None)),
    )
    runner._token_padding_state = state
    for valid, padded in [(15, 16), (16, 16), (255, 256), (256, 256), (3, 32)]:
        _step(runner, valid, padded)
        expected_mask = [False] * 256
        expected_mask[valid:padded] = [True] * (padded - valid)
        assert state.local_padding_mask.tolist() == expected_mask
        assert runner._unfenced_h2d_sources[-1][0].tolist() == expected_mask
    assert len(runner._unfenced_h2d_sources) == 5


def _load_model_runner(
    monkeypatch, *, additional_config: dict | None = None
) -> TPUModelRunner:
    from tests.runner.test_model_hooks import patch_load_model_deps

    events: list[str] = []
    patch_load_model_deps(
        monkeypatch, torch.nn.Linear(1, 1), events, skip_padded_tokens=True
    )
    runner = _runner()
    runner._pcp_enabled = False
    runner.pcp_manager = None
    runner.model_config = SimpleNamespace(
        architecture="ToyPaddingForCausalLM", quantization=None
    )
    runner.kv_cache_manager = SimpleNamespace()
    runner.device_config = SimpleNamespace()
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        additional_config={} if additional_config is None else additional_config,
    )
    runner.load_config = None
    runner.mesh = None
    runner.lora_config = None
    runner.drafter = None
    runner.device = torch.device("cpu")
    runner.max_num_tokens = 8
    runner.max_num_reqs = 4
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.is_pooling_model = True
    runner._pp_is_last = True
    runner.speculative_config = None
    runner._resolve_bf16_moe_skip_policy = lambda: None
    runner._prompt_logprobs_unsupported_reason = lambda: None
    runner._resolve_static_pooler = lambda: None
    runner._initialize_pallas_kernels = lambda: None
    runner._install_model_all_reduce = lambda: None
    runner._arm_hier_reduce_scatter = lambda: None
    runner._update_num_xla_graphs = lambda case: None
    return runner


def test_load_model_wires_token_padding_host_retention(monkeypatch):
    """load_model wires retain_h2d_source into TokenPaddingState for all callers."""
    runner = _load_model_runner(monkeypatch)

    try:
        TPUModelRunner.load_model(runner)
        assert runner._token_padding_state is not None
        _step(runner, 3, 6)
        token_padding.mark_padding(1, 4)
        runner._token_padding_state.update(2, 5)
    finally:
        token_padding.set_padding_state(None)

    assert len(runner._unfenced_h2d_sources) == 3
    expected = [
        [False, False, False, True, True, True, False, False],
        [False, True, True, True, False, False, False, False],
        [False, False, True, True, True, False, False, False],
    ]
    for (host, release), want in zip(runner._unfenced_h2d_sources, expected):
        assert host.tolist() == want
        assert callable(release)


def test_load_model_wires_device_qsl_mask(monkeypatch):
    runner = _load_model_runner(
        monkeypatch, additional_config={MOE_DEVICE_PADDING_MASK_KEY: True}
    )
    try:
        TPUModelRunner.load_model(runner)
        assert runner._token_padding_state is not None
        assert runner._token_padding_state.use_device_qsl_mask is True
    finally:
        token_padding.set_padding_state(None)


@pytest.mark.parametrize(
    "case, expected_match",
    [
        ("pcp_static", "SequenceLayoutKind.ALL"),
        ("pcp_manager", "SequenceLayoutKind.ALL"),
        ("mxfp4", "MXFP4"),
        ("dflash", "DFlash"),
    ],
)
def test_load_model_rejects_unsupported_device_qsl_mask(
    monkeypatch, case: str, expected_match: str
):
    runner = _load_model_runner(
        monkeypatch, additional_config={MOE_DEVICE_PADDING_MASK_KEY: True}
    )
    if case == "pcp_static":
        runner._pcp_enabled = True
    elif case == "pcp_manager":
        runner.pcp_manager = object()
    elif case == "mxfp4":
        mxfp4_layer = torch.nn.Linear(1, 1)
        mxfp4_layer.quant_method = object.__new__(
            mxfp4_moe_mod.VllmCompressedTensorsW4ANMxfp4MoEMethod
        )
        monkeypatch.setattr(
            "vllm_torchtpu.runner.tpu_runner.get_model_loader",
            lambda cfg: SimpleNamespace(load_model=lambda **kw: mxfp4_layer),
        )
    elif case == "dflash":
        runner.drafter = object.__new__(DFlashProposer)

    with pytest.raises(NotImplementedError, match=expected_match):
        TPUModelRunner.load_model(runner)


def test_build_device_is_padding():
    runner = _runner()
    qsl = torch.tensor([0, 2, 5, 5], dtype=torch.int32)
    meta = {
        "layer0": AttentionMetadata(
            input_positions=None,
            query_start_loc=qsl,
            sequence_layout_kind=runner_module.SequenceLayoutKind.ALL.value,
        )
    }

    assert runner._build_device_is_padding(meta, 8) is None

    state = token_padding.TokenPaddingState.create(
        16, torch.device("cpu"), use_device_qsl_mask=True
    )

    def _fail_copy(*_args, **_kwargs):
        raise AssertionError("unexpected H2D copy on local_padding_mask")

    state.local_padding_mask.copy_ = _fail_copy  # type: ignore[method-assign]
    runner._token_padding_state = state

    real_mask = runner._build_device_is_padding(meta, 8)
    assert real_mask is not None
    assert real_mask.tolist() == [False] * 5 + [True] * 3

    dummy_mask = runner._build_device_is_padding(meta, 8, all_padded=True)
    assert dummy_mask is not None
    assert dummy_mask.tolist() == [True] * 8


def test_resolve_bf16_policy_supported_enables_skipping(monkeypatch):
    runner = _supported_runner(monkeypatch)
    policy = runner._resolve_bf16_moe_skip_policy()
    assert policy.enabled is True
    assert policy.fallback_reason is None

    # Setting TPU_MOE_SEQUENCE_PARALLEL=1 on chunked DP+EP where
    # parallel_config.use_sequence_parallel_moe is False must still enable
    # skipping (no layer is sequence-parallel).
    monkeypatch.setenv("TPU_MOE_SEQUENCE_PARALLEL", "1")
    monkeypatch.setenv("TPU_MOE_COLLECTION_CHUNK_SIZE", "16")
    runner.parallel_config.data_parallel_size = 2
    runner.parallel_config.enable_expert_parallel = True
    dp_policy = runner._resolve_bf16_moe_skip_policy()
    assert dp_policy.enabled is True
    assert dp_policy.fallback_reason is None


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda r, mp: mp.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0"), None),
        (
            lambda r, mp: setattr(r.vllm_config, "quant_config", object()),
            "quantized model",
        ),
        (
            lambda r, mp: setattr(r.parallel_config, "pipeline_parallel_size", 2),
            "pipeline_parallel_size",
        ),
        (
            lambda r, mp: setattr(
                r.parallel_config, "prefill_context_parallel_size", 2
            ),
            "prefill_context_parallel_size",
        ),
        (
            lambda r, mp: setattr(r.parallel_config, "decode_context_parallel_size", 2),
            "decode_context_parallel_size",
        ),
        (
            lambda r, mp: (
                setattr(r.parallel_config, "use_sequence_parallel_moe", True),
                mp.setenv("TPU_MOE_COLLECTION_CHUNK_SIZE", "16"),
            ),
            "sequence-parallel",
        ),
        (lambda r, mp: mp.setenv("USE_MOE_TP_DECODE_KERNEL", "1"), "fused MoE decode"),
        (lambda r, mp: mp.setenv("FUSED_MOE_DECODE_KERNEL", "1"), "fused MoE decode"),
        (lambda r, mp: setattr(r, "drafter", object()), "speculative"),
        (lambda r, mp: setattr(r, "lora_config", object()), "LoRA"),
    ],
)
def test_resolve_bf16_policy_falls_back_early(monkeypatch, mutate, expected):
    runner = _supported_runner(monkeypatch)
    mutate(runner, monkeypatch)
    policy = runner._resolve_bf16_moe_skip_policy()
    assert policy.enabled is False
    if expected is None:
        assert policy.fallback_reason is None
    else:
        assert policy.fallback_reason is not None and expected in policy.fallback_reason


def test_draft_moe_layers_follow_the_runner_policy(monkeypatch):
    """Flag on with an MTP / EAGLE drafter, in load_model order.

    Speculative decoding turns the policy off, so TokenPaddingState tracks no
    valid-token count. The drafter loads after the target's policy scope has
    closed; its BF16 MoE layers must still take the runner's policy and run
    the stock path instead of reading the missing count.
    """
    runner = _supported_runner(monkeypatch)
    drafter = object.__new__(Eagle3Proposer)
    runner.drafter = drafter
    runner.speculative_config = SimpleNamespace()
    monkeypatch.setattr(
        unquantized.UnquantizedFusedMoEMethod, "__init__", lambda self, moe: None
    )
    moe_cfg = SimpleNamespace(
        experts_per_token=2,
        has_bias=False,
        moe_parallel_config=SimpleNamespace(use_ep=False),
    )

    runner._bf16_moe_skip_policy = runner._resolve_bf16_moe_skip_policy()
    policy = runner._bf16_moe_skip_policy
    assert policy.enabled is False
    assert policy.fallback_reason == "speculative decoding"

    with msp.bf16_policy_scope(policy):
        target_method = VllmUnquantizedFusedMoEMethod(moe_cfg)
    assert target_method._skip_padded_tokens is False
    runner.model = SimpleNamespace()

    draft_methods: list[VllmUnquantizedFusedMoEMethod] = []

    def _load_draft(target_model):
        assert target_model is runner.model
        assert msp.get_active_bf16_policy() is policy
        draft_methods.append(VllmUnquantizedFusedMoEMethod(moe_cfg))

    monkeypatch.setattr(drafter, "load_model", _load_draft, raising=False)
    runner._load_async_drafter()
    assert msp.get_active_bf16_policy() is None
    assert [m._skip_padded_tokens for m in draft_methods] == [False]

    state = token_padding.TokenPaddingState.create(16, "cpu")

    calls: list[dict] = []
    weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    ids = torch.zeros(4, 2, dtype=torch.int32)
    monkeypatch.setattr(
        unquantized.moe_routing,
        "route",
        lambda layer, x, logits, **kwargs: (weights, ids),
    )
    monkeypatch.setattr(
        unquantized, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(
        unquantized,
        "fused_moe_gmm",
        lambda **kwargs: (calls.append(kwargs), kwargs["hidden_states"])[1],
    )
    draft_layer = SimpleNamespace(
        w13_weight=torch.zeros(4, 128, 256, dtype=torch.bfloat16),
        w2_weight=torch.zeros(4, 128, 128, dtype=torch.bfloat16),
        _experts_start=torch.zeros((), dtype=torch.int32),
        moe_config=moe_cfg,
    )
    draft_method = draft_methods[0]
    draft_method._tpu_activation_str = "silu"
    token_padding.set_padding_state(state)
    try:
        draft_method._forward_monolithic_tpu(
            draft_layer,
            torch.ones(4, 128, dtype=torch.bfloat16),
            torch.zeros(4, 4, dtype=torch.bfloat16),
        )
    finally:
        token_padding.set_padding_state(None)
    assert len(calls) == 1
    assert calls[0]["skip_padded_tokens"] is False
    assert calls[0]["row_info"] is None
