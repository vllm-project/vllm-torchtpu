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

import itertools
from enum import Enum
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import pytest
import torch
from vllm.config import (
    CompilationConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    set_current_vllm_config,
)

from vllm_torchtpu.layers.adapter import fused_moe
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    get_fused_moe_activation,
    resolve_silu_bf16,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16 import (  # noqa: E501
    VllmCompressedTensorsW4A16MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
    VllmDeepseekV4Mxfp4MoEMethod,
    VllmMxfp4MoEMethod,
)


class _Activation(Enum):
    SILU = "silu"


@pytest.mark.parametrize("activation", ["silu", _Activation.SILU])
def test_get_fused_moe_activation_preserves_standard_activations(activation):
    assert get_fused_moe_activation(activation, object()) == "silu"


def _vllm_config(**additional_config):
    return SimpleNamespace(additional_config=additional_config)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "activation",
    ["silu", "gelu", "swigluoai", "silu_and_mul_with_clamp", "situ:4.0:none"],
)
def test_resolve_silu_bf16_maps_only_silu(enabled, activation):
    expected = "silu_bf16" if enabled and activation == "silu" else activation
    assert resolve_silu_bf16(activation, enabled) == expected


class _Method(TpuMoEActivationMixin):
    pass


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("threshold", [0, 64])
def test_set_tpu_activation_reads_additional_config(monkeypatch, enabled, threshold):
    warnings = []
    monkeypatch.setattr(
        fused_moe,
        "get_current_vllm_config_or_none",
        lambda: _vllm_config(tpu_moe_silu_bf16=enabled),
    )
    monkeypatch.setattr(fused_moe.envs, "TPU_MOE_DENSE_EXPERT_THRESHOLD", threshold)
    monkeypatch.setattr(
        fused_moe.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    method = _Method()
    layer = SimpleNamespace(activation=_Activation.SILU, moe_config=None)

    expected = "silu_bf16" if enabled else "silu"
    assert method._set_tpu_activation(layer) == expected
    assert method._tpu_activation_str == expected
    assert method._tpu_topk_weights_float32 is False
    if enabled and threshold:
        assert len(warnings) == 1
        assert "tpu_moe_silu_bf16" in warnings[0]
        assert "TPU_MOE_DENSE_EXPERT_THRESHOLD=64" in warnings[0]
    else:
        assert warnings == []


@pytest.mark.parametrize("enabled", [False, True])
def test_set_tpu_activation_configures_topk_weights_float32(monkeypatch, enabled):
    monkeypatch.setattr(
        fused_moe,
        "get_current_vllm_config_or_none",
        lambda: _vllm_config(tpu_moe_topk_weights_float32=enabled),
    )
    layer = SimpleNamespace(activation=_Activation.SILU, moe_config=None)
    method, other = _Method(), _Method()

    # Only the silu_bf16 setting changes the activation.
    assert method._set_tpu_activation(layer) == "silu"
    # Stored per quant method, so another layer's method is unaffected.
    assert method._tpu_topk_weights_float32 is enabled
    assert other._tpu_topk_weights_float32 is False


@pytest.mark.parametrize("enabled", [False, True])
def test_mxfp4_methods_resolve_silu_bf16(monkeypatch, enabled):
    monkeypatch.setattr(
        fused_moe,
        "get_current_vllm_config_or_none",
        lambda: _vllm_config(tpu_moe_silu_bf16=enabled),
    )
    layer = SimpleNamespace(activation=_Activation.SILU, moe_config=None)

    plain = VllmMxfp4MoEMethod.__new__(VllmMxfp4MoEMethod)
    assert plain._set_tpu_activation(layer) == ("silu_bf16" if enabled else "silu")
    # DeepSeek-V4's clamped SiLU keeps float32 intermediates in both settings.
    clamped = VllmDeepseekV4Mxfp4MoEMethod.__new__(VllmDeepseekV4Mxfp4MoEMethod)
    assert clamped._set_tpu_activation(layer) == "silu_and_mul_with_clamp"


def test_w4a16_resolves_activation_at_weight_load():
    # Resolution reads additional_config and logs, which the compiled forward
    # must not do; the method stores the string at load like the others.
    assert issubclass(VllmCompressedTensorsW4A16MoEMethod, TpuMoEActivationMixin)


@pytest.mark.parametrize("limit", [4.0, 5.0, 7.0, 10.0])
def test_get_fused_moe_activation_encodes_swiglustep(limit):
    config = SimpleNamespace(swiglu_limit=limit)
    assert get_fused_moe_activation("swiglustep", config) == f"swiglustep:{limit}"


def test_get_fused_moe_activation_requires_swiglu_limit():
    with pytest.raises(AssertionError, match="swiglu_limit"):
        get_fused_moe_activation("swiglustep", SimpleNamespace(swiglu_limit=None))


@pytest.mark.parametrize(
    "linear_beta,expected",
    [
        (None, "situ:4.0:none"),
        (25.0, "situ:4.0:25.0"),
    ],
)
def test_get_fused_moe_activation_encodes_situ(linear_beta, expected):
    moe_config = SimpleNamespace(
        activation_situ_beta=4.0,
        activation_situ_linear_beta=linear_beta,
    )

    assert get_fused_moe_activation("situ", moe_config) == expected


def test_get_fused_moe_activation_requires_situ_beta():
    moe_config = SimpleNamespace(
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )

    with pytest.raises(AssertionError):
        get_fused_moe_activation("situ", moe_config)


@pytest.mark.tpu_test
def test_get_fused_moe_activation_compiles():
    @torch.compile(fullgraph=True)
    def compiled_fn(x, activation):
        act_str = get_fused_moe_activation(activation, None)
        if act_str == "silu":
            return x * 2
        return x

    res = compiled_fn(torch.ones(1).to("tpu"), _Activation.SILU)
    assert res.cpu() == 2.0


@pytest.mark.tpu_test
@pytest.mark.parametrize("limit", [5.0, 7.0, 10.0])
def test_shared_expert_swiglustep_compiles(limit):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SwigluStepAndMul

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("tpu"))):
        activation = SwigluStepAndMul(limit)
        x = torch.tensor(
            [[-20, -1, 0, limit, limit + 1, 20, -20, -limit, 2, limit, 20, -20]],
            dtype=torch.bfloat16,
        )
        expected = activation.forward_native(x)
        actual = torch.compile(activation, fullgraph=True)(x.to("tpu"))
        torch.testing.assert_close(actual.cpu(), expected)


def _assert_adapter_row_mask_matches_stock(
    *,
    t_per_rank: int,
    counts: list[int],
    local_experts: int,
    global_experts: int,
    topk: int,
    experts_start_val: int | None,
    zero_first_real_gate: bool = False,
) -> None:
    use_ep = experts_start_val is not None
    hidden, inter = 2048, 768
    num_tokens = t_per_rank * len(counts)
    dev = torch.device("tpu")
    gen = torch.Generator().manual_seed(0)
    w1 = (torch.randn(local_experts, hidden, 2 * inter, generator=gen) * 0.02).to(
        torch.bfloat16
    )
    w2 = (torch.randn(local_experts, inter, hidden, generator=gen) * 0.02).to(
        torch.bfloat16
    )
    x = torch.randn(num_tokens, hidden, generator=gen)
    pad = torch.zeros(num_tokens, dtype=torch.bool)
    for r, n in enumerate(counts):
        pad[r * t_per_rank + n : (r + 1) * t_per_rank] = True
    x[pad] *= 50

    rows = torch.arange(num_tokens)[:, None]
    ids = ((rows + 2 * torch.arange(topk)[None, :]) % global_experts).to(torch.int32)
    weights = torch.rand(num_tokens, topk, generator=gen) * 0.25 + 0.05
    if zero_first_real_gate and (~pad).any():
        weights[0, 0] = 0.0
    experts_start = (
        torch.tensor(experts_start_val, dtype=torch.int32).to(dev)
        if experts_start_val is not None
        else None
    )

    w1, w2, x, ids, weights, row_info = (
        t.to(dev)
        for t in (
            w1,
            w2,
            x.to(torch.bfloat16),
            ids,
            weights.to(torch.bfloat16),
            pad,
        )
    )

    fused_moe.prebuild_fused_moe_kernel(
        topk=topk, activation="silu", use_ep=use_ep, skip_padded_tokens=False
    )
    fused_moe.prebuild_fused_moe_kernel(
        topk=topk,
        activation="silu",
        use_ep=use_ep,
        skip_padded_tokens=True,
        has_row_info=True,
    )

    def stock(x, weights, ids, experts_start):
        return fused_moe.fused_moe_gmm(
            x,
            w1,
            w2,
            None,
            None,
            None,
            None,
            weights,
            ids,
            experts_start,
            topk,
            "silu",
            skip_padded_tokens=False,
        )

    def masked(x, weights, ids, experts_start, row_info):
        return fused_moe.fused_moe_gmm(
            x,
            w1,
            w2,
            None,
            None,
            None,
            None,
            weights,
            ids,
            experts_start,
            topk,
            "silu",
            skip_padded_tokens=True,
            row_info=row_info,
        )

    compile_opts = dict(backend="tpu", fullgraph=True, dynamic=False)
    ref = torch.compile(stock, **compile_opts)(x, weights, ids, experts_start).cpu()
    out = torch.compile(masked, **compile_opts)(
        x, weights, ids, experts_start, row_info
    ).cpu()
    assert torch.isfinite(out).all()
    if (~pad).any():
        assert torch.equal(out[~pad], ref[~pad])
    if pad.any():
        assert torch.equal(out[pad], torch.zeros_like(out[pad]))
        assert ref[pad].float().abs().max() > 0


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens,num_valid", [(16, 0), (16, 9), (16, 16)])
def test_adapter_row_mask_through_custom_op_matches_stock(num_tokens, num_valid):
    """fused_moe_gmm passes the boolean padding mask as row_info: real rows
    match the stock op bit for bit, padded rows (non-zero gates, perturbed
    hidden states) are dropped."""
    _assert_adapter_row_mask_matches_stock(
        t_per_rank=num_tokens,
        counts=[num_valid],
        local_experts=16,
        global_experts=16,
        topk=8,
        experts_start_val=None,
        zero_first_real_gate=True,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "t_per_rank, counts, experts_start_val",
    [
        # One-hot permute / unpermute path: single-rank and DP-gathered EP
        (16, [9], 0),
        (8, [6, 0, 8, 3], 8),
        # SparseCore ragged_gather_v2 permute gate (> 511 routed rows on v5p/7x)
        (64, [50, 0, 64, 7], 8),
        # SparseCore ragged_gather_reduce_v2 VMEM gate (~4,900 rows at H=2048 bf16)
        (320, [300, 0, 320, 7], 0),
        (320, [0, 0, 0, 0], 0),
    ],
)
def test_adapter_ep_row_mask_through_custom_op_matches_stock(
    t_per_rank, counts, experts_start_val
):
    """fused_moe_gmm with use_ep=True and boolean padding mask row_info:
    active rows match the stock EP op bit for bit and padded rows across every
    rank segment are exact zero (while non-zero in the stock reference)."""
    _assert_adapter_row_mask_matches_stock(
        t_per_rank=t_per_rank,
        counts=counts,
        local_experts=8,
        global_experts=16,
        topk=4,
        experts_start_val=experts_start_val,
    )


class _DecodeStepCase(NamedTuple):
    """Parameter bundle for decode-step routed-row calculation tests."""

    topk: int
    max_num_seqs: int
    compile_sizes: list[int] | None
    data_parallel_size: int
    draft_tokens: int
    expected: int


@pytest.mark.parametrize(
    "case",
    [
        _DecodeStepCase(10, 48, [48, 1024], 2, 0, 960),
        _DecodeStepCase(10, 12, [12, 1024], 8, 0, 960),
        _DecodeStepCase(10, 48, [16, 32, 64, 1024], 2, 0, 1280),
        _DecodeStepCase(10, 48, [1024, 16, 64, 32], 2, 0, 1280),
        _DecodeStepCase(10, 16, [0, -16, 32], 2, 0, 640),
        _DecodeStepCase(10, 48, [48, 192, 1024], 2, 3, 3840),
        _DecodeStepCase(10, 4096, [48, 1024], 1, 0, 10240),
        _DecodeStepCase(10, 48, None, 2, 0, 960),
        _DecodeStepCase(8, 1, [1, 16, 32], 1, 0, 8),
        _DecodeStepCase(10, 0, [16, 32], 2, 0, 0),
        _DecodeStepCase(-1, 16, [16, 32], 1, 0, 0),
        _DecodeStepCase(8, -1, [16, 32], 1, -2, 0),
        _DecodeStepCase(8, 16, [16, 32], 0, 0, 0),
        _DecodeStepCase(8, 16, [16, 32], -2, 0, 0),
        _DecodeStepCase(8, 16, [16, 32], 1, -1, 0),
    ],
)
def test_compute_routed_rows_per_decode_step(case: _DecodeStepCase) -> None:
    """Verify pure decode-step routed-row calculation across buckets and drafts."""
    actual = fused_moe.compute_routed_rows_per_decode_step(
        case.topk,
        max_num_seqs=case.max_num_seqs,
        data_parallel_size=case.data_parallel_size,
        num_speculative_tokens=case.draft_tokens,
        compile_sizes=case.compile_sizes,
    )
    assert actual == case.expected


def test_routed_rows_per_decode_step_returns_zero_without_vllm_config() -> None:
    """Verify routed_rows_per_decode_step returns 0 when no VllmConfig is active."""
    assert fused_moe.routed_rows_per_decode_step(topk=8) == 0


class _ConfigDecodeStepCase(NamedTuple):
    """Parameter bundle for VllmConfig-reading decode-step routed-row tests."""

    topk: int
    max_num_seqs: int
    compile_sizes: list[int | str] | None
    data_parallel_size: int
    draft_tokens: int | None
    expected: int
    unset_spec_tokens: bool = False


def _make_decode_step_vllm_config(
    *,
    max_num_seqs: int,
    compile_sizes: list[int | str] | None,
    data_parallel_size: int,
    draft_tokens: int | None,
    unset_spec_tokens: bool = False,
) -> SimpleNamespace:
    """Build a lightweight config bundle wrapping real vLLM sub-config dataclasses."""
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=1024,
        max_model_len=1024,
        is_encoder_decoder=False,
    )
    parallel_config = ParallelConfig(data_parallel_size=data_parallel_size)
    compilation_config = CompilationConfig(compile_sizes=compile_sizes)
    spec_config: SpeculativeConfig | SimpleNamespace | None = None
    if unset_spec_tokens:
        spec_config = SimpleNamespace(num_speculative_tokens=None)
    elif draft_tokens is not None:
        spec_config = SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=draft_tokens,
            prompt_lookup_max=3,
            prompt_lookup_min=1,
        )
    return SimpleNamespace(
        scheduler_config=scheduler_config,
        parallel_config=parallel_config,
        compilation_config=compilation_config,
        speculative_config=spec_config,
    )


@pytest.mark.parametrize(
    "case",
    [
        _ConfigDecodeStepCase(10, 48, [48, 1024], 2, None, 960),
        _ConfigDecodeStepCase(10, 48, [48, 192, 1024], 2, 3, 3840),
        _ConfigDecodeStepCase(10, 48, [1024, 16, 64, 32], 4, None, 2560),
        _ConfigDecodeStepCase(10, 48, None, 2, None, 960),
        _ConfigDecodeStepCase(8, 16, ["cudagraph_capture_sizes", 32], 2, None, 512),
        _ConfigDecodeStepCase(8, 16, ["cudagraph_capture_sizes"], 2, None, 256),
        _ConfigDecodeStepCase(10, 16, [16, 32], 2, None, 320, unset_spec_tokens=True),
    ],
)
def test_routed_rows_per_decode_step_reads_active_vllm_config(
    monkeypatch: pytest.MonkeyPatch,
    case: _ConfigDecodeStepCase,
) -> None:
    """Verify routed_rows_per_decode_step extracts scheduler, DP, spec, and buckets."""
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    cfg = _make_decode_step_vllm_config(
        max_num_seqs=case.max_num_seqs,
        compile_sizes=case.compile_sizes,
        data_parallel_size=case.data_parallel_size,
        draft_tokens=case.draft_tokens,
        unset_spec_tokens=case.unset_spec_tokens,
    )
    with set_current_vllm_config(cast("Any", cfg)):
        assert fused_moe.routed_rows_per_decode_step(case.topk) == case.expected


def test_routed_rows_per_decode_step_honors_torch_tpu_dp_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify routed_rows_per_decode_step uses ``utils.get_dp_size``."""
    expected_default_rows = 128
    expected_override_rows = 512
    cfg = _make_decode_step_vllm_config(
        max_num_seqs=16,
        compile_sizes=[16, 32],
        data_parallel_size=1,
        draft_tokens=None,
    )
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    with set_current_vllm_config(cast("Any", cfg)):
        assert fused_moe.routed_rows_per_decode_step(topk=8) == expected_default_rows
        monkeypatch.setenv("TORCH_TPU_DP_SIZE", "4")
        assert fused_moe.routed_rows_per_decode_step(topk=8) == expected_override_rows


def test_compute_routed_rows_per_decode_step_grid_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify decode-step row counts over empty buckets, None spec, and scaling."""
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    for topk, max_seqs, dp_size in itertools.product((1, 4, 8), (1, 16), (1, 2, 4)):
        base = fused_moe.compute_routed_rows_per_decode_step(
            topk,
            max_num_seqs=max_seqs,
            data_parallel_size=dp_size,
            num_speculative_tokens=0,
            compile_sizes=[],
        )
        assert base == topk * max_seqs * dp_size
        scaled = fused_moe.compute_routed_rows_per_decode_step(
            2 * topk,
            max_num_seqs=max_seqs,
            data_parallel_size=dp_size,
            num_speculative_tokens=0,
            compile_sizes=[],
        )
        assert scaled == 2 * base
        cfg = _make_decode_step_vllm_config(
            max_num_seqs=max_seqs,
            compile_sizes=[],
            data_parallel_size=dp_size,
            draft_tokens=None,
            unset_spec_tokens=True,
        )
        with set_current_vllm_config(cast("Any", cfg)):
            assert fused_moe.routed_rows_per_decode_step(topk) == base
