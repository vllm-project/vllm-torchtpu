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
"""CPU unit tests for the out-of-tree TPU GemmaRMSNorm adapter."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
from torch import nn
from vllm import ir
from vllm.config import DeviceConfig, LoadConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import IrOpPriorityConfig
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from vllm_torchtpu import additional_config_flags, patch_registry
from vllm_torchtpu.layers.adapter.layernorm import (
    FOLDED_WEIGHT_BUFFER,
    TpuGemmaRMSNorm,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
from vllm_torchtpu.weight_sync.manifest_generator import generate_manifest_dict


def _make_config(*, additional_config: dict[str, Any] | None = None) -> VllmConfig:
    return VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        additional_config={} if additional_config is None else additional_config,
    )


def _ir_priority(provider: str) -> IrOpPriorityConfig:
    return IrOpPriorityConfig.with_default(
        ["native"],
        rms_norm=[provider],
        fused_add_rms_norm=[provider],
    )


def test_tpu_gemma_rmsnorm_registered_via_oot_and_patch_registry() -> None:
    expected_patch = patch_registry.Patch(
        "vllm_torchtpu.layers.adapter.layernorm",
        ("platform_activation", "worker_init"),
    )
    assert expected_patch in patch_registry.PATCHES
    assert (
        additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY
        not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    )

    assert op_registry_oot["GemmaRMSNorm"] is TpuGemmaRMSNorm
    with set_current_vllm_config(_make_config()):
        norm = GemmaRMSNorm(16)
    assert type(norm) is TpuGemmaRMSNorm
    assert getattr(norm.weight, "dummy_weight_value", None) == 0.0
    assert FOLDED_WEIGHT_BUFFER in norm._buffers
    assert FOLDED_WEIGHT_BUFFER in norm._non_persistent_buffers_set


@pytest.mark.parametrize(
    "extra",
    [{}, {additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: False}],
    ids=["unset", "false"],
)
def test_default_flag_off_leaves_weight_unfolded(
    extra: dict[str, Any],
) -> None:
    with set_current_vllm_config(_make_config(additional_config=extra)):
        norm = cast(TpuGemmaRMSNorm, GemmaRMSNorm(32).to(torch.bfloat16))

    assert norm._fold_weight is False
    assert norm._folded_weight is None

    with torch.no_grad():
        norm.weight.copy_(torch.linspace(-0.5, 0.5, 32, dtype=torch.bfloat16))
    before = norm.weight.detach().clone()
    norm.process_weights_after_loading()

    assert norm._folded_weight is None
    assert FOLDED_WEIGHT_BUFFER not in dict(norm.named_buffers())
    assert norm.weight.dtype == torch.bfloat16
    assert torch.equal(norm.weight, before)
    assert set(norm.state_dict()) == {"weight"}


def test_flag_on_folds_fp32_buffer_idempotently_preserving_raw_weight() -> None:
    with set_current_vllm_config(
        _make_config(
            additional_config={
                additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True
            }
        )
    ):
        norm = cast(TpuGemmaRMSNorm, GemmaRMSNorm(32).to(torch.bfloat16))

    assert norm._fold_weight is True
    assert norm._folded_weight is None
    assert getattr(norm.weight, "dummy_weight_value", None) == 0.0

    g = torch.Generator().manual_seed(42)
    w1 = torch.randn(32, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(w1)

    norm.process_weights_after_loading()
    assert FOLDED_WEIGHT_BUFFER in dict(norm.named_buffers())
    folded_buf = norm._folded_weight
    assert folded_buf is not None
    assert folded_buf.dtype == torch.float32
    assert torch.equal(folded_buf, w1.float() + 1.0)
    assert norm.weight.dtype == torch.bfloat16
    assert torch.equal(norm.weight, w1)
    assert set(norm.state_dict()) == {"weight"}

    # Repeated invocation must be idempotent and keep buffer identity.
    norm.process_weights_after_loading()
    assert norm._folded_weight is folded_buf
    assert torch.equal(norm._folded_weight, w1.float() + 1.0)

    # In-place weight update followed by reload updates the folded buffer in place.
    w2 = torch.randn(32, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(w2)
    norm.process_weights_after_loading()
    assert norm._folded_weight is folded_buf
    assert torch.equal(norm._folded_weight, w2.float() + 1.0)
    assert torch.equal(norm.weight, w2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("ir_provider", ["tpu", "native"])
@pytest.mark.parametrize("fold_after_load", [False, True])
def test_forward_matches_upstream_native(
    dtype: torch.dtype,
    with_residual: bool,
    ir_provider: str,
    fold_after_load: bool,
) -> None:
    TpuPlatform.import_ir_kernels()
    g = torch.Generator().manual_seed(7)
    hidden_size = 64

    with set_current_vllm_config(
        _make_config(
            additional_config={
                additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True
            }
        )
    ):
        norm = cast(TpuGemmaRMSNorm, GemmaRMSNorm(hidden_size, eps=1e-6).to(dtype))
    with torch.no_grad():
        norm.weight.copy_((0.25 * torch.randn(hidden_size, generator=g)).to(dtype))
    if fold_after_load:
        norm.process_weights_after_loading()

    x = torch.randn(8, hidden_size, generator=g).to(dtype)
    residual = (
        torch.randn(8, hidden_size, generator=g).to(dtype) if with_residual else None
    )
    ref_x = x.clone()
    ref_residual = residual.clone() if residual is not None else None

    with _ir_priority(ir_provider).set_priority():
        actual = norm.forward_native(x, residual)
        expected = GemmaRMSNorm.forward_native(norm, ref_x, ref_residual)

    if with_residual:
        actual_out, actual_res = cast(tuple[torch.Tensor, torch.Tensor], actual)
        expected_out, expected_res = cast(tuple[torch.Tensor, torch.Tensor], expected)
        torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
        torch.testing.assert_close(actual_res, expected_res, rtol=0, atol=0)
    else:
        actual_out = cast(torch.Tensor, actual)
        expected_out = cast(torch.Tensor, expected)
        torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)


def test_torch_compile_fullgraph_tracks_reloaded_folded_buffer() -> None:
    TpuPlatform.import_ir_kernels()
    g = torch.Generator().manual_seed(11)
    hidden_size = 32

    with set_current_vllm_config(
        _make_config(
            additional_config={
                additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True
            }
        )
    ):
        norm = cast(TpuGemmaRMSNorm, GemmaRMSNorm(hidden_size).to(torch.bfloat16))
    with torch.no_grad():
        norm.weight.copy_(torch.randn(hidden_size, generator=g).to(torch.bfloat16))
    norm.process_weights_after_loading()

    compiled = torch.compile(norm, backend="eager", fullgraph=True)
    x = torch.randn(4, hidden_size, generator=g).to(torch.bfloat16)

    with _ir_priority("tpu").set_priority():
        torch.testing.assert_close(compiled(x), norm.forward_native(x), rtol=0, atol=0)

        new_w = torch.randn(hidden_size, generator=g).to(torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(new_w)
        norm.process_weights_after_loading()
        torch.testing.assert_close(compiled(x), norm.forward_native(x), rtol=0, atol=0)


@pytest.mark.parametrize("fold", [False, True])
def test_dummy_model_loader_preserves_zero_weight_and_folds_to_one(fold: bool) -> None:
    TpuPlatform.import_ir_kernels()

    class _NormModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = GemmaRMSNorm(16).to(torch.bfloat16)

    with set_current_vllm_config(
        _make_config(
            additional_config={
                additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: fold
            }
        )
    ):
        model = _NormModel()

    norm = cast(TpuGemmaRMSNorm, model.norm)
    loader = DummyModelLoader(LoadConfig(load_format="dummy"))
    loader.load_weights(model, cast(Any, None))
    assert torch.equal(norm.weight, torch.zeros(16, dtype=torch.bfloat16))

    finalize_model_weights(model, torch.device("cpu"))
    assert torch.equal(norm.weight, torch.zeros(16, dtype=torch.bfloat16))
    if fold:
        assert norm._folded_weight is not None
        assert torch.equal(norm._folded_weight, torch.ones(16, dtype=torch.float32))
    else:
        assert norm._folded_weight is None

    x = torch.randn(2, 16, dtype=torch.bfloat16)
    with _ir_priority("tpu").set_priority():
        actual = norm.forward_native(x)
        expected = GemmaRMSNorm.forward_native(norm, x.clone())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fold_after_load", [False, True])
def test_manifest_generator_supports_unfolded_and_rejects_folded(
    fold_after_load: bool,
) -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = GemmaRMSNorm(16).to(torch.bfloat16)

    with set_current_vllm_config(
        _make_config(
            additional_config={
                additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: False
            }
        )
    ):
        unfolded_model = _ToyModel()
    cast(TpuGemmaRMSNorm, unfolded_model.norm).process_weights_after_loading()
    manifest = generate_manifest_dict(unfolded_model, tp_size=1)
    assert manifest["rules"] == [
        {
            "source_keys": ["norm.weight"],
            "target_keys": ["norm.weight"],
            "ops": [],
            "sharding": [None],
        }
    ]

    with set_current_vllm_config(
        _make_config(
            additional_config={
                additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True
            }
        )
    ):
        folded_model = _ToyModel()
    if fold_after_load:
        cast(TpuGemmaRMSNorm, folded_model.norm).process_weights_after_loading()
    with pytest.raises(
        NotImplementedError,
        match=additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY,
    ):
        generate_manifest_dict(folded_model, tp_size=1)


@pytest.mark.parametrize("with_residual", [False, True])
def test_forward_reads_folded_weight_buffer_eager_and_compiled(
    with_residual: bool,
) -> None:
    """Mutate ``norm.weight`` without refolding so any fallback ignoring
    ``_folded_weight`` diverges from both eager and compiled calls."""
    TpuPlatform.import_ir_kernels()
    g = torch.Generator().manual_seed(19)
    hidden_size = 32

    with set_current_vllm_config(
        _make_config(
            additional_config={
                additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True
            }
        )
    ):
        norm = cast(TpuGemmaRMSNorm, GemmaRMSNorm(hidden_size).to(torch.bfloat16))
    with torch.no_grad():
        w1 = torch.randn(hidden_size, generator=g).to(torch.bfloat16)
        norm.weight.copy_(w1)
    norm.process_weights_after_loading()
    assert norm._folded_weight is not None

    # Diverge raw `weight` from `_folded_weight` without re-folding.
    with torch.no_grad():
        norm.weight.copy_((w1 + 2.0).to(torch.bfloat16))

    compiled = torch.compile(norm, backend="eager", fullgraph=True)
    x = torch.randn(4, hidden_size, generator=g).to(torch.bfloat16)
    res = (
        torch.randn(4, hidden_size, generator=g).to(torch.bfloat16)
        if with_residual
        else None
    )

    with _ir_priority("tpu").set_priority():
        if with_residual:
            assert res is not None
            eager_out, eager_res = norm(x.clone(), res.clone())
            comp_out, comp_res = compiled(x.clone(), res.clone())
            exp_out, exp_res = ir.ops.fused_add_rms_norm(
                x.clone(), res.clone(), norm._folded_weight, norm.variance_epsilon
            )
            ref_out, _ = GemmaRMSNorm.forward_native(norm, x.clone(), res.clone())
            assert eager_out.dtype == torch.bfloat16
            assert comp_out.dtype == torch.bfloat16
            torch.testing.assert_close(eager_out, exp_out, rtol=0, atol=0)
            torch.testing.assert_close(eager_res, exp_res, rtol=0, atol=0)
            torch.testing.assert_close(comp_out, exp_out, rtol=0, atol=0)
            torch.testing.assert_close(comp_res, exp_res, rtol=0, atol=0)
            assert not torch.equal(eager_out, ref_out)
        else:
            eager_out = norm(x.clone())
            comp_out = compiled(x.clone())
            exp_out = ir.ops.rms_norm(
                x.clone(), norm._folded_weight, norm.variance_epsilon
            )
            ref_out = GemmaRMSNorm.forward_native(norm, x.clone())
            assert eager_out.dtype == torch.bfloat16
            assert comp_out.dtype == torch.bfloat16
            torch.testing.assert_close(eager_out, exp_out, rtol=0, atol=0)
            torch.testing.assert_close(comp_out, exp_out, rtol=0, atol=0)
            assert not torch.equal(eager_out, ref_out)


def test_weight_transfer_config_rejects_folded_norm_at_init() -> None:
    cfg_on = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        additional_config={additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True},
        weight_transfer_config=WeightTransferConfig(backend="raiden"),
    )
    with (
        set_current_vllm_config(cfg_on),
        pytest.raises(
            NotImplementedError,
            match=additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY,
        ),
    ):
        GemmaRMSNorm(16)

    cfg_off = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        additional_config={
            additional_config_flags.FOLD_GEMMA_RMSNORM_WEIGHT_KEY: False
        },
        weight_transfer_config=WeightTransferConfig(backend="raiden"),
    )
    with set_current_vllm_config(cfg_off):
        norm = GemmaRMSNorm(16)
    assert type(norm) is TpuGemmaRMSNorm
