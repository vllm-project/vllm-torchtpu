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
"""The model-owned FP8 MoE method, on CPU."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.models.qwen4_exp.experimental import moe_method
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.adaptive_fused_moe import (
    vllm_adapter as adaptive_moe,
)


def _shared_method():
    return VllmFp8MoEMethodTPU.__new__(VllmFp8MoEMethodTPU)


@pytest.mark.parametrize("ag_lead", [False, True])
@pytest.mark.parametrize("sp", [False, True])
def test_own_moe_layer_swaps_only_the_shared_fp8_method(sp, ag_lead, monkeypatch):
    if ag_lead:
        monkeypatch.setenv("MOE_ADAPTIVE_AG_LEAD_AXIS", "1")
    else:
        monkeypatch.delenv("MOE_ADAPTIVE_AG_LEAD_AXIS", raising=False)
    layer = torch.nn.Module()
    layer.quant_method = method = _shared_method()
    assert moe_method.own_moe_layer(layer, sequence_parallel_variant=sp)
    assert layer.quant_method is method
    assert type(method) is moe_method.Qwen4ExpFp8MoEMethod
    assert getattr(layer, adaptive_moe.AG_LEAD_AXIS_ATTR) is ag_lead
    assert getattr(layer, adaptive_moe.SEQUENCE_PARALLEL_VARIANT_ATTR) is sp

    other = torch.nn.Module()
    other.quant_method = NS()
    assert not moe_method.own_moe_layer(other, sequence_parallel_variant=True)
    assert not hasattr(other, adaptive_moe.AG_LEAD_AXIS_ATTR)


def _owned(adaptive):
    method = _shared_method()
    method.__class__ = moe_method.Qwen4ExpFp8MoEMethod
    method._use_adaptive_fused_moe = adaptive
    return method


def test_apply_runs_the_fused_decode_first(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: "decoded", raising=False
    )
    assert _owned(True).apply_monolithic(NS(), None, None) == "decoded"


def test_apply_runs_the_model_adaptive_op_with_its_scales(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: None, raising=False
    )
    seen = []
    monkeypatch.setattr(
        adaptive_moe,
        "run_adaptive_fused_moe",
        lambda owner, x, w1, w2, s1, s2, logits: seen.append((s1, s2)) or "out",
    )
    layer = torch.nn.Module()
    layer.w13_weight = layer.w2_weight = None
    layer.w13_weight_scale_inv = torch.ones(4, 1, 1, 8)
    layer.w2_weight_scale_inv = torch.ones(4, 1, 1, 6)
    assert _owned(True).apply_monolithic(layer, "x", "logits") == "out"
    ((s1, s2),) = seen
    assert s1.shape == (4, 1, 1, 8)
    assert s2.shape == (4, 1, 1, 6)


def test_apply_without_adaptive_keeps_the_shared_path(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: None, raising=False
    )
    monkeypatch.setattr(
        VllmFp8MoEMethodTPU, "apply_monolithic", lambda self, *a: "shared"
    )
    assert _owned(False).apply_monolithic(NS(), "x", "logits") == "shared"


def test_nonep_moe_env_knobs_are_registered_and_validated(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import envs

    expected_names = (
        "TPU_MOE_NONEP_GATHER",
        "TPU_MOE_NONEP_PERMUTE",
        "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT",
        "TPU_MOE_NONEP_FUSED_MLP",
        "TPU_MOE_NONEP_COMBINE_PACKED",
        "TPU_MOE_NONEP_COMBINE_PRESORTED",
        "TPU_MOE_NONEP_GMM_BUCKET",
        "TPU_SC_COMBINE_DENSE",
        "TPU_MOE_NONEP_RFORM_PORT",
        "TPU_MOE_COMBINE_PRESORTED",
        "TPU_MOE_NONEP_DISPATCH_CHUNKS",
        "FUSED_MOE_DECODE_COMPACT_ROWS",
        "FUSED_MOE_DECODE_COMPACT_PIPE",
        "FUSED_MOE_DECODE_COMPACT_PIPE_ROWS",
    )
    for name in expected_names:
        assert name in envs.environment_variables, name

    monkeypatch.delenv("TPU_MOE_NONEP_FUSED_MLP", raising=False)
    assert envs.TPU_MOE_NONEP_FUSED_MLP is False
    monkeypatch.setenv("TPU_MOE_NONEP_FUSED_MLP", "1")
    assert envs.TPU_MOE_NONEP_FUSED_MLP is True

    monkeypatch.setenv("TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT", "2")
    assert int(envs.TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT) == 2
    monkeypatch.setenv("TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT", "3")
    with pytest.raises(ValueError):
        _ = envs.TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT
    monkeypatch.delenv("TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT")
    assert envs.TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT == "1"

    monkeypatch.setenv("TPU_MOE_NONEP_DISPATCH_CHUNKS", "2")
    assert envs.TPU_MOE_NONEP_DISPATCH_CHUNKS == "2"
    monkeypatch.setenv("TPU_MOE_NONEP_DISPATCH_CHUNKS", "3")
    with pytest.raises(ValueError):
        _ = envs.TPU_MOE_NONEP_DISPATCH_CHUNKS
    monkeypatch.delenv("TPU_MOE_NONEP_DISPATCH_CHUNKS")
    assert envs.TPU_MOE_NONEP_DISPATCH_CHUNKS == "1"


def _nonep_layer(use_ep: bool = False):
    layer = torch.nn.Module()
    layer.moe_config = NS(
        experts_per_token=10,
        moe_parallel_config=NS(use_ep=use_ep),
    )
    layer._experts_start = torch.zeros((), dtype=torch.int32) if use_ep else None
    layer.w13_weight = "w13"
    layer.w2_weight = "w2"
    layer.w13_weight_scale_inv = "s13"
    layer.w2_weight_scale_inv = "s2"
    return layer


def test_apply_routes_non_ep_optimizations_to_model_owned_nonep_moe(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.nonep_moe import (
        vllm_adapter as nonep_moe,
    )

    monkeypatch.setenv("TPU_MOE_NONEP_GATHER", "sc_padded")
    monkeypatch.setenv("TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT", "2")
    monkeypatch.setenv("TPU_SC_COMBINE_DENSE", "reg")
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: None, raising=False
    )
    monkeypatch.setattr(
        moe_method, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(
        moe_method.moe_routing,
        "route",
        lambda layer, x, logits, topk_weights_float32: ("wts", "ids"),
    )
    padded_calls = []
    monkeypatch.setattr(
        moe_method.token_padding,
        "zero_routing_weights_for_padding",
        lambda ids, wts, is_local_tensor: (
            padded_calls.append(is_local_tensor) or ("ids_z", "wts_z")
        ),
    )
    seen = []
    monkeypatch.setattr(
        nonep_moe,
        "fused_moe_gmm",
        lambda **kw: seen.append(kw) or "nonep_out",
    )

    method = _owned(False)
    method._tpu_activation_str = "silu"
    method._tpu_topk_weights_float32 = False
    layer = _nonep_layer(use_ep=False)
    assert method.apply_monolithic(layer, "x", "logits") == "nonep_out"
    assert padded_calls == [False]
    assert len(seen) == 1
    call = seen[0]
    assert call["topk"] == 10
    assert call["activation"] == "silu"
    assert call["topk_ids"] == "ids_z"
    assert call["topk_weights"] == "wts_z"
    assert call["skip_padded_tokens"] is True
    assert call["config"].gather == "sc_padded"
    assert call["config"].gmm_experts_per_visit == 2
    assert call["config"].sc_combine_dense == "reg"


def test_apply_skips_nonep_moe_when_ep_enabled(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    monkeypatch.setenv("TPU_MOE_NONEP_GATHER", "sc_padded")
    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: None, raising=False
    )
    monkeypatch.setattr(
        VllmFp8MoEMethodTPU, "apply_monolithic", lambda self, *a: "shared_ep"
    )
    method = _owned(False)
    method._tpu_activation_str = "silu"
    assert method.apply_monolithic(_nonep_layer(use_ep=True), "x", "logits") == (
        "shared_ep"
    )


def test_process_weights_prebuilds_nonep_moe_when_enabled(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.nonep_moe import (
        vllm_adapter as nonep_moe,
    )

    monkeypatch.setenv("TPU_MOE_NONEP_COMBINE_PACKED", "1")
    monkeypatch.setattr(
        VllmFp8MoEMethodTPU,
        "process_weights_after_loading",
        lambda self, layer: None,
    )
    built = []
    monkeypatch.setattr(
        nonep_moe,
        "prebuild_fused_moe_kernel",
        lambda **kw: built.append(kw),
    )
    method = _owned(False)
    method._tpu_activation_str = "silu"
    method._tpu_topk_weights_float32 = True
    method.process_weights_after_loading(_nonep_layer(use_ep=False))
    assert len(built) == 1
    assert built[0]["topk"] == 10
    assert built[0]["activation"] == "silu"
    assert built[0]["use_ep"] is False
    assert built[0]["topk_weights_float32"] is True
    assert built[0]["config"].combine_packed is True


def test_nonep_moe_config_rform_port_and_4026_fields(monkeypatch):
    import dataclasses

    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.nonep_moe import (
        vllm_adapter as nonep_moe,
    )

    @dataclasses.dataclass(frozen=True)
    class _AlignedNonepMoEConfig:
        use_sparse_core: bool = True
        onehot_permute_threshold: int = 0
        dense_expert_threshold: int = 0
        gather: str = "default"
        permute: str = "default"
        gmm_experts_per_visit: int = 1
        fused_mlp: bool = False
        combine_packed: bool = False
        gmm_bucket: int = 0
        sc_combine_dense: str = "off"
        dispatch_chunks: int = 1
        combine_presorted: bool = False
        fp4_w4a8: bool = False

    monkeypatch.setattr(nonep_moe, "NonepMoEConfig", _AlignedNonepMoEConfig)
    for var in (
        "TPU_MOE_NONEP_GATHER",
        "TPU_MOE_NONEP_PERMUTE",
        "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT",
        "TPU_MOE_NONEP_FUSED_MLP",
        "TPU_MOE_NONEP_COMBINE_PACKED",
        "TPU_MOE_NONEP_COMBINE_PRESORTED",
        "TPU_MOE_NONEP_GMM_BUCKET",
        "TPU_SC_COMBINE_DENSE",
        "TPU_MOE_NONEP_RFORM_PORT",
        "TPU_MOE_COMBINE_PRESORTED",
        "TPU_MOE_NONEP_DISPATCH_CHUNKS",
    ):
        monkeypatch.delenv(var, raising=False)

    default_cfg = moe_method._nonep_moe_config()
    assert default_cfg.gather == "xla"
    assert default_cfg.permute == "sorts"
    assert default_cfg.dispatch_chunks == 1
    assert default_cfg.combine_presorted is False

    monkeypatch.setenv("TPU_MOE_NONEP_RFORM_PORT", "1")
    cfg = moe_method._nonep_moe_config()
    assert cfg is not None
    assert cfg.permute == "packed_onehot"
    assert cfg.gather == "sc_fp8"
    assert cfg.dispatch_chunks == 2
    assert cfg.combine_presorted is True

    monkeypatch.delenv("TPU_MOE_NONEP_RFORM_PORT")
    monkeypatch.setenv("TPU_MOE_NONEP_DISPATCH_CHUNKS", "4")
    monkeypatch.setenv("TPU_MOE_COMBINE_PRESORTED", "1")
    cfg = moe_method._nonep_moe_config()
    assert cfg is not None
    assert cfg.dispatch_chunks == 4
    assert cfg.combine_presorted is True
    assert cfg.gather == "xla"
    assert cfg.permute == "sorts"


def test_nonep_moe_config_avoids_runtime_dataclasses_fields_for_torchdynamo(
    monkeypatch,
):
    import dataclasses

    def _forbidden_fields(*_args, **_kwargs):
        raise AssertionError(
            "_nonep_moe_config() must use precomputed _NONEP_MOE_CONFIG_FIELDS "
            "instead of calling dataclasses.fields() inside TorchDynamo tracing"
        )

    monkeypatch.setattr(dataclasses, "fields", _forbidden_fields)
    cfg = moe_method._nonep_moe_config()
    assert cfg is not None
    assert cfg.fp4_w4a8 is False
