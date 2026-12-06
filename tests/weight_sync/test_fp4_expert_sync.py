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
"""CPU tests: weight sync of routed experts requantized on load (fp4 / FP8).

`MOE_REQUANTIZE_WEIGHT_DTYPE` leaves the FP8 MoE method holding K-major
experts in `float4_e2m1fn_x2` (two values per element on the last axis) or
`float8_e4m3fn`, with fp32 `[E, K // block, 1, N]` scales. The manifest emits
EP-sharded identity rules for them and Raiden binds them as stored.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tests.weight_sync._fakes import Qwen3_5MoeForCausalLM
from tests.weight_sync.test_raiden_worker_sync import _patched_ws
from vllm_torchtpu.weight_sync import raiden_worker_sync
from vllm_torchtpu.weight_sync.manifest_generator import (
    FP4_PACKED_DTYPE,
    generate_manifest_dict,
    has_quantized_experts,
)

FP4 = FP4_PACKED_DTYPE
# The class name is what the generator keys on (no torch_tpu on CPU).
VllmFp8MoEMethodTPU = type("VllmFp8MoEMethodTPU", (nn.Module,), {})

EXPERT = "model.layers.0.mlp.experts.routed_experts"


def _quantize_experts(
    model: nn.Module,
    *,
    dtype: torch.dtype = FP4,
    block: int | None = None,
    seed: int = 0,
) -> None:
    """Swap the fake RoutedExperts to the FP8 MoE method's requantized layout."""
    gen = torch.Generator().manual_seed(seed)
    for mod in model.modules():
        if type(mod).__name__ != "RoutedExperts":
            continue
        e, hidden, n13 = mod.w13_weight.shape  # [E, H, 2 * I_al], K-major
        inter = mod.w2_weight.shape[1]

        def weight(k: int, n: int, e: int = e) -> nn.Parameter:
            if dtype == FP4:
                codes = torch.randint(0, 256, (e, k, n // 2), generator=gen)
                t = codes.to(torch.uint8).view(FP4)
            else:
                t = torch.randn(e, k, n, generator=gen).to(dtype)
            return nn.Parameter(t, requires_grad=False)

        def scale(k: int, n: int, e: int = e) -> nn.Parameter:
            blocks = 1 if block is None else k // block
            return nn.Parameter(
                torch.rand(e, blocks, 1, n, generator=gen), requires_grad=False
            )

        mod.quant_method = VllmFp8MoEMethodTPU()
        mod.w13_weight = weight(hidden, n13)
        mod.w2_weight = weight(inter, hidden)
        mod.w13_weight_scale_inv = scale(hidden, n13)
        mod.w2_weight_scale_inv = scale(inter, hidden)


def _rules_by_target(manifest: dict) -> dict[str, dict]:
    return {t: r for r in manifest["rules"] for t in r["target_keys"]}


@pytest.mark.parametrize("dtype", [FP4, torch.float8_e4m3fn])
@pytest.mark.parametrize("block", [None, 32])
def test_manifest_admits_requantized_experts(dtype, block) -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model, dtype=dtype, block=block)
    assert has_quantized_experts(model)

    manifest = generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)

    rules = _rules_by_target(manifest)
    for leaf, ndim in (
        ("w13_weight", 3),
        ("w2_weight", 3),
        ("w13_weight_scale_inv", 4),
        ("w2_weight_scale_inv", 4),
    ):
        rule = rules[f"{EXPERT}.{leaf}"]
        # Identity, keyed by the vLLM name: Raiden reads targets + sharding.
        assert rule["source_keys"] == [f"{EXPERT}.{leaf}"]
        assert rule["ops"] == []
        assert rule["sharding"] == ["ep"] + [None] * (ndim - 1)
    assert manifest["stripes"]["ep_size"] == 2
    assert manifest["stripes"]["moe_tp_size"] == 1
    # The rest of the model keeps its normal (HF-sourced) rules.
    assert rules["model.layers.0.linear_attn.in_proj_qkvz.weight"]["ops"]


def test_raiden_binds_fp4_experts_with_global_packed_shapes() -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    local = model.get_submodule(EXPERT)
    manifest = generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)

    variables = raiden_worker_sync.collect_variables_from_manifest(
        model, manifest=manifest
    )

    by_name = {v.name: v for v in variables}
    w13 = by_name[f"{EXPERT}.w13_weight"]
    assert w13.tensor.dtype == FP4
    assert w13.shard_domain == "ep" and w13.shard_dim == 0
    e, k, half_n = local.w13_weight.shape
    # Bound as stored: [E, K, N / 2] bytes, the shape of the source's float8 view.
    assert w13.global_shape == (2 * e, k, half_n)
    s2 = by_name[f"{EXPERT}.w2_weight_scale_inv"]
    assert s2.tensor.dtype == torch.float32 and s2.shard_domain == "ep"


def _e2m1_abs(code: int) -> float:
    exp, man = (code >> 1) & 3, code & 1
    return man * 0.5 if exp == 0 else 2.0 ** (exp - 1) * (1 + man / 2)


def test_raiden_checksums_count_fp4_logical_values() -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    with (
        _patched_ws(),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        sync = raiden_worker_sync.RaidenWorkerSync(
            "replica_rollout-0", tp_rank=1, tp_size=2, dp_size=1
        )
        sync.bind(model)
        sums = sync.checksums(sample=None)

    expected_total, expected_count = [], 0
    for v in sync.variables:
        t = v.tensor
        if t.dtype == FP4:
            codes = t.view(torch.uint8).reshape(-1).tolist()
            expected_total.append(
                math.fsum(_e2m1_abs(c & 15) + _e2m1_abs(c >> 4) for c in codes)
            )
            expected_count += 2 * t.numel()
        else:
            expected_total.append(float(t.abs().sum(dtype=torch.float32)))
            expected_count += t.numel()
    assert sums["__element_count__"] == expected_count
    assert math.isclose(
        sums["__grand_total__"], math.fsum(expected_total), rel_tol=1e-5
    )
    w13 = f"{EXPERT}.w13_weight"
    idx = [v.name for v in sync.variables].index(w13)
    assert math.isclose(sums[w13], expected_total[idx], rel_tol=1e-5)


def test_check_bindable_accepts_fp4() -> None:
    tensor = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        dtype=FP4,
        shape=(2, 64, 256),
        is_contiguous=lambda: True,
        storage_offset=lambda: 0,
        dim=lambda: 3,
        numel=lambda: 2 * 64 * 256,
        data_ptr=lambda: 0x1000,
    )
    raiden_worker_sync._check_bindable(
        raiden_worker_sync.BoundVariable.create(name="w13_weight", tensor=tensor)
    )


def test_manifest_rejects_moe_tp_for_requantized_experts() -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=1, moe_tp_size=2)
    _quantize_experts(model)
    with pytest.raises(NotImplementedError, match="expert parallelism only"):
        generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=1)


def test_manifest_rejects_fp4_expert_width_not_doubled() -> None:
    """An fp4 w13 whose torch last dim is the logical N, not N / 2."""
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    experts = model.get_submodule(EXPERT)
    e, k, half_n = experts.w13_weight.shape
    experts.w13_weight = nn.Parameter(
        torch.zeros(e, k, 2 * half_n, dtype=torch.uint8).view(FP4),
        requires_grad=False,
    )
    with pytest.raises(ValueError, match="logical"):
        generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)


def test_manifest_rejects_non_fp32_expert_scale() -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    experts = model.get_submodule(EXPERT)
    experts.w2_weight_scale_inv = nn.Parameter(
        experts.w2_weight_scale_inv.data.to(torch.bfloat16), requires_grad=False
    )
    with pytest.raises(NotImplementedError, match="expected float32"):
        generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)


def test_manifest_still_rejects_fp4_outside_requantized_experts() -> None:
    """fp4 weights under the unquantized MoE method stay unsupported."""
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    experts = model.get_submodule(EXPERT)
    e, k, n = experts.w13_weight.shape
    experts.w13_weight = nn.Parameter(
        torch.zeros(e, k, n // 2, dtype=torch.uint8).view(FP4), requires_grad=False
    )
    assert not has_quantized_experts(model)
    with pytest.raises(NotImplementedError, match="Unsupported dtype"):
        generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)


def test_manifest_admits_tpu_gate_linear() -> None:
    """vllm-torchtpu swaps the MoE router to `TpuGateLinear` (a replicated
    `GateLinear` subclass), which the real Qwen3.5 model carries."""
    from tests.weight_sync._fakes import GateLinear

    tpu_gate_linear = type("TpuGateLinear", (GateLinear,), {})
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    gates = [m for m in model.modules() if type(m) is GateLinear]
    assert gates
    for m in gates:
        m.__class__ = tpu_gate_linear
    _quantize_experts(model)

    manifest = generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)

    rules = _rules_by_target(manifest)
    assert rules["model.layers.0.mlp.gate.weight"]["sharding"] == [None, None]
