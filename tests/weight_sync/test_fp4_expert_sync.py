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
from tests.weight_sync.test_raiden_worker_sync import (
    _HAS_TORCH_TPU_AND_TPU_SYNC,
    _patched_ws,
)
from vllm_torchtpu.weight_sync import raiden_worker_sync
from vllm_torchtpu.weight_sync.manifest_generator import (
    FP4_PACKED_DTYPE,
    generate_manifest_dict,
    has_quantized_experts,
    staged_fp4_expert_bytes,
)
from vllm_torchtpu.weight_sync.weight_installer import ShardingCoords

FP4 = FP4_PACKED_DTYPE
# The class name is what the generator keys on (no torch_tpu on CPU).
VllmFp8MoEMethodTPU = type("VllmFp8MoEMethodTPU", (nn.Module,), {})

EXPERT = "model.layers.0.mlp.experts.routed_experts"
# Rank 1 of the fake model's TP2 / EP2 (MoE TP 1) layout.
COORDS = ShardingCoords(
    tp_rank=1,
    tp_size=2,
    dp_rank=0,
    dp_size=1,
    ep_rank=1,
    ep_size=2,
    moe_tp_rank=0,
    moe_tp_size=1,
)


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


def test_raiden_checksums_count_fp4_logical_values(monkeypatch) -> None:
    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    with (
        _patched_ws(),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        sync = raiden_worker_sync.RaidenWorkerSync("replica_rollout-0", coords=COORDS)
        sync.bind(model)
        # Staging bytes Raiden wrote but finalize has not installed must not
        # count: checksums read what the model serves.
        for v in sync.variables:
            if v.staged_fp4:
                v.tensor.zero_()
        sums = sync.checksums(sample=None)

    params = dict(model.named_parameters())
    expected_total, expected_count = [], 0
    for v in sync.variables:
        t = params[v.name].data
        if t.dtype == FP4:
            assert v.staged_fp4 and v.tensor.dtype == torch.uint8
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


def _bound_fp4_sync(model: nn.Module) -> raiden_worker_sync.RaidenWorkerSync:
    sync = raiden_worker_sync.RaidenWorkerSync("replica_rollout-0", coords=COORDS)
    sync.bind(model)
    return sync


def test_bind_stages_fp4_experts_as_uint8_bytes(monkeypatch) -> None:
    """With TPU_RAIDEN_STAGE_FP4=1, Raiden binds a uint8 staging copy with the
    same bytes and shape (fallback for older tpu_sync without 4-bit support)."""
    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    params = dict(model.named_parameters())
    with _patched_ws() as (ws_cls, _):
        sync = _bound_fp4_sync(model)

    by_name = {v.name: v for v in sync.variables}
    for leaf in ("w13_weight", "w2_weight"):
        v = by_name[f"{EXPERT}.{leaf}"]
        param = params[v.name]
        assert v.staged_fp4
        assert v.tensor.dtype == torch.uint8
        assert v.tensor.shape == param.shape
        assert v.tensor.data_ptr() != param.data_ptr()
        assert torch.equal(v.tensor, param.data.view(torch.uint8))
    scale = by_name[f"{EXPERT}.w13_weight_scale_inv"]
    assert not scale.staged_fp4
    assert scale.tensor.data_ptr() == params[scale.name].data_ptr()
    # The synchronizer gets the staging buffers, not the fp4 parameters.
    bound = [t for (t,) in ws_cls.call_args.args[0]]
    assert all(t.dtype != FP4 for t in bound)
    assert any(t is by_name[f"{EXPERT}.w2_weight"].tensor for t in bound)


def test_h2d_installs_staged_fp4_bytes_into_parameters(monkeypatch) -> None:
    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    experts = model.get_submodule(EXPERT)
    with (
        _patched_ws() as (_, ws_inst),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        sync = _bound_fp4_sync(model)
        staging = {v.name: v.tensor for v in sync.variables if v.staged_fp4}
        w13 = staging[f"{EXPERT}.w13_weight"]
        ptrs = [t.data_ptr() for t in staging.values()]
        # Raiden's DMA lands new bytes in the staging buffer.
        new_bytes = torch.randint(0, 256, w13.shape, dtype=torch.uint8)
        w13.copy_(new_bytes)
        sync.h2d(uuid=5)

        assert experts.w13_weight.dtype == FP4
        assert experts.w13_weight.shape == w13.shape
        assert torch.equal(experts.w13_weight.data.view(torch.uint8), new_bytes)
        # The parameter has its own buffer; Raiden's buffers did not move, so
        # the next h2d passes the pointer check and a re-bind reuses them.
        assert experts.w13_weight.data_ptr() != w13.data_ptr()
        w13.copy_(torch.zeros_like(w13))
        sync.h2d(uuid=6)
        assert not experts.w13_weight.data.view(torch.uint8).any()
        sync.bind(model)
        assert ws_inst.bind_weights.call_count == 0
        assert [v.tensor.data_ptr() for v in sync.variables if v.staged_fp4] == ptrs


def test_finalize_staged_rejects_shape_mismatch(monkeypatch) -> None:
    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    with _patched_ws():
        sync = _bound_fp4_sync(model)
    experts = model.get_submodule(EXPERT)
    e, k, half_n = experts.w2_weight.shape
    experts.w2_weight = nn.Parameter(
        torch.zeros(e, k, half_n // 2, dtype=torch.uint8).view(FP4),
        requires_grad=False,
    )
    with pytest.raises(RuntimeError, match="staged fp4"):
        sync.finalize_staged()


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


def test_check_bindable_accepts_only_uint8_staging_for_staged_fp4() -> None:
    def tensor(dtype: torch.dtype) -> SimpleNamespace:
        return SimpleNamespace(
            device=SimpleNamespace(type="tpu"),
            dtype=dtype,
            shape=(2, 64, 256),
            is_contiguous=lambda: True,
            storage_offset=lambda: 0,
            dim=lambda: 3,
            numel=lambda: 2 * 64 * 256,
            data_ptr=lambda: 0x1000,
        )

    def staged(dtype: torch.dtype) -> raiden_worker_sync.BoundVariable:
        return raiden_worker_sync.BoundVariable(
            name="w13_weight",
            tensor=tensor(dtype),
            shard_dim=0,
            num_shards=1,
            shard_domain="ep",
            global_shape=(2, 64, 256),
            staged_fp4=True,
        )

    raiden_worker_sync._check_bindable(staged(torch.uint8))
    with pytest.raises(ValueError, match="unsupported tensor dtype"):
        raiden_worker_sync._check_bindable(staged(FP4))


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


def test_fp4_packed_byte_ops_match_torch_x2_layout() -> None:
    """The JAX byte ops behind the staging buffer use the `float4_e2m1fn_x2`
    byte layout: two values per byte, low nibble = even index."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        fp4_l1_sum,
        fp4_to_packed_bytes,
        packed_bytes_to_fp4,
        packed_fp4_bytes_l1_sum,
    )

    codes = np.random.default_rng(0).integers(0, 16, size=(2, 4, 8), dtype=np.uint8)
    lut = np.array(
        [_e2m1_abs(c & 7) * (-1 if c & 8 else 1) for c in range(16)], np.float32
    )
    w = jnp.asarray(lut[codes], jnp.float4_e2m1fn)
    packed = np.asarray(fp4_to_packed_bytes(w))
    expected = codes[..., 0::2] | (codes[..., 1::2] << 4)
    np.testing.assert_array_equal(packed, expected)
    # Same bytes as torch's x2 view of the pairs.
    x2 = torch.from_numpy(expected).view(FP4)
    assert x2.shape == (2, 4, 4)
    back = packed_bytes_to_fp4(jnp.asarray(packed))
    np.testing.assert_array_equal(
        np.asarray(back.astype(jnp.float32)), lut[codes].astype(np.float32)
    )
    assert float(packed_fp4_bytes_l1_sum(jnp.asarray(packed))) == float(fp4_l1_sum(w))


def test_staged_fp4_expert_bytes_counts_fp4_expert_weights_only(monkeypatch) -> None:
    """The HBM the Raiden staging buffers take: 0 by default (direct binding),
    or one uint8 byte per fp4_x2 element when TPU_RAIDEN_STAGE_FP4=1."""
    monkeypatch.delenv("TPU_RAIDEN_STAGE_FP4", raising=False)
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    assert staged_fp4_expert_bytes(model) == 0
    _quantize_experts(model)
    assert staged_fp4_expert_bytes(model) == 0

    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    want = sum(
        m.w13_weight.numel() + m.w2_weight.numel()
        for m in model.modules()
        if type(m).__name__ == "RoutedExperts"
    )
    assert want > 0 and staged_fp4_expert_bytes(model) == want

    fp8 = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(fp8, dtype=torch.float8_e4m3fn)
    assert staged_fp4_expert_bytes(fp8) == 0


def test_bind_direct_fp4_default_no_staging(monkeypatch) -> None:
    """By default (TPU_RAIDEN_STAGE_FP4 != '1'), FP4 experts bind directly
    with zero staging buffers while checksums still count logical E2M1 values."""
    monkeypatch.delenv("TPU_RAIDEN_STAGE_FP4", raising=False)
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    params = dict(model.named_parameters())
    with (
        _patched_ws() as (ws_cls, _),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        sync = _bound_fp4_sync(model)
        sums = sync.checksums(sample=None)

    by_name = {v.name: v for v in sync.variables}
    for leaf in ("w13_weight", "w2_weight"):
        v = by_name[f"{EXPERT}.{leaf}"]
        param = params[v.name]
        assert not v.staged_fp4
        assert v.tensor.dtype == FP4
        assert v.tensor.data_ptr() == param.data_ptr()
    bound = [t for (t,) in ws_cls.call_args.args[0]]
    assert any(t.dtype == FP4 for t in bound)

    expected_count = sum(
        (2 if params[v.name].data.dtype == FP4 else 1) * params[v.name].data.numel()
        for v in sync.variables
    )
    assert sums["__element_count__"] == expected_count


def test_manifest_admits_fp8_checkpoint_with_quantized_experts_only() -> None:
    """An FP8 checkpoint whose only quantized modules are VllmFp8MoEMethodTPU
    routed experts is admitted; non-FP8 or dense quantized modules still fail."""
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model, dtype=FP4, block=32)
    model.quant_config = SimpleNamespace(get_name=lambda: "fp8")
    model_config = SimpleNamespace(
        quantization="fp8",
        hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
    )

    manifest = generate_manifest_dict(
        model, tp_size=2, dp_size=1, ep_size=2, model_config=model_config
    )
    assert _rules_by_target(manifest)[f"{EXPERT}.w13_weight"]["sharding"] == [
        "ep",
        None,
        None,
    ]

    # Non-FP8 checkpoint quantization still fails closed.
    bad_cfg = SimpleNamespace(
        quantization="awq",
        hf_config=SimpleNamespace(quantization_config={"quant_method": "awq"}),
    )
    with pytest.raises(NotImplementedError, match="Quantization"):
        generate_manifest_dict(
            model, tp_size=2, dp_size=1, ep_size=2, model_config=bad_cfg
        )

    # FP8 checkpoint without quantized routed experts still fails closed.
    unquant = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    with pytest.raises(NotImplementedError, match="Quantization"):
        generate_manifest_dict(
            unquant, tp_size=2, dp_size=1, ep_size=2, model_config=model_config
        )


def test_raiden_binds_fp8_experts_unstaged() -> None:
    """Requantized float8_e4m3fn experts are bound as stored: no staging, the
    parameter itself, published with their global EP shape."""
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model, dtype=torch.float8_e4m3fn)
    experts = model.get_submodule(EXPERT)
    with _patched_ws():
        sync = _bound_fp4_sync(model)
        meta = sync.metadata_dict()

    by_name = {v.name: v for v in sync.variables}
    published = {v["name"]: v for v in meta["variables"]}
    for leaf in ("w13_weight", "w2_weight"):
        v = by_name[f"{EXPERT}.{leaf}"]
        param = getattr(experts, leaf)
        assert not v.staged_fp4
        assert v.tensor.dtype == torch.float8_e4m3fn
        assert v.tensor.data_ptr() == param.data_ptr()
        e, k, n = param.shape
        assert v.global_shape == (2 * e, k, n)
        assert published[v.name]["shape"] == [2 * e, k, n]
        assert published[v.name]["item_size"] == 1
    assert not any(v.staged_fp4 for v in sync.variables)


def _write_staging(sync, name: str) -> torch.Tensor:
    """Out-of-band write into one staging buffer (as Raiden's DMA does)."""
    v = next(v for v in sync.variables if v.name == name)
    new = torch.randint(0, 256, v.tensor.shape, dtype=torch.uint8)
    v.tensor.copy_(new)
    return new


def test_finalize_staged_raises_when_install_keeps_missing(monkeypatch) -> None:
    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    with _patched_ws():
        sync = _bound_fp4_sync(model)
    w13 = f"{EXPERT}.w13_weight"
    _write_staging(sync, w13)
    with (
        patch.object(sync, "_install_staged") as install,
        patch("vllm_torchtpu.utils.synchronize_device"),
        patch.object(raiden_worker_sync.time, "sleep") as sleep,
        pytest.raises(RuntimeError, match=rf"after 3 retries \(e\.g\. {w13}"),
    ):
        sync.finalize_staged()
    assert install.call_count == 4  # first install + 3 retries
    assert sleep.call_count == 3


def test_finalize_staged_reinstalls_a_mismatch(monkeypatch) -> None:
    """A first install that misses (a write still landing) is retried."""
    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    experts = model.get_submodule(EXPERT)
    with _patched_ws():
        sync = _bound_fp4_sync(model)
    new = _write_staging(sync, f"{EXPERT}.w13_weight")
    real_install = sync._install_staged
    calls = []

    def install(pending):
        calls.append(len(pending))
        if len(calls) > 1:
            real_install(pending)

    with (
        patch.object(sync, "_install_staged", side_effect=install),
        patch("vllm_torchtpu.utils.synchronize_device"),
        patch.object(raiden_worker_sync.time, "sleep"),
    ):
        sync.finalize_staged()
    # The retry installs only the parameter that still differed.
    assert calls == [2 * len(_expert_modules(model)), 1]
    assert torch.equal(experts.w13_weight.data.view(torch.uint8), new)


def _expert_modules(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if type(m).__name__ == "RoutedExperts"]


def test_engine_finish_installs_staging_written_after_h2d(monkeypatch) -> None:
    """finish_weight_update installs the staged bytes again, so a Raiden write
    that lands after update_weights' install is still served."""
    monkeypatch.setenv("TPU_RAIDEN_STAGE_FP4", "1")
    from vllm.config.weight_transfer import WeightTransferConfig

    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    experts = model.get_submodule(EXPERT)
    engine = raiden_worker_sync.RaidenWeightTransferEngine(
        WeightTransferConfig(backend="raiden"),
        SimpleNamespace(  # type: ignore[arg-type]
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=True,
                enable_eplb=False,
                eplb_config=None,
            ),
            model_config=SimpleNamespace(quantization=None, hf_config=None),
            additional_config={},
        ),
        torch.device("cpu"),
        model,
    )
    with (
        _patched_ws(),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        engine._sync = _bound_fp4_sync(model)
        engine.start_weight_update()
        first = _write_staging(engine._sync, f"{EXPERT}.w13_weight")
        engine.update_weights({"uuid": 3})
        assert torch.equal(experts.w13_weight.data.view(torch.uint8), first)
        late = _write_staging(engine._sync, f"{EXPERT}.w13_weight")
        engine.finish_weight_update()
    assert torch.equal(experts.w13_weight.data.view(torch.uint8), late)
    assert not engine.has_incomplete_weight_update


def _fp4_code(value: float) -> int:
    grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    return grid.index(abs(value)) | (8 if value < 0 else 0)


@pytest.mark.tpu_test
def test_fp4_byte_ops_through_torch_tpu_bridge(device) -> None:
    """The staging byte ops on TPU, through the torch_tpu jax_op bridge:
    bytes round-trip, the L1 sum matches the CPU lookup table, and a fp4
    tensor a JAX op produces packs pairs low nibble = even N, the byte layout
    torch's float4_e2m1fn_x2 view (and the trainer) uses."""
    from vllm_torchtpu.layers.adapter.fused_moe import quantize_native_fp4_kmajor

    gen = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 256, (4, 64, 128), generator=gen, dtype=torch.uint8)
    on_tpu = codes.to(device)
    fp4 = raiden_worker_sync._bytes_to_fp4(on_tpu)
    assert fp4.dtype == FP4 and tuple(fp4.shape) == (4, 64, 128)
    assert torch.equal(raiden_worker_sync._fp4_to_bytes(fp4).cpu(), codes)
    tpu_sum = float(raiden_worker_sync._fp4_bytes_l1_sum(on_tpu).cpu())
    cpu_sum = float(raiden_worker_sync._fp4_bytes_l1_sum(codes))
    assert math.isclose(tpu_sum, cpu_sum, rel_tol=1e-6)

    # Pair order: K=2 rows, one +-6 per column so every column's scale is 1
    # and each value quantizes to itself.
    grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    # No -0.0: the cast keeps its sign bit, which the reference below drops.
    row1 = [grid[i % 8] * (-1 if i % 3 == 0 and i % 8 else 1) for i in range(16)]
    row0 = [6.0 if i % 2 == 0 else -6.0 for i in range(16)]
    w = torch.tensor([[row0, row1]], dtype=torch.float32)  # [1, K=2, N=16]
    q, scale = quantize_native_fp4_kmajor(w.to(device), block=2, pack=False)
    assert torch.equal(scale.cpu(), torch.ones(1, 1, 1, 16))
    got = raiden_worker_sync._fp4_to_bytes(q).cpu()
    want = torch.tensor(
        [
            [
                [_fp4_code(r[n]) | (_fp4_code(r[n + 1]) << 4) for n in range(0, 16, 2)]
                for r in (row0, row1)
            ]
        ],
        dtype=torch.uint8,
    )
    assert torch.equal(got, want)


@pytest.mark.tpu_test
@pytest.mark.skipif(
    not _HAS_TORCH_TPU_AND_TPU_SYNC,
    reason="torch_tpu and tpu_sync are required for the real WeightSynchronizer",
)
def test_fp4_experts_bind_and_install_on_tpu(device) -> None:
    """Real TPU parameters and an unmocked WeightSynchronizer: bind() stages
    the fp4 experts, finalize_staged() copies new staging bytes into the
    parameters in place, and the checksums read the installed bytes."""
    from vllm_torchtpu.utils import synchronize_tensors

    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    _quantize_experts(model)
    with torch.no_grad():
        for mod in model.modules():
            for leaf, param in list(mod.named_parameters(recurse=False)):
                if param.dtype == FP4:
                    data = raiden_worker_sync._bytes_to_fp4(
                        param.data.view(torch.uint8).to(device)
                    )
                else:
                    data = param.data.to(device)
                setattr(mod, leaf, nn.Parameter(data, requires_grad=False))
    synchronize_tensors([p.data for p in model.parameters()], wait=True)
    experts = model.get_submodule(EXPERT)
    w13 = f"{EXPERT}.w13_weight"

    sync = raiden_worker_sync.RaidenWorkerSync(
        "tpu_fp4_bind_test", coords=COORDS, parallelism=1, auto_h2d=False
    )
    try:
        sync.bind(model)
        staged = {v.name: v for v in sync.variables if v.staged_fp4}
        assert w13 in staged and staged[w13].tensor.device.type == "tpu"
        param_ptr = experts.w13_weight.data_ptr()

        new = torch.randint(0, 256, staged[w13].tensor.shape, dtype=torch.uint8)
        staged[w13].tensor.copy_(new.to(device))
        synchronize_tensors([staged[w13].tensor], wait=True)
        sync.finalize_staged()

        assert experts.w13_weight.data_ptr() == param_ptr
        installed = raiden_worker_sync._fp4_to_bytes(experts.w13_weight.data)
        assert torch.equal(installed.cpu(), new)
        sync.check_bound_ptrs_unchanged()
        sums = sync.checksums(sample=None)
        want = float(raiden_worker_sync._fp4_bytes_l1_sum(new))
        assert math.isclose(sums[w13], want, rel_tol=1e-5)
    finally:
        sync.shutdown()


def test_stage_fp4_setting_reaches_ray_workers():
    """The manifest and every rank's Raiden binding read TPU_RAIDEN_STAGE_FP4,
    so the driver's choice is forwarded to Ray workers."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert "TPU_RAIDEN_STAGE_FP4" in TpuPlatform.additional_env_vars
