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
"""The MoE layers' router gate and latent projections on the dense matmul
kernel: which linears take it, and its output against `F.linear`; and the
model's own combine of the routed and shared experts."""

from types import SimpleNamespace

import pytest
import torch


def _linear(in_size, out_size, *, bias=False, dtype=torch.bfloat16):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    return ReplicatedLinear(in_size, out_size, bias=bias, params_dtype=dtype)


def test_dense_matmul_takes_only_plain_bias_free_bf16_linears(tensor_parallel_group):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_torchtpu.models.hy_v4_flash.model import (
        DenseMatmulLinearMethod,
        use_dense_matmul,
    )

    plain = _linear(256, 128)
    assert use_dense_matmul(plain, torch.float32)
    assert isinstance(plain.quant_method, DenseMatmulLinearMethod)

    with_bias = _linear(256, 128, bias=True)
    fp32 = _linear(256, 128, dtype=torch.float32)
    # Another method (FP8, or the TPU's flipped layout) keeps its own layout.
    other = _linear(256, 128)
    other.quant_method = type("OtherMethod", (UnquantizedLinearMethod,), {})()
    for linear in (with_bias, fp32, other, None):
        method = getattr(linear, "quant_method", None)
        assert not use_dense_matmul(linear, torch.bfloat16)
        assert getattr(linear, "quant_method", None) is method


@pytest.mark.tpu_test
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_dense_matmul_linear_matches_f_linear(tensor_parallel_group, out_dtype):
    from vllm_torchtpu.models.hy_v4_flash.model import use_dense_matmul

    gen = torch.Generator().manual_seed(0)
    linear = _linear(3072, 512)
    linear.weight.data = (torch.randn(512, 3072, generator=gen) / 64).bfloat16()
    x = torch.randn(48, 3072, generator=gen).bfloat16()
    want = torch.nn.functional.linear(x.float(), linear.weight.data.float())

    assert use_dense_matmul(linear, out_dtype)
    got, _ = linear.to("tpu")(x.to("tpu"))

    assert got.dtype == out_dtype
    got = got.cpu().float()
    if out_dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(got, want, rtol=2.0**-8, atol=1e-6)


def _latent_moe(up_proj):
    shared = torch.nn.Linear(16, 32, bias=False).bfloat16()
    return SimpleNamespace(shared_experts=shared, routed_expert_up_proj=up_proj)


@pytest.mark.parametrize("dense_matmul", [True, False])
def test_combine_adds_the_shared_output_and_reduces_once(
    tensor_parallel_group, monkeypatch, dense_matmul
):
    from vllm_torchtpu.models.hy_v4_flash import model, sequence_parallel

    fused = []

    def add_op(lat, w, addend):  # the kernel's result, on CPU
        fused.append((lat, w, addend))
        return torch.nn.functional.linear(lat, w) + addend

    # The method builds the op when `use_dense_matmul` gives it to the linear.
    monkeypatch.setattr(model, "dense_matmul_add_op", lambda: add_op)
    gen = torch.Generator().manual_seed(0)
    up_proj = _linear(8, 32)
    up_proj.weight.data = torch.randn(32, 8, generator=gen).bfloat16()
    assert model.use_dense_matmul(up_proj, torch.bfloat16)
    if not dense_matmul:
        up_proj.quant_method = type(
            "OtherMethod", (model.UnquantizedLinearMethod,), {}
        )()
    moe = _latent_moe(up_proj)
    x = torch.randn(4, 16, generator=gen).bfloat16()
    latent = torch.randn(4, 8, generator=gen).bfloat16()

    def built_in_forward():
        pytest.fail("the forward built a Pallas op, which Dynamo cannot trace")

    monkeypatch.setattr(model, "dense_matmul_add_op", built_in_forward)
    reduced = []
    monkeypatch.setattr(
        sequence_parallel,
        "tensor_model_parallel_all_reduce",
        lambda t: reduced.append(t) or 8 * t,
    )

    got = model.combine_latent_moe(moe, x, latent)

    shared = moe.shared_experts(x)
    want = torch.nn.functional.linear(latent, up_proj.weight) + shared
    assert len(reduced) == 1
    torch.testing.assert_close(reduced[0], want, rtol=0, atol=0)
    torch.testing.assert_close(got, 8 * want, rtol=0, atol=0)
    # The dense matmul kernel adds the shared output itself.
    assert len(fused) == int(dense_matmul)
    if dense_matmul:
        assert fused[0][1] is up_proj.weight
        torch.testing.assert_close(fused[0][2], shared, rtol=0, atol=0)


def test_combine_reduces_in_the_up_projection_where_one_kernel_can(
    tensor_parallel_group, monkeypatch
):
    """Where the Pallas all-reduce runs the up projection, the shared output's
    add and the all-reduce as one kernel, nothing else runs."""
    from vllm_torchtpu.models.hy_v4_flash import model, sequence_parallel

    monkeypatch.setattr(model, "dense_matmul_add_op", lambda: None)
    up_proj = _linear(8, 32)
    assert model.use_dense_matmul(up_proj, torch.bfloat16)
    moe = _latent_moe(up_proj)
    x = torch.randn(4, 16).bfloat16()
    latent = torch.randn(4, 8).bfloat16()
    calls = []
    monkeypatch.setattr(
        model, "matmul_all_reduce", lambda *args: calls.append(args) or "reduced"
    )

    def must_not_run(*args):
        pytest.fail("the up projection or all-reduce ran on its own")

    monkeypatch.setattr(up_proj.quant_method, "apply_with_addend", must_not_run)
    monkeypatch.setattr(
        sequence_parallel, "tensor_model_parallel_all_reduce", must_not_run
    )

    assert model.combine_latent_moe(moe, x, latent) == "reduced"
    ((got_latent, got_weight, got_shared),) = calls
    assert got_latent is latent and got_weight is up_proj.weight
    torch.testing.assert_close(got_shared, moe.shared_experts(x), rtol=0, atol=0)


@pytest.mark.tpu_test
def test_up_projection_adds_the_shared_output_as_a_bf16_add(tensor_parallel_group):
    from vllm_torchtpu.models.hy_v4_flash import model

    gen = torch.Generator().manual_seed(0)
    up_proj = _linear(1536, 3072)
    up_proj.weight.data = (torch.randn(3072, 1536, generator=gen) / 40).bfloat16()
    assert model.use_dense_matmul(up_proj, torch.bfloat16)
    up_proj = up_proj.to("tpu")
    latent = torch.randn(48, 1536, generator=gen).bfloat16().to("tpu")
    shared = torch.randn(48, 3072, generator=gen).bfloat16().to("tpu")

    got = up_proj.quant_method.apply_with_addend(up_proj, latent, shared)

    want = up_proj(latent)[0] + shared
    torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0)
