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
"""TPU test of the dense SwiGLU MLP op (layer 0, the shared experts) against
the unfused PyTorch math: linears around vLLM's `SiluAndMul`, the gate and up
rows `[out, in]` and the down projection `[in, out]` as the TPU linear stores
it."""

import pytest
import torch
from vllm.model_executor.layers.activation import SiluAndMul

pytestmark = pytest.mark.tpu_test

HIDDEN, INTER = 1024, 192


def _proj(x, weight):
    return (x.float() @ weight.float()).bfloat16()


def test_fused_swiglu_op_matches_the_unfused_math():
    from vllm_torchtpu.models.hy_v4_flash.ops.dense import swiglu_mlp_op

    gen = torch.Generator().manual_seed(0)

    def randn(*shape, scale=1.0):
        return (torch.randn(shape, generator=gen) * scale).bfloat16()

    x = randn(48, HIDDEN)
    w_gate_up = randn(2 * INTER, HIDDEN, scale=HIDDEN**-0.5)
    w_down = randn(INTER, HIDDEN, scale=INTER**-0.5)

    got = swiglu_mlp_op()(x.to("tpu"), w_gate_up.to("tpu"), w_down.to("tpu"))

    want = _proj(SiluAndMul.forward_native(_proj(x, w_gate_up.T)), w_down)
    got = got.cpu().float()
    assert got.shape == want.shape
    # An intermediate rounded the other way, carried through down_proj.
    tol = 2.0**-6 * want.float().abs().max().item()
    torch.testing.assert_close(got, want.float(), rtol=0, atol=tol)


def test_fused_mlp_takes_the_down_projection_as_the_tpu_linear_stores_it(
    tensor_parallel_group, vllm_config_context
):
    """The down projection takes the TPU linear's method, which stores it
    `[in, out]` once loaded, so its minor dimension is the hidden size: in
    vLLM's `[out, in]` it would be the intermediate share (192 on 8 chips).
    In xprof traces on a v6e-8, XLA stored such a weight column-major and
    copied it into rows before every call."""
    from vllm_torchtpu.models.hy_v4_flash.model import FlashGatedMLP

    # vLLM's plain unquantized method on both linears, as the model builds them.
    mlp = FlashGatedMLP(HIDDEN, INTER, "silu", quant_config=None, prefix="mlp")
    assert mlp.fused
    for linear in (mlp.gate_up_proj, mlp.down_proj):
        linear.quant_method.process_weights_after_loading(linear)
    assert tuple(mlp.gate_up_proj.weight.shape) == (2 * INTER, HIDDEN)
    assert tuple(mlp.down_proj.weight.shape) == (INTER, HIDDEN)
