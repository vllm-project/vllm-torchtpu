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
"""The e4m3-rows shared-in-combine MoE op (TPU_MOE_SP_E4M3_LHS): it builds,
is prebuilt outside the trace (never on first use inside torch.compile), and
an SP trace through it takes the same parameters in the same order as the
bf16-rows trace (activations only are added)."""

import pytest
import torch

from vllm_torchtpu.layers.adapter import fused_moe as fm


@pytest.mark.parametrize("tp_dense", [False, True])
def test_e4m3_shared_op_builds_and_is_ready(tp_dense):
    key = dict(
        topk=5,
        activation="swigluoai",
        use_ep=True,
        skip_padded_tokens=False,
        tp_dense=tp_dense,
    )
    assert not fm.fused_moe_shared_e4m3_ready(**key)
    fm.prebuild_fused_moe_shared_kernel(**key, e4m3_rows=True)
    assert fm.fused_moe_shared_e4m3_ready(**key)
    # A distinct op from the bf16-rows one.
    assert fm._get_fused_moe_shared_custom_op(**key, e4m3_rows=True) is not (
        fm._get_fused_moe_shared_custom_op(**key)
    )


def _trace_inputs(e4m3: bool, pass_copy: bool) -> tuple[list[str], int]:
    """Placeholder names Dynamo gives one MoE layer through the shared op,
    with bf16 rows or e4m3 rows + row scales; plus the ops built in the trace."""

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name, shape in [
                ("shared_w", (8, 16)),
                ("shared_scale", (16,)),
                ("w13_weight", (2, 16, 8)),
                ("w2_weight", (2, 4, 16)),
                ("w13_weight_scale", (2, 1, 1, 8)),
                ("w2_weight_scale", (2, 1, 1, 16)),
                ("_tpd_w", (4, 24, 8)),
                ("_tpd_s", (4, 3, 8)),
                ("next_norm", (16,)),
            ]:
                self.register_buffer(name, torch.zeros(shape))
            self.register_buffer("_experts_start", torch.zeros((), dtype=torch.int32))

        def forward(self, q8, row_scale):
            x = (q8.float() * row_scale).to(torch.bfloat16)
            topk_weights = x[:, :2].float()
            topk_ids = x[:, :2].int()
            act = x[:, :8] * 2
            shared_w = self.shared_w.view(self.shared_w.shape)
            shared_scale = self.shared_scale.view(self.shared_scale.shape)
            out = fm.fused_moe_gmm_shared(
                q8 if e4m3 else x,
                self.w13_weight,
                self.w2_weight,
                self.w13_weight_scale,
                self.w2_weight_scale,
                topk_weights,
                topk_ids,
                self._experts_start,
                act,
                shared_w,
                shared_scale,
                topk=2,
                activation="swigluoai",
                skip_padded_tokens=False,
                tp_dense=(self._tpd_w, self._tpd_s) if pass_copy else None,
                **({"hidden_row_scale": row_scale} if e4m3 else {}),
            )
            assert out.dtype == torch.bfloat16
            return out * self.next_norm

    key = dict(
        topk=2,
        activation="swigluoai",
        use_ep=True,
        skip_padded_tokens=False,
        tp_dense=pass_copy,
    )
    fm.prebuild_fused_moe_shared_kernel(**key)
    fm.prebuild_fused_moe_shared_kernel(**key, e4m3_rows=True)
    built_before = len(fm._fused_moe_shared_kernel_cache)
    seen: list[list[str]] = []

    class _Captured(Exception):
        pass

    def backend(gm, example_inputs):
        seen.append([n.name for n in gm.graph.nodes if n.op == "placeholder"])
        raise _Captured

    torch._dynamo.reset()
    q8 = torch.zeros(4, 16).to(torch.float8_e4m3fn)
    rs = torch.ones(4, 1)
    with pytest.raises(Exception) as info:
        torch.compile(Layer(), backend=backend, fullgraph=True)(q8, rs)
    assert seen, info.value
    params = [n for n in seen[0] if "self" in n.lower() or "buffers" in n.lower()]
    return params, len(fm._fused_moe_shared_kernel_cache) - built_before


@pytest.mark.parametrize("pass_copy", [False, True])
def test_e4m3_rows_trace_keeps_parameter_order(pass_copy):
    bf16, built_bf16 = _trace_inputs(e4m3=False, pass_copy=pass_copy)
    e4m3, built_e4m3 = _trace_inputs(e4m3=True, pass_copy=pass_copy)
    assert e4m3 == bf16 and any("w13" in n for n in e4m3), (e4m3, bf16)
    assert built_bf16 == built_e4m3 == 0  # no jax_op built inside the trace
