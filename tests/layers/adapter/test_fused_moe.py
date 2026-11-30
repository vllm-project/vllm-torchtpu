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

from enum import Enum
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.fused_moe import get_fused_moe_activation


class _Activation(Enum):
    SILU = "silu"


@pytest.mark.parametrize("activation", ["silu", _Activation.SILU])
def test_get_fused_moe_activation_preserves_standard_activations(activation):
    assert get_fused_moe_activation(activation, object()) == "silu"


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


@pytest.mark.parametrize("which", ["plain", "shared"])
def test_fused_moe_ops_build(which):
    """Both MoE jax_ops build (nvfp4 process_weights_after_loading prebuilds
    them): the plain op's schema has no kwarg-only Tensor (fused_moe_func's
    shared_* operands stay out of it) and the shared op's function is
    annotated."""
    from vllm_torchtpu.layers.adapter import fused_moe as fm

    build = (
        fm.prebuild_fused_moe_kernel
        if which == "plain"
        else fm.prebuild_fused_moe_shared_kernel
    )
    build(topk=3, activation="swigluoai", use_ep=False, skip_padded_tokens=False)


def _moe_input_order(tp_dense_path: bool, pass_copy: bool) -> list[str]:
    """Dynamo's input list (buffer names, in first-use order) for one MoE
    layer and the next layer's norm, through the TP-dense decode op
    (apply_monolithic) or the shared-in-combine op (apply_monolithic_shared,
    the >= SHARED_IN_COMBINE_MIN_TOKENS trace)."""
    from vllm_torchtpu.layers.adapter import fused_moe as fm
    from vllm_torchtpu.layers.adapter import moe_tp_dense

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
            self._tpd_fs = 4

        def forward(self, x):
            topk_weights = x[:, :2].float()
            topk_ids = x[:, :2].int()
            act = x[:, :8] * 2
            if tp_dense_path:
                shared = (act @ self.shared_w) * self.shared_scale
                kwargs = {
                    "hidden_states": x, "w1": self.w13_weight, "w2": self.w2_weight,
                    "w1_scale": self.w13_weight_scale, "w2_scale": self.w2_weight_scale,
                    "topk_weights": topk_weights, "topk_ids": topk_ids,
                    "experts_start": self._experts_start, "topk": 2,
                    "activation": "swigluoai",
                }
                out = moe_tp_dense.fused_moe(self, kwargs, topk_ids) + shared
            else:
                shared_w = self.shared_w.view(self.shared_w.shape)
                shared_scale = self.shared_scale.view(self.shared_scale.shape)
                out = fm.fused_moe_gmm_shared(
                    x, self.w13_weight, self.w2_weight, self.w13_weight_scale,
                    self.w2_weight_scale, topk_weights, topk_ids,
                    self._experts_start, act, shared_w, shared_scale, topk=2,
                    activation="swigluoai", skip_padded_tokens=False,
                    tp_dense=(self._tpd_w, self._tpd_s) if pass_copy else None,
                )
            return out * self.next_norm

    # Built outside the trace, as nvfp4's process_weights_after_loading does.
    moe_tp_dense.get_op(topk=2, fs=4, activation="swigluoai")
    fm.prebuild_fused_moe_shared_kernel(
        topk=2, activation="swigluoai", use_ep=True, skip_padded_tokens=False,
        tp_dense=pass_copy,
    )
    seen: list[list[str]] = []

    class _Captured(Exception):
        pass

    def backend(gm, example_inputs):
        seen.append([n.name for n in gm.graph.nodes if n.op == "placeholder"])
        raise _Captured

    torch._dynamo.reset()
    with pytest.raises(Exception) as info:
        torch.compile(Layer(), backend=backend, fullgraph=True)(torch.zeros(4, 16))
    assert seen, info.value
    return [n for n in seen[0] if "self" in n.lower() or "buffers" in n.lower()]


def test_shared_in_combine_takes_tp_dense_inputs_like_decode_trace():
    """The warmup hands the small buckets compiled by the decode trace (MoE via
    the TP-dense op) to the >= SHARED_IN_COMBINE_MIN_TOKENS trace, which stays
    live: both must take the same subgraph inputs in the same order
    (shape_variants.BucketExecutables.get), or startup fails with
    ShapeSpecializationError. Without the pass-through copy the shared trace
    drops _tpd_w/_tpd_s (negative control)."""
    decode = _moe_input_order(tp_dense_path=True, pass_copy=True)
    shared = _moe_input_order(tp_dense_path=False, pass_copy=True)
    assert any("_tpd_w" in n for n in decode), decode
    assert shared == decode
    assert _moe_input_order(tp_dense_path=False, pass_copy=False) != decode
