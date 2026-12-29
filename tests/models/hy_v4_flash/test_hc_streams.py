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
"""The iHC streams enter the first layer as the one embedding stream: the
traced shapes of its two iHC mixes, the second writing out the streams. The
mixes take the banked stacks of the layers' gates and norm weights."""

from types import SimpleNamespace

import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

HC, DIM, TOKENS = 4, 384, 32


def test_first_layer_mixes_take_the_one_embedding_stream():
    from vllm_torchtpu.models.hy_v4_flash.model import HCLayer

    config = SimpleNamespace(
        hc_mult=HC, hidden_size=DIM, rms_norm_eps=1e-6, hc_eps=1e-6, hc_magnitude=2.0
    )
    with FakeTensorMode(allow_non_fake_inputs=True):
        attn_mix, mlp_mix = HCLayer(config), HCLayer(config)
        # The mixes read only the norms' weights.
        norm = SimpleNamespace(weight=torch.empty(DIM, dtype=torch.bfloat16))
        embeds = torch.empty(TOKENS, DIM, dtype=torch.bfloat16)
        hidden, x, post = attn_mix.mix(embeds, norm, None)
        assert hidden is embeds
        assert x.shape == (TOKENS, DIM) and post.shape == (TOKENS, HC)
        out = torch.empty(TOKENS, DIM, dtype=torch.bfloat16)
        hidden, x, post = mlp_mix.mix(hidden, norm, (out, post, norm))
        assert hidden.shape == (TOKENS, HC * DIM)
        assert x.shape == (TOKENS, DIM) and post.shape == (TOKENS, HC)


class _Norm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(DIM).bfloat16(), requires_grad=False)


def test_mixes_take_the_banked_stacks_and_the_layers_indices():
    from vllm_torchtpu.models.hy_v4_flash.model import HCLayer
    from vllm_torchtpu.models.hy_v4_flash.param_bank import bank_small_tensors

    config = SimpleNamespace(
        hc_mult=HC, hidden_size=DIM, rms_norm_eps=1e-6, hc_eps=1e-6, hc_magnitude=2.0
    )

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hc = HCLayer(config)
            self.norm = _Norm()

    root = nn.Module()
    root.layers = nn.ModuleList(Layer() for _ in range(3))
    for layer in root.layers:
        layer.hc.hc_pre.hc_scale.normal_()
        layer.hc.hc_pre.hc_base.normal_()
    scale, base = root.layers[2].hc.hc_pre.hc_scale, root.layers[2].hc.hc_pre.hc_base
    weight, out_weight = root.layers[2].norm.weight, root.layers[1].norm.weight
    want = [t.clone() for t in (scale, base, weight, out_weight)]
    bank_small_tensors(root)

    calls = []
    mixer = root.layers[2].hc
    mixer._mix_op = lambda *args: calls.append(args) or (None, None)
    mixer._add_op = lambda *args: calls.append(args)
    hidden = torch.zeros(TOKENS, HC * DIM, dtype=torch.bfloat16)
    mixer.mix(hidden, root.layers[2].norm, None)
    out = torch.zeros(TOKENS, DIM, dtype=torch.bfloat16)
    mixer.mix(hidden, root.layers[2].norm, (out, None, root.layers[1].norm))

    (_, _, *mix_stacks, mix_indices), add_args = calls
    out_stack, _, *add_stacks, add_indices = add_args[3:]
    for stacks, indices in ((mix_stacks, mix_indices), (add_stacks, add_indices)):
        # Whole stacks of the three layers' copies: columns for the gates.
        assert [tuple(s.shape) for s in stacks] == [(2, 3), (2 * HC, 3), (3, DIM)]
        assert indices.dtype == torch.int32
        assert torch.equal(stacks[0][:, indices[0]], want[0])
        assert torch.equal(stacks[1][:, indices[1]], want[1])
        assert torch.equal(stacks[2][indices[2]], want[2])
    assert mix_indices.shape == (3,)
    assert out_stack.shape == (3, DIM)
    assert torch.equal(out_stack[add_indices[3]], want[3])
